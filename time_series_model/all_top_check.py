# early_warning_per_topology.py
import argparse
import copy
import glob
import os
import random
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # no pop-up windows inside the topology loop
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------- CONFIG -----------------------------

mode_data = "both"          # "raw", "AE" or "both" (both = same split, raw vs AE comparison)

AE_weights_path = Path(
    "../results_real/AE_dihedral_261026/dihedral_ae_n_v1/"
    "all_runs_streamed/models/ae_latent64.pt"
)

IN_DIR = "../Autoencoder/cache_dihedrals"
OUT_DIR = "../early_warning_per_topology/"
CSV_FILE = "../lifetimes_data_simple.csv"

STRIDE = 25
MAX_N_COLS = 118
FRAMES_PS = 20 * STRIDE            # 20 ps * 25 = 500 ps per cached row

WINDOW = 20                        # frames
H_NS = 10
H_FRAMES = int(H_NS * 1000 / FRAMES_PS)
CENSOR_PS = 1_000_000              # unf_time >= this -> stable (censored) run

SAMPLE_STRIDE = 4
BS = 128
DROPOUT = 0.2
HIDDEN_DIM = 128
LAYERS = 2
EPOCHS = 30
LR = 1e-4
PATIENCE = 5
WEIGHT_DECAY = 1e-4
SEED = 42

LEAD_BINS_PS = [
    (0, 10_000), (10_000, 25_000), (25_000, 50_000), (50_000, 100_000),
    (100_000, 250_000), (250_000, 500_000), (500_000, 1_000_000),
]

NAME_RE = re.compile(
    rf"_(\d{{3}})_([^_]+)_([^_]+)_(\d+)_bb_dihedrals\.txt_s{STRIDE}\.npy$"
)

# ----------------------------- DATA -------------------------------

def load_run(path, target_dihedrals):
    a = np.nan_to_num(np.load(path).astype(np.float32))
    rad = np.deg2rad(a)
    t, n = rad.shape
    if n > target_dihedrals:
        raise ValueError(f"File has {n} dihedrals, expected at most {target_dihedrals}: {path}")

    x = np.zeros((t, 2 * target_dihedrals), dtype=np.float32)
    mask = np.zeros((t, 2 * target_dihedrals), dtype=np.float32)
    x[:, :n] = np.cos(rad)
    x[:, target_dihedrals:target_dihedrals + n] = np.sin(rad)
    mask[:, :n] = 1.0
    mask[:, target_dihedrals:target_dihedrals + n] = 1.0
    return x, mask, n


def parse_names(path):
    m = NAME_RE.search(os.path.basename(path))
    if m is None:
        raise ValueError(f"Bad file name: {path}")
    seq, top, lay, copy_id = m.groups()
    return int(seq), top.strip(), lay.strip(), int(copy_id)


def build_items(cache_dir, csv_path, min_unf_ps=2 * H_NS * 1000):
    df = pd.read_csv(csv_path)
    df["seq"] = df["seq"].astype(int)
    df["copy"] = df["copy"].astype(int)
    df["top"] = df["top"].astype(str).str.strip()
    df["lay"] = df["lay"].astype(str).str.strip()
    key = df.set_index(["seq", "top", "lay", "copy"])["unf_time"]
    if not key.index.is_unique:
        raise ValueError("Duplicates in the metadata CSV.")

    items = []
    files = sorted(glob.glob(os.path.join(cache_dir, "*.npy")))
    print(f"Found {len(files)} .npy files in {cache_dir}")
    for path in files:
        try:
            run_id = parse_names(path)
        except ValueError:
            continue
        if run_id not in key.index:
            continue
        unf_ps = float(key.loc[run_id])
        if unf_ps < min_unf_ps:
            continue
        items.append((path, unf_ps))
    print(f"{len(items)} runs after filtering.")

    skipped = {"bad_name": 0, "not_in_csv": 0, "too_short": 0}
    for path in files:
        try:
            run_id = parse_names(path)
        except ValueError:
            skipped["bad_name"] += 1
            continue
        if run_id not in key.index:
            skipped["not_in_csv"] += 1
            continue
        unf_ps = float(key.loc[run_id])
        if unf_ps < min_unf_ps:
            skipped["too_short"] += 1
            continue
        items.append((path, unf_ps))
    print("Odrzucone:", skipped)
    return items


def split_runs(items, val_frac=0.15, test_frac=0.20, seed=SEED):
    """Group split by (seq, top, lay), stratified so that train/val/test each get at least
    one group that really unfolds (otherwise there are no positive windows -> AUC undefined).
    Returns None if the topology has fewer than 3 unfolding groups."""
    groups = {}
    for item in items:
        groups.setdefault(parse_names(item[0])[:3], []).append(item)

    def unfolds(k):
        return any(unf < CENSOR_PS for _, unf in groups[k])

    event_keys = sorted(k for k in groups if unfolds(k))
    stable_keys = sorted(k for k in groups if not unfolds(k))
    print(f"  grupy z rozwinięciem: {len(event_keys)}, stabilne: {len(stable_keys)}")
    if len(event_keys) < 3:
        return None

    rng = random.Random(seed)
    tr, va, te = [], [], []
    for keys, need_one in ((event_keys, True), (stable_keys, False)):
        rng.shuffle(keys)
        n_te = round(len(keys) * test_frac)
        n_va = round(len(keys) * val_frac)
        if need_one:
            n_te, n_va = max(1, n_te), max(1, n_va)
        te += keys[:n_te]
        va += keys[n_te:n_te + n_va]
        tr += keys[n_te + n_va:]

    pick = lambda ks: [it for k in ks for it in groups[k]]
    return pick(tr), pick(va), pick(te)


def run_features(path, target_dihedrals, mode, ae_model, device):
    """Whole run -> (T, D) GRU input. The AE is frame-wise (MLP), so encoding the full run once
    and slicing windows gives exactly the same latents as encoding every window separately."""
    x, mask, n_valid = load_run(path, target_dihedrals)
    if mode == "AE":
        with torch.no_grad():
            z = ae_model(torch.from_numpy(x).to(device))[1].cpu()
        feats = torch.cat([z, torch.from_numpy(mask)], dim=-1)
    else:
        feats = torch.from_numpy(np.concatenate([x, mask], axis=-1))
    return feats, n_valid


class EarlyWarningDataset(Dataset):
    """One sample = window of WINDOW frames ending at time t.
    label 1 = collapse within the next H_NS ns; 0 = no collapse in that horizon.
    Windows of stable runs whose horizon is not fully observed are skipped."""

    def __init__(self, items, window_size, horizon_frames, mode, ae_model, device, target_dihedrals):
        self.samples = []
        for path, unf_ps in items:
            feats, n_valid = run_features(path, target_dihedrals, mode, ae_model, device)
            n_frames = feats.shape[0]
            is_censored = unf_ps >= CENSOR_PS

            for end in range(window_size, n_frames + 1, SAMPLE_STRIDE):
                window_end_ps = end * FRAMES_PS
                remaining_ps = unf_ps - window_end_ps
                if remaining_ps <= 0:
                    continue
                remaining_frames = remaining_ps / FRAMES_PS
                if is_censored and remaining_frames <= horizon_frames:
                    continue
                self.samples.append({
                    "x": feats[end - window_size:end],
                    "label": float(remaining_frames <= horizon_frames),
                    "remaining_ps": remaining_ps,
                    "n_valid": n_valid,
                    "run_path": path,
                    "window_end_ps": window_end_ps,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return (s["x"],
                torch.tensor([s["label"]], dtype=torch.float32),
                torch.tensor([s["remaining_ps"]], dtype=torch.float32))


def collate_with_time(batch):
    xs, ys, rem = zip(*batch)
    return torch.stack(xs), torch.stack(ys), torch.stack(rem)

# ----------------------------- MODELS -----------------------------

class AE(nn.Module):
    """Same architecture / layer names as the trained AE: enc.* and dec.*"""

    def __init__(self, n_in, latent, hidden):
        super().__init__()
        h1, h2 = hidden
        self.enc = nn.Sequential(
            nn.Linear(n_in, h1), nn.GELU(), nn.Linear(h1, h2), nn.GELU(), nn.Linear(h2, latent))
        self.dec = nn.Sequential(
            nn.Linear(latent, h2), nn.GELU(), nn.Linear(h2, h1), nn.GELU(),
            nn.Linear(h1, n_in), nn.Tanh())

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def load_ae(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = AE(ck["n_in"], ck["latent"], tuple(ck["hidden"]))
    model.load_state_dict(ck["state_dict"])
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False
    return model, int(ck["latent"]), int(ck["n_in"] // 2)


class WindowGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim, layers, dropout):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, layers,
                          dropout=dropout if layers > 1 else 0.0, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        _, hidden = self.rnn(x)
        return self.head(hidden[-1])

# --------------------------- TRAINING -----------------------------

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / max(n, 1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels, rem = [], [], []
    for x, y, r in loader:
        probs.extend(torch.sigmoid(model(x.to(device))).cpu().numpy().ravel())
        labels.extend(y.numpy().ravel())
        rem.extend(r.numpy().ravel())
    return np.asarray(probs), np.asarray(labels), np.asarray(rem)


def safe_auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def train_model(train_loader, val_loader, input_dim, device, tag):
    torch.manual_seed(SEED)
    model = WindowGRU(input_dim, HIDDEN_DIM, LAYERS, DROPOUT).to(device)

    labels = np.asarray([s["label"] for s in train_loader.dataset.samples])
    n_pos = labels.sum()
    pos_weight = torch.tensor((len(labels) - n_pos) / max(n_pos, 1.0),
                              dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_auc, best_state, patience = -np.inf, copy.deepcopy(model.state_dict()), PATIENCE
    for epoch in range(EPOCHS):
        train_loss = run_epoch(model, train_loader, loss_fn, optimizer, device)
        vp, vl, _ = predict(model, val_loader, device)
        val_auc = safe_auc(vl, vp)
        print(f"  [{tag}] epoch {epoch + 1:02d} | train loss {train_loss:.4f} | val AUC {val_auc:.4f}")

        if not np.isnan(val_auc) and val_auc > best_auc:
            best_auc, best_state, patience = val_auc, copy.deepcopy(model.state_dict()), PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                print("  early stopping")
                break

    model.load_state_dict(best_state)
    return model, best_auc

# ------------------------- EARLY WARNING --------------------------

def auc_by_lead_time(probs, labels, remaining_ps):
    rows = []
    for lo, hi in LEAD_BINS_PS:
        m = (remaining_ps > lo) & (remaining_ps <= hi)
        rows.append({
            "lead_min_ns": lo / 1000, "lead_max_ns": hi / 1000,
            "n_samples": int(m.sum()), "n_positive": int(labels[m].sum()),
            "mean_probability": float(np.mean(probs[m])) if m.sum() else np.nan,
            "auc": safe_auc(labels[m], probs[m]),
        })
    return pd.DataFrame(rows)


def save_window_predictions(dataset, probs, labels, remaining, path):
    rows = []
    for s, p, y, r in zip(dataset.samples, probs, labels, remaining):
        seq, top, lay, cp = parse_names(s["run_path"])
        rows.append({"seq": seq, "top": top, "lay": lay, "copy": cp,
                     "window_end_ns": s["window_end_ps"] / 1000,
                     "remaining_to_event_ns": r / 1000,
                     "true_label": int(y), "predicted_probability": float(p),
                     "n_valid_dihedrals": s["n_valid"]})
    pd.DataFrame(rows).to_csv(path, index=False)


def run_topology(top, items, mode, ae, device):
    """ae = (model, latent_dim, target_dihedrals) or None. Returns (summary_row, lead_table)."""
    tag = f"{top}|{mode}"
    split = split_runs(items)
    if split is None:
        print(f"[{tag}] skipped: fewer than 3 groups with an unfolding run")
        return None, None
    train_items, val_items, test_items = split

    if mode == "AE":
        ae_model, latent_dim, target = ae
        input_dim = latent_dim + 2 * target
    else:
        ae_model, target = None, MAX_N_COLS
        input_dim = 4 * target

    make = lambda its: EarlyWarningDataset(its, WINDOW, H_FRAMES, mode, ae_model, device, target)
    train_ds, val_ds, test_ds = make(train_items), make(val_items), make(test_items)
    print(f"[{tag}] runs {len(train_items)}/{len(val_items)}/{len(test_items)} | "
          f"windows {len(train_ds)}/{len(val_ds)}/{len(test_ds)} | GRU input {input_dim}")

    loader = lambda ds, sh: DataLoader(ds, batch_size=BS, shuffle=sh, collate_fn=collate_with_time)
    model, best_val_auc = train_model(loader(train_ds, True), loader(val_ds, False),
                                      input_dim, device, tag)

    probs, labels, remaining = predict(model, loader(test_ds, False), device)
    overall_auc = safe_auc(labels, probs)
    lead = auc_by_lead_time(probs, labels, remaining)
    print(f"[{tag}] TEST AUC {overall_auc:.4f}")

    out = os.path.join(OUT_DIR, f"top_{top}_{mode}")
    os.makedirs(out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out, "gru.pt"))
    lead.to_csv(os.path.join(out, "auc_by_lead_time.csv"), index=False)
    save_window_predictions(test_ds, probs, labels, remaining,
                            os.path.join(out, "test_window_predictions.csv"))

    row = {"topology": top, "mode": mode,
           "runs_train": len(train_items), "runs_val": len(val_items), "runs_test": len(test_items),
           "windows_test": len(test_ds), "positives_test": int(labels.sum()),
           "best_val_auc": best_val_auc, "test_auc": overall_auc}
    return row, lead

# ------------------------------ MAIN ------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--topo", help="comma-separated, written with '=': --topo=-p-p-p,+l+l-p (default: all)")
    ap.add_argument("--mode", choices=["raw", "AE", "both"], help="overrides mode_data")
    args = ap.parse_args()
    mode_sel = args.mode or mode_data
    modes = ["raw", "AE"] if mode_sel == "both" else [mode_sel]

    os.makedirs(OUT_DIR, exist_ok=True)
    device = get_device()
    print(f"Device: {device}")

    items = build_items(IN_DIR, CSV_FILE)
    by_top = {}
    for it in items:
        by_top.setdefault(parse_names(it[0])[1], []).append(it)

    by_top["ALL"]=items
    print("Topologies:", {t: len(v) for t, v in sorted(by_top.items())})

    ae = None
    if "AE" in modes:
        ae = load_ae(AE_weights_path, device)
        print(f"AE: latent={ae[1]}, expected dihedrals={ae[2]}")

    topologies = args.topo.split(",") if args.topo else sorted(by_top)

    rows, leads = [], {m: {} for m in modes}
    for top in topologies:
        if top not in by_top:
            print(f"[{top}] not found")
            continue
        for mode in modes:
            row, lead = run_topology(top, by_top[top], mode, ae, device)
            if row:
                rows.append(row)
                leads[mode][top] = lead

    if rows:
        summary = pd.DataFrame(rows)
        summary.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
        print("\n=== SUMMARY (test AUC per topology) ===")
        print(summary.to_string(index=False))

        for mode in modes:                       # AUC vs lead time, one line per topology
            if not leads[mode]:
                continue
            plt.figure(figsize=(9, 5))
            for top, lead in leads[mode].items():
                centers = lead["lead_min_ns"] + 0.5 * (lead["lead_max_ns"] - lead["lead_min_ns"])
                plt.plot(centers, lead["auc"], marker="o", label=top)
            plt.axhline(0.5, color="gray", linestyle="--")
            plt.xscale("log")
            plt.xlabel("Time remaining to collapse [ns]")
            plt.ylabel("AUC-ROC")
            plt.title(f"Early warning per topology | window {WINDOW * FRAMES_PS / 1000:g} ns, "
                      f"horizon {H_NS} ns, mode {mode}")
            plt.legend(fontsize=7, ncol=2)
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"auc_vs_lead_time_{mode}.png"), dpi=300)
            plt.close()