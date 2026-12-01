import os
import sys
import re
import time
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# ====================================================================
# Config
# ====================================================================

mode_data = "AE"  # "raw" or "AE"
AE_weights_path = Path(
    '../results_real/AE_dihedral_261026/dihedral_ae_n_v1/all_runs_streamed/models/ae_latent64.pt'
)

IN_DIR = Path('../Autoencoder/cache_dihedrals/')
OUT_DIR = Path('../struc_rec_dih_test/')
STRIDE = 25

N_COLS = 118
ANGLE_DIM = 2 * N_COLS
MASK_DIM = N_COLS

frames_train = 500
max_samples_per_epoch = 200_000
frames_val = 20
frames_test = 150

val_size = 0.1
test_size = 0.1

hidden_dims = 128
batch_size = 256
drop = 0.3

LR = 1e-4
WD = 1e-4
use_class_weights = False
seq_loss_weight = 1.0

patience = 10
epoches = 40
rnd_state = 69
log_every = 100

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

if device.type == "cuda" and sys.platform.startswith("linux"):
    n_workers = 4
else:
    n_workers = 0


# ====================================================================
# Vocabularies
# ====================================================================

replace_vocab = {
    '+l+l+l': 'nl_wl_nl', '+l+l+p': 'nl_wl_lp',
    '+l+p+l': 'nl_sp_wl', '+l+p+p': 'nl_sp_sp',
    '+ld-l': 'nl_d_wl', '+ld-p': 'nl_d_sp',
    '+p+l+l': 'lp_nl_wl', '+p+l+p': 'lp_nl_sp',
    '+p+p+l': 'lp_lp_nl', '+p+p+p': 'lp_lp_lp',
    '+pd-l': 'lp_d_nl', '+pd-p': 'lp_d_lp',
    '-l-l-l': 'wl_nl_wl', '-l-l-p': 'wl_nl_sp',
    '-l-p-l': 'wl_lp_nl', '-l-p-p': 'wl_lp_lp',
    '-ld+l': 'wl_d_nl', '-ld+p': 'wl_d_lp',
    '-p-l-l': 'sp_wl_nl', '-p-l-p': 'sp_wl_lp',
    '-p-p-l': 'sp_sp_wl', '-p-p-p': 'sp_sp_sp',
    '-pd+l': 'sp_d_wl', '-pd+p': 'sp_d_sp',
    'd+pd': 'd_sp_d', 'd-pd': 'd_lp_d'
}

inv_replace = {v: k for k, v in replace_vocab.items()}

vocab_top = ['lp', 'sp', 'nl', 'wl', 'd']
vocab_seq = ['1', '2', '3', '4']

vocab = {}
token_id = 0
for t in vocab_top:
    for s in vocab_seq:
        vocab[f'{t}_{s}'] = token_id
        token_id += 1

inverse_vocab = {v: k for k, v in vocab.items()}

valid_topologies = sorted(set(replace_vocab.values()))
topology_to_id = {t: i for i, t in enumerate(valid_topologies)}
id_to_topology = {i: t for t, i in topology_to_id.items()}
N_TOPOLOGIES = len(valid_topologies)

alts = sorted(set(replace_vocab) | set(replace_vocab.values()), key=len, reverse=True)
ALT = "|".join(re.escape(a) for a in alts)
SEP = r"[_/\\]"
PAT = re.compile(rf"{SEP}([1-4]{{3}}){SEP}({ALT}){SEP}")


# ====================================================================
# Helpers
# ====================================================================

def load_coder(cpkt, device):
    ck = torch.load(cpkt, map_location=device, weights_only=False)

    model = AE(
        n_in=ck['n_in'],
        latent=ck['latent'],
        HIDDEN=tuple(ck['hidden']),
    )

    model.load_state_dict(ck['state_dict'])
    model.eval().to(device)

    return model, list(ck['all_names']), ck


def labels_from_path(name):
    hits = list(PAT.finditer(str(name)))

    if not hits:
        raise ValueError(f"no seq/top found in {name}")

    seq, top_raw = hits[-1].groups()
    top = replace_vocab.get(top_raw, top_raw).split("_")

    token_labels = [vocab[f"{t}_{c}"] for t, c in zip(top, seq)]
    topology_label = topology_to_id["_".join(top)]

    return token_labels, topology_label


def decode(ids):
    ids = np.atleast_1d(ids)
    parts = [inverse_vocab[int(i)].split("_") for i in ids]

    top = "_".join(p[0] for p in parts)
    seq = "".join(p[1] for p in parts)

    return top, seq


def build_manifest(in_dir, stride):
    manifest, skipped = {}, []
    name_re = re.compile(rf"_s{stride}(-kopia)?\.npy$")

    for f in sorted(in_dir.glob("*.npy")):
        if not name_re.search(f.name):
            continue

        is_copy = "-kopia" in f.name
        base = f.name.replace("-kopia", "")

        if is_copy and base in manifest:
            continue

        try:
            token_labels, topology_label = labels_from_path(base)
        except (ValueError, KeyError) as e:
            skipped.append((f.name, str(e)))
            continue

        T, C = np.load(f, mmap_mode="r").shape

        if C > N_COLS:
            skipped.append((f.name, f"{C} columns > N_COLS={N_COLS}"))
            continue

        manifest[base] = {
            "cache_file": str(f),
            "labels": token_labels,
            "topology_label": topology_label,
            "n_frames": int(T),
            "n_cols": int(C),
        }

    return manifest, skipped


def check_imbalance(manifest, train_runs, out_dir):
    n_tok = len(vocab)

    all_counts = np.zeros(n_tok, dtype=np.int64)
    tr_counts = np.zeros(n_tok, dtype=np.int64)

    for r in manifest:
        for t in manifest[r]["labels"]:
            all_counts[t] += 1

    for r in train_runs:
        for t in manifest[r]["labels"]:
            tr_counts[t] += 1

    total_tr = tr_counts.sum()
    nonzero = tr_counts[tr_counts > 0]
    ratio = nonzero.max() / nonzero.min() if len(nonzero) else float("inf")
    zero_tokens = [inverse_vocab[i] for i, c in enumerate(tr_counts) if c == 0]

    print(
        f"Token imbalance (train, {total_tr} slots): "
        f"max/min={ratio:.2f}x | missing in train={zero_tokens}",
        flush=True,
    )

    df = pd.DataFrame({
        "token_id": np.arange(n_tok),
        "token": [inverse_vocab[i] for i in range(n_tok)],
        "train_count": tr_counts,
        "train_pct": np.round(tr_counts / max(total_tr, 1) * 100, 4),
        "all_count": all_counts,
    }).sort_values("train_count", ascending=False)

    df.to_csv(out_dir / "token_imbalance.csv", index=False)

    weights = np.zeros(n_tok, dtype=np.float32)

    for i, c in enumerate(tr_counts):
        weights[i] = total_tr / (n_tok * c) if c > 0 else 0.0

    if weights.sum() > 0:
        weights = weights / weights[weights > 0].mean()

    return torch.tensor(weights, dtype=torch.float32)


def forward_angles(x, AE_model):
    """
    x: (B, 236) in AE-compatible order: [cos(118), sin(118)]

    Returns:
        raw mode: x, shape (B, 236)
        AE mode:  latent, shape (B, latent_size)
    """
    x = x.to(device)

    if mode_data == "AE" and AE_model is not None:
        _, latent = AE_model(x)
        return latent

    return x


# ====================================================================
# Dataset
# ====================================================================

class DihedralDataset(Dataset):
    """
    Returns:
        x:      (236,) = [cos(118), sin(118)] — exactly AE input format
        mask:   (118,) = 1 for real dihedral, 0 for padding
        y_tok:  (3,) token labels
        y_top:  scalar topology label
    """

    def __init__(self, runs, manifest, frames, fixed=True, n_samples=None):
        self.runs = list(runs)
        self.m = manifest
        self.fixed = fixed

        self.T = np.array([manifest[r]["n_frames"] for r in self.runs])

        if fixed:
            self.run_of = np.repeat(np.arange(len(self.runs)), frames)
            self.t_of = np.concatenate([
                np.linspace(0, T - 1, frames).astype(np.int64)
                for T in self.T
            ])
            self.length = len(self.run_of)
        else:
            self.length = n_samples if n_samples is not None else len(self.runs) * frames

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        if self.fixed:
            ri, t = int(self.run_of[i]), int(self.t_of[i])
        else:
            ri = int(torch.randint(len(self.runs), (1,)))
            t = int(torch.randint(int(self.T[ri]), (1,)))

        r = self.runs[ri]

        row = np.array(
            np.load(self.m[r]["cache_file"], mmap_mode="r")[t],
            dtype=np.float32,
        )[:N_COLS]

        n_real = len(row)

        deg = np.zeros(N_COLS, dtype=np.float32)
        deg[:n_real] = row

        mask = np.zeros(N_COLS, dtype=np.float32)
        mask[:n_real] = 1.0

        rad = np.deg2rad(deg)

        # AE-compatible order: cosines first, then sines.
        x = np.concatenate([
            np.cos(rad) * mask,
            np.sin(rad) * mask,
        ]).astype(np.float32)

        return (
            torch.from_numpy(np.nan_to_num(x)),
            torch.from_numpy(mask),
            torch.tensor(self.m[r]["labels"], dtype=torch.long),
            torch.tensor(self.m[r]["topology_label"], dtype=torch.long),
        )


def make_loaders(manifest, train_runs, val_runs, test_runs, bs=batch_size, workers=n_workers):
    pin = device.type == "cuda"
    n_train = min(len(train_runs) * frames_train, max_samples_per_epoch)
    w_eval = min(workers, 2)

    tr = DataLoader(
        DihedralDataset(
            train_runs, manifest, frames_train,
            fixed=False, n_samples=n_train,
        ),
        batch_size=bs,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=pin,
    )

    va = DataLoader(
        DihedralDataset(val_runs, manifest, frames_val),
        batch_size=bs,
        shuffle=False,
        num_workers=w_eval,
        persistent_workers=w_eval > 0,
        pin_memory=pin,
    )

    te = DataLoader(
        DihedralDataset(test_runs, manifest, frames_test),
        batch_size=bs,
        shuffle=False,
        num_workers=w_eval,
        persistent_workers=w_eval > 0,
        pin_memory=pin,
    )

    return tr, va, te


# ====================================================================
# Models
# ====================================================================

class AE(nn.Module):
    """
    Compatible with checkpoints created by Autoencoder_dihedral.py.

    forward(x) returns:
        reconstruction, latent
    """

    def __init__(self, n_in, latent, HIDDEN):
        super().__init__()
        h1, h2 = HIDDEN

        self.enc = nn.Sequential(
            nn.Linear(n_in, h1), nn.GELU(),
            nn.Linear(h1, h2), nn.GELU(),
            nn.Linear(h2, latent),
        )

        self.dec = nn.Sequential(
            nn.Linear(latent, h2), nn.GELU(),
            nn.Linear(h2, h1), nn.GELU(),
            nn.Linear(h1, n_in), nn.Tanh(),
        )

    def forward(self, x):
        z = self.enc(x)
        reconstruction = self.dec(z)
        return reconstruction, z


class StructuralPred(nn.Module):
    """
    Inputs:
        angles: raw [cos, sin] or AE latent
        mask:   118-dimensional validity mask

    Outputs:
        topology: one of 26 valid G4 topologies
        seq_1/2/3: sequence digit at each position
    """

    def __init__(self, angle_dim, mask_dim=MASK_DIM, hidden_dim=hidden_dims):
        super().__init__()

        self.angle_proj = nn.Linear(angle_dim, hidden_dim)
        self.mask_proj = nn.Linear(mask_dim, hidden_dim)

        self.backbone = nn.Sequential(
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
        )

        self.topology_head = nn.Linear(hidden_dim, N_TOPOLOGIES)
        self.seq_head_1 = nn.Linear(hidden_dim, len(vocab_seq))
        self.seq_head_2 = nn.Linear(hidden_dim, len(vocab_seq))
        self.seq_head_3 = nn.Linear(hidden_dim, len(vocab_seq))

    def forward(self, angles, mask):
        h = self.angle_proj(angles) + self.mask_proj(mask)
        h = self.backbone(h)

        return {
            "topology": self.topology_head(h),
            "seq_1": self.seq_head_1(h),
            "seq_2": self.seq_head_2(h),
            "seq_3": self.seq_head_3(h),
        }


# ====================================================================
# Loss
# ====================================================================

def loss_fn(outputs, y_tokens, y_topology, criterion_top, criterion_seq):
    loss_top = criterion_top(outputs["topology"], y_topology)

    loss_seq = (
        criterion_seq(outputs["seq_1"], y_tokens[:, 0])
        + criterion_seq(outputs["seq_2"], y_tokens[:, 1])
        + criterion_seq(outputs["seq_3"], y_tokens[:, 2])
    ) / 3.0

    loss = loss_top + seq_loss_weight * loss_seq

    return loss, loss_top, loss_seq


# ====================================================================
# Evaluation
# ====================================================================

@torch.no_grad()
def eval_loss(model, dl, criterion_top, criterion_seq, AE_model):
    model.eval()

    total, top_total, seq_total, n = 0.0, 0.0, 0.0, 0

    for x, mask, y_tokens, y_top in dl:
        x = forward_angles(x, AE_model)
        x, mask = x.to(device), mask.to(device)
        y_tokens, y_top = y_tokens.to(device), y_top.to(device)

        outputs = model(x, mask)

        loss, loss_top, loss_seq = loss_fn(
            outputs, y_tokens, y_top, criterion_top, criterion_seq
        )

        bs = len(x)
        total += loss.item() * bs
        top_total += loss_top.item() * bs
        seq_total += loss_seq.item() * bs
        n += bs

    return total / n, top_total / n, seq_total / n


@torch.no_grad()
def eval_per_run(model, dl, runs, manifest, frames, AE_model):
    model.eval()

    top_probs_all, seq_probs_all = [], []

    for x, mask, _, _ in dl:
        x = forward_angles(x, AE_model)
        outputs = model(x.to(device), mask.to(device))

        top_probs_all.append(
            F.softmax(outputs["topology"], dim=1).cpu()
        )

        seq_probs = torch.stack([
            F.softmax(outputs["seq_1"], dim=1),
            F.softmax(outputs["seq_2"], dim=1),
            F.softmax(outputs["seq_3"], dim=1),
        ], dim=2)

        seq_probs_all.append(seq_probs.cpu())

    top_probs = torch.cat(top_probs_all)
    seq_probs = torch.cat(seq_probs_all)

    top_probs = top_probs.view(len(runs), frames, N_TOPOLOGIES).mean(1)
    seq_probs = seq_probs.view(len(runs), frames, 3, len(vocab_seq)).mean(1)

    top_pred = top_probs.argmax(dim=1)
    seq_pred = seq_probs.argmax(dim=2)

    y_top = torch.tensor([manifest[r]["topology_label"] for r in runs])
    y_tokens = torch.tensor([manifest[r]["labels"] for r in runs])

    pred_tokens = torch.empty_like(y_tokens)

    for i, (top_id, seq_ids) in enumerate(zip(top_pred, seq_pred)):
        top_name = id_to_topology[int(top_id)]
        top_parts = top_name.split("_")

        for p in range(3):
            seq_digit = int(seq_ids[p]) + 1
            pred_tokens[i, p] = vocab[f"{top_parts[p]}_{seq_digit}"]

    topology_acc = (top_pred == y_top).float().mean().item() * 100
    full_acc = (pred_tokens == y_tokens).all(dim=1).float().mean().item() * 100
    two_of_three = ((pred_tokens == y_tokens).sum(dim=1) == 2).float().mean().item() * 100
    token_acc = (pred_tokens == y_tokens).float().mean().item() * 100

    return {
        "topology_acc": topology_acc,
        "full_acc": full_acc,
        "two_of_three": two_of_three,
        "token_acc": token_acc,
        "top_pred": top_pred,
        "seq_pred": seq_pred,
        "pred_tokens": pred_tokens,
        "y_top": y_top,
        "y_tokens": y_tokens,
        "top_probs": top_probs,
        "seq_probs": seq_probs,
    }


def coverage_report(manifest, train_runs, test_runs):
    seen_topologies = {manifest[r]["topology_label"] for r in train_runs}
    covered = [manifest[r]["topology_label"] in seen_topologies for r in test_runs]

    print(
        f"test topologies seen in training: {sum(covered)}/{len(covered)}",
        flush=True,
    )


# ====================================================================
# Plots and CSV
# ====================================================================

def make_plots(y_true_tokens, y_pred_tokens, y_true_top, y_pred_top, out_dir):
    labels = [inverse_vocab[i] for i in range(len(vocab))]

    cm = confusion_matrix(
        y_true_tokens.reshape(-1),
        y_pred_tokens.reshape(-1),
        labels=range(len(vocab)),
    )

    plt.figure(figsize=(12, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted token")
    plt.ylabel("True token")
    plt.title("Token-level confusion matrix")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=300)
    plt.close()

    cm_top = confusion_matrix(
        y_true_top,
        y_pred_top,
        labels=range(N_TOPOLOGIES),
    )

    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm_top,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=valid_topologies,
        yticklabels=valid_topologies,
    )
    plt.xlabel("Predicted topology")
    plt.ylabel("True topology")
    plt.title("Topology-level confusion matrix")
    plt.tight_layout()
    plt.savefig(out_dir / "topology_confusion_matrix.png", dpi=300)
    plt.close()


def save_predictions_csv(
    path,
    test_runs,
    y_true_tokens,
    y_pred_tokens,
    y_true_top,
    y_pred_top,
    top_probs,
    seq_probs,
):
    rows = []

    for i, run in enumerate(test_runs):
        t_top, t_seq = decode(y_true_tokens[i])

        p_top = id_to_topology[int(y_pred_top[i])]
        _, p_seq = decode(y_pred_tokens[i])

        rows.append({
            "run": run,
            "true_top": t_top,
            "true_top_raw": inv_replace.get(t_top, ""),
            "true_seq": t_seq,
            "pred_top": p_top,
            "pred_top_raw": inv_replace.get(p_top, ""),
            "pred_seq": p_seq,
            "topology_conf": round(float(top_probs[i, y_pred_top[i]]), 4),
            "seq_conf_1": round(float(seq_probs[i, 0].max()), 4),
            "seq_conf_2": round(float(seq_probs[i, 1].max()), 4),
            "seq_conf_3": round(float(seq_probs[i, 2].max()), 4),
            "tokens_correct": int((y_true_tokens[i] == y_pred_tokens[i]).sum()),
            "all_correct": bool((y_true_tokens[i] == y_pred_tokens[i]).all()),
            "valid_topology": True,
        })

    pd.DataFrame(rows).to_csv(path, index=False)


# ====================================================================
# Main
# ====================================================================

def main():
    print(
        f"device: {device}, workers: {n_workers}, mode: {mode_data}",
        flush=True,
    )

    os.makedirs(OUT_DIR, exist_ok=True)

    torch.manual_seed(rnd_state)
    np.random.seed(rnd_state)

    manifest, skipped = build_manifest(IN_DIR, STRIDE)

    print(f"{len(manifest)} runs, {len(skipped)} skipped", flush=True)

    for name, why in skipped[:10]:
        print("  skipped:", name[-60:], "|", why)

    assert manifest, f"no usable _s{STRIDE}.npy files in {IN_DIR.resolve()}"

    runs = list(manifest)

    # Split by topology label: all runs with the same topology stay together.
    groups = [str(manifest[r]["topology_label"]) for r in runs]

    print(f"{len(set(groups))} distinct topology classes", flush=True)

    idx = np.arange(len(runs))

    tr, te = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=rnd_state,
        ).split(idx, groups=groups)
    )

    trainval_runs = [runs[i] for i in tr]
    test_runs = [runs[i] for i in te]

    g_tv = [groups[i] for i in tr]

    tr2, va2 = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=val_size,
            random_state=rnd_state,
        ).split(np.arange(len(trainval_runs)), groups=g_tv)
    )

    train_runs = [trainval_runs[i] for i in tr2]
    val_runs = [trainval_runs[i] for i in va2]

    print(
        f"train {len(train_runs)} | val {len(val_runs)} | "
        f"test {len(test_runs)} runs",
        flush=True,
    )

    coverage_report(manifest, train_runs, test_runs)

    cls_weights = check_imbalance(manifest, train_runs, OUT_DIR).to(device)

    AE_model = None

    if mode_data == "AE":
        AE_model, _, ckpt = load_coder(AE_weights_path, device)

        for p in AE_model.parameters():
            p.requires_grad = False

        angle_dim = ckpt["latent"]
        print(f"AE latent size: {angle_dim}", flush=True)

    else:
        angle_dim = ANGLE_DIM
        print(f"Raw dihedrals used: {angle_dim} angle features", flush=True)

    train_loader, val_loader, test_loader = make_loaders(
        manifest, train_runs, val_runs, test_runs
    )

    print(f"{len(train_loader)} batches per epoch", flush=True)

    model = StructuralPred(
        angle_dim=angle_dim,
        mask_dim=MASK_DIM,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WD)

    criterion_top = nn.CrossEntropyLoss()
    criterion_seq = nn.CrossEntropyLoss(
        weight=cls_weights if use_class_weights else None
    )

    best_val = float("inf")
    bad_epochs = 0
    best_state = None
    t0 = time.time()

    for epoch in range(epoches):
        model.train()
        total, total_top, total_seq = 0.0, 0.0, 0.0

        for b, (x, mask, y_tokens, y_top) in enumerate(train_loader):
            x = forward_angles(x, AE_model)
            x, mask = x.to(device), mask.to(device)
            y_tokens, y_top = y_tokens.to(device), y_top.to(device)

            optimizer.zero_grad()

            outputs = model(x, mask)

            loss, loss_top, loss_seq = loss_fn(
                outputs, y_tokens, y_top, criterion_top, criterion_seq
            )

            loss.backward()
            optimizer.step()

            total += loss.item()
            total_top += loss_top.item()
            total_seq += loss_seq.item()

            if b % log_every == 0:
                print(
                    f"epoch {epoch + 1}/{epoches} "
                    f"batch {b}/{len(train_loader)} "
                    f"loss {loss.item():.4f} "
                    f"(top {loss_top.item():.4f}, seq {loss_seq.item():.4f}) "
                    f"{time.time() - t0:.0f}s",
                    flush=True,
                )

        train_loss = total / len(train_loader)

        val_loss, val_top_loss, val_seq_loss = eval_loss(
            model, val_loader, criterion_top, criterion_seq, AE_model
        )

        print(
            f"Epoch {epoch + 1}/{epoches} | "
            f"train loss {train_loss:.4f} | "
            f"val loss {val_loss:.4f} | "
            f"val top {val_top_loss:.4f} | "
            f"val seq {val_seq_loss:.4f} | "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )

        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1

            if bad_epochs >= patience:
                print("Early stopping", flush=True)
                break

    torch.save(best_state, OUT_DIR / "model.pth")
    model.load_state_dict(best_state)

    result = eval_per_run(
        model,
        test_loader,
        test_runs,
        manifest,
        frames=frames_test,
        AE_model=AE_model,
    )

    print(
        f"Topology acc: {result['topology_acc']:.2f}% | "
        f"Full acc: {result['full_acc']:.2f}% | "
        f"2/3 tokens: {result['two_of_three']:.2f}% | "
        f"Token acc: {result['token_acc']:.2f}%",
        flush=True,
    )

    make_plots(
        result["y_tokens"].numpy(),
        result["pred_tokens"].numpy(),
        result["y_top"].numpy(),
        result["top_pred"].numpy(),
        OUT_DIR,
    )

    save_predictions_csv(
        OUT_DIR / "predictions.csv",
        test_runs,
        result["y_tokens"].numpy(),
        result["pred_tokens"].numpy(),
        result["y_top"].numpy(),
        result["top_pred"].numpy(),
        result["top_probs"].numpy(),
        result["seq_probs"].numpy(),
    )

    print("done", flush=True)


if __name__ == "__main__":
    main()