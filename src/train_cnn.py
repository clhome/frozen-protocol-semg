"""Compact 1D-CNN baseline for the GRABMyo pilot (frozen design: DESIGN.md).

Pooled across pilot subjects 1-20. Train = Session 1 trials 1-5,
val/test-within-day = Session 1 trials 6-7, cross-day = Sessions 2 and 3.
Input: raw windows (28 ch, 256 samples @1024 Hz) from the cache, float16 on disk.
Memory-safe: train/val held as NORMALIZED float16 numpy (~1.4 GB total);
batches converted to float32 per sample in the Dataset; S2/S3 evaluated
one subject-session file at a time, never held in RAM.
Per-channel z-score from the train split only.
Saves results/cnn.json (best-epoch evals). Torch lives in the sleep venv.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "cache"
PARTS = list(range(1, 21))


class Net(nn.Module):
    def __init__(self, n_cls=17):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(28, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_cls))

    def forward(self, x):
        return self.fc(self.net(x).squeeze(-1))


class WinDS(Dataset):
    """Holds normalized float16 windows; converts one sample at a time."""

    def __init__(self, X, y, k):
        self.X, self.y, self.k = X, y, k

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (torch.from_numpy(self.X[i].astype(np.float32)),
                int(self.y[i]), int(self.k[i]))


def load_norm(session, lo, hi, mu, sd):
    xs, ys, ks = [], [], []
    for p in PARTS:
        d = np.load(CACHE / f"s{session}_p{p}.npz")
        m = (d["trial"] >= lo) & (d["trial"] <= hi)
        xs.append(((d["raw"][m].astype(np.float32) - mu) / sd).astype(np.float16))
        ys.append(d["label"][m])
        ks.append(d["label"][m] * 10 + d["trial"][m] + p * 10000)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ks)


def trial_acc(pred, key, y):
    out, yt = [], []
    for k in np.unique(key):
        m = key == k
        vals, counts = np.unique(pred[m], return_counts=True)
        out.append(vals[np.argmax(counts)])
        yt.append(y[m][0])
    return float((np.array(out) == np.array(yt)).mean())


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, ys, ks = [], [], []
    for xb, yb, kb in loader:
        preds.append(model(xb).argmax(1).numpy())
        ys.append(np.array(yb))
        ks.append(np.array(kb))
    pred = np.concatenate(preds)
    y = np.concatenate(ys)
    k = np.concatenate(ks)
    return {"win_acc": float((pred == y).mean()),
            "trial_acc": trial_acc(pred, k, y)}


@torch.no_grad()
def evaluate_session(model, session, mu, sd):
    """Evaluate one session file-by-file (memory-safe)."""
    model.eval()
    preds, ys, ks = [], [], []
    for p in PARTS:
        d = np.load(CACHE / f"s{session}_p{p}.npz")
        X = ((d["raw"].astype(np.float32) - mu) / sd).astype(np.float16)
        y = d["label"]
        k = y * 10 + d["trial"] + p * 10000
        ds = WinDS(X, y, k)
        for i in range(0, len(ds), 512):
            xb = torch.stack([torch.from_numpy(ds[j][0].numpy())
                              for j in range(i, min(i + 512, len(ds)))])
            preds.append(model(xb).argmax(1).numpy())
            ys.append(y[i:min(i + 512, len(ds))])
            ks.append(k[i:min(i + 512, len(ds))])
        del X, ds
    pred = np.concatenate(preds)
    y = np.concatenate(ys)
    k = np.concatenate(ks)
    return {"win_acc": float((pred == y).mean()),
            "trial_acc": trial_acc(pred, k, y)}


def main():
    torch.manual_seed(0)
    # train stats from Session 1 trials 1-5 (computed file-by-file, float32 temp)
    sums, sqs, n = None, None, 0
    for p in PARTS:
        d = np.load(CACHE / f"s1_p{p}.npz")
        m = d["trial"] <= 5
        X = d["raw"][m].astype(np.float32)
        sums = X.sum(axis=(0, 2)) if sums is None else sums + X.sum(axis=(0, 2))
        sqs = (X ** 2).sum(axis=(0, 2)) if sqs is None else sqs + (X ** 2).sum(axis=(0, 2))
        n += X.shape[0]
        del X
    mu = (sums / n).reshape(28, 1)
    sd = (np.sqrt(np.maximum(sqs / n - (sums / n) ** 2, 1e-8)) + 1e-6).reshape(28, 1)
    print(f"train windows: {n}, mu/sd ready", flush=True)

    Xtr, ytr, ktr = load_norm(1, 1, 5, mu, sd)
    Xva, yva, kva = load_norm(1, 6, 7, mu, sd)
    tr = DataLoader(WinDS(Xtr, ytr, ktr), batch_size=256, shuffle=True)
    va = DataLoader(WinDS(Xva, yva, kva), batch_size=512)
    del Xtr, ytr, ktr  # Dataset holds refs; keep Xva alive via va loader

    model = Net()
    n_param = sum(p.numel() for p in model.parameters())
    print(f"params: {n_param}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    crit = nn.CrossEntropyLoss()

    best, best_state, patience = -1.0, None, 0
    for ep in range(30):
        model.train()
        for xb, yb, _ in tr:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
        sched.step()
        r = evaluate(model, va)
        print(f"epoch {ep}: val win {r['win_acc']:.3f} trial {r['trial_acc']:.3f}",
              flush=True)
        if r["win_acc"] > best:
            best, best_state, patience = r["win_acc"], {
                k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 6:
                print("early stop", flush=True)
                break

    model.load_state_dict(best_state)
    results = {"params": n_param, "best_val_win": best,
               "within_day": evaluate(model, va),
               "cross_day_s2": evaluate_session(model, 2, mu, sd),
               "cross_day_s3": evaluate_session(model, 3, mu, sd)}
    print(json.dumps(results, indent=2), flush=True)
    out = ROOT / "results" / "cnn.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
