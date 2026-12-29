"""Pooled CNN on DB6 (16 ch, 8 classes), frozen protocol.

Train: all 10 subjects, session 0, trials 1-8; val: session 0 trials
9-12 (early stop). Cross-session: sessions 1-9 (trials 1-12).
Same compact architecture as the GRABMyo CNN, input adapted to
(16, 250). Per-epoch checkpoint to results/cnn_db6_ckpt.pt (resume-safe);
final results/cnn_db6.json + results/cnn_db6.pt.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "db6" / "cache"
SUBJS = list(range(1, 11))
torch.manual_seed(0)
np.random.seed(0)


class Net(nn.Module):
    def __init__(self, in_ch=16, n_cls=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, 9, padding=4), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(64, n_cls)

    def forward(self, x):
        return self.fc(self.net(x).squeeze(-1))


class WinDS(Dataset):
    def __init__(self, X, y, k):
        self.X, self.y, self.k = X, y, k

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (torch.from_numpy(self.X[i].astype(np.float32)),
                int(self.y[i]), int(self.k[i]))


def trial_acc(pred, key, y):
    ok, tot = 0, 0
    for k in np.unique(key):
        m = key == k
        vals, cnts = np.unique(pred[m], return_counts=True)
        ok += int(vals[np.argmax(cnts)] == y[m][0])
        tot += 1
    return ok / tot


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, ys, ks = [], [], []
    for xb, yb, kb in loader:
        preds.append(model(xb).argmax(1).numpy())
        ys.append(yb.numpy())
        ks.append(kb.numpy())
    pred = np.concatenate(preds)
    y = np.concatenate(ys)
    k = np.concatenate(ks)
    return {"win_acc": float((pred == y).mean()),
            "trial_acc": trial_acc(pred, k, y)}


def load(sess, parts, lo=None, hi=None):
    xs, ys, ks = [], [], []
    for p in parts:
        d = np.load(CACHE / f"sub{p}_sess{sess}.npz")
        m = np.ones(len(d["label"]), dtype=bool)
        if lo is not None:
            m = (d["trial"] >= lo) & (d["trial"] <= hi)
        xs.append(d["raw"][m])
        ys.append(d["label"][m])
        ks.append(d["label"][m] * 100 + d["trial"][m] + p * 100000)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ks)


def main():
    Xtr_raw, ytr, _ = load(0, SUBJS, 1, 8)
    mu = Xtr_raw.astype(np.float32).mean(axis=(0, 2), keepdims=True)
    sd = Xtr_raw.astype(np.float32).std(axis=(0, 2), keepdims=True) + 1e-6

    def norm(X):
        return ((X.astype(np.float32) - mu) / sd).astype(np.float16)

    Xtr = norm(Xtr_raw)
    del Xtr_raw
    Xva_raw, yva, kva = load(0, SUBJS, 9, 12)
    Xva = norm(Xva_raw)
    del Xva_raw
    train_ds = WinDS(Xtr, ytr, np.zeros(len(ytr), dtype=int))
    va_loader = DataLoader(WinDS(Xva, yva, kva), batch_size=512)
    print(f"train {len(ytr)} val {len(yva)}", flush=True)

    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    lossf = nn.CrossEntropyLoss()
    best, best_state, patience, start_epoch = 0.0, None, 0, 0
    ckpt = ROOT / "results" / "cnn_db6_ckpt.pt"
    if ckpt.exists():
        ck = torch.load(ckpt)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best, best_state = ck["best"], ck["best_state"]
        patience, start_epoch = ck["patience"], ck["epoch"] + 1
        print(f"resumed from checkpoint at epoch {start_epoch} (best {best:.3f})",
              flush=True)
    print("params:", sum(p.numel() for p in model.parameters()), flush=True)

    for epoch in range(start_epoch, 30):
        model.train()
        loader = DataLoader(train_ds, batch_size=256, shuffle=True)
        for xb, yb, _ in loader:
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        r = evaluate(model, va_loader)
        print(f"epoch {epoch}: val win {r['win_acc']:.3f} "
              f"trial {r['trial_acc']:.3f}", flush=True)
        if r["win_acc"] > best:
            best = r["win_acc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "best": best,
                    "best_state": best_state, "patience": patience,
                    "epoch": epoch}, ckpt)
        if patience >= 6:
            print("early stop", flush=True)
            break

    model.load_state_dict(best_state)
    out = {"params": sum(p.numel() for p in model.parameters()),
           "best_val_win": best, "within_day": evaluate(model, va_loader)}
    for sess in range(1, 10):
        X, y, k = load(sess, SUBJS)
        Xn = norm(X)
        del X
        out[f"sess{sess}"] = evaluate(
            model, DataLoader(WinDS(Xn, y, k), batch_size=512))
        del Xn
        print(f"sess{sess}: {out[f'sess{sess}']}", flush=True)
    torch.save({"state_dict": best_state, "mu": mu, "sd": sd},
               ROOT / "results" / "cnn_db6.pt")
    (ROOT / "results" / "cnn_db6.json").write_text(json.dumps(out, indent=2))
    ckpt.unlink(missing_ok=True)
    print("wrote results/cnn_db6.json", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"elapsed {time.time() - t0:.0f}s", flush=True)
