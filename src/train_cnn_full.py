"""Pooled 43-subject CNN for the GRABMyo paper + INT8 quantization input.

Same architecture/hparams/splits as the pilot pooled CNN (train_cnn.py),
but participants 1-43. Checkpointed per epoch (model+optimizer+scheduler+
best state) to results/cnn_full43_ckpt.pt; rerunning resumes automatically.
Final: results/cnn_full43.pt (best weights + mu/sd) and cnn_full43.json.
Memory-safe pattern identical to train_cnn.py.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from train_cnn import Net, WinDS, evaluate, trial_acc  # noqa: E402

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "cache"
PARTS = list(range(1, 44))
CKPT = ROOT / "results" / "cnn_full43_ckpt.pt"


def load_norm(session, lo, hi, mu, sd):
    xs, ys, ks = [], [], []
    for p in PARTS:
        d = np.load(CACHE / f"s{session}_p{p}.npz")
        m = (d["trial"] >= lo) & (d["trial"] <= hi)
        xs.append(((d["raw"][m].astype(np.float32) - mu) / sd).astype(np.float16))
        ys.append(d["label"][m])
        ks.append(d["label"][m] * 10 + d["trial"][m] + p * 10000)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ks)


@torch.no_grad()
def evaluate_session(model, session, mu, sd):
    model.eval()
    preds, ys, ks = [], [], []
    for p in PARTS:
        d = np.load(CACHE / f"s{session}_p{p}.npz")
        X = ((d["raw"].astype(np.float32) - mu) / sd).astype(np.float16)
        y = d["label"]
        k = y * 10 + d["trial"] + p * 10000
        ds = WinDS(X, y, k)
        loader = DataLoader(ds, batch_size=512)
        for xb, yb, kb in loader:
            preds.append(model(xb).argmax(1).numpy())
            ys.append(np.array(yb))
            ks.append(np.array(kb))
        del X, ds
    pred = np.concatenate(preds)
    y = np.concatenate(ys)
    k = np.concatenate(ks)
    return {"win_acc": float((pred == y).mean()),
            "trial_acc": trial_acc(pred, k, y)}


def main():
    torch.manual_seed(0)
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
    print(f"train windows: {n}", flush=True)

    Xtr, ytr, ktr = load_norm(1, 1, 5, mu, sd)
    Xva, yva, kva = load_norm(1, 6, 7, mu, sd)
    tr = DataLoader(WinDS(Xtr, ytr, ktr), batch_size=256, shuffle=True)
    va = DataLoader(WinDS(Xva, yva, kva), batch_size=512)

    model = Net()
    n_param = sum(p.numel() for p in model.parameters())
    print(f"params: {n_param}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    crit = nn.CrossEntropyLoss()

    start_ep, best, best_state, patience = 0, -1.0, None, 0
    if CKPT.exists():
        ck = torch.load(CKPT)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_ep = ck["epoch"] + 1
        best, best_state, patience = ck["best"], ck["best_state"], ck["patience"]
        print(f"resumed from checkpoint at epoch {start_ep} (best {best:.3f})",
              flush=True)

    for ep in range(start_ep, 30):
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
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "best": best,
                    "best_state": best_state, "patience": patience}, CKPT)
        if patience >= 6:
            print("early stop", flush=True)
            break

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "mu": mu, "sd": sd,
                "best_val_win": best}, ROOT / "results" / "cnn_full43.pt")
    results = {"params": n_param, "best_val_win": best,
               "within_day": evaluate(model, va),
               "cross_day_s2": evaluate_session(model, 2, mu, sd),
               "cross_day_s3": evaluate_session(model, 3, mu, sd)}
    print(json.dumps(results, indent=2), flush=True)
    out = ROOT / "results" / "cnn_full43.json"
    out.write_text(json.dumps(results, indent=2))
    CKPT.unlink(missing_ok=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
