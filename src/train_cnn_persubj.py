"""Per-subject compact 1D-CNN for the GRABMyo pilot (protocol probe).

Same architecture/hparams as train_cnn.py, but one model per subject:
train = subject's Session 1 trials 1-5, val = trials 6-7, test = Sessions 2/3.
Answers: does the CNN's cross-day robustness survive the realistic
per-user protocol, or was the pooled drop small because pooling regularizes?
Usage: --participants 1-5  (shard). Writes one JSON per subject immediately
(results/cnn_persubj_p{N}.json) so a reboot loses at most one subject.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from train_cnn import Net, WinDS, evaluate, evaluate_session, trial_acc  # noqa: E402

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "cache"


def load_norm(p, session, lo, hi, mu, sd):
    d = np.load(CACHE / f"s{session}_p{p}.npz")
    m = (d["trial"] >= lo) & (d["trial"] <= hi)
    X = ((d["raw"][m].astype(np.float32) - mu) / sd).astype(np.float16)
    return X, d["label"][m], d["label"][m] * 10 + d["trial"][m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", required=True,
                    help="e.g. 1-5")
    args = ap.parse_args()
    lo, hi = map(int, args.participants.split("-"))
    torch.manual_seed(0)

    for p in range(lo, hi + 1):
        out = ROOT / "results" / f"cnn_persubj_p{p}.json"
        if out.exists():
            print(f"p{p}: cached, skip", flush=True)
            continue
        d = np.load(CACHE / f"s1_p{p}.npz")
        m = d["trial"] <= 5
        X = d["raw"][m].astype(np.float32)
        mu = X.mean(axis=(0, 2), keepdims=True).reshape(28, 1)
        sd = (X.std(axis=(0, 2), keepdims=True) + 1e-6).reshape(28, 1)
        del X

        Xtr, ytr, ktr = load_norm(p, 1, 1, 5, mu, sd)
        Xva, yva, kva = load_norm(p, 1, 6, 7, mu, sd)
        tr = DataLoader(WinDS(Xtr, ytr, ktr), batch_size=256, shuffle=True)
        va = DataLoader(WinDS(Xva, yva, kva), batch_size=512)

        model = Net()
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
            if r["win_acc"] > best:
                best, best_state, patience = r["win_acc"], {
                    k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= 6:
                    break
        model.load_state_dict(best_state)
        res = {"participant": p, "best_val_win": best,
               "within_day": evaluate(model, va)}
        # cross-day: evaluate this subject's S2/S3 files only
        for s in (2, 3):
            d2 = np.load(CACHE / f"s{s}_p{p}.npz")
            X2 = ((d2["raw"].astype(np.float32) - mu) / sd).astype(np.float16)
            y2 = d2["label"]
            k2 = y2 * 10 + d2["trial"]
            loader = DataLoader(WinDS(X2, y2, k2), batch_size=512)
            res[f"cross_day_s{s}"] = evaluate(model, loader)
            del X2
        out.write_text(json.dumps(res, indent=2))
        print(f"p{p}: within {res['within_day']['win_acc']:.3f} "
              f"S2 {res['cross_day_s2']['win_acc']:.3f} "
              f"S3 {res['cross_day_s3']['win_acc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
