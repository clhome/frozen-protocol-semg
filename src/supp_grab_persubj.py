"""Modules 1+2: GRABMyo per-user CNN re-trained with model saving, plus
AdaBN and few-shot fine-tuning on sessions 2 and 3.

Identical training protocol to train_cnn_persubj.py (Net from train_cnn.py,
AdamW lr 1e-3 wd 1e-4, cosine 30, patience 6, batch 256, seed 0; train =
subject's S1 trials 1-5, val = trials 6-7, per-channel z-score from the
train split). Adds: model checkpoint per subject, AdaBN per target
session, few-shot fine-tune k=1/2 per target session (first k trial ids
per class, test on the rest). One JSON per subject, written immediately.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from train_cnn import Net, WinDS, evaluate  # noqa: E402
from supp_common import adabn_eval, eval_arrays, fewshot_ft_eval  # noqa: E402

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "cache"
OUT = ROOT / "results" / "supp"
MODELS = OUT / "models"


def load_norm(p, session, mu, sd, lo=None, hi=None):
    d = np.load(CACHE / f"s{session}_p{p}.npz")
    m = np.ones(len(d["label"]), dtype=bool)
    if lo is not None:
        m = (d["trial"] >= lo) & (d["trial"] <= hi)
    X = ((d["raw"][m].astype(np.float32) - mu) / sd).astype(np.float16)
    return X, d["label"][m], d["trial"][m]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    for p in range(1, 44):
        out = OUT / f"grab_persubj_{p}.json"
        if out.exists():
            print(f"p{p}: cached, skip", flush=True)
            continue
        t0 = time.time()
        torch.manual_seed(0)
        d = np.load(CACHE / f"s1_p{p}.npz")
        m = d["trial"] <= 5
        X = d["raw"][m].astype(np.float32)
        mu = X.mean(axis=(0, 2), keepdims=True).reshape(28, 1)
        sd = (X.std(axis=(0, 2), keepdims=True) + 1e-6).reshape(28, 1)
        del X

        Xtr, ytr, ttr = load_norm(p, 1, mu, sd, 1, 5)
        Xva, yva, tva = load_norm(p, 1, mu, sd, 6, 7)
        tr = DataLoader(WinDS(Xtr, ytr, ytr * 10 + ttr), batch_size=256,
                        shuffle=True)
        va = DataLoader(WinDS(Xva, yva, yva * 10 + tva), batch_size=512)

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
        torch.save({"state_dict": best_state, "mu": mu, "sd": sd},
                   MODELS / f"grab_persubj_{p}.pt")
        res = {"participant": p, "best_val_win": best,
               "within_day": evaluate(model, va), "sessions": {}}
        for s in (2, 3):
            Xs, ys, ts = load_norm(p, s, mu, sd)
            k = ys * 10 + ts
            row = {"base": eval_arrays(model, WinDS, Xs, ys, k),
                   "adabn": adabn_eval(model, WinDS, Xs, ys, k),
                   "ft_k1": fewshot_ft_eval(model, WinDS, Xs, ys, ts, k, 1),
                   "ft_k2": fewshot_ft_eval(model, WinDS, Xs, ys, ts, k, 2)}
            res["sessions"][f"s{s}"] = row
            del Xs
            print(f"p{p} s{s}: base {row['base']['trial_acc']:.3f} "
                  f"adabn {row['adabn']['trial_acc']:.3f} "
                  f"ft1 {row['ft_k1']['trial_acc']:.3f} "
                  f"ft2 {row['ft_k2']['trial_acc']:.3f}", flush=True)
        out.write_text(json.dumps(res, indent=2))
        print(f"p{p} done in {time.time() - t0:.0f}s: within win "
              f"{res['within_day']['win_acc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
