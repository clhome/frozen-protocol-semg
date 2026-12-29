"""Module 1.1 + 2: DB6 per-user CNN with AdaBN and few-shot fine-tuning.

Per subject 1-10: train the DB6 CNN (same architecture/hyperparameters as
train_cnn_db6.py: Adam lr 1e-3, wd 1e-4, cosine 30 epochs, patience 6,
batch 256, seed 0) on session 0 trials 1-8; val/within = session 0 trials
9-12; cross = sessions 1-9, trials 1-12 (trial 0 pre-start rest excluded,
same as the classical protocol). For every cross session: base eval,
AdaBN (unlabeled), few-shot fine-tune k=1 and k=2 (first k trial ids per
class, test on the rest). One JSON + one model file per subject, written
immediately (reboot-safe).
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
from train_cnn_db6 import Net, WinDS, evaluate  # noqa: E402
from supp_common import adabn_eval, eval_arrays, fewshot_ft_eval  # noqa: E402

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "db6" / "cache"
OUT = ROOT / "results" / "supp"
MODELS = OUT / "models"


def load_subj(p, sess, lo=None, hi=None):
    d = np.load(CACHE / f"sub{p}_sess{sess}.npz")
    m = d["trial"] >= 1
    if lo is not None:
        m &= (d["trial"] >= lo) & (d["trial"] <= hi)
    return d["raw"][m], d["label"][m], d["trial"][m]


def key_of(y, trial):
    return y * 100 + trial


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    for p in range(1, 11):
        out = OUT / f"db6_persubj_{p}.json"
        if out.exists():
            print(f"sub{p}: cached, skip", flush=True)
            continue
        t0 = time.time()
        torch.manual_seed(0)
        np.random.seed(0)
        Xtr_raw, ytr, _ = load_subj(p, 0, 1, 8)
        mu = Xtr_raw.astype(np.float32).mean(axis=(0, 2), keepdims=True)
        sd = Xtr_raw.astype(np.float32).std(axis=(0, 2), keepdims=True) + 1e-6

        def norm(X):
            return ((X.astype(np.float32) - mu) / sd).astype(np.float16)

        Xtr = norm(Xtr_raw)
        del Xtr_raw
        Xva_raw, yva, tva = load_subj(p, 0, 9, 12)
        Xva = norm(Xva_raw)
        del Xva_raw
        va_loader = DataLoader(WinDS(Xva, yva, key_of(yva, tva)), batch_size=512)

        model = Net()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
        crit = nn.CrossEntropyLoss()
        best, best_state, patience = -1.0, None, 0
        train_ds = WinDS(Xtr, ytr, np.zeros(len(ytr), dtype=int))
        for ep in range(30):
            model.train()
            loader = DataLoader(train_ds, batch_size=256, shuffle=True)
            for xb, yb, _ in loader:
                opt.zero_grad()
                crit(model(xb), yb).backward()
                opt.step()
            sched.step()
            r = evaluate(model, va_loader)
            if r["win_acc"] > best:
                best, best_state, patience = r["win_acc"], {
                    k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= 6:
                    break
        model.load_state_dict(best_state)
        torch.save({"state_dict": best_state, "mu": mu, "sd": sd},
                   MODELS / f"db6_persubj_{p}.pt")
        res = {"subject": p, "best_val_win": best,
               "within": evaluate(model, va_loader), "sessions": {}}
        for sess in range(1, 10):
            Xs_raw, ys, ts = load_subj(p, sess)
            Xs = norm(Xs_raw)
            del Xs_raw
            k = key_of(ys, ts)
            row = {"base": eval_arrays(model, WinDS, Xs, ys, k),
                   "adabn": adabn_eval(model, WinDS, Xs, ys, k),
                   "ft_k1": fewshot_ft_eval(model, WinDS, Xs, ys, ts, k, 1),
                   "ft_k2": fewshot_ft_eval(model, WinDS, Xs, ys, ts, k, 2)}
            res["sessions"][f"sess{sess}"] = row
            del Xs
            print(f"sub{p} sess{sess}: base {row['base']['trial_acc']:.3f} "
                  f"adabn {row['adabn']['trial_acc']:.3f} "
                  f"ft1 {row['ft_k1']['trial_acc']:.3f} "
                  f"ft2 {row['ft_k2']['trial_acc']:.3f}", flush=True)
        out.write_text(json.dumps(res, indent=2))
        print(f"sub{p} done in {time.time() - t0:.0f}s: "
              f"within trial {res['within']['trial_acc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
