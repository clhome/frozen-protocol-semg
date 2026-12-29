"""Shared helpers for the supplementary experiments (mentor revision round).

AdaBN: recompute BatchNorm running statistics on the target session's
unlabeled windows (cumulative-average mode), then evaluate in eval mode.
Dropout modules are held in eval mode during statistic collection so the
only train-mode behaviour is the BN update itself.

Few-shot fine-tuning: mirror the LDA calibration split exactly - per class,
the first k trial ids of the target session form the fine-tune set, the
remaining trials are the test set. The first two convolutional layers are
frozen; the rest is fine-tuned at lr 1e-4 for 12 epochs.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def trial_vote_acc(pred, key, y):
    ok, tot = 0, 0
    for k in np.unique(key):
        m = key == k
        vals, cnts = np.unique(pred[m], return_counts=True)
        ok += int(vals[np.argmax(cnts)] == y[m][0])
        tot += 1
    return ok / tot


@torch.no_grad()
def eval_arrays(model, WinDS, X, y, key, batch=512):
    model.eval()
    ds = WinDS(X, y, key)
    loader = DataLoader(ds, batch_size=batch)
    preds = []
    for xb, _, _ in loader:
        preds.append(model(xb).argmax(1).numpy())
    pred = np.concatenate(preds)
    return {"win_acc": float((pred == y).mean()),
            "trial_acc": float(trial_vote_acc(pred, key, y))}


@torch.no_grad()
def adabn_eval(model, WinDS, X, y, key, batch=512):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm1d):
            mod.reset_running_stats()
            mod.momentum = None  # cumulative average over the session
            mod.train()
        elif isinstance(mod, nn.Dropout):
            mod.eval()
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch].astype(np.float32))
        m(xb)
    return eval_arrays(m, WinDS, X, y, key, batch)


def fewshot_split(y, trial, kshot):
    """Per class: first kshot trial ids -> fine-tune set; rest -> test set."""
    ft_mask = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        tids = np.sort(np.unique(trial[y == c]))
        ft_mask |= (y == c) & np.isin(trial, tids[:kshot])
    return ft_mask, ~ft_mask


def fewshot_ft_eval(model, WinDS, X, y, trial, key, kshot,
                    epochs=12, lr=1e-4, batch=64, seed=0):
    ft_mask, te_mask = fewshot_split(y, trial, kshot)
    m = copy.deepcopy(model)
    # freeze the first two convolutional layers (indices 0 and 4 in both Nets)
    for idx in (0, 4):
        for prm in m.net[idx].parameters():
            prm.requires_grad = False
    torch.manual_seed(seed)
    ds = WinDS(X[ft_mask], y[ft_mask], key[ft_mask])
    loader = DataLoader(ds, batch_size=batch, shuffle=True)
    opt = torch.optim.AdamW(
        [p for p in m.parameters() if p.requires_grad],
        lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    m.train()
    for _ in range(epochs):
        for xb, yb, _ in loader:
            opt.zero_grad()
            crit(m(xb), yb).backward()
            opt.step()
    return eval_arrays(m, WinDS, X[te_mask], y[te_mask], key[te_mask], 512)
