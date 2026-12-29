"""Revision sensitivity: harmonized LDA pipeline across both benchmarks.

Reviewer 2 (BSPC) point 2: implementation differed between datasets
(GRABMyo: StandardScaler + LDA svd + CORAL eps=1e-3 on z-scored feats;
 DB6: no scaler + LDA lsqr/shrinkage=auto + CORAL eps=1e-4 on raw feats).
This script cross-applies each pipeline to the other dataset and recomputes
within/base/k1/k2/CORAL trial accuracy + per-participant recovery, to test
whether the cross-benchmark recovery gap survives full harmonization.
Writes results/revision/harmonized_lda.json (does not touch prior results).
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
OUT = ROOT / "results" / "revision" / "harmonized_lda.json"


def trial_acc(pred, key, y):
    ok = tot = 0
    for k in np.unique(key):
        m = key == k
        vals, cnts = np.unique(pred[m], return_counts=True)
        ok += int(vals[np.argmax(cnts)] == y[m][0])
        tot += 1
    return ok / tot


def coral(Xs, Xt, eps):
    cs = np.cov(Xs.T) + np.eye(Xs.shape[1]) * eps
    ct = np.cov(Xt.T) + np.eye(Xt.shape[1]) * eps

    def msqrt(A, inv=False):
        w, V = np.linalg.eigh(A)
        w = np.clip(w, 1e-8, None)
        return V @ np.diag(w ** (-0.5 if inv else 0.5)) @ V.T

    return (Xt - Xt.mean(0)) @ msqrt(ct, inv=True) @ msqrt(cs) + Xs.mean(0)


PIPES = {
    "P_grab": dict(scaler=True, lda=lambda: LinearDiscriminantAnalysis(), eps=1e-3),
    "P_db6": dict(scaler=False,
                  lda=lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                  eps=1e-4),
}


def run_arms(pipe, Xtr, ytr, targets):
    """targets: list of (X, y, trial_ids, key). Returns per-target dict of trial acc."""
    sc = StandardScaler().fit(Xtr) if pipe["scaler"] else None
    Z = (lambda A: sc.transform(A)) if sc is not None else (lambda A: A)
    base_model = pipe["lda"]().fit(Z(Xtr), ytr)
    rows = []
    for X, y, tt, key in targets:
        row = {"base": trial_acc(base_model.predict(Z(X)), key, y)}
        Xa = coral(Z(Xtr), Z(X), pipe["eps"])
        row["coral"] = trial_acc(base_model.predict(Xa), key, y)
        for k in (1, 2):
            cal = tt <= k
            m = pipe["lda"]().fit(Z(np.vstack([Xtr, X[cal]])),
                                  np.concatenate([ytr, y[cal]]))
            row[f"k{k}"] = trial_acc(m.predict(Z(X[~cal])), key[~cal], y[~cal])
        rows.append(row)
    return rows


def summarize(per_participant):
    """per_participant: list of dicts with within + method means across sessions."""
    out = {}
    within = np.array([r["within"] for r in per_participant])
    base = np.array([r["base"] for r in per_participant])
    out["within_trial_mean"] = float(within.mean())
    out["base_trial_mean"] = float(base.mean())
    for meth in ("k1", "k2", "coral"):
        m = np.array([r[meth] for r in per_participant])
        rec = np.where(np.abs(within - base) >= 0.02,
                       (m - base) / (within - base), np.nan)
        rec = rec[~np.isnan(rec)]
        out[meth] = {
            "trial_mean": float(m.mean()),
            "recovery_median": float(np.median(rec)),
            "recovery_iqr": [float(np.percentile(rec, 25)),
                             float(np.percentile(rec, 75))],
            "recovery_per_participant": [float(x) for x in rec],
            "n_recovery": int(len(rec)),
        }
    return out


def grabmyo(pipe):
    per = []
    for p in range(1, 44):
        d1 = np.load(ROOT / "cache" / f"s1_p{p}.npz")
        X1, y1, t1 = d1["feats"], d1["label"], d1["trial"]
        sc = StandardScaler().fit(X1[t1 <= 5]) if pipe["scaler"] else None
        Z = (lambda A: sc.transform(A)) if sc is not None else (lambda A: A)
        m = pipe["lda"]().fit(Z(X1[t1 <= 5]), y1[t1 <= 5])
        within = trial_acc(m.predict(Z(X1[t1 > 5])),
                           y1[t1 > 5] * 10 + t1[t1 > 5], y1[t1 > 5])
        targets = []
        for s in (2, 3):
            d = np.load(ROOT / "cache" / f"s{s}_p{p}.npz")
            targets.append((d["feats"], d["label"], d["trial"],
                            d["label"] * 10 + d["trial"]))
        rows = run_arms(pipe, X1, y1, targets)
        per.append({"within": within,
                    **{k: float(np.mean([r[k] for r in rows]))
                       for k in ("base", "k1", "k2", "coral")}})
    return summarize(per)


def db6(pipe):
    per = []
    for subj in range(1, 11):
        src = np.load(ROOT / "db6" / "cache" / f"sub{subj}_sess0.npz")
        Xs, ys, ts = src["feats"], src["label"], src["trial"]
        tr, va = (ts >= 1) & (ts <= 8), (ts >= 9) & (ts <= 12)
        sc = StandardScaler().fit(Xs[tr]) if pipe["scaler"] else None
        Z = (lambda A: sc.transform(A)) if sc is not None else (lambda A: A)
        m = pipe["lda"]().fit(Z(Xs[tr]), ys[tr])
        within = trial_acc(m.predict(Z(Xs[va])), ys[va] * 100 + ts[va], ys[va])
        targets = []
        for sess in range(1, 10):
            d = np.load(ROOT / "db6" / "cache" / f"sub{subj}_sess{sess}.npz")
            X, y, t = d["feats"], d["label"], d["trial"]
            keep = (t >= 1) & (t <= 12)
            targets.append((X[keep], y[keep], t[keep], y[keep] * 100 + t[keep]))
        rows = run_arms(pipe, Xs[tr], ys[tr], targets)
        per.append({"within": within,
                    **{k: float(np.mean([r[k] for r in rows]))
                       for k in ("base", "k1", "k2", "coral")}})
    return summarize(per)


def main():
    results = {}
    for pname, pipe in PIPES.items():
        for dname, fn in (("grabmyo", grabmyo), ("db6", db6)):
            results[f"{dname}|{pname}"] = fn(pipe)
            r = results[f"{dname}|{pname}"]
            print(f"{dname} {pname}: within {r['within_trial_mean']:.3f} "
                  f"base {r['base_trial_mean']:.3f} "
                  + " ".join(f"{k} rec-med {r[k]['recovery_median']:.3f}"
                             for k in ("k1", "k2", "coral")), flush=True)
            OUT.write_text(json.dumps(results, indent=2))
    for pname in PIPES:
        for meth in ("k1", "k2", "coral"):
            a = results[f"grabmyo|{pname}"][meth]["recovery_per_participant"]
            b = results[f"db6|{pname}"][meth]["recovery_per_participant"]
            u = stats.mannwhitneyu(a, b)
            print(f"MW {pname} {meth}: U={u.statistic:.0f} p={u.pvalue:.3g}")
            results[f"mw|{pname}|{meth}"] = {"U": float(u.statistic),
                                             "p": float(u.pvalue)}
    OUT.write_text(json.dumps(results, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
