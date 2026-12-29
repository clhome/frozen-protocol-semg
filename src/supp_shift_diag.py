"""Module 4: quantitative distribution-shift diagnostics on cached TD
features (no model training).

Per subject and target session:
  - MMD^2 (RBF kernel, median-heuristic bandwidth) between source-session
    features and target-session features, before and after the pipeline's
    CORAL alignment (coral_transform copied verbatim from
    run_calibration.py: target whitened, recoloured with source
    covariance; features z-scored with source statistics first).
  - Class separability of the target session: Fisher ratio
    trace(Sb)/trace(Sw) and silhouette score, computed (a) on the source
    session itself, (b) on the raw target session, (c) on the CORAL-
    aligned target session (the representation the classifier sees).
GRABMyo: source = S1 (all trials), targets = S2, S3.
DB6: source = sess0 trials 1-8, targets = sess1-9 trials 1-12.
Subsamples are stratified by class with fixed seeds (MMD <= 1000/side,
silhouette <= 800) to keep the O(n^2) statistics tractable.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).parent.parent
OUT = ROOT / "results" / "supp"
rng = np.random.default_rng(0)


def coral_transform(Xs, Xt):
    """Verbatim from run_calibration.py (align target Xt to source Xs)."""
    cs = np.cov(Xs.T) + np.eye(Xs.shape[1]) * 1e-3
    ct = np.cov(Xt.T) + np.eye(Xt.shape[1]) * 1e-3
    ws, _ = np.linalg.eigh(cs)
    wt, vt = np.linalg.eigh(ct)
    ws = np.clip(ws, 1e-6, None)
    wt = np.clip(wt, 1e-6, None)
    A = (vt * (1.0 / np.sqrt(wt))) @ vt.T
    B = (np.linalg.eigh(cs)[1] * np.sqrt(np.clip(np.linalg.eigvalsh(cs), 1e-6, None))) \
        @ np.linalg.eigh(cs)[1].T
    mu_s, mu_t = Xs.mean(0), Xt.mean(0)
    return (Xt - mu_t) @ A @ B + mu_s


def subsample(X, y, n, seed):
    r = np.random.default_rng(seed)
    if len(y) <= n:
        return X, y
    idx = []
    classes, counts = np.unique(y, return_counts=True)
    per = np.maximum(1, (counts / counts.sum() * n).astype(int))
    for c, k in zip(classes, per):
        pool = np.where(y == c)[0]
        idx.append(r.choice(pool, size=min(k, len(pool)), replace=False))
    return X[np.concatenate(idx)], y[np.concatenate(idx)]


def mmd2(X, Y, seed):
    Xs, _ = subsample(X, np.zeros(len(X), int), 1000, seed)
    Ys, _ = subsample(Y, np.zeros(len(Y), int), 1000, seed + 1)
    Z = np.concatenate([Xs, Ys])
    d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    med = np.median(d2[d2 > 0])
    gamma = 1.0 / max(med, 1e-9)
    K = np.exp(-gamma * d2)
    n, m = len(Xs), len(Ys)
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    return float((Kxx.sum() - np.trace(Kxx)) / (n * (n - 1))
                 + (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1))
                 - 2 * Kxy.mean())


def fisher_ratio(X, y):
    mu = X.mean(0)
    sw, sb = 0.0, 0.0
    for c in np.unique(y):
        Xc = X[y == c]
        sw += ((Xc - Xc.mean(0)) ** 2).sum()
        sb += len(Xc) * ((Xc.mean(0) - mu) ** 2).sum()
    return float(sb / max(sw, 1e-12))


def diag_pair(Xs, ys, Xt, yt, seed):
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-9
    Zs, Zt = (Xs - mu) / sd, (Xt - mu) / sd
    Zt_al = coral_transform(Zs, Zt)
    sil_s = silhouette_score(*subsample(Zs, ys, 800, seed + 2))
    sil_t = silhouette_score(*subsample(Zt, yt, 800, seed + 3))
    sil_a = silhouette_score(*subsample(Zt_al, yt, 800, seed + 4))
    return {"mmd_before": mmd2(Zs, Zt, seed),
            "mmd_after_coral": mmd2(Zs, Zt_al, seed),
            "fisher_source": fisher_ratio(Zs, ys),
            "fisher_target": fisher_ratio(Zt, yt),
            "fisher_target_coral": fisher_ratio(Zt_al, yt),
            "sil_source": float(sil_s), "sil_target": float(sil_t),
            "sil_target_coral": float(sil_a)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"grabmyo": {}, "db6": {}}
    for p in range(1, 44):
        src = np.load(ROOT / "cache" / f"s1_p{p}.npz")
        rows = {}
        for s in (2, 3):
            tgt = np.load(ROOT / "cache" / f"s{s}_p{p}.npz")
            rows[f"s{s}"] = diag_pair(src["feats"], src["label"],
                                      tgt["feats"], tgt["label"],
                                      seed=1000 * p + s)
        out["grabmyo"][f"p{p}"] = rows
        print(f"grab p{p} done", flush=True)
    for p in range(1, 11):
        src = np.load(ROOT / "db6" / "cache" / f"sub{p}_sess0.npz")
        m = (src["trial"] >= 1) & (src["trial"] <= 8)
        Xs, ys = src["feats"][m], src["label"][m]
        rows = {}
        for s in range(1, 10):
            tgt = np.load(ROOT / "db6" / "cache" / f"sub{p}_sess{s}.npz")
            mt = tgt["trial"] >= 1
            rows[f"sess{s}"] = diag_pair(Xs, ys, tgt["feats"][mt],
                                         tgt["label"][mt],
                                         seed=5000 * p + s)
        out["db6"][f"sub{p}"] = rows
        print(f"db6 sub{p} done", flush=True)
    (OUT / "shift_diag.json").write_text(json.dumps(out, indent=2))
    for ds in ("grabmyo", "db6"):
        rows = [r for subj in out[ds].values() for r in subj.values()]
        agg = {k: (float(np.mean([r[k] for r in rows])),
                   float(np.std([r[k] for r in rows]))) for k in rows[0]}
        print(ds, {k: f"{v[0]:.4f}±{v[1]:.4f}" for k, v in agg.items()},
              flush=True)
    print("wrote results/supp/shift_diag.json", flush=True)


if __name__ == "__main__":
    main()
