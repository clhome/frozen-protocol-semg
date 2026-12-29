"""H2 experiments for the GRABMyo pilot (frozen design: DESIGN.md).

Per-subject LDA (train Session 1, all trials), target = Session 2 / 3.
  base      : no calibration
  fewshot k : add k trials/class from the target day to the training set,
              test on the remaining trials (k = 1, 2)
  coral     : unlabeled CORAL alignment of target-day features to source
Recovery fraction uses trial accuracy:
  (calib - base) / (within_day_trial - base), within-day from baselines.json.
Writes results/calibration.json.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "cache"
PARTS = list(range(1, 21))


def load():
    data = {}
    for s in (1, 2, 3):
        for p in PARTS:
            d = np.load(CACHE / f"s{s}_p{p}.npz")
            data[(s, p)] = (d["feats"], d["label"], d["trial"],
                            d["label"] * 10 + d["trial"])
    return data


def trial_acc(pred, key, y):
    out, yt = [], []
    for k in np.unique(key):
        m = key == k
        vals, counts = np.unique(pred[m], return_counts=True)
        out.append(vals[np.argmax(counts)])
        yt.append(y[m][0])
    return float((np.array(out) == np.array(yt)).mean())


def fit_predict(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    m = LinearDiscriminantAnalysis().fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte)), sc, m


def coral_transform(Xs, Xt):
    """Align target features Xt to source Xs (CORAL, on z-scored features)."""
    cs = np.cov(Xs.T) + np.eye(Xs.shape[1]) * 1e-3
    ct = np.cov(Xt.T) + np.eye(Xt.shape[1]) * 1e-3
    ws, _ = np.linalg.eigh(cs)
    wt, vt = np.linalg.eigh(ct)
    ws = np.clip(ws, 1e-6, None)
    wt = np.clip(wt, 1e-6, None)
    # whiten target, recolor with source covariance
    A = (vt * (1.0 / np.sqrt(wt))) @ vt.T
    B = (np.linalg.eigh(cs)[1] * np.sqrt(np.clip(np.linalg.eigvalsh(cs), 1e-6, None))) \
        @ np.linalg.eigh(cs)[1].T
    mu_s, mu_t = Xs.mean(0), Xt.mean(0)
    return (Xt - mu_t) @ A @ B + mu_s


def main():
    data = load()
    base = json.loads((ROOT / "results" / "baselines.json").read_text())
    within_trial = base["within_day_persubj_lda"]["trial_mean"]
    results = {"within_day_trial_lda": within_trial}

    for s in (2, 3):
        for method in ("base", "fewshot1", "fewshot2", "coral"):
            wins, trials = [], []
            for p in PARTS:
                Xtr, ytr = data[(1, p)][0], data[(1, p)][1]
                Xte, yte, tte, kte = data[(s, p)]
                if method == "base":
                    mte = np.ones(len(yte), dtype=bool)
                    pred, _, _ = fit_predict(Xtr, ytr, Xte[mte])
                    pw, tw = (pred == yte[mte]).mean(), trial_acc(pred, kte[mte], yte[mte])
                elif method.startswith("fewshot"):
                    k = int(method[-1])
                    mcal = tte <= k
                    mte = tte > k
                    Xtr2 = np.concatenate([Xtr, Xte[mcal]])
                    ytr2 = np.concatenate([ytr, yte[mcal]])
                    pred, _, _ = fit_predict(Xtr2, ytr2, Xte[mte])
                    pw, tw = (pred == yte[mte]).mean(), trial_acc(pred, kte[mte], yte[mte])
                else:  # coral: unlabeled target stats, LDA trained on source
                    sc = StandardScaler().fit(Xtr)
                    Xtr_s = sc.transform(Xtr)
                    Xte_s = sc.transform(Xte)
                    Xte_a = coral_transform(Xtr_s, Xte_s)
                    m = LinearDiscriminantAnalysis().fit(Xtr_s, ytr)
                    pred = m.predict(Xte_a)
                    pw, tw = (pred == yte).mean(), trial_acc(pred, kte, yte)
                wins.append(float(pw))
                trials.append(float(tw))
            rec = (np.mean(trials) - np.mean(
                results.get(f"cross_day_s{s}_base_trial", [np.mean(trials)]))) \
                if method != "base" else None
            results[f"cross_day_s{s}_{method}"] = {
                "win_mean": float(np.mean(wins)), "win_std": float(np.std(wins)),
                "trial_mean": float(np.mean(trials)), "trial_std": float(np.std(trials))}
            if method == "base":
                results[f"cross_day_s{s}_base_trial"] = float(np.mean(trials))
            print(f"S{s} {method}: win {np.mean(wins):.3f}±{np.std(wins):.3f} "
                  f"trial {np.mean(trials):.3f}±{np.std(trials):.3f}", flush=True)

    # recovery fractions (trial acc)
    for s in (2, 3):
        b = results[f"cross_day_s{s}_base_trial"]
        denom = within_trial - b
        for method in ("fewshot1", "fewshot2", "coral"):
            t = results[f"cross_day_s{s}_{method}"]["trial_mean"]
            results[f"cross_day_s{s}_{method}_recovery"] = float((t - b) / denom)
            print(f"S{s} {method} recovery: {(t - b) / denom:.2f}", flush=True)

    out = ROOT / "results" / "calibration.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
