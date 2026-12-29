"""Full-43 classical run for the GRABMyo paper (same frozen protocol as pilot).

Per-subject LDA + LinearSVC: within-day (S1 trials 1-5 -> 6-7),
cross-day base (S1 all -> S2/S3), few-shot k=1/2, CORAL (reuses pilot code).
Resume-capable: loads results/full43.json if present and skips finished blocks.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).parent))
from run_calibration import coral_transform  # noqa: E402

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "cache"
PARTS = list(range(1, 44))
OUT = ROOT / "results" / "full43.json"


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


def fit_pred(model, Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    m = model.fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte))


def agg(vals):
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}


def save(results):
    OUT.write_text(json.dumps(results, indent=2))


def main():
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    data = load()

    # within-day per-subject
    for name, mk in [("lda", lambda: LinearDiscriminantAnalysis()),
                     ("linsvc", lambda: LinearSVC(C=1.0, max_iter=5000))]:
        if f"within_day_{name}" in results:
            print(f"within-day {name}: cached, skip", flush=True)
            continue
        wins, trials = [], []
        for p in PARTS:
            X, y, tr, key = data[(1, p)]
            pred = fit_pred(mk(), X[tr <= 5], y[tr <= 5], X[tr > 5])
            wins.append(float((pred == y[tr > 5]).mean()))
            trials.append(trial_acc(pred, key[tr > 5], y[tr > 5]))
        results[f"within_day_{name}"] = {"win": agg(wins), "trial": agg(trials),
                                        "win_per": wins, "trial_per": trials}
        print(f"within-day {name}: win {np.mean(wins):.3f} trial {np.mean(trials):.3f}",
              flush=True)
        save(results)

    # cross-day: base / fewshot / coral (LDA)
    within_trial = results["within_day_lda"]["trial"]["mean"]
    for s in (2, 3):
        for method in ("base", "fewshot1", "fewshot2", "coral"):
            key = f"cross_day_s{s}_{method}"
            if key in results:
                print(f"S{s} {method}: cached, skip", flush=True)
                continue
            wins, trials = [], []
            for p in PARTS:
                Xtr, ytr = data[(1, p)][0], data[(1, p)][1]
                Xte, yte, tte, kte = data[(s, p)]
                if method == "base":
                    pred = fit_pred(LinearDiscriminantAnalysis(), Xtr, ytr, Xte)
                    mte = np.ones(len(yte), dtype=bool)
                elif method.startswith("fewshot"):
                    k = int(method[-1])
                    mcal, mte = tte <= k, tte > k
                    pred = fit_pred(LinearDiscriminantAnalysis(),
                                    np.concatenate([Xtr, Xte[mcal]]),
                                    np.concatenate([ytr, yte[mcal]]), Xte[mte])
                else:
                    sc = StandardScaler().fit(Xtr)
                    Xtr_s = sc.transform(Xtr)
                    Xte_a = coral_transform(Xtr_s, sc.transform(Xte))
                    pred = LinearDiscriminantAnalysis().fit(Xtr_s, ytr).predict(Xte_a)
                    mte = np.ones(len(yte), dtype=bool)
                wins.append(float((pred == yte[mte]).mean()))
                trials.append(trial_acc(pred, kte[mte], yte[mte]))
            results[key] = {"win": agg(wins), "trial": agg(trials), "trial_per": trials}
            print(f"S{s} {method}: win {np.mean(wins):.3f} trial {np.mean(trials):.3f}",
                  flush=True)
            save(results)
        b = results[f"cross_day_s{s}_base"]["trial"]["mean"]
        for method in ("fewshot1", "fewshot2", "coral"):
            t = results[f"cross_day_s{s}_{method}"]["trial"]["mean"]
            results[f"cross_day_s{s}_{method}_recovery"] = float((t - b) / (within_trial - b))
            print(f"S{s} {method} recovery: {(t - b) / (within_trial - b):.2f}", flush=True)
        save(results)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
