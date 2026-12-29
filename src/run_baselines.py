"""Classical baselines for the GRABMyo pilot (frozen design: DESIGN.md).

Splits (pre-registered, trial-level, no leakage):
  within-day : Session 1, trials 1-5 train / 6-7 test, per subject AND pooled
  cross-day  : train Session 1 (all trials), test Session 2 and Session 3
  cross-subj : Session 1, leave-one-subject-out (LDA only)
Models: LDA and LinearSVC on the 140-dim TD features, z-scored on train only.
Metrics: window accuracy + trial majority-vote accuracy.
Record key: a "trial" is one (gesture, repetition) record = 39 windows.
  Within one subject-session, key = label*10 + trial; pooled adds subject offset.
Writes results/baselines.json.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "cache"
PARTS = list(range(1, 21))


def load():
    data = {}  # (session, part) -> (X feats, y, trial, key)
    for s in (1, 2, 3):
        for p in PARTS:
            d = np.load(CACHE / f"s{s}_p{p}.npz")
            key = d["label"] * 10 + d["trial"]  # unique per record in subject-session
            data[(s, p)] = (d["feats"], d["label"], d["trial"], key)
    return data


def trial_vote(pred, key, y):
    out, yt = [], []
    for k in np.unique(key):
        m = key == k
        vals, counts = np.unique(pred[m], return_counts=True)
        out.append(vals[np.argmax(counts)])
        yt.append(y[m][0])
    return np.array(out), np.array(yt)


def eval_split(model, Xtr, ytr, Xte, yte, key_te):
    sc = StandardScaler().fit(Xtr)
    m = model
    m.fit(sc.transform(Xtr), ytr)
    pw = m.predict(sc.transform(Xte))
    tw, ty = trial_vote(pw, key_te, yte)
    return {"win_acc": float((pw == yte).mean()),
            "trial_acc": float((tw == ty).mean())}


def main():
    data = load()
    results = {}

    # ---- within-day per-subject: S1 trials 1-5 -> 6-7 (primary feasibility number)
    for name, mk in [("lda", lambda: LinearDiscriminantAnalysis()),
                     ("linsvc", lambda: LinearSVC(C=1.0, max_iter=5000))]:
        wins, trials = [], []
        for p in PARTS:
            X, y, tr, key = data[(1, p)]
            mtr, mte = tr <= 5, tr > 5
            r = eval_split(mk(), X[mtr], y[mtr], X[mte], y[mte], key[mte])
            wins.append(r["win_acc"])
            trials.append(r["trial_acc"])
        results[f"within_day_persubj_{name}"] = {
            "win_mean": float(np.mean(wins)), "win_std": float(np.std(wins)),
            "trial_mean": float(np.mean(trials)), "trial_std": float(np.std(trials))}
        print(f"within-day per-subj {name}: win {np.mean(wins):.3f}±{np.std(wins):.3f} "
              f"trial {np.mean(trials):.3f}±{np.std(trials):.3f}", flush=True)

    # ---- within-day pooled (reference only)
    def cat(s, p, m):
        return np.concatenate([data[(s, q)][0][m(data[(s, q)])] for q in p])
    Xtr = np.concatenate([data[(1, p)][0][data[(1, p)][2] <= 5] for p in PARTS])
    ytr = np.concatenate([data[(1, p)][1][data[(1, p)][2] <= 5] for p in PARTS])
    Xte = np.concatenate([data[(1, p)][0][data[(1, p)][2] > 5] for p in PARTS])
    yte = np.concatenate([data[(1, p)][1][data[(1, p)][2] > 5] for p in PARTS])
    kte = np.concatenate([data[(1, p)][3][data[(1, p)][2] > 5] + p * 10000
                          for p in PARTS])
    for name, model in [("lda", LinearDiscriminantAnalysis()),
                        ("linsvc", LinearSVC(C=1.0, max_iter=5000))]:
        results[f"within_day_pooled_{name}"] = eval_split(model, Xtr, ytr, Xte, yte, kte)
        print(f"within-day pooled {name}: {results[f'within_day_pooled_{name}']}",
              flush=True)

    # ---- cross-day: S1 all -> S2 / S3 all, per subject (primary) + pooled
    for s in (2, 3):
        for name, mk in [("lda", lambda: LinearDiscriminantAnalysis()),
                         ("linsvc", lambda: LinearSVC(C=1.0, max_iter=5000))]:
            wins, trials = [], []
            for p in PARTS:
                Xtr, ytr = data[(1, p)][0], data[(1, p)][1]
                Xte, yte, _, kte = data[(s, p)]
                r = eval_split(mk(), Xtr, ytr, Xte, yte, kte)
                wins.append(r["win_acc"])
                trials.append(r["trial_acc"])
            results[f"cross_day_s{s}_persubj_{name}"] = {
                "win_mean": float(np.mean(wins)), "win_std": float(np.std(wins)),
                "trial_mean": float(np.mean(trials)), "trial_std": float(np.std(trials))}
            print(f"cross-day S{s} per-subj {name}: win {np.mean(wins):.3f}±{np.std(wins):.3f} "
                  f"trial {np.mean(trials):.3f}±{np.std(trials):.3f}", flush=True)
        # pooled reference
        Xtr = np.concatenate([data[(1, p)][0] for p in PARTS])
        ytr = np.concatenate([data[(1, p)][1] for p in PARTS])
        Xte = np.concatenate([data[(s, p)][0] for p in PARTS])
        yte = np.concatenate([data[(s, p)][1] for p in PARTS])
        kte = np.concatenate([data[(s, p)][3] + p * 10000 for p in PARTS])
        for name, model in [("lda", LinearDiscriminantAnalysis()),
                            ("linsvc", LinearSVC(C=1.0, max_iter=5000))]:
            results[f"cross_day_s{s}_pooled_{name}"] = eval_split(
                model, Xtr, ytr, Xte, yte, kte)
            print(f"cross-day S{s} pooled {name}: {results[f'cross_day_s{s}_pooled_{name}']}",
                  flush=True)

    # ---- cross-subject LOSO on S1 (LDA, trial acc)
    per = []
    for p in PARTS:
        Xtr = np.concatenate([data[(1, q)][0] for q in PARTS if q != p])
        ytr = np.concatenate([data[(1, q)][1] for q in PARTS if q != p])
        Xte, yte, _, kte = data[(1, p)]
        r = eval_split(LinearDiscriminantAnalysis(), Xtr, ytr, Xte, yte, kte)
        per.append(r["trial_acc"])
    results["cross_subj_s1_lda_trial_mean"] = float(np.mean(per))
    results["cross_subj_s1_lda_trial_std"] = float(np.std(per))
    print(f"cross-subject S1 LDA trial acc: {np.mean(per):.3f} ± {np.std(per):.3f}",
          flush=True)

    out = ROOT / "results" / "baselines.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
