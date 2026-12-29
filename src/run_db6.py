"""DB6 classical replication under the frozen protocol (TD features + LDA).

Per subject (1-10): source = session 0 (Day1 T1), train trials 1-8,
within-session eval trials 9-12 (trial 0 = pre-start rest, excluded).
Cross-session: sessions 1-9, trials 1-12. Few-shot k=1/2 from the target
session (first k trial ids per class, eval on the rest). CORAL aligns
target-session covariance to the source (unlabeled), eval on all trials.
Per-subject JSON checkpoints in results/db6_parts/; aggregate written to
results/db6_classical.json. Mirrors the GRABMyo run_full43 protocol.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "db6" / "cache"
PARTS = ROOT / "results" / "db6_parts"


def trial_vote(pred, key, y):
    ok, tot = 0, 0
    for k in np.unique(key):
        m = key == k
        vals, cnts = np.unique(pred[m], return_counts=True)
        ok += int(vals[np.argmax(cnts)] == y[m][0])
        tot += 1
    return ok / tot


def coral_align(Xs, Xt):
    cs = np.cov(Xs.T) + np.eye(Xs.shape[1]) * 1e-4
    ct = np.cov(Xt.T) + np.eye(Xt.shape[1]) * 1e-4

    def msqrt(A, inv=False):
        w, V = np.linalg.eigh(A)
        w = np.clip(w, 1e-8, None)
        return V @ np.diag(w ** (-0.5 if inv else 0.5)) @ V.T

    return (Xt - Xt.mean(0)) @ msqrt(ct, inv=True) @ msqrt(cs) + Xs.mean(0)


def ev(clf, X, y, key):
    p = clf.predict(X)
    return {"win": float((p == y).mean()), "trial": trial_vote(p, key, y)}


def run_subject(subj):
    src = np.load(CACHE / f"sub{subj}_sess0.npz")
    Xs, ys, ts = src["feats"], src["label"], src["trial"]
    tr = (ts >= 1) & (ts <= 8)
    va = (ts >= 9) & (ts <= 12)
    Xtr, ytr = Xs[tr], ys[tr]
    key_va = ys[va] * 100 + ts[va]
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(Xtr, ytr)
    res = {"within": ev(lda, Xs[va], ys[va], key_va), "sessions": {}}
    for sess in range(1, 10):
        d = np.load(CACHE / f"sub{subj}_sess{sess}.npz")
        Xt, yt, tt = d["feats"], d["label"], d["trial"]
        m_all = (tt >= 1) & (tt <= 12)
        Xt, yt, tt = Xt[m_all], yt[m_all], tt[m_all]
        key = yt * 100 + tt
        row = {"base": ev(lda, Xt, yt, key)}
        for k in (1, 2):
            cal = np.isin(tt, list(range(1, k + 1)))
            evm = ~cal
            m2 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            m2.fit(np.vstack([Xtr, Xt[cal]]), np.concatenate([ytr, yt[cal]]))
            row[f"k{k}"] = ev(m2, Xt[evm], yt[evm], key[evm])
        Xa = coral_align(Xtr, Xt)
        m3 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        m3.fit(Xtr, ytr)
        row["coral"] = ev(m3, Xa, yt, key)
        res["sessions"][str(sess)] = row
        print(f"sub{subj} sess{sess}: base trial {row['base']['trial']:.3f} "
              f"k1 {row['k1']['trial']:.3f} coral {row['coral']['trial']:.3f}",
              flush=True)
    return res


def agg(vals):
    a = np.array(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std())}


def main():
    PARTS.mkdir(parents=True, exist_ok=True)
    per = {}
    for subj in range(1, 11):
        f = PARTS / f"db6_sub{subj}.json"
        if f.exists():
            per[subj] = json.loads(f.read_text())
            print(f"skip sub{subj} (done)", flush=True)
            continue
        r = run_subject(subj)
        f.write_text(json.dumps(r))
        per[subj] = r
        print(f"sub{subj} done: within trial {r['within']['trial']:.3f}",
              flush=True)
    out = {"within_win": agg([per[s]["within"]["win"] for s in per]),
           "within_trial": agg([per[s]["within"]["trial"] for s in per]),
           "per_subject": {str(s): per[s] for s in per}}
    for sess in range(1, 10):
        day = (sess + 2) // 2  # sess 1,2 -> day2? no: sess idx 1=D1T2(day1)
        out[f"sess{sess}"] = {
            m: agg([per[s]["sessions"][str(sess)][m]["trial"] for s in per])
            for m in ("base", "k1", "k2", "coral")}
    # day-level base trial accuracy: sessions grouped by day of recording
    day_sessions = {1: [1], 2: [2, 3], 3: [4, 5], 4: [6, 7], 5: [8, 9]}
    out["base_by_day"] = {}
    for day, ss in day_sessions.items():
        vals = [per[s]["sessions"][str(x)]["base"]["trial"]
                for s in per for x in ss]
        out["base_by_day"][str(day)] = agg(vals)
    w = out["within_trial"]["mean"]
    for day, ss in day_sessions.items():
        b = out["base_by_day"][str(day)]["mean"]
        rec = {}
        for m in ("k1", "k2", "coral"):
            mv = np.mean([per[s]["sessions"][str(x)][m]["trial"]
                          for s in per for x in ss])
            rec[m] = float((mv - b) / (w - b)) if w > b else None
        out["base_by_day"][str(day)]["recovery"] = rec
    p = ROOT / "results" / "db6_classical.json"
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
