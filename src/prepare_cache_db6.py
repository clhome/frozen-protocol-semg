"""Build the DB6 window cache under the same frozen protocol as GRABMyo.

Source: db6/extracted/DB6_s{n}_{a,b}/S{n}_D{d}_T{t}.mat (10 subjects x
10 sessions: days 1-5 x T1/T2). Per (subject, session) writes
db6/cache/sub{subj}_sess{s}.npz with:
  feats  TD features, 5 per channel x 16 ch = 80 dims
  raw    filtered, decimated x2 (2000->1000 Hz), 250-sample windows,
         float16, shape (n, 16, 250)
  label  class 0..7 (restimulus remapped: 0->0, 1,3,4,6,9,10,11 -> 1..7)
  trial  rerepetition id (key for trial voting = label*100 + trial)
Filter: 20-450 Hz 4th-order Butterworth, same as GRABMyo.
Windows: 250 ms (500 samples), stride 125 ms, inside (stimulus,
repetition) segments only. Skips existing cache files (resume-safe).
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).parent.parent
SRC = ROOT / "db6" / "extracted"
OUT = ROOT / "db6" / "cache"
FS = 2000
WIN, STRIDE = 500, 250
REMAP = {0: 0, 1: 1, 3: 2, 4: 3, 6: 4, 9: 5, 10: 6, 11: 7}


def td_features(w):
    mav = np.mean(np.abs(w), axis=1)
    rms = np.sqrt(np.mean(w ** 2, axis=1))
    wl = np.sum(np.abs(np.diff(w, axis=1)), axis=1)
    d = np.diff(w, axis=1)
    zc = np.sum((w[:, :-1] * w[:, 1:] < 0) & (np.abs(d) > 1e-4), axis=1)
    ssc = np.sum((d[:, :-1] * d[:, 1:] < 0) & (np.abs(d[:, 1:]) > 1e-4), axis=1)
    return np.stack([mav, rms, wl, zc, ssc], axis=1).reshape(-1)


def build(mat_path, out_path):
    m = sio.loadmat(mat_path)
    emg = m["emg"].astype(np.float64)          # (N, 16)
    stim = m["restimulus"].ravel().astype(int)
    rep = m["rerepetition"].ravel().astype(int)
    sos = butter(4, [20, 450], btype="bandpass", fs=FS, output="sos")
    emg = sosfiltfilt(sos, emg, axis=0)
    # segment boundaries: runs of constant (stimulus, repetition)
    key = stim * 100 + rep
    bounds = np.flatnonzero(np.diff(key)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(key)]])
    feats, raws, labels, trials = [], [], [], []
    for s, e in zip(starts, ends):
        st = stim[s]
        if st not in REMAP:
            raise ValueError(f"unexpected stimulus {st} in {mat_path}")
        seg = emg[s:e]
        n_win = (len(seg) - WIN) // STRIDE + 1
        for i in range(max(n_win, 0)):
            w = seg[i * STRIDE: i * STRIDE + WIN]        # (500, 16)
            feats.append(td_features(w.T))
            raws.append(w.T[:, ::2].astype(np.float16))  # (16, 250)
            labels.append(REMAP[st])
            trials.append(int(rep[s]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, feats=np.array(feats, dtype=np.float32),
                        raw=np.stack(raws), label=np.array(labels),
                        trial=np.array(trials))
    tmp.rename(out_path)
    return len(labels)


def main():
    jobs = []
    for subj in range(1, 11):
        sess = 0
        for day in range(1, 6):
            for t in (1, 2):
                half = "a" if day <= 3 else "b"
                mat = SRC / f"DB6_s{subj}_{half}" / f"S{subj}_D{day}_T{t}.mat"
                jobs.append((subj, sess, mat))
                sess += 1
    for subj, sess, mat in jobs:
        out = OUT / f"sub{subj}_sess{sess}.npz"
        if out.exists():
            print(f"skip sub{subj} sess{sess}", flush=True)
            continue
        if not mat.exists():
            print(f"MISSING {mat}", flush=True)
            sys.exit(1)
        n = build(mat, out)
        print(f"sub{subj} sess{sess}: {n} windows", flush=True)
    print("cache complete", flush=True)


if __name__ == "__main__":
    main()
