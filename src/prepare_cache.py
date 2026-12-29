"""GRABMyo pilot cache builder (frozen design: DESIGN.md, 2026-11-21).

Per (session, participant): read all WFDB records, keep the 28 used channels
(F1-F16, W1-W6, W7-W12; U channels dropped), bandpass 20-450 Hz (4th-order
Butterworth, filtfilt), then per 250 ms window (125 ms stride, 39 windows per
5 s record) cache:
  feats : (n_win, 140) float32  time-domain features (MAV/RMS/WL/ZC/SSC x 28)
  raw   : (n_win, 28, 256) float16  filtered waveform decimated to 1024 Hz
  meta  : label (gesture-1; 16 = Rest), trial, record index arrays
Cache file: cache/s{session}_p{participant}.npz (atomic write, skip if done).
Only complete .dat+.hea pairs on disk are processed; n_records is stored so
callers can assert completeness (119) before training.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "grabmyo"
CACHE = ROOT / "cache"
USED = list(range(0, 16)) + list(range(17, 23)) + list(range(25, 31))  # 28 ch
FS = 2048
WIN, STRIDE = 512, 256          # at 2048 Hz: 250 ms / 125 ms
WIN_DS, STRIDE_DS = 256, 128    # at 1024 Hz after decimation by 2


def td_features(w):
    """w: (n_win, 28, WIN) -> (n_win, 140): MAV, RMS, WL, ZC, SSC per channel."""
    mav = np.abs(w).mean(axis=2)
    rms = np.sqrt((w ** 2).mean(axis=2))
    wl = np.abs(np.diff(w, axis=2)).sum(axis=2)
    d = np.diff(w, axis=2)
    zc = ((w[:, :, :-1] * w[:, :, 1:] < 0) & (np.abs(d) > 0.01)).sum(axis=2)
    ssc = ((d[:, :, :-1] * d[:, :, 1:] < 0) & (np.abs(d[:, :, 1:] - d[:, :, :-1]) > 0.01)).sum(axis=2)
    return np.stack([mav, rms, wl, zc, ssc], axis=2).reshape(len(w), -1).astype(np.float32)


def process(session, participant):
    sdir = DATA / f"Session{session}" / f"session{session}_participant{participant}"
    dats = sorted(sdir.glob("*.dat"))
    b, a = butter(4, [20, 450], btype="bandpass", fs=FS)
    feats, raws, labels, trials = [], [], [], []
    for dat in dats:
        hea = dat.with_suffix(".hea")
        if not hea.exists():
            continue
        stem = dat.stem
        gesture = int(stem.split("_gesture")[1].split("_")[0])
        trial = int(stem.split("_trial")[1])
        rec = wfdb.rdrecord(str(dat)[:-4])
        sig = rec.p_signal[:, USED].T.astype(np.float64)  # (28, 10240)
        sig = filtfilt(b, a, sig, axis=1)
        w = np.stack([sig[:, i:i + WIN] for i in range(0, sig.shape[1] - WIN + 1, STRIDE)])
        feats.append(td_features(w))
        sig_ds = sig[:, ::2]  # 1024 Hz
        w_ds = np.stack([sig_ds[:, i:i + WIN_DS]
                         for i in range(0, sig_ds.shape[1] - WIN_DS + 1, STRIDE_DS)])
        raws.append(w_ds.astype(np.float16))
        labels.append(np.full(len(w), gesture - 1, dtype=np.int64))
        trials.append(np.full(len(w), trial, dtype=np.int64))
    out = {"feats": np.concatenate(feats), "raw": np.concatenate(raws),
           "label": np.concatenate(labels), "trial": np.concatenate(trials),
           "n_records": np.array([len(feats)])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default="1,2,3")
    ap.add_argument("--participants", default="1-20")
    args = ap.parse_args()
    if "-" in args.participants:
        lo, hi = args.participants.split("-")
        parts = range(int(lo), int(hi) + 1)
    else:
        parts = [int(x) for x in args.participants.split(",")]
    CACHE.mkdir(exist_ok=True)
    for session in [int(x) for x in args.sessions.split(",")]:
        for p in parts:
            out = CACHE / f"s{session}_p{p}.npz"
            if out.exists():
                print(f"  skip s{session}_p{p} (cached)", flush=True)
                continue
            t = time.time()
            d = process(session, p)
            tmp = out.with_name(out.stem + ".tmp.npz")
            np.savez_compressed(tmp, **d)
            tmp.replace(out)
            print(f"  s{session}_p{p}: {d['n_records'][0]} records, "
                  f"{len(d['label'])} windows ({time.time()-t:.0f}s)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
