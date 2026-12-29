"""Modules 1.2 + 2: per-subject evaluation of the two POOLED CNNs, plus
pooled AdaBN.

Loads results/cnn_full43.pt (GRABMyo) and results/cnn_db6.pt (DB6) and
evaluates per subject: within-session, each cross session base, and each
cross session after AdaBN on that subject's own target-session windows.
This yields the per-subject distributions behind the pooled rows of
Tables 1-2 (mean +/- SD) and the pooled AdaBN comparison.
Sanity check printed at the end: pooled trial means vs. the published
aggregates in cnn_full43.json / cnn_db6.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train_cnn import Net as GrabNet, WinDS as GrabDS  # noqa: E402
from train_cnn_db6 import Net as Db6Net, WinDS as Db6DS  # noqa: E402
from supp_common import adabn_eval, eval_arrays  # noqa: E402

ROOT = Path(__file__).parent.parent
OUT = ROOT / "results" / "supp"


def grabmyo():
    ck = torch.load(ROOT / "results" / "cnn_full43.pt", weights_only=False)
    model = GrabNet()
    model.load_state_dict(ck["state_dict"])
    mu, sd = ck["mu"], ck["sd"]
    rows = {}
    for p in range(1, 44):
        def load(s, lo=None, hi=None):
            d = np.load(ROOT / "cache" / f"s{s}_p{p}.npz")
            m = np.ones(len(d["label"]), dtype=bool)
            if lo is not None:
                m = (d["trial"] >= lo) & (d["trial"] <= hi)
            X = ((d["raw"][m].astype(np.float32) - mu) / sd).astype(np.float16)
            return X, d["label"][m], d["trial"][m]
        X, y, t = load(1, 6, 7)
        row = {"within": eval_arrays(model, GrabDS, X, y, y * 10 + t)}
        for s in (2, 3):
            X, y, t = load(s)
            k = y * 10 + t
            row[f"s{s}"] = {"base": eval_arrays(model, GrabDS, X, y, k),
                            "adabn": adabn_eval(model, GrabDS, X, y, k)}
        rows[f"p{p}"] = row
        print(f"grab p{p} done", flush=True)
    return rows


def db6():
    ck = torch.load(ROOT / "results" / "cnn_db6.pt", weights_only=False)
    model = Db6Net()
    model.load_state_dict(ck["state_dict"])
    mu, sd = ck["mu"], ck["sd"]
    rows = {}
    for p in range(1, 11):
        def load(sess, lo=None, hi=None):
            d = np.load(ROOT / "db6" / "cache" / f"sub{p}_sess{sess}.npz")
            m = d["trial"] >= 1
            if lo is not None:
                m &= (d["trial"] >= lo) & (d["trial"] <= hi)
            X = ((d["raw"][m].astype(np.float32) - mu) / sd).astype(np.float16)
            return X, d["label"][m], d["trial"][m]
        X, y, t = load(0, 9, 12)
        row = {"within": eval_arrays(model, Db6DS, X, y, y * 100 + t),
               "sessions": {}}
        for s in range(1, 10):
            X, y, t = load(s)
            k = y * 100 + t
            row["sessions"][f"sess{s}"] = {
                "base": eval_arrays(model, Db6DS, X, y, k),
                "adabn": adabn_eval(model, Db6DS, X, y, k)}
        rows[f"sub{p}"] = row
        print(f"db6 sub{p} done", flush=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = grabmyo()
    d = db6()
    (OUT / "pooled_persubj.json").write_text(json.dumps(
        {"grabmyo": g, "db6": d}, indent=2))
    # sanity: aggregate trial means vs published
    pub_g = json.loads((ROOT / "results" / "cnn_full43.json").read_text())
    pub_d = json.loads((ROOT / "results" / "cnn_db6.json").read_text())
    gw = np.mean([r["within"]["trial_acc"] for r in g.values()])
    gs2 = np.mean([r["s2"]["base"]["trial_acc"] for r in g.values()])
    print(f"GRABMyo pooled within trial: mine {gw:.4f} vs published "
          f"{pub_g['within_day']['trial_acc']:.4f}; S2 mine {gs2:.4f} vs "
          f"{pub_g['cross_day_s2']['trial_acc']:.4f}", flush=True)
    dw = np.mean([r["within"]["trial_acc"] for r in d.values()])
    dall = np.mean([r["sessions"][f"sess{s}"]["base"]["trial_acc"]
                    for r in d.values() for s in range(1, 10)])
    pub_all = np.mean([pub_d[f"sess{s}"]["trial_acc"] for s in range(1, 10)])
    print(f"DB6 pooled within trial: mine {dw:.4f} vs published "
          f"{pub_d['within_day']['trial_acc']:.4f}; cross mean mine "
          f"{dall:.4f} vs published {pub_all:.4f}", flush=True)
    print("wrote results/supp/pooled_persubj.json", flush=True)


if __name__ == "__main__":
    main()
