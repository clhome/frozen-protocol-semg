"""Modules 1.2 + 3: complete tables (mean +/- SD, recovery median/IQR),
paired statistics, and figure data exports.

Per-subject trial-level series are assembled from the original result
JSONs plus the supplementary runs. Recovery per subject =
(method - base) / (within - base) using the same model family's within
and base; subjects with |within - base| < 0.02 are excluded from
recovery statistics (count reported). Tests: Wilcoxon signed-rank for
paired comparisons (degradation: within vs base; efficacy: method vs
base) with rank-biserial r and a subject-bootstrap 95% CI of the mean
paired difference (10,000 resamples, seed 0); Mann-Whitney U for the
cross-dataset recovery comparison (GRABMyo n=43 vs DB6 n=10).
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).parent.parent
R = ROOT / "results"
S = R / "supp"
rng = np.random.default_rng(0)


def ms(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def med_iqr(x):
    x = np.asarray(x, float)
    return (float(np.median(x)), float(np.percentile(x, 25)),
            float(np.percentile(x, 75)))


def recovery(method, base, within):
    out = []
    for m, b, w in zip(method, base, within):
        out.append((m - b) / (w - b) if abs(w - b) >= 0.02 else np.nan)
    return np.array(out)


def wilcox(a, b):
    """Paired Wilcoxon of a vs b (per subject). Returns dict."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    diff = a - b
    if np.all(diff == 0):
        return {"n": int(len(diff)), "W": 0.0, "p": 1.0, "r_rb": 0.0,
                "mean_diff": 0.0, "ci95": [0.0, 0.0]}
    w = stats.wilcoxon(a, b)
    ranks = stats.rankdata(np.abs(diff[diff != 0]))
    r_rb = float((ranks[diff[diff != 0] > 0].sum()
                  - ranks[diff[diff != 0] < 0].sum()) / ranks.sum())
    boots = [rng.choice(diff, size=len(diff), replace=True).mean()
             for _ in range(10000)]
    return {"n": int(len(diff)), "W": float(w.statistic),
            "p": float(w.pvalue), "r_rb": r_rb,
            "mean_diff": float(diff.mean()),
            "ci95": [float(np.percentile(boots, 2.5)),
                     float(np.percentile(boots, 97.5))]}


def load_grabmyo():
    f = json.loads((R / "full43.json").read_text())
    g = {"lda_within": np.array(f["within_day_lda"]["trial_per"]),
         "lda_base": (np.array(f["cross_day_s2_base"]["trial_per"])
                      + np.array(f["cross_day_s3_base"]["trial_per"])) / 2,
         "lda_k1": (np.array(f["cross_day_s2_fewshot1"]["trial_per"])
                    + np.array(f["cross_day_s3_fewshot1"]["trial_per"])) / 2,
         "lda_k2": (np.array(f["cross_day_s2_fewshot2"]["trial_per"])
                    + np.array(f["cross_day_s3_fewshot2"]["trial_per"])) / 2,
         "lda_coral": (np.array(f["cross_day_s2_coral"]["trial_per"])
                       + np.array(f["cross_day_s3_coral"]["trial_per"])) / 2,
         "lda_base_s2": np.array(f["cross_day_s2_base"]["trial_per"]),
         "lda_base_s3": np.array(f["cross_day_s3_base"]["trial_per"])}
    cnn_w, cnn_b = [], []
    for p in range(1, 44):
        d = json.loads((R / f"cnn_persubj_p{p}.json").read_text())
        cnn_w.append(d["within_day"]["trial_acc"])
        cnn_b.append((d["cross_day_s2"]["trial_acc"]
                      + d["cross_day_s3"]["trial_acc"]) / 2)
    g["cnn_within"], g["cnn_base"] = np.array(cnn_w), np.array(cnn_b)
    pool = json.loads((S / "pooled_persubj.json").read_text())["grabmyo"]
    pw, pb, pa = [], [], []
    for p in range(1, 44):
        r = pool[f"p{p}"]
        pw.append(r["within"]["trial_acc"])
        pb.append((r["s2"]["base"]["trial_acc"]
                   + r["s3"]["base"]["trial_acc"]) / 2)
        pa.append((r["s2"]["adabn"]["trial_acc"]
                   + r["s3"]["adabn"]["trial_acc"]) / 2)
    g["pool_within"], g["pool_base"] = np.array(pw), np.array(pb)
    g["pool_adabn"] = np.array(pa)
    cw, cb, ca, cf1, cf2 = [], [], [], [], []
    for p in range(1, 44):
        d = json.loads((S / f"grab_persubj_{p}.json").read_text())
        cw.append(d["within_day"]["trial_acc"])
        cb.append(np.mean([d["sessions"][s]["base"]["trial_acc"]
                           for s in ("s2", "s3")]))
        ca.append(np.mean([d["sessions"][s]["adabn"]["trial_acc"]
                           for s in ("s2", "s3")]))
        cf1.append(np.mean([d["sessions"][s]["ft_k1"]["trial_acc"]
                            for s in ("s2", "s3")]))
        cf2.append(np.mean([d["sessions"][s]["ft_k2"]["trial_acc"]
                            for s in ("s2", "s3")]))
    g["cnn2_within"], g["cnn2_base"] = np.array(cw), np.array(cb)
    g["cnn_adabn"], g["cnn_ft1"], g["cnn_ft2"] = (np.array(ca),
                                                  np.array(cf1),
                                                  np.array(cf2))
    return g


def load_db6():
    lda_w, lda = [], {k: [] for k in ("base", "k1", "k2", "coral")}
    traj = {k: [] for k in ("lda_base", "lda_coral", "lda_k2")}
    drops = []
    for p in range(1, 11):
        d = json.loads((R / "db6_parts" / f"db6_sub{p}.json").read_text())
        lda_w.append(d["within"]["trial"])
        sess = [d["sessions"][str(s)] for s in range(1, 10)]
        for k in lda:
            lda[k].append(np.mean([s[k]["trial"] for s in sess]))
        for i, s in enumerate(sess):
            for src, dst in (("base", "lda_base"), ("coral", "lda_coral"),
                             ("k2", "lda_k2")):
                if len(traj[dst]) <= i:
                    traj[dst].append([])
                traj[dst][i].append(s[src]["trial"])
        drops.append(d["within"]["trial"]
                     - np.mean([s["base"]["trial"] for s in sess]))
    d6 = {"lda_within": np.array(lda_w),
          **{f"lda_{k}": np.array(v) for k, v in lda.items()},
          "lda_drops": np.array(drops), "traj_lda": traj}
    pool = json.loads((S / "pooled_persubj.json").read_text())["db6"]
    pw, pb, pa = [], [], []
    traj_pool, traj_pool_a = [], []
    for p in range(1, 11):
        r = pool[f"sub{p}"]
        pw.append(r["within"]["trial_acc"])
        pb.append(np.mean([r["sessions"][f"sess{s}"]["base"]["trial_acc"]
                           for s in range(1, 10)]))
        pa.append(np.mean([r["sessions"][f"sess{s}"]["adabn"]["trial_acc"]
                           for s in range(1, 10)]))
        for i, s in enumerate(range(1, 10)):
            if len(traj_pool) <= i:
                traj_pool.append([])
                traj_pool_a.append([])
            traj_pool[i].append(r["sessions"][f"sess{s}"]["base"]["trial_acc"])
            traj_pool_a[i].append(
                r["sessions"][f"sess{s}"]["adabn"]["trial_acc"])
    d6["pool_within"], d6["pool_base"] = np.array(pw), np.array(pb)
    d6["pool_adabn"] = np.array(pa)
    d6["traj_pool"], d6["traj_pool_adabn"] = traj_pool, traj_pool_a
    cw, cb, ca, cf1, cf2 = [], [], [], [], []
    traj_cnn, traj_cnn_a = [], []
    for p in range(1, 11):
        d = json.loads((S / f"db6_persubj_{p}.json").read_text())
        cw.append(d["within"]["trial_acc"])
        sess = [d["sessions"][f"sess{s}"] for s in range(1, 10)]
        cb.append(np.mean([s["base"]["trial_acc"] for s in sess]))
        ca.append(np.mean([s["adabn"]["trial_acc"] for s in sess]))
        cf1.append(np.mean([s["ft_k1"]["trial_acc"] for s in sess]))
        cf2.append(np.mean([s["ft_k2"]["trial_acc"] for s in sess]))
        for i, s in enumerate(sess):
            if len(traj_cnn) <= i:
                traj_cnn.append([])
                traj_cnn_a.append([])
            traj_cnn[i].append(s["base"]["trial_acc"])
            traj_cnn_a[i].append(s["adabn"]["trial_acc"])
    d6["cnn_within"], d6["cnn_base"] = np.array(cw), np.array(cb)
    d6["cnn_adabn"], d6["cnn_ft1"], d6["cnn_ft2"] = (np.array(ca),
                                                     np.array(cf1),
                                                     np.array(cf2))
    d6["traj_cnn"], d6["traj_cnn_adabn"] = traj_cnn, traj_cnn_a
    return d6


def fmt(x):
    m, s = ms(x)
    return f"{m * 100:.1f} ± {s * 100:.1f}"


def main():
    g, d = load_grabmyo(), load_db6()
    tests = {"grabmyo": {}, "db6": {}}
    lines = ["# Complete tables with per-subject SDs (supplementary round)",
             "", "All values are trial accuracy in percent, mean ± SD across "
             "subjects unless noted. Cross-session values are subject means "
             "over the target sessions.", ""]
    for name, D, models in (
            ("GRABMyo (n=43)", g,
             [("LDA", "lda_within", "lda_base",
               [("k=1", "lda_k1"), ("k=2", "lda_k2"), ("CORAL", "lda_coral")]),
              ("Per-user CNN", "cnn2_within", "cnn2_base",
               [("AdaBN", "cnn_adabn"), ("FT k=1", "cnn_ft1"),
                ("FT k=2", "cnn_ft2")]),
              ("Pooled CNN", "pool_within", "pool_base",
               [("AdaBN", "pool_adabn")])]),
            ("Ninapro DB6 (n=10)", d,
             [("LDA", "lda_within", "lda_base",
               [("k=1", "lda_k1"), ("k=2", "lda_k2"), ("CORAL", "lda_coral")]),
              ("Per-user CNN", "cnn_within", "cnn_base",
               [("AdaBN", "cnn_adabn"), ("FT k=1", "cnn_ft1"),
                ("FT k=2", "cnn_ft2")]),
              ("Pooled CNN", "pool_within", "pool_base",
               [("AdaBN", "pool_adabn")])])):
        key = "grabmyo" if name.startswith("GRAB") else "db6"
        lines += [f"## {name}", "",
                  "| Model | Within | Cross base | Intervention | Cross "
                  "adapted | Recovery mean ± SD | Recovery median [IQR] |",
                  "|---|---|---|---|---|---|---|"]
        for label, wk, bk, ivs in models:
            tests[key][f"{label} degradation"] = wilcox(D[wk], D[bk])
            for iv_label, ivk in ivs:
                rec = recovery(D[ivk], D[bk], D[wk])
                rm, rs = ms(rec[~np.isnan(rec)])
                md, q1, q3 = med_iqr(rec[~np.isnan(rec)])
                lines.append(
                    f"| {label} | {fmt(D[wk])} | {fmt(D[bk])} | {iv_label} "
                    f"| {fmt(D[ivk])} | {rm:.2f} ± {rs:.2f} "
                    f"| {md:.2f} [{q1:.2f}, {q3:.2f}] |")
                tests[key][f"{label} {iv_label} vs base"] = wilcox(D[ivk],
                                                                  D[bk])
        lines.append("")
    # cross-dataset recovery comparison (Mann-Whitney U)
    shared = [("LDA k=1", "lda_k1", "lda_base", "lda_within"),
              ("LDA k=2", "lda_k2", "lda_base", "lda_within"),
              ("LDA CORAL", "lda_coral", "lda_base", "lda_within"),
              ("CNN AdaBN", "cnn_adabn", None, None),
              ("CNN FT k=1", "cnn_ft1", None, None),
              ("CNN FT k=2", "cnn_ft2", None, None),
              ("Pooled AdaBN", "pool_adabn", "pool_base", "pool_within")]
    tests["mann_whitney_recovery"] = {}
    for label, mk, bk, wk in shared:
        if bk is None:  # CNN family: per-dataset base/within keys differ
            gb, gw = (g["cnn2_base"], g["cnn2_within"])
            db, dw = (d["cnn_base"], d["cnn_within"])
            rg = recovery(g[mk], gb, gw)
            rd = recovery(d[mk], db, dw)
        else:
            rg = recovery(g[mk], g[bk], g[wk])
            rd = recovery(d[mk], d[bk], d[wk])
        rg, rd = rg[~np.isnan(rg)], rd[~np.isnan(rd)]
        u = stats.mannwhitneyu(rg, rd, alternative="two-sided")
        tests["mann_whitney_recovery"][label] = {
            "U": float(u.statistic), "p": float(u.pvalue),
            "grab_median": float(np.median(rg)),
            "db6_median": float(np.median(rd)),
            "n_grab": int(len(rg)), "n_db6": int(len(rd))}
    (S / "stats_tests.json").write_text(json.dumps(tests, indent=2))
    (S / "tables_complete.md").write_text("\n".join(lines))
    # Fig. 3 trajectory (DB6 per-session trial mean +/- SD)
    with open(S / "fig3_db6_trajectory.csv", "w", newline="") as fh:
        wcsv = csv.writer(fh)
        wcsv.writerow(["session", "lda_base", "lda_base_sd", "lda_coral",
                       "lda_coral_sd", "lda_k2", "lda_k2_sd", "cnn_base",
                       "cnn_base_sd", "pool_base", "pool_base_sd",
                       "cnn_adabn", "cnn_adabn_sd", "pool_adabn",
                       "pool_adabn_sd"])
        for i in range(9):
            row = [i + 1]
            for series in (d["traj_lda"]["lda_base"],
                           d["traj_lda"]["lda_coral"],
                           d["traj_lda"]["lda_k2"], d["traj_cnn"],
                           d["traj_pool"], d["traj_cnn_adabn"],
                           d["traj_pool_adabn"]):
                m, s = ms(series[i])
                row += [round(m * 100, 2), round(s * 100, 2)]
            wcsv.writerow(row)
    # Fig. 4 per-subject drops
    with open(S / "fig4_drops_grabmyo.csv", "w", newline="") as fh:
        wcsv = csv.writer(fh)
        wcsv.writerow(["subject", "lda_drop", "cnn_drop", "pool_drop"])
        for i in range(43):
            wcsv.writerow([i + 1,
                           round((g["lda_within"][i] - g["lda_base"][i]) * 100, 2),
                           round((g["cnn2_within"][i] - g["cnn2_base"][i]) * 100, 2),
                           round((g["pool_within"][i] - g["pool_base"][i]) * 100, 2)])
    with open(S / "fig4_drops_db6.csv", "w", newline="") as fh:
        wcsv = csv.writer(fh)
        wcsv.writerow(["subject", "lda_drop", "cnn_drop", "pool_drop"])
        for i in range(10):
            wcsv.writerow([i + 1,
                           round((d["lda_within"][i] - d["lda_base"][i]) * 100, 2),
                           round((d["cnn_within"][i] - d["cnn_base"][i]) * 100, 2),
                           round((d["pool_within"][i] - d["pool_base"][i]) * 100, 2)])
    print("wrote tables_complete.md, stats_tests.json, fig3/fig4 CSVs",
          flush=True)


if __name__ == "__main__":
    main()
