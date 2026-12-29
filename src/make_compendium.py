"""Extract every number used in the paper from the saved result JSONs
and write paper/results_compendium.md. All derived quantities (drops,
recoveries, cross-session means) are computed here from the files,
never copied from chat text.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent.parent
R = ROOT / "results"
OUT = ROOT / "paper"
OUT.mkdir(exist_ok=True)


def ms(d):
    return f"{d['mean']*100:.1f} ± {d['std']*100:.1f}"


def agg(vals):
    a = np.array(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std())}


L = ["# Results compendium (generated from saved JSONs, do not hand-edit)", ""]

# ---- GRABMyo classical
f = json.load(open(R / "full43.json"))
L += ["## GRABMyo classical (n=43, TD features)",
      f"- LDA within-day: win {ms(f['within_day_lda']['win'])}, "
      f"trial {ms(f['within_day_lda']['trial'])}",
      f"- LinSVC within-day: win {ms(f['within_day_linsvc']['win'])}, "
      f"trial {ms(f['within_day_linsvc']['trial'])}"]
for s in ("s2", "s3"):
    L.append(f"- {s.upper()} trial: base {ms(f[f'cross_day_{s}_base']['trial'])} | "
             f"k1 {ms(f[f'cross_day_{s}_fewshot1']['trial'])} "
             f"(rec {f[f'cross_day_{s}_fewshot1_recovery']:.2f}) | "
             f"k2 {ms(f[f'cross_day_{s}_fewshot2']['trial'])} "
             f"(rec {f[f'cross_day_{s}_fewshot2_recovery']:.2f}) | "
             f"CORAL {ms(f[f'cross_day_{s}_coral']['trial'])} "
             f"(rec {f[f'cross_day_{s}_coral_recovery']:.2f})")
    L.append(f"- {s.upper()} win: base {ms(f[f'cross_day_{s}_base']['win'])} | "
             f"k1 {ms(f[f'cross_day_{s}_fewshot1']['win'])} | "
             f"k2 {ms(f[f'cross_day_{s}_fewshot2']['win'])} | "
             f"CORAL {ms(f[f'cross_day_{s}_coral']['win'])}")

# ---- GRABMyo per-subject CNN (aggregates computed from per-subject rows)
c = json.load(open(R / "cnn_persubj_summary43.json"))
rows = c["per_subject"]
w_win = [r["within_win"] for r in rows]
w_tri = [r["within_trial"] for r in rows]
s2_win = [r["s2_win"] for r in rows]
s2_tri = [r["s2_trial"] for r in rows]
s3_win = [r["s3_win"] for r in rows]
s3_tri = [r["s3_trial"] for r in rows]
d2 = [a - b for a, b in zip(w_win, s2_win)]
d3 = [a - b for a, b in zip(w_win, s3_win)]
d2t = [a - b for a, b in zip(w_tri, s2_tri)]
d3t = [a - b for a, b in zip(w_tri, s3_tri)]
L += ["", "## GRABMyo per-subject CNN (n=43)",
      f"- within: win {ms(agg(w_win))}, trial {ms(agg(w_tri))}",
      f"- S2: win {ms(agg(s2_win))}, trial {ms(agg(s2_tri))}; "
      f"drop win {np.mean(d2)*100:.1f} ± {np.std(d2)*100:.1f} pp, "
      f"trial {np.mean(d2t)*100:.1f} ± {np.std(d2t)*100:.1f} pp",
      f"- S3: win {ms(agg(s3_win))}, trial {ms(agg(s3_tri))}; "
      f"drop win {np.mean(d3)*100:.1f} ± {np.std(d3)*100:.1f} pp, "
      f"trial {np.mean(d3t)*100:.1f} ± {np.std(d3t)*100:.1f} pp",
      f"- subjects dropping >=10 pp (win): S2 {sum(v >= 0.10 for v in d2)}/43, "
      f"S3 {sum(v >= 0.10 for v in d3)}/43; <5 pp: "
      f"S2 {sum(v < 0.05 for v in d2)}/43, S3 {sum(v < 0.05 for v in d3)}/43"]

# ---- GRABMyo pooled CNN + INT8
p = json.load(open(R / "cnn_full43.json"))
q = json.load(open(R / "quantization.json"))
L += ["", "## GRABMyo pooled CNN (n=43) + INT8",
      f"- params {p['params']}; within win {p['within_day']['win_acc']*100:.1f}, "
      f"trial {p['within_day']['trial_acc']*100:.1f}",
      f"- S2 win {p['cross_day_s2']['win_acc']*100:.1f} "
      f"(drop {(p['within_day']['win_acc']-p['cross_day_s2']['win_acc'])*100:.1f} pp), "
      f"trial {p['cross_day_s2']['trial_acc']*100:.1f}",
      f"- S3 win {p['cross_day_s3']['win_acc']*100:.1f} "
      f"(drop {(p['within_day']['win_acc']-p['cross_day_s3']['win_acc'])*100:.1f} pp), "
      f"trial {p['cross_day_s3']['trial_acc']*100:.1f}",
      f"- INT8 static PTQ: size {q['fp32']['size_kb']:.1f} -> "
      f"{q['int8_static']['size_kb']:.1f} KB; latency (VM x86, per window) "
      f"{q['fp32']['latency_ms_per_window']:.2f} -> "
      f"{q['int8_static']['latency_ms_per_window']:.2f} ms; "
      f"within win {q['int8_static']['within_day']['win_acc']*100:.1f}, "
      f"S2 {q['int8_static']['cross_day_s2']['win_acc']*100:.1f}, "
      f"S3 {q['int8_static']['cross_day_s3']['win_acc']*100:.1f}"]

# ---- DB6 classical
d6 = json.load(open(R / "db6_classical.json"))
L += ["", "## DB6 classical (n=10, TD features + LDA)",
      f"- within-session: win {ms(d6['within_win'])}, trial {ms(d6['within_trial'])}"]
base_trials, k1_trials, k2_trials, coral_trials = [], [], [], []
for s in range(1, 10):
    d = d6[f"sess{s}"]
    base_trials.append(d["base"]["mean"]); k1_trials.append(d["k1"]["mean"])
    k2_trials.append(d["k2"]["mean"]); coral_trials.append(d["coral"]["mean"])
    L.append(f"- sess{s} trial: base {ms(d['base'])} | k1 {ms(d['k1'])} | "
             f"k2 {ms(d['k2'])} | CORAL {ms(d['coral'])}")
L.append(f"- cross-session trial means over 9 sessions: base "
         f"{np.mean(base_trials)*100:.1f}, k1 {np.mean(k1_trials)*100:.1f}, "
         f"k2 {np.mean(k2_trials)*100:.1f}, CORAL {np.mean(coral_trials)*100:.1f}")
for day in ("1", "2", "3", "4", "5"):
    d = d6["base_by_day"][day]
    L.append(f"- day {day}: base trial {ms(d)}; recovery k1 "
             f"{d['recovery']['k1']:.2f}, k2 {d['recovery']['k2']:.2f}, "
             f"CORAL {d['recovery']['coral']:.2f}")

# ---- DB6 pooled CNN
n6 = json.load(open(R / "cnn_db6.json"))
cross = [n6[f"sess{s}"]["trial_acc"] for s in range(1, 10)]
crossw = [n6[f"sess{s}"]["win_acc"] for s in range(1, 10)]
L += ["", "## DB6 pooled CNN (n=10)",
      f"- params {n6['params']}; within win {n6['within_day']['win_acc']*100:.1f}, "
      f"trial {n6['within_day']['trial_acc']*100:.1f}",
      "- cross-session trial per session: "
      + ", ".join(f"{v*100:.1f}" for v in cross)
      + f"; mean {np.mean(cross)*100:.1f} (win mean {np.mean(crossw)*100:.1f})",
      f"- drop (trial): {(n6['within_day']['trial_acc']-np.mean(cross))*100:.1f} pp"]

(OUT / "results_compendium.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
