# Frozen-Protocol Cross-Day sEMG Benchmarking — Analysis Code

Analysis code for the paper:

> Lei Chen. *Adaptation Effect Sizes Are a Property of the Benchmark: A Frozen-Protocol Study of Cross-Day sEMG Gesture Recognition on GRABMyo and Ninapro DB6.* Manuscript (2026).

One pre-registered ("frozen") preprocessing, splitting, modelling and adaptation protocol is applied unchanged to two multi-day surface-EMG (sEMG) benchmarks. The scripts below reproduce every number, table and figure dataset reported in the paper from the two public datasets.

## Data (not included)

The datasets are public but are **not** redistributed with this code. Download them from the original sources and place them as indicated:

| Dataset | Source | Expected location |
|---|---|---|
| GRABMyo v1.1.0 | PhysioNet, https://doi.org/10.13026/89dm-f662 | `data/grabmyo/` |
| Ninapro DB6 | Ninapro repository, https://ninapro.hevs.ch (see the DB6 instructions page) | `db6/` (archives extracted under `db6/extracted/`) |

All scripts are run from the project root (the directory containing `src/`, `data/`, `db6/`); intermediate window caches are written to `cache/` and `db6/cache/`, results to `results/`.

## Environment

Python 3.12; package versions used for the published results are pinned in `requirements.txt` (numpy, pandas, scipy, scikit-learn, wfdb, torch). All experiments were run on CPU. Random seed is fixed to 0 in every training script.

## Pipeline

Run in this order. Each step writes JSON result files; later steps read them.

1. **Window caches** (band-pass 20–450 Hz, 250 ms windows / 125 ms stride, Hudgins time-domain features + decimated waveforms)
   - `src/prepare_cache.py` — GRABMyo
   - `src/prepare_cache_db6.py` — Ninapro DB6
2. **Classical pipelines** (TD features + regularized LDA / linear SVC; few-shot calibration; CORAL)
   - `src/run_full43.py` → `results/full43.json` (paper Table 1, classical rows)
   - `src/run_db6.py` → `results/db6_classical.json`, `results/db6_parts/` (paper Table 2, classical rows)
   - `src/run_baselines.py`, `src/run_calibration.py` — pilot-stage (20-participant) runs that preceded the full-43 run; kept for completeness.
3. **CNN pipelines** (compact 1D-CNNs; see the paper's Methods for the two architectures)
   - `src/train_cnn.py` — GRABMyo network definition and training
   - `src/train_cnn_persubj.py` → per-user GRABMyo CNNs (original run reported in the paper)
   - `src/train_cnn_full.py` → pooled GRABMyo CNN + checkpoint `results/cnn_full43.pt`
   - `src/train_cnn_db6.py` → pooled DB6 CNN + checkpoint `results/cnn_db6.pt`
   - `src/quantize.py` → INT8 static post-training quantization of the pooled GRABMyo CNN
4. **Supplementary round** (per-user CNNs on both benchmarks, CNN-side adaptation, statistics, diagnostics)
   - `src/supp_common.py` — shared helpers
   - `src/supp_grab_persubj.py` → `results/supp/grab_persubj_*.json` (per-user CNN re-training with model saving, AdaBN, few-shot fine-tuning; paper Table 1, CNN rows)
   - `src/supp_db6_persubj.py` → `results/supp/db6_persubj_*.json` (same for DB6; paper Table 2, CNN rows)
   - `src/supp_pooled.py` → `results/supp/pooled_persubj.json` (per-subject evaluation of both pooled CNNs, pooled AdaBN)
   - `src/supp_shift_diag.py` → `results/supp/shift_diag.json` (MMD / Fisher ratio / silhouette diagnostics; paper Table 4)
   - `src/supp_stats.py` → `results/supp/stats_tests.json`, `results/supp/tables_complete.md`, and the figure-data files `results/supp/fig3_db6_trajectory.csv`, `results/supp/fig4_drops_grabmyo.csv`, `results/supp/fig4_drops_db6.csv` (paper Table 3; data behind Figures 2–4)
5. **Harmonization sensitivity** (cross-applies each dataset's LDA pipeline — scaler, solver, CORAL regularization — to the other dataset)
   - `src/rev_harmonized_lda.py` → `results/revision/harmonized_lda.json`
6. **Audit trail**
   - `src/make_compendium.py` → `paper/results_compendium.md`, a program-generated listing of every number used in the paper, extracted from the result JSONs.

`DESIGN.md` is the frozen protocol specification, fixed before any cross-day results were inspected.

## Protocol notes

- All splits are enforced at the repetition (trial) level or above; windows never cross repetition boundaries.
- DB6 repetition 0 is a pre-start rest segment and is excluded from all training and evaluation.
- Few-shot convention on both datasets: the first *k* repetitions per class of a target session form the calibration / fine-tuning set; the remaining repetitions form the test set.
- Recovery is computed per subject and excludes subjects whose within-session minus cross-session gap is below 0.02.
- Small numerical differences are possible with different library versions or hardware; the frozen protocol, splits and seeds are the reference.

## Contact

Lei Chen, College of Electrical and Information Engineering, Quzhou University, Quzhou, Zhejiang, China — wzuccie@gmail.com

## License

MIT — see `LICENSE`.
