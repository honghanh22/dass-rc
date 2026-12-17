# Reproducibility guide (TMU-PC)

This document answers three questions for a reviewer: where the method is implemented, which command and configuration
produce each result, and which file to compare with each table. Data sources and preparation are in
[DATA.md](DATA.md). The full experimental log, including every post-hoc decision with its date, is
[METHOD_RC.md](METHOD_RC.md) (Vietnamese).

**Paper focus.** The paper presents TMU-PC (`A3_tmu_poolcov`) as its main rule, a choice made after the test results
were seen; the study protocol had pre-specified a different selection variant, documented with its results in
METHOD_RC.md (§5.4z–§5.4ac). The paper's extra analyses are post hoc and are reproduced as follows:

| Paper element | Command | Output |
|---|---|---|
| A3 vs. B0 / B2 / BF / BL at threshold 0.5 (Table 9, §5.4aa) | `python scripts/rc_a3_t05_bootstrap.py` | `results/2026-12-17_cdbdb5b/a3_t05_bootstrap.csv` |
| Descriptive ΔAP CIs, A3 − {A0, A1} (Figure 2, §5.4ab) | `python scripts/rc_a3_axis_ci.py` | `results/2026-12-17_cdbdb5b/a3_axis_ci.csv` |
| Result tables of the paper (filtered snapshot) | `python scripts/rc_tmu_pc_export.py` | `results/2026-12-17_cdbdb5b/paper_tmu_pc/` |
| Recall at validation-locked specificity 90 %: CIs of A3 − {B2, A00, A0, B0} and backbone pooling (§5.4ae) | `python scripts/rc_spec90_ci.py --out results/2026-12-17_cdbdb5b/paper_tmu_pc/` | `paper_tmu_pc/spec90_ci.csv`, `spec90_meta.csv` |
| Filtering funnel (paper Table 5) | `python scripts/rc_funnel.py --root <root> --out results/2026-12-17_cdbdb5b/paper_tmu_pc/funnel.csv` | `paper_tmu_pc/funnel.csv` |
| Figures 1–3 | `python paper/figs.py en` / `vi` | `paper/figures/` |
| Paper (EN / VI) | `python paper/build_paper_a3.py <out.docx>` / `build_paper_a3_vi.py` | Word file |

A3 reuses the locked hyper-parameters (η by A2, μ by A1, σ and α by the protocol's pre-specified variant), so it was
not tuned for itself.

## 1. Where the method lives

| Step | Code | Config keys |
|---|---|---|
| Candidate pool, `⌈3·K_c⌉` images per class, `K_c = N_c` | `pipeline/stages/rc.py::prepare`, `pipeline/pool.py` | `rc.pool_mult`, `generator.gen_seed` |
| NC near-copy check (Inception-v3, `τ = Q_0.01` of real nearest-neighbour distances) | `selection/rc.py::nc_threshold`, `nc_check` | `rc.nc_quantile` |
| Gate `m_c(q) ≥ δ` on the `E_d` logit | `selection/rc.py::gate`, `class_margin` | `rc.delta` |
| TMU (target-margin utility) | `selection/rc.py::margin_stats`, `tmu_center`, `tmu` | `rc.mu_percentile`, `rc.sigma` |
| RDC (real-data coverage, facility location + λ·log coverage) | `selection/rc.py::coverage`, `greedy_select` | `rc.eta`, `rc.lam` |
| Lazy-greedy objective `F = (α/K)·ΣT + (1−α)·RDC` | `selection/rc.py::greedy_select` | `rc.alpha` |
| All A methods on the same eligible set and budget | `selection/rc.py::select_class` | – |
| Hyper-parameter search on validation (η → μ → (σ, α)) | `pipeline/stages/rc.py::search` | `rc.*_grid`, `rc.search_model`, `rc.search_seed` |
| Training sets per method | `pipeline/stages/rc.py::_specs`, `data/variants.py` | – |
| Class × source sampler (4 real neg / 4 synth neg / 4 real pos / 4 synth pos per batch of 16) | `data/loaders.py::class_source_dataset` | – |
| Classifier training, fixed steps, checkpoint on validation PR-AUC | `engine/trainer.py` | `classifier.*` |
| Loss baselines BF (focal, γ = 2) and BL (logit adjustment, τ = 1) | `engine/losses.py` | – |
| Metrics, threshold, bootstrap, Holm | `evaluation/classification.py`, `evaluation/statistics.py` | `evaluation.*` |

Method codes: `B0_imbalanced` (real only), `B2_ros` (random oversampling to 1 : 1), `BF_focal`, `BL_logit_adj`,
`A00_random_raw` (random from the raw pool, no NC / gate), `A0_random` (random from the eligible pool),
`A1_tmu`, `A2_rdc`, `A3_tmu_poolcov` (**TMU-PC**), `A4_maxmargin_rdc`. The `A*` methods add
`K_c = N_c` synthetic images to **every** class, so the class ratio of the training set is unchanged; class balance
in each batch comes from the sampler.

## 2. From a table to a file

| Result | Config | Command | File |
|---|---|---|---|
| Locked hyper-parameters | `configs/server/<ds>_rc.yaml` | `dass -c … rc-search` | `checkpoints_<run_tag>/data/rc_params.json`, search log `results_<run_tag>/metrics/rc_search.csv` |
| Selected synthetic image IDs per method and class | same | `dass -c … rc-select` (also run by `rc-train`) | `checkpoints_<run_tag>/data/rc_selections/final.json` |
| One trained run (model × method × seed) | same (+ `--set classifier.bn_freeze=true --set rc.artefacts_from=base --tag bnfz` for ResNet50) | `dass -c … rc-train --model M --seeds S` | `results_<run_tag>[_bnfz]/predictions/<M>__<method>_k3__s<S>.npz` |
| Main table (AP, ROC-AUC, Sens@Spec, MCC…; mean ± SD over 3 seeds) | – | `python scripts/paper_tables.py` | `summary.csv`, `per_seed_metrics.csv` |
| Paired comparisons (ΔAP, ΔROC-AUC, 95 % CI, Holm) | – | `python scripts/paper_tables.py` | `paired_bootstrap.csv` |
| Selection reproducibility check | – | `python scripts/verify_rc_selection.py <checkpoints_dir>` | stdout |
| Overlap between selections (A3 ∩ A0, …) | – | `python scripts/rc_selection_overlap.py` | `rc_audit/selection_overlap.csv` |
| E_d margin vs. classifier margin agreement | – | `python scripts/rc_margin_agreement.py` | `rc_audit/rc_margin_agreement.csv` |

Run tags: ISIC `isic_rc1`, RSNA `rsna_rc1`, PCam `pcam_rc1` (`_bnfz` for ResNet50). Upstream runs that provide the
generator and `E_d`: ISIC `isic_v6` / `v14_srv`, RSNA `rsna_v6` / `rsna_v5_srv`, PCam `pcam6` / `pcam6_v1_srv`.
`scripts/reproduce_rc.sh <isic|rsna|pcam>` runs the whole chain in the order used for the reported results.

Every prediction file stores `y_val, p_val, y_test, p_test, y_train, p_train, test_files, best_epoch, sampler,
fixed_steps, monitor, code_version`. Every stage appends its resolved configuration, git commit and library versions to
`results_<run_tag>/run_manifest.json`.

## 3. Selection rule vs. A0 (random): what is held fixed

Checked in code and on the saved artefacts (`verify_rc_selection.py`, 2026-12-15):

| Factor | A0 vs. selection rules (A1–A4) | Evidence |
|---|---|---|
| Candidate set | identical: pool → NC → gate, computed once per class | `select_class` builds `eligible` once and passes it to every method |
| Budget per class | identical, `K_c = N_c` (no shortfall on any dataset) | `final.json → meta.classes.*.budget` |
| Selection reproducible from the cache | yes, all methods, ISIC / RSNA / PCam | `verify_rc_selection.py` prints `ALL SELECTIONS REPRODUCED` |
| Same selection for every backbone | yes (same `final.json` hash in `*_rc1` and `*_rc1_bnfz`) | – |
| Sampler, batch size, steps per epoch | identical (`class_source`, 16, `⌈N_real/16⌉`) | `train_classifier`; stored in each `.npz` |
| Backbone, optimiser, epochs, early stopping | identical (`classifier.*`) | config + `run_manifest.json` |
| Checkpoint rule | best validation PR-AUC, patience 8 | `classifier.monitor = val_pr_auc` |
| Classifier seeds | 2026, 2027, 2028 (paired: same seed for every method) | file names |
| Random selection seed of A0 | **fixed** (`seed = 2026`) for all classifier seeds | `select_class(seed=cfg.seed)` |
| Hyper-parameters | selection rules use values tuned on validation; A0 has none | `rc_params.json` |

Pool funnel, from `final.json`, `rc_cache.npz` and `rc_nc_confirmed.json` (gate pass rate relative to the NC output):

| Dataset / class | Budget K_c | Pool | Within-pool duplicates | Near-train suspects (confirmed copies) | After NC | Eligible ℰ_c | Gate pass |
|---|---|---|---|---|---|---|---|
| ISIC benign | 618 | 1,854 | 368 | 8 (0) | 1,486 | 1,297 | 87 % |
| ISIC malignant | 148 | 444 | 18 | 2 (0) | 426 | 217 | 51 % |
| RSNA negative | 7,522 | 22,566 | 1,256 | 181 (2) | 21,310 | 17,881 | 84 % |
| RSNA positive | 1,059 | 3,177 | 6 | 2 (0) | 3,171 | 2,375 | 75 % |
| PCam negative | 18,012 | 54,036 | 21,069 | 759 (0) | 32,967 | 28,618 | 87 % |
| PCam positive | 3,002 | 9,006 | 267 | 14 (0) | 8,739 | 6,242 | 71 % |

No candidate was a pixel duplicate of a training image; every class has ℰ_c ≥ K_c (no budget shortfall).

Generator snapshot selection (KID on `E_d` features vs. real training images of the same class; worst class, EMA 0.5;
validation and test never used):

| Dataset | Trained (kimg) | Selected (kimg) | KID negative | KID positive | Stop |
|---|---|---|---|---|---|
| ISIC 2016 | 3,000 | 2,600 | 0.118 | 0.115 | cap of 3,000 kimg |
| RSNA | 3,800 | 3,300 | 0.025 | 0.027 | early stopping (cap raised 3,000 → 4,500) |
| PCam | 1,300 | 800 | 1.474 | 0.058 | early stopping |

So the A3–A0 comparison measures the effect of the **selection rule alone** (TMU-PC vs. uniform sampling) given
the same filtered pool, budget and training recipe. Two consequences for interpretation:

* Where the eligible set is only slightly larger than the budget (ISIC malignant: 148 of 217; PCam negative: 18,012 of
  28,618), any two selections must share many images, which bounds how different A0 and A3 can be.
* A0 uses a single random draw. Variation over classifier seeds does not include variation over random selections.

## 4. Role of each split

| Step | train | validation | test |
|---|---|---|---|
| GAN training and snapshot choice (KID on `E_d` features) | ✔ | – | – |
| `E_d` training | ✔ | epoch only | – |
| NC threshold, gate, TMU statistics, RDC anchors | ✔ | – | – |
| `rc-search` (ConvNeXt-T, seed 2026 only) | ✔ | AP used to pick η, μ, σ, α | – |
| Classifier | ✔ | epoch (PR-AUC) and threshold (max MCC) | predicted once |

* **AP** = `sklearn.metrics.average_precision_score` (step-wise, not trapezoidal), on real test images.
* **Threshold** for threshold-dependent metrics: per run, the validation threshold that maximises MCC
  (`evaluation.threshold_rule: val_max_mcc`; ties → higher sensitivity). AP, ROC-AUC and Sens@Spec are threshold-free.
* **Across seeds:** tables report mean ± SD of the per-seed metric; paired tests use the **seed ensemble** (mean
  predicted probability over the three seeds), class-stratified bootstrap with 2,000 resamples, Holm within each
  (dataset, backbone, metric).

## 5. Manual steps

1. **NC confirmation.** `rc-prepare` writes near-copy suspects to `rc_nc_review/` (image pairs + `nc_suspects.csv`).
   A person inspects them and writes `checkpoints_<run_tag>/data/rc_nc_confirmed.json`
   (`{"<class>": [<confirmed copy file names>]}`); `rc-select` refuses to run without it. Reported runs: ISIC none,
   RSNA 2 negative-class images, PCam none. Ship this file with released artefacts.
2. **GPU time limits.** Training can be interrupted at any epoch and restarted with the same command; finished runs
   are skipped (`.npz` present), unfinished runs resume from the last epoch backup.

## 6. Known inconsistencies and limitations (read before interpreting results)

| # | Issue | Affects | How to check / fix |
|---|---|---|---|
| 0 | **Post-hoc choice of the paper's main rule.** A3 (TMU-PC) was chosen as the paper's focus after test results were seen; it reuses hyper-parameters tuned for the pre-specified variant; A3 vs. A0 is not in a pre-specified family. | the paper's main claim | Treat A3 results as exploratory; confirmation needs a pre-registered study on unseen data. |
| 1 | **Post-hoc arms.** A00, A7, AUM / calibrated gates, the ×2-steps arms, BF / BL and design 2 (minority-only synthetic) were declared after test results of A0–A4 were seen (dates in METHOD_RC.md). | interpretation | Report them as exploratory. |
| 2 | **Unequal exposure to real images.** With the class × source sampler, half of each batch is synthetic, so in the same number of steps the `A*` methods see each real image about half as often as B0 / B2 / BF / BL. | A vs. B comparisons, not between A methods | Double-step arms exist for PCam, seed 2026, only (METHOD_RC.md). |
| 3 | **Validation used three times** (hyper-parameter search, checkpoint, threshold). The search used one backbone and one seed. Test is never used for any choice. | A1–A4 vs. A0 (A0 is not tuned) | Expected optimistic bias for tuned methods on validation, not on test. |
| 4 | **Shared `E_d`.** The same `E_d` chooses the GAN snapshot and scores candidates (gate, TMU). | all A methods | Documented limitation; `scripts/rc_margin_agreement.py` measures how far `E_d` margins agree with the trained classifiers. |
| 5 | **Mixed code versions.** Prediction files were produced by several commits (`code_version` in each `.npz`); 129 of them were written from a working tree with uncommitted changes (`c5e61f6-dirty`), which were committed later (`b7734f5`…`f6d3cf7`). The training path for the BCE methods is unchanged across these versions (checked by diff; `bn_freeze` defaults to off, the XLA switch only affects Swin-T, and every Swin-T run post-dates it). | provenance | Tag a release commit and, for a clean audit, re-run one cell (e.g. ISIC ConvNeXt-T, all methods, one seed) from that tag and compare AP. |
| 6 | **Large NC removal on PCam** (negative pool 54,036 → 32,967, 39 %). | PCam pool composition | `rc_nc_review/` and `rc_cache.npz` (`*__nc_dup_of`) show which rule removed each image. |
| 7 | **`*_rc.yaml` lists one backbone and one seed** (`ConvNeXtTiny`, `2026`), the setting of the first phase. The full grid is passed on the command line (`--model`, `--seeds`). | convenience | Use `scripts/reproduce_rc.sh`. |
| 8 | **Documents of the earlier DASS 2.0.0 pipeline** (minority-only synthetic images, M1–M6, ROC-AUC checkpoint, threshold 0.5) are kept in `docs/legacy/`. The RC pipeline uses all-class synthetic images, PR-AUC checkpoint and the validation max-MCC threshold. | documentation | `docs/GUIDE.md`, `docs/METHOD_RC.md`, this file and the README describe the RC pipeline; the code still supports the earlier pipeline. |
| 9 | **Tuning.** η, μ, σ, α were tuned on validation for the pre-specified variant and reused for TMU-PC without separate tuning; the tuning backbone / seed (ConvNeXt-T, 2026) is also part of the reported runs. | all A methods | METHOD_RC.md §3, §5.4z. |
| 10 | **Small ISIC test set** (75 positives; validation 25). Binomial SE of recall ≈ 6 points; at validation-locked specificity 90 % the pooled A3 − B2 recall difference is +3.5 [−5.3, +12.2] points and changes sign across backbones. | ISIC operating-point comparisons | METHOD_RC.md §5.4ae; `spec90_meta.csv`. |

## 7. Environment used for the reported runs

Lab server, one NVIDIA RTX 3090 Ti (24 GB), driver 535; Python 3.11.16; TensorFlow 2.21.0, Keras 3.15.1,
KerasHub 0.32.0 (Swin-T); PyTorch 2.5.1 + CUDA 12.1 (StyleGAN2-ADA, Inception-v3 features); NumPy 2.4.6,
SciPy 1.17.1, scikit-learn 1.9.1, pandas 3.0.6, Pillow 12.3.0, h5py 3.14.0, pydicom 3.0.2.
The exact versions of each run are also stored in `run_manifest.json → versions`.
