# TMU-PC: selecting GAN-synthesized images for imbalanced medical image classification

Code for a controlled study of **post-hoc selection of StyleGAN2-ADA images** as extra training data for binary,
class-imbalanced medical image classification, on three modalities: dermoscopy (ISIC 2016), chest X-ray (RSNA
Pneumonia) and histopathology (PatchCamelyon).

**TMU-PC** filters a class-conditional candidate pool (near-copy check and an `E_d` margin gate) and then selects, per
class, the images that maximise **Target-Margin Utility (TMU)** + **coverage of the filtered synthetic pool (PC)** by
lazy greedy search. It is compared with random selection from the same eligible pool (A0), its components and further
ablations, all with the same per-class budget, sampler and training recipe. Reference points are the real-only
baseline, random oversampling, focal loss and logit adjustment.

> **Note.** TMU-PC (`A3_tmu_poolcov`) was identified as the paper's focus after the test results were seen; the
> study protocol had pre-specified a different selection variant. The full experimental log, including that variant
> and every post-hoc decision with its date, is [docs/METHOD_RC.md](docs/METHOD_RC.md) (§5.4z–§5.4ac).

> **Status.** Experiments are in progress; the paper is not yet published. Numbers are reported only where a result
> file exists (see [Results](#results)). The repository also contains the earlier DASS 2.0.0 pipeline
> ([docs/legacy/](docs/legacy/)).

**Contents:** [Method](#method) · [Repository layout](#repository-layout) · [Installation](#installation) ·
[Quick start](#quick-start) · [Data](#data) · [Reproducing the experiments](#reproducing-the-experiments) ·
[Outputs](#outputs) · [Results](#results) · [Reproducibility notes](#reproducibility-notes) ·
[License and citation](#license-and-citation) · [References](#references)

---

## Method

```mermaid
flowchart LR
    A["Real data<br/>train / val / test"] --> B["StyleGAN2-ADA<br/>class-conditional, train split"]
    B --> C["Candidate pool<br/>⌈3·N_c⌉ per class"]
    C --> D["NC: near-copy filter<br/>Inception-v3, τ = Q0.01"]
    D --> E["Gate: E_d margin ≥ 0"]
    E --> F["Selection, K_c = N_c per class<br/>A0 random · A3 TMU-PC · A1, A2, A4 ablations"]
    F --> G["Classifier<br/>ResNet50 · ConvNeXt-T · Swin-T, 3 seeds<br/>class × source sampler, fixed steps"]
    A --> G
    G --> H["Test once (real images)<br/>AP, ROC-AUC, Sens@Spec, bootstrap + Holm"]
```

For each class `c` with `N_c` real training images, `K_c = N_c` synthetic images are added, so the class ratio of the
training set does not change; each batch of 16 holds 4 real negative, 4 synthetic negative, 4 real positive and
4 synthetic positive images.

| Component | Definition (per class `c`) | Code |
|---|---|---|
| NC | drop pixel duplicates and confirmed near-copies of any training image; `τ_NC` = 1st percentile of real nearest-neighbour distances (Inception-v3) | `selection/rc.py::nc_check` |
| Gate | keep candidates with `E_d` class margin `m_c(q) ≥ δ = 0` | `selection/rc.py::gate` |
| TMU | `T(q) = exp(−(m̄(q) − μ_c)² / 2σ²)`, `m̄` = margin standardised by real images of class `c` | `selection/rc.py::tmu` |
| Coverage | `C_X(U) = Σ_{x∈X} w(x)[max_{q∈U} κ(x,q) + λ·log(1 + Σ_{q∈U} κ(x,q))]`, Gaussian kernel on `E_d` features, `w = 1/|X|`, `λ = 0.01`, bandwidth `h = η·h⁽⁰⁾` (median heuristic on real images) | `selection/rc.py::coverage` |
| PC | pool coverage: `C_X` with anchors `X = ℰ_c`, the eligible synthetic pool itself (ablations A2 / A4 use `X` = real training images of class `c`, called RDC) | `selection/rc.py::select_class` |
| Objective | TMU-PC: `F(U) = (α/K)·Σ_{q∈U} T(q) + (1 − α)·C_{ℰ_c}(U)`, monotone submodular, exact lazy greedy | `selection/rc.py::greedy_select` |

`E_d` is a DenseNet-121 trained on real training images only. η, μ, σ, α were chosen on the **validation** set (one
backbone, one seed) for the pre-specified variant, locked before any test prediction, and reused unchanged for TMU-PC
(no separate tuning for TMU-PC).

| Code | Method | Training data |
|---|---|---|
| `B0_imbalanced` | real only | real |
| `B2_ros` | random oversampling to 1 : 1 | real + duplicated positives |
| `BF_focal` / `BL_logit_adj` | focal loss (γ = 2) / logit adjustment (τ = 1, Menon et al. 2021) | real |
| `A00_random_raw` | random from the raw pool (no NC, no gate) | real + `K_c` synthetic per class |
| `A0_random` | random from the eligible pool | same |
| `A1_tmu`, `A2_rdc`, `A4_maxmargin_rdc` | ablations of the selection rule | same |
| `A3_tmu_poolcov` | **TMU-PC**: TMU + coverage of the eligible synthetic pool (focus of the paper, chosen post hoc) | same |
| `A5_poolcov` | pool coverage only (TMU-PC with α = 0); declared 2026-12-17 for the confirmatory study, not yet run (`dass rc-poolcov`) | same |

## Repository layout

```
├── src/dass/                  Python package (CLI `dass`)
│   ├── selection/rc.py        RC pipeline: NC, gate, TMU, RDC, greedy, all selection methods (numpy only)
│   ├── pipeline/stages/rc.py  rc-prepare, rc-search, rc-select, rc-train (+ exploratory arms)
│   ├── engine/                classifier training (trainer.py), losses (focal, logit adjustment)
│   ├── evaluation/            metrics, bootstrap, Holm, result tables
│   ├── data/                  sources, splits, training-set variants, tf.data loaders and sampler
│   └── models/                StyleGAN2-ADA wrapper, encoders (E_d), classifiers
├── configs/
│   ├── _base_/                shared defaults (rc.yaml = RC pipeline defaults and search grids)
│   ├── datasets/              per-dataset settings only
│   └── server/*_rc.yaml       the RC runs reported here (isic2016_rc, rsna_pneumonia_rc, pcam_rc)
├── scripts/
│   ├── reproduce_rc.sh        full chain for one dataset, in the order used for the results
│   ├── verify_rc_selection.py re-run the selection from the cache and compare with the IDs used for training
│   ├── paper_tables.py        result tables and paired tests from the saved predictions
│   ├── rc_selection_demo.py   CPU smoke test of the selector on toy data
│   ├── preprocess_pcam.py     PCam → imbalanced HDF5
│   └── …                      diagnostics (overlap, margin agreement, shortcut probe, GAN checks)
├── tests/                     unit + regression tests (no GPU needed)
├── docs/                      REPRODUCIBILITY.md, DATA.md (English); GUIDE.md, METHOD_RC.md (Vietnamese); legacy/ = DASS 2.0.0 docs
└── notebooks/                 Colab driver for the earlier pipeline; archived original notebook
```

## Installation

```bash
git clone https://github.com/honghanh22/tmu-pc.git && cd tmu-pc
python -m venv .venv && source .venv/bin/activate        # Python 3.10–3.12
pip install -r requirements-dev.txt && pip install -e . --no-deps   # CPU part: config, selection, evaluation, tests
```

For GPU stages install TensorFlow ≥ 2.16 (with `keras-hub`) and PyTorch ≥ 2.0 with CUDA first, then
`pip install -r requirements.txt && pip install -e . --no-deps`. StyleGAN2-ADA is cloned and patched at runtime by
`dass gan-setup`. Versions used for the reported runs (one RTX 3090 Ti, 24 GB): Python 3.11.16, TensorFlow 2.21.0,
Keras 3.15.1, KerasHub 0.32.0, PyTorch 2.5.1 + CUDA 12.1, NumPy 2.4.6, scikit-learn 1.9.1, pandas 3.0.6.

## Quick start

No data and no GPU needed (about one minute):

```bash
pytest -q                                  # unit + regression tests
python scripts/rc_selection_demo.py        # run every selection method on toy features; checks same pool and budget
dass -c configs/server/isic2016_rc.yaml show-config   # resolved configuration of the ISIC RC run
```

Run artefacts (`checkpoints_<run_tag>/data/`, `results_<run_tag>[_bnfz]/predictions/`) are **not yet released**. Where
they are available (e.g. on the machine that ran the experiments), everything downstream of training runs on a CPU:

```bash
python scripts/verify_rc_selection.py <root>/ISIC2016/checkpoints_isic_rc1   # → ALL SELECTIONS REPRODUCED
python scripts/paper_tables.py --root <root> --out results_tables/
```

## Data

Download links, access conditions and preparation (including the PCam HDF5 build) are in [docs/DATA.md](docs/DATA.md).
Dataset and output locations are configuration values (`data.source.*`, `paths.drive_root`, `paths.local_root`);
override them with `--set key=value` or a copy of the config file.

## Reproducing the experiments

```bash
bash scripts/reproduce_rc.sh isic            # or rsna | pcam; stages: upstream | prepare | search | train | tables
```

| Stage | Command (ISIC shown) | Needs | Writes |
|---|---|---|---|
| upstream | `dass -c configs/server/isic2016.yaml --tag srv prepare` · `gan-setup` · `gan` | raw data, GPU, ~days | split, `E_d`, generator `checkpoints_isic_v6/` |
| prepare | `dass -c configs/server/isic2016_rc.yaml rc-prepare` | generator + `E_d`, GPU | `rc_cache.npz`, `rc_nc_review/` |
| manual | write `rc_nc_confirmed.json` after reviewing `rc_nc_review/` | a person | NC decisions |
| search | `… rc-search` | GPU | `rc_params.json`, `metrics/rc_search.csv` |
| train | `… rc-train --model ConvNeXtTiny --seeds 2026` (ResNet50: add `--set classifier.bn_freeze=true --set rc.artefacts_from=base --tag bnfz`) | GPU; one command trains every method for one backbone × seed | `predictions/*.npz` |
| tables | `python scripts/paper_tables.py` | CPU | `summary.csv`, `paired_bootstrap.csv` |

All stages resume after an interruption; finished runs are skipped. Configuration is resolved as
`configs/_base_/*` → dataset → experiment → server → `*_rc.yaml` → `--set` → `--tag`; unknown keys are rejected.

## Outputs

| File | Content |
|---|---|
| `checkpoints_<run_tag>/data/rc_selections/final.json` | selected synthetic file names per method and class + funnel counts (`meta`) |
| `checkpoints_<run_tag>/data/rc_params.json` | locked η, μ, σ, α |
| `results_<run_tag>/predictions/<model>__<method>_k3__s<seed>.npz` | validation / test labels and probabilities, best epoch, protocol, code version |
| `results_<run_tag>/run_manifest.json` | per stage: git commit, resolved configuration, library versions |
| `summary.csv` | mean ± SD over seeds: AP, ROC-AUC, Sens@Spec90/95, and sensitivity, specificity, precision, F1, balanced accuracy, MCC at two thresholds (suffix `_valmcc`, `_t05`); `thr_valmcc` = validation threshold |
| `paired_bootstrap.csv` | ΔAP and ΔROC-AUC, 95 % CI, p, Holm-adjusted p |

AP is `sklearn.metrics.average_precision_score`. Threshold-dependent metrics are reported at two thresholds: per run,
the validation threshold that maximises MCC (`_valmcc`, primary), and a fixed 0.5 (`_t05`, secondary; sensitive to
calibration, not used to rank methods). Paired tests use the seed ensemble (mean probability over 3 seeds) and a class-stratified bootstrap
(2,000 resamples), with Holm correction within each dataset × backbone × metric.

## Results

Prediction files are complete for ISIC, RSNA and PCam (3 backbones × 3 seeds) for B0, B2, BF, BL, A00 and A0–A4:
10 methods × 27 = 270 runs. The TMU-PC result set is exported by `scripts/rc_tmu_pc_export.py` to
[`results/2026-12-17_cdbdb5b/paper_tmu_pc/`](results/2026-12-17_cdbdb5b/paper_tmu_pc/). A confirmatory study on a
new dataset (ISIC 2020) is declared in METHOD_RC.md §5.4ad and not yet run. `scripts/paper_tables.py` regenerates every number from those files; a snapshot is kept in
[`results/`](results/) with the date and commit it was produced from.

Average precision on the test set (mean over 3 backbones × 3 seeds; best per column in bold):

| Code | ISIC 2016 | RSNA | PCam |
|---|---|---|---|
| B0 | 0.594 | 0.449 | 0.884 |
| B2 | 0.583 | 0.431 | 0.880 |
| BF | 0.564 | 0.450 | **0.887** |
| BL | 0.582 | **0.454** | 0.886 |
| A00 | 0.594 | 0.426 | 0.872 |
| A0 | 0.615 | 0.440 | 0.873 |
| A1 | 0.606 | 0.439 | 0.885 |
| A2 | 0.605 | 0.436 | 0.878 |
| **A3 TMU-PC** | **0.628** | 0.435 | 0.883 |
| A4 | 0.601 | 0.439 | 0.882 |

* Mean rank over six metrics and nine dataset × backbone cells, among the six synthetic-image variants: A3 2.75, A4 3.20,
  A2 3.33, A1 3.47, A0 3.59, A00 4.65 (descriptive).
* ΔAP A3 − A0 (95 % bootstrap CI, descriptive): the interval excludes zero only on PCam, for all three backbones
  (+0.005 to +0.010).
* At threshold 0.5, recall / specificity (%) of A3 vs. A0 vs. B0: ISIC 57.2 / 88.3, 51.6 / 90.7, 39.1 / 95.1;
  RSNA 63.7 / 86.7, 62.9 / 86.7, 24.8 / 96.7; PCam 84.0 / 96.0, 82.3 / 96.1, 77.4 / 98.1. With specificity locked at
  90 % on validation, recall A3 − A0 is +2.4 / −0.1 / +0.9 points.
* These results are exploratory: TMU-PC was chosen after the test results were seen.

Filtering funnel (pool → after NC → eligible ℰ_c → budget K_c):

| Dataset | Negative class | Positive class |
|---|---|---|
| ISIC | 1,854 → 1,486 → 1,297 → 618 | 444 → 426 → 217 → 148 |
| RSNA | 22,566 → 21,310 → 17,881 → 7,522 | 3,177 → 3,171 → 2,375 → 1,059 |
| PCam | 54,036 → 32,967 → 28,618 → 18,012 | 9,006 → 8,739 → 6,242 → 3,002 |

Per-step counts (within-pool duplicates, near-train suspects, confirmed copies) and the generator snapshot table are in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) §3.

## Reproducibility notes

[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) lists, for every result, the configuration, command and output file;
what is held fixed between A0 and the selection rules (verified on the saved artefacts); the role of train / validation / test at each
step; the manual NC step; and known limitations that affect interpretation (post-hoc arms, unequal exposure to real
images under the sampler, validation reuse, shared `E_d`, mixed code versions).

## License and citation

Code: see [LICENSE](LICENSE). Datasets keep their own licenses (see [docs/DATA.md](docs/DATA.md)).
Citation metadata: [CITATION.cff](CITATION.cff) (paper reference to be added on publication).

## References

1. T. Karras et al. *Training Generative Adversarial Networks with Limited Data.* NeurIPS 2020.
2. D. Gutman et al. *Skin Lesion Analysis toward Melanoma Detection: A Challenge at ISBI 2016.* arXiv:1605.01397.
3. G. Shih et al. *Augmenting the NIH Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia.*
   Radiology: Artificial Intelligence, 2019.
4. B. S. Veeling et al. *Rotation Equivariant CNNs for Digital Pathology.* MICCAI 2018 (PatchCamelyon).
5. A. K. Menon et al. *Long-tail learning via logit adjustment.* ICLR 2021.
6. T.-Y. Lin et al. *Focal Loss for Dense Object Detection.* ICCV 2017.
7. G. Pleiss et al. *Identifying Mislabeled Data using the Area Under the Margin Ranking.* NeurIPS 2020.

[StyleGAN2-ADA](https://github.com/NVlabs/stylegan2-ada-pytorch) (NVIDIA) is cloned at runtime and used with
compatibility patches only.
