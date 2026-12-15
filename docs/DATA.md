# Data: sources, access and preparation

The datasets are **not** redistributed with this repository. Download each one from its official source, accept its
terms of use, and point the dataset config to the local copy. Paths are configuration values only
(`paths.*` and `data.source.*`); no code change is needed.

| Dataset | Official source | Access | Positive class (label 1) |
|---|---|---|---|
| ISIC 2016 Challenge, Part 3 (lesion classification) | ISIC Challenge archive, <https://challenge.isic-archive.com/data/#2016> | free download; ISIC terms of use | malignant |
| RSNA Pneumonia Detection Challenge 2018 | RSNA / MD.ai release, also on Kaggle (<https://www.kaggle.com/c/rsna-pneumonia-detection-challenge>) | registration; competition data terms | lung opacity |
| PatchCamelyon (PCam) v1 | <https://github.com/basveeling/pcam> (Zenodo links) | free download; see the PCam license | tumour |

Check each dataset's license before redistributing derived files (synthetic images, pre-processed HDF5).

## 1. ISIC 2016

Expected layout (official file names):

```
<ISIC_ROOT>/
├── ISBI2016_ISIC_Part3_Training_Data/*.jpg
├── ISBI2016_ISIC_Part3_Training_GroundTruth.csv
├── ISBI2016_ISIC_Part3_Test_Data/*.jpg
└── ISBI2016_ISIC_Part3_Test_GroundTruth.csv
```

Set `data.source.*` in a copy of `configs/server/isic2016.yaml` (or pass `--set data.source.train_images=...`).
Split: official test set; 15 % of the training set becomes validation, stratified, with the algorithm locked by
`tests/regression/test_split_reproduction.py`.

## 2. RSNA Pneumonia

Use the RSNA website export (MD.ai format: DICOM tree + `pneumonia-challenge-annotations-adjudicated-kaggle_2018.json`
+ `pneumonia-challenge-dataset-mappings_2018.json`). The mapping file provides patient identities, so the split keeps one
image per patient and no patient crosses train / validation / test. The Kaggle CSV release also loads, but it lacks the
patient mapping and the "Exclude" flags, so it does not reproduce the reported split.

Split: stratified 70 / 15 / 15, locked by `split.expected` (`checkpoints_rsna_v2/data/real_val_split.json`) and the
regression test.

## 3. PCam (pre-processing required)

PCam is converted once into a single imbalanced HDF5 file. The file used for every reported PCam result was built with
the parameters stored in its own HDF5 attributes:

```bash
# 1) pool the three official splits, drop exact duplicates and background-dominated patches,
#    WSI-grouped 70/15/15 split, 12 : 1 sampling
python scripts/preprocess_pcam.py --raw <PCAM_RAW>/pcamv1 --out <DATA>/PCam/pcam_imb12.h5 \
    --n-pos 4290 --ratio 12 --max-white 0.5 --seed 2026
# 2) 6 : 1 subset of that file (keeps every positive, removes negatives per WSI)
#    (--raw is required by the argument parser but not read in this mode)
python scripts/preprocess_pcam.py --raw <PCAM_RAW>/pcamv1 --subset-from <DATA>/PCam/pcam_imb12.h5 \
    --ratio 6 --out <DATA>/PCam/pcam_imb6.h5 --seed 2026
```

Resulting sizes (negative / positive): train 18,012 / 3,002 (210 WSIs), validation 3,864 / 644, test 3,864 / 644.
Each step also writes `<out>_split.csv` (`image_id,split`), read by `split.type: file`. The MD5 of every image array
is stored in the HDF5 attributes; compare them to confirm you rebuilt the same file:

```bash
python -c "import h5py, json; print(json.loads(h5py.File('<DATA>/PCam/pcam_imb6.h5', 'r').attrs['params']))"
```

## 4. What each split is used for

| Step | train (real) | validation (real) | test (real) |
|---|---|---|---|
| StyleGAN2-ADA training | ✔ both classes | – | – |
| GAN snapshot choice (KID on `E_d` features) | ✔ reference set | – | – |
| `E_d` (DenseNet-121) training | ✔ | epoch selection only | – |
| NC near-copy threshold (Inception-v3) | ✔ | – | – |
| Gate / TMU / RDC statistics and anchors | ✔ | – | – |
| DASS-RC hyper-parameter search (`rc-search`) | ✔ training | AP of one backbone/seed | – |
| Classifier training | ✔ (+ selected synthetic) | epoch selection (PR-AUC) and decision threshold (max MCC) | – |
| Reported metrics | – | – | ✔ predicted once |

Validation and test contain real images only; `assert_clean_eval_sets` stops a run if a synthetic or duplicated image
is found there.
