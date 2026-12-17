#!/usr/bin/env bash
# Reproduce the DASS-RC experiment for one dataset, in the order used for the reported results.
#
#   bash scripts/reproduce_rc.sh isic   [stage]
#   bash scripts/reproduce_rc.sh rsna   [stage]
#   bash scripts/reproduce_rc.sh pcam   [stage]
#
# stage: all (default) | upstream | prepare | search | train | tables
#   upstream  split, E_d and StyleGAN2-ADA (GPU, days). Skip it if you restore the released
#             checkpoints_<gan_tag>/ and checkpoints_<e_d run>/ folders into paths.drive_root.
#   prepare   candidate pool for every class, NC near-copy check, E_d features -> rc_cache.npz (GPU, ~1 h)
#             then STOP: review rc_nc_review/ and write rc_nc_confirmed.json (manual step, see docs/REPRODUCIBILITY.md)
#   search    sequential hyper-parameter search on VALIDATION -> rc_params.json (GPU)
#   train     3 backbones x 3 seeds x all methods (GPU); finished runs are skipped, interrupted runs resume
#   tables    CPU: verify the selection and build the result tables from the saved predictions
#
# Set the dataset and output paths in the config files (paths.*, data.source.*) or append, e.g.
#   EXTRA="--set paths.drive_root=/my/results --set paths.local_root=/my/scratch"
set -euo pipefail

DS=${1:?usage: reproduce_rc.sh isic|rsna|pcam [stage]}
STAGE=${2:-all}
EXTRA=${EXTRA:-}
case $DS in
  isic) BASE=configs/server/isic2016.yaml;        RC=configs/server/isic2016_rc.yaml ;;
  rsna) BASE=configs/server/rsna_pneumonia.yaml;  RC=configs/server/rsna_pneumonia_rc.yaml ;;
  pcam) BASE=configs/server/pcam.yaml;            RC=configs/server/pcam_rc.yaml ;;
  *) echo "unknown dataset: $DS" >&2; exit 2 ;;
esac
SEEDS="2026 2027 2028"
METHODS="B0_imbalanced B2_ros BF_focal BL_logit_adj A00_random_raw A0_random A1_tmu A2_rdc A3_tmu_poolcov A4_maxmargin_rdc A6_dass_rc"
# ResNet50 is reported with frozen BatchNorm only; its runs live in a separate folder (--tag bnfz)
declare -A MODEL_ARGS=([ResNet50]="--set classifier.bn_freeze=true --set rc.artefacts_from=base --tag bnfz" [ConvNeXtTiny]="" [SwinT]="")

run() { echo "+ $*"; "$@"; }

if [[ $STAGE == all || $STAGE == upstream ]]; then
  # E_d is trained inside the `gan` stage (KID on E_d features selects the GAN snapshot) and reused by DASS-RC
  run dass -c "$BASE" $EXTRA --tag srv prepare
  run dass -c "$BASE" $EXTRA --tag srv gan-setup
  run dass -c "$BASE" $EXTRA --tag srv gan
fi
if [[ $STAGE == all || $STAGE == prepare ]]; then
  run dass -c "$RC" $EXTRA preflight
  run dass -c "$RC" $EXTRA rc-prepare
  echo "Review the near-copy suspects listed in checkpoints_<run_tag>/data/../rc_nc_review/ and write"
  echo "rc_nc_confirmed.json before continuing (rc-select refuses to run without it)."
  [[ $STAGE == all ]] && exit 0
fi
if [[ $STAGE == all || $STAGE == search ]]; then
  run dass -c "$RC" $EXTRA rc-search
fi
if [[ $STAGE == all || $STAGE == train ]]; then
  for model in ResNet50 ConvNeXtTiny SwinT; do
    for seed in $SEEDS; do
      # shellcheck disable=SC2086
      run dass -c "$RC" $EXTRA ${MODEL_ARGS[$model]} rc-train --model "$model" --seeds "$seed" --methods $METHODS
    done
  done
fi
if [[ $STAGE == all || $STAGE == tables ]]; then
  ROOT=$(dass -c "$RC" $EXTRA show-config | python -c "import json,sys,pathlib; print(pathlib.Path(json.load(sys.stdin)['paths']['drive_root']).parent)")
  RUN=$(dass -c "$RC" $EXTRA show-config | python -c "import json,sys; c=json.load(sys.stdin)['paths']; print(c['drive_root'] + '/checkpoints_' + c['run_tag'])")
  run python scripts/verify_rc_selection.py "$RUN"
  run python scripts/paper_tables.py --root "$ROOT" --out "results_tables/$DS" --datasets "$(echo "$DS" | sed 's/isic/ISIC/;s/rsna/RSNA/;s/pcam/PCam/')"
fi
