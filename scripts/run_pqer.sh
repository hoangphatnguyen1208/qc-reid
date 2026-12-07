#!/usr/bin/env bash
set -euo pipefail

KPR_REPO=${KPR_REPO:-../keypoint_promptable_reidentification}
DATA_ROOT=${DATA_ROOT:-../data}
CHECKPOINT=${CHECKPOINT:-${CKPT_DIR:-weights}/pqer-reference.pth.tar}
OUT_DIR=${OUT_DIR:-outputs}
args=(--kpr-repo "$KPR_REPO" --data-root "$DATA_ROOT" --checkpoint "$CHECKPOINT"
      --out-dir "$OUT_DIR/pqer" --workers "${WORKERS:-2}")
cache=()
if [[ -n "${FEATURES_CACHE:-}" ]]; then
    cache=(--features-cache "$FEATURES_CACHE")
fi
python -m pqer.train_stage_a "${args[@]}"
python -m pqer.eval_corruption "${args[@]}" --pqer-weights "$OUT_DIR/pqer/pqer-latest.pt" "${cache[@]}"
