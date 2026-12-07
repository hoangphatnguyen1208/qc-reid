#!/usr/bin/env bash
set -euo pipefail

KPR_REPO=${KPR_REPO:-../keypoint_promptable_reidentification}
DATA_ROOT=${DATA_ROOT:-../data}
CKPT_DIR=${CKPT_DIR:-weights}
OUT_DIR=${OUT_DIR:-outputs}

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$OUT_DIR"
occ=kpr_occ_reid_SOLIDER.pth.tar
duke=kpr_occ_duke_SOLIDER.pth.tar

run() {
    local name=$1 dataset=$2 checkpoint=$3 topk=$4
    shift 4
    python "$script_dir/../qcreid/qc_rerank.py" "$KPR_REPO" "$DATA_ROOT" \
        "$CKPT_DIR/$checkpoint" "$OUT_DIR/$name.json" --dataset "$dataset" \
        --topk "$topk" --min-groups 2 "$@"
}

run qc-occ-sol occluded_reid "$occ" 20
for radius in 0.15 0.25; do
    run "qc-occ-e$radius" occluded_reid "$occ" 20 --erase --dilate "$radius"
    run "qc-occ-e$radius-shuf" occluded_reid "$occ" 20 --erase --dilate "$radius" --shuffle-gate
    run "qc-od-e$radius" occluded_duke "$duke" 20 --workers 4 --erase --dilate "$radius"
done
run qc-od-e0.15-shuf occluded_duke "$duke" 20 --workers 4 --erase --dilate 0.15 --shuffle-gate
run qc-mkt-e0.15 market1501 "$occ" 10 --erase --dilate 0.15

for k in 5 10 50; do
    run "qc-occ-e0.15-k$k" occluded_reid "$occ" "$k" --erase --dilate 0.15
done
for radius in 0.10 0.20 0.30; do
    run "qc-occ-e$radius" occluded_reid "$occ" 20 --erase --dilate "$radius"
done
run qc-occ-e0.15-erase-only occluded_reid "$occ" 20 --erase --dilate 0.15 --no-prompt-gate
for model in kpr_market_SOLIDER kpr_occ_reid_IN; do
    run "qc-occ-e0.15-$model" occluded_reid "$model.pth.tar" 20 --erase --dilate 0.15
    run "qc-occ-e0.15-$model-shuf" occluded_reid "$model.pth.tar" 20 --erase --dilate 0.15 --shuffle-gate
done
