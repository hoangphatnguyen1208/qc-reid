# Seeing What the Query Sees: Query-Conditioned Gallery Re-encoding with Promptable Person Re-Identification Models

QC uses a frozen Keypoint Promptable ReID (KPR) model to rank gallery images, then re-encodes the top candidates for each query. The visible body-part groups in the query determine which channels of each candidate's own keypoint prompt to keep. Optional erasing also masks gallery pixels around excluded groups. QC reranks the shortlist using the new scores alone (QC) or their arithmetic mean with the original scores (fused). The paper keeps the original scores when fewer than two prompt groups are visible.

## Results

Each cell gives Rank-1 / mAP in percent. The erasing radius parameter `r` is the dilation fraction of the prompt-map width. Occluded-REID and Occluded-Duke use 20 candidates and Market-1501 uses 10.

| Dataset | Setting | KPR baseline | QC | Fused |
| --- | --- | ---: | ---: | ---: |
| Occluded-REID | Prompt only, original run¹ | 84.80 / 82.56 | 85.00 / 82.56 | 85.00 / 82.57 |
| Occluded-REID | r = 0.15 | 84.80 / 82.56 | **86.40 / 82.26** | 85.70 / 82.66 |
| Occluded-REID | r = 0.25 | 84.80 / 82.56 | 85.70 / 81.97 | **86.10 / 82.81** |
| Occluded-REID | r = 0.15, shuffled | 84.80 / 82.56 | 84.00 / 80.42 | 84.80 / 81.94 |
| Occluded-REID | r = 0.25, shuffled | 84.80 / 82.56 | 82.30 / 79.49 | 84.30 / 81.56 |
| Market-1501 | r = 0.15 | 96.85 / 93.24 | 96.88 / 93.21 | 96.94 / 93.22 |
| Occluded-Duke | r = 0.15 | 84.25 / 75.12 | 84.25 / 74.96 | 83.98 / 75.06 |
| Occluded-Duke | r = 0.25 | 84.25 / 75.12 | 84.34 / 74.85 | 84.25 / 75.05 |
| Occluded-Duke | r = 0.15, shuffled | 84.25 / 75.12 | 83.76 / 74.58 | 83.85 / 74.92 |

¹ The nine archived JSONs were produced without fallback. The erasing rows apply the paper's fallback to the stored per-query records, as in `stats.py --min-groups 2`. The prompt-only archive contains aggregate scores only. Run the prompt-only experiment to obtain its fallback scores.

QC helps most on Occluded-REID, where queries are occluded and the gallery is mostly holistic. At r = 0.15, QC gains 1.6 Rank-1 points (paired bootstrap 95% CI [+0.5, +2.8]) while losing 0.30 mAP points. Fusing at r = 0.25 improves both metrics. Shuffling the query gates removes the Rank-1 gain. On Occluded-Duke, where the gallery also contains occlusions, QC at r = 0.15 preserves Rank-1 and slightly reduces mAP. Without fallback it scores 83.53 / 74.55 (fused 83.62 / 74.91). There are 208 queries with no detected keypoint groups on this dataset. Market-1501 changes by approximately 0.03 points on each metric.

## Setup

For inference, clone KPR (ECCV 2024) and check out the tested revision. Run these commands from the QC repository root.

```sh
git clone https://github.com/VlSomers/keypoint_promptable_reidentification.git ../keypoint_promptable_reidentification
git -C ../keypoint_promptable_reidentification checkout e3e6ee2ffb74fd86a39518ce9a25ff91fbd973fa
```

Install KPR and its dependencies according to its README. Download its released checkpoints and the datasets and keypoints following the same instructions. Build Occluded-Duke from DukeMTMC-reID using the official Occluded-Duke (PGFA) script. [KPR setup and downloads](https://github.com/VlSomers/keypoint_promptable_reidentification/tree/e3e6ee2ffb74fd86a39518ce9a25ff91fbd973fa#readme) · [PGFA dataset preparation](https://github.com/lightas/Occluded-DukeMTMC-Dataset)

If a keypoint directory has the `_v3` suffix and KPR expects the unsuffixed name, run this in the directory containing it.

```sh
ln -s pifpaf_keypoints_pifpaf_maskrcnn_filtering_v3 pifpaf_keypoints_pifpaf_maskrcnn_filtering
```

The main Occluded-REID and Market-1501 runs both use `kpr_occ_reid_SOLIDER.pth.tar`. This released Occluded-REID checkpoint was trained on Market-1501 under the standard protocol. Occluded-Duke uses `kpr_occ_duke_SOLIDER.pth.tar`. The checkpoint ablations use `kpr_market_SOLIDER.pth.tar` and `kpr_occ_reid_IN.pth.tar`. The setup script applies its KPR compatibility patches in memory and leaves the upstream source tree unchanged.

## Run the experiments

```sh
export KPR_REPO=../keypoint_promptable_reidentification
export DATA_ROOT=../data
export CKPT_DIR=weights
export OUT_DIR=outputs
bash scripts/run_paper.sh
```

The script runs the nine archived settings with the two-group fallback, then varies shortlist length, dilation, prompt gating, and checkpoint. Outputs go to `OUT_DIR`. To run one setting or reproduce the original no-fallback scores, use the reranker directly. Omit `--min-groups 2` for the original scores.

```sh
mkdir -p "$OUT_DIR"
python qcreid/qc_rerank.py "$KPR_REPO" "$DATA_ROOT" "$CKPT_DIR/kpr_occ_reid_SOLIDER.pth.tar" \
  "$OUT_DIR/qc-occ-e0.15.json" --dataset occluded_reid --topk 20 --erase --dilate 0.15 --min-groups 2
```

Use `--shuffle-gate` for the seeded control, or combine `--erase --no-prompt-gate` for erase-only. JSON output includes baseline, QC and fused scores, Rank-1 by visible query-part count, and per-query records.

## Analyze archived runs

These commands use only the Python standard library. Gains are percentage points. Input files for comparisons must use the same query order.

```sh
python qcreid/stats.py ci results/qc-occ-e0.15.json --min-groups 2
python qcreid/stats.py ci results/qc-od-e0.15.json --min-groups 2
python qcreid/stats.py ci results/qc-occ-e0.15.json --vs results/qc-occ-e0.15-shuf.json --min-groups 2
python qcreid/stats.py heldout results/qc-occ-e0.15.json results/qc-occ-e0.25.json --min-groups 2
```

`ci` resamples paired query differences 1,000 times with seed 0 and reports percentile intervals. With `--vs`, it compares the two QC scores by query index. Each run uses its own stored `ngroups`, including shuffled gates. `heldout` draws 200 random half splits with seed 0. On the first half it chooses the file and score type with the highest mean Rank-1 plus AP, breaking ties by input order and then preferring QC. On the other half it measures gain against that file's baseline and reports the mean and sample standard deviation across splits.

## Inspect visibility

```sh
mkdir -p "$OUT_DIR"
python qcreid/kpr_setup.py "$KPR_REPO" "$DATA_ROOT" "$CKPT_DIR/kpr_occ_reid_SOLIDER.pth.tar" \
  "$OUT_DIR/occ-features.pt" --dataset occluded_reid
python qcreid/visibility_stats.py "$OUT_DIR/occ-features.pt"
```

The feature file stores embeddings, visibility, person IDs and camera IDs for query and gallery. The visibility report excludes the foreground embedding in column 0 and prints the image count, percentage with all parts visible, and mean visible-part count per split. This measures embedding visibility. The fallback uses the separate prompt-group count.

## License

This repository's code is released under the [MIT License](LICENSE). KPR is licensed under the Hippocratic License 3.0 and is distributed separately by its authors. [Upstream KPR](https://github.com/VlSomers/keypoint_promptable_reidentification)

## Citation

Fill in the authors and publication details when available.

```bibtex
@misc{anonymous2026qc,
  author = {Anonymous},
  title  = {Seeing What the Query Sees: Query-Conditioned Gallery Re-encoding with Promptable Person Re-Identification Models},
  year   = {2026}
}
```
