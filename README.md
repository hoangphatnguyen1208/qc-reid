# Seeing What the Query Sees: Query-Conditioned Gallery Re-encoding with Promptable Person Re-Identification Models

A part-based retrieval model can compare the body parts visible in both images while still encoding the *entire* gallery image. Query-conditioned gallery re-encoding (QC) uses the query's visible keypoint groups to change what a frozen KPR model sees on a second pass over its shortlist. This repository includes the retrieval code, per-query results, statistical analysis, and the earlier prompt quality estimation and refinement (PQER) experiment that motivated QC. [Paper link pending](#citation)

## Highlights

- On Occluded-REID, QC moves Rank-1 from **84.8% to 86.4%**. That is 16 additional correct first matches among 1,000 queries. The paired 95% interval for the gain is **+0.5 to +2.8 percentage points**.
- The same operation with shuffled query visibility gives **84.0%** Rank-1. QC leaves Rank-1 essentially unchanged on Occluded-Duke and Market-1501.
- Removing every target keypoint from Market-1501 queries costs the ImageNet KPR baseline **0.30 mAP points**. Learning to refine the remaining points yields no retrieval gain.

## From prompt refinement to visibility transfer

**PQER (paper Section III).** Before KPR renders a target person's prompt, a small CNN pools local image features around each landmark. An edge network summarizes offsets, pose confidence and validity for adjacent joints. The refiner combines these signals with the joint type, position and target indicator, then predicts a correction bounded to length 0.1 in normalized crop coordinates and a reliability that scales the landmark heatmap. Initial offsets are zero and initial reliability is 0.95 for valid points.

Stage A freezes KPR and trains the refiner on Market-1501 for three epochs. A seeded draw holds out 100 training identities (seed 42). In each batch, half the images and half the valid joints within them are selected in expectation for Gaussian offsets. Each image draws a scale from {0.01, 0.03, 0.05}. Valid landmarks with original pose confidence at least 0.7 supervise both heads. The coordinate loss is Smooth-L1 (beta 0.01), and the reliability loss is BCE against a Gaussian of the detached residual error (scale 0.03). AdamW uses learning rate 0.001 and weight decay 0.0001. The frozen model supplies the retrieval evaluation. Even relatively large displacements barely affected mAP, and Stage A did not recover the loss. The study ended before task-adapted training.

**QC (paper Section IV).** A query can lack a leg even when its gallery match shows a full body. QC uses that observation to suppress the leg at the candidate's own location. It requires no additional training.

```text
Stage 1   query + gallery -> frozen KPR -> co-visible part distances -> top-k
                 |
                 +-> six query prompt-group peaks -> visibility gate
                                                      |
Stage 2   candidate image + prompt <------------------+
                 |
                 +-> gate target channels and erase region R
                 +-> frozen KPR -> score against original query -> rerank top-k
```

1. Encode each image once. Stage 1 uses the negative mean Euclidean distance over jointly visible, L2-normalized embeddings. Exclude same-person, same-camera gallery images.
2. For head, left/right arm, left/right leg and torso, set the gate to one when the query heatmap peak exceeds 0.1. Multiply the candidate's six target channels by this gate. Preserve its background and negative-person channels.
3. On the candidate's original prompt grid, take the maximum heatmap over excluded groups and over retained groups separately. The erased region is `R = dilate(H_excluded > 0.1, r) minus dilate(H_retained > 0.1, r/2)`. Max pooling uses odd windows based on prompt-map width. Upsample the region by nearest neighbor and fill with zero in normalized image space. The smaller dilation protects pixels near retained landmarks.
4. Score the re-encoded candidates against the original query. **Re-enc.** orders the shortlist by the new score. **Fused** uses the arithmetic mean of the two scores. Candidates below the shortlist keep their order. With `--min-groups 2`, queries with zero or one detected group use their Stage 1 scores. The implementation applies this fallback after batched inference. The shuffled control permutes gates with seed 0.

## Repository structure

```text
.
|-- .gitignore                      Local weights, environments and outputs
|-- LICENSE                         MIT license
|-- README.md                       Setup, protocol and results
|-- requirements.txt                Dependency note for the KPR environment
|-- pqer/
|   |-- __init__.py                 Package marker
|   |-- model.py                    Landmark refiner and two supervision losses
|   |-- experiment.py               Frozen Market KPR, corruption and rendering
|   |-- train_stage_a.py            Training, checkpoint and clean/diagnostic scores
|   |-- eval_corruption.py          Seeded query variants and cache-free extraction
|   |-- evaluate.py                 Retrieval metrics and identity bootstrap
|   `-- smoke.py                    CPU refiner and optional KPR tokenizer checks
|-- qcreid/
|   |-- kpr_setup.py                Released-model setup and split feature extraction
|   |-- qc_rerank.py                Two-stage ranking, controls and ablations
|   |-- stats.py                    Paired intervals and held-out setting selection
|   `-- visibility_stats.py         Query/gallery embedding visibility
|-- demo/                        CPU browser demo (Gradio) and qualitative figure
|-- scripts/
|   |-- run_paper.sh                QC experiments, including ablations
|   `-- run_pqer.sh                 Stage A followed by corruption evaluation
`-- results/
    |-- qc-occ-sol.json             Occluded-REID, prompt gating alone (aggregate)
    |-- qc-occ-e0.15.json           Occluded-REID, dilation 0.15
    |-- qc-occ-e0.15-shuf.json      Matched shuffled control
    |-- qc-occ-e0.25.json           Occluded-REID, dilation 0.25
    |-- qc-occ-e0.25-shuf.json      Matched shuffled control
    |-- qc-od-e0.15.json            Occluded-Duke, dilation 0.15
    |-- qc-od-e0.15-shuf.json       Matched shuffled control
    |-- qc-od-e0.25.json            Occluded-Duke, dilation 0.25
    |-- qc-mkt-e0.15.json           Market-1501, dilation 0.15
    |-- qc-occ-e0.15-k{5,10,50}.json      Ablation: shortlist size k
    |-- qc-occ-e{0.10,0.20,0.30}.json     Ablation: dilation r
    |-- qc-occ-e0.15-erase-only.json      Ablation: erasing without prompt gating
    |-- qc-occ-e0.15-<checkpoint>[-shuf].json  Ablation: other KPR checkpoints, with shuffled controls
    `-- pqer/pilot-192ids.json      Earlier 192-identity pilot, seed 101
```

## Installation

The statistics commands need only Python's standard library. The CPU smoke check needs PyTorch. Full PQER experiments require CUDA. For full reproduction use Bash and the pinned KPR environment. Start in this repository's root.

```bash
export KPR_REPO=../keypoint_promptable_reidentification
git clone https://github.com/VlSomers/keypoint_promptable_reidentification.git "$KPR_REPO"
git -C "$KPR_REPO" checkout e3e6ee2ffb74fd86a39518ce9a25ff91fbd973fa

conda create -n kpr python=3.10 pytorch==1.13.0 torchvision==0.14.0 pytorch-cuda=11.7 -c pytorch -c nvidia -y
conda activate kpr
(cd "$KPR_REPO" && python -m pip install -r requirements.txt && python setup.py develop)
python pqer/smoke.py
```

To check the upstream tokenizer as well, run `python pqer/smoke.py --kpr-repo "$KPR_REPO"`. This compares the original tokenizer with an in-memory copy that permits prompt gradients. Stage A uses the coordinate and reliability losses directly.

KPR supplies the experiment dependencies. Its released annotations let you skip running a pose estimator. For a standalone CPU model check, run `uv run --no-project --with torch python pqer/smoke.py`. [Pinned KPR installation and downloads](https://github.com/VlSomers/keypoint_promptable_reidentification/tree/e3e6ee2ffb74fd86a39518ce9a25ff91fbd973fa#installation-instructions)

## Data preparation

Set `DATA_ROOT` to the parent of the three dataset directories. Place each dataset's KPR keypoint JSONs under `external_annotation/` and its parsing arrays under `masks/`. Preserve the split names and filenames from the annotation archives. Occluded-REID images have identity subfolders. Its keypoint and parsing files sit directly inside the corresponding annotation split. [KPR annotation downloads](https://github.com/VlSomers/keypoint_promptable_reidentification#download-annotations-for-existing-datasets)

```text
DATA_ROOT/
|-- Market-1501-v15.09.15/
|   |-- bounding_box_train/   query/   bounding_box_test/
|   |-- external_annotation/pifpaf_keypoints_pifpaf_maskrcnn_filtering/<split>/
|   `-- masks/pifpaf_maskrcnn_filtering/<split>/
|-- Occluded_REID/
|   |-- occluded_body_images/<identity>/    (query)
|   |-- whole_body_images/<identity>/       (gallery)
|   |-- external_annotation/pifpaf_keypoints_pifpaf_maskrcnn_filtering/<split>/
|   `-- masks/pifpaf_maskrcnn_filtering/<split>/
`-- Occluded_Duke/
    |-- bounding_box_train/   query/   bounding_box_test/
    |-- external_annotation/pifpaf_keypoints_pifpaf_maskrcnn_filtering/<split>/
    `-- masks/pifpaf_maskrcnn_filtering/<split>/
```

To build Occluded-Duke, obtain DukeMTMC-reID, use the official PGFA split lists and run its `convert_duke_to_occduke.py` from the PGFA repository root as `python convert_duke_to_occduke.py /path/to/DukeMTMC-reID.zip`. Place the resulting `Occluded_Duke` directory under `DATA_ROOT`, then add the matching KPR annotations. [Official PGFA conversion instructions](https://github.com/lightas/Occluded-DukeMTMC-Dataset)

If an archive supplies the keypoint folder with a `_v3` suffix, run the following from that dataset's `external_annotation/` directory when KPR expects the unsuffixed name.

```bash
ln -s pifpaf_keypoints_pifpaf_maskrcnn_filtering_v3 pifpaf_keypoints_pifpaf_maskrcnn_filtering
```

## Checkpoints

The scripts use the following local filenames. Match the release by backbone and training dataset when naming downloads. For PQER, `CHECKPOINT` can point directly at the upstream file named in `configs/kpr/imagenet/kpr_market_test.yaml`. [KPR model downloads](https://github.com/VlSomers/keypoint_promptable_reidentification#download-the-pre-trained-models)

| Local filename | Backbone | ReID training data | Used for |
|---|---|---|---|
| `kpr_occ_reid_SOLIDER.pth.tar` | SOLIDER Swin-B | Market-1501 | Main Occluded-REID and Market QC runs |
| `kpr_occ_duke_SOLIDER.pth.tar` | SOLIDER Swin-B | Occluded-Duke | Duke QC runs |
| `kpr_market_SOLIDER.pth.tar` | SOLIDER Swin-B | Market-1501 | Second release, checkpoint ablation |
| `kpr_occ_reid_IN.pth.tar` | ImageNet Swin-B | Market-1501 | Occluded-REID checkpoint ablation |
| `pqer-reference.pth.tar` | ImageNet Swin-B | Market-1501 | Frozen reference for Stage A and PQER evaluation |
| `pqer-latest.pt` | PromptRefiner | Market-1501 Stage A | Learned refiner written by training |

### Download links

Released KPR weights come from the [official KPR release](https://github.com/VlSomers/keypoint_promptable_reidentification#download-the-pre-trained-models). The table below mirrors the files used for this project on Google Drive, together with the two Occluded-Duke models we fine-tuned ourselves (one seed each; see Limitations of the paper). The mirrored KPR weights remain under the [KPR license](https://github.com/VlSomers/keypoint_promptable_reidentification#license).

| File | Size | MD5 | Source | Link |
|---|---|---|---|---|
| `kpr_occ_duke_SOLIDER.pth.tar` | 392 MB | `42ce863b583c955952c6ae1ff3567519` | KPR release (mirror) | [Google Drive](https://drive.google.com/file/d/1CbFCEZKDdR3lgPX3p6YciQDe0gllNSE4/view?usp=sharing) |
| `od-base-s1.pth.tar` | 392 MB | `cf5defd053acf3d80ace3b29006caa62` | Ours: Occluded-Duke fine-tune, baseline | [Google Drive](https://drive.google.com/file/d/17AYfqViD91YKI_cWCsGZ6EVJs7YI2_XZ/view?usp=sharing) |
| `od-vt-s1.pth.tar` | 392 MB | `0da53a54dfbe0b8b828e2a441c8c0088` | Ours: Occluded-Duke fine-tune with visibility transfer | [Google Drive](https://drive.google.com/file/d/14bolwhQZf72HCD38_y0sjCINJX7Pot3V/view?usp=sharing) |

`kpr_occ_reid_SOLIDER.pth.tar` (MD5 `23e9d2373d2bd7daf4c693052e29aca4`), the model behind the main Occluded-REID results and the demo, is taken directly from the official KPR release.

On Occluded-Duke (Rank-1 / mAP, %), the fine-tuned models reach 83.62 / 74.52 (`od-base-s1`) and 83.85 / 75.03 (`od-vt-s1`), below the released model (84.25 / 75.12). QC without fallback gives 83.26 / 74.06 and 83.53 / 74.76 on them.

## Quick start

Run one full Occluded-REID experiment with the main checkpoint. The output contains all three rankings' metrics.

```bash
export DATA_ROOT=../data CKPT_DIR=weights OUT_DIR=outputs
mkdir -p "$OUT_DIR"
python qcreid/qc_rerank.py "$KPR_REPO" "$DATA_ROOT" "$CKPT_DIR/kpr_occ_reid_SOLIDER.pth.tar" \
  "$OUT_DIR/qc-occ-e0.15.json" --dataset occluded_reid --topk 20 --erase --dilate 0.15 --min-groups 2
```

## Live demo (CPU)

`demo/` contains a browser demo that runs the released KPR model and QC for one Occluded-REID query at a time,
without a GPU. It shows the KPR top-5, the candidates as the query sees them (the actual erased inputs), and the
top-5 after QC, with timings. A recording of the demo (about 2 minutes, 4 queries) is available on
[Google Drive](https://drive.google.com/file/d/1XtGzSS-gXoS7Jwg1HVERxokMf_WsD7rn/view?usp=sharing).

```bash
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
pip install gradio numpy==1.26.4 opencv-python-headless pillow scipy h5py yacs albumentations==1.3.1 \
    pandas tabulate deepdiff monai==1.4.0 torchmetrics==1.3.0 timm scikit-image tqdm omegaconf \
    scikit-learn matplotlib wandb tensorboard
export QC_KPR_REPO=/path/to/keypoint_promptable_reidentification
export QC_DATA=/path/to/datasets          # contains Occluded_REID/
export QC_CKPT=/path/to/kpr_occ_reid_SOLIDER.pth.tar
python demo/check_stage1.py               # computes and caches stage-1 features once, prints Rank-1 / mAP
python demo/app.py                        # open http://127.0.0.1:7860
```

On a 16-core CPU, the one-time feature extraction takes about 25 minutes (2,000 images) and reproduces the
stage-1 result (84.80 Rank-1, 82.55 mAP). Each QC query then takes 10-20 s (20 candidates re-encoded).
`demo/qual_figure.py` produces the qualitative figure of the paper, and `demo/record.py` records the demo video
with headless Chrome.

## Reproducing the paper

Run the following commands from the repository root with the variables above. The QC script writes each setting to `OUT_DIR`. The PQER script writes its checkpoint and reports to `OUT_DIR/pqer`. The table distinguishes archived measurements from experiments that require a fresh run.

| Paper result | Command | Output or field |
|---|---|---|
| Table I, clean KPR and +PQER | `bash scripts/run_pqer.sh` | `pqer/metrics.json`, conditions `original` and `pqer-original` |
| Table I, corrupted queries | `bash scripts/run_pqer.sh` | `pqer/prompt-directions.json`, mean of the seed-specific mAP values per method and condition |
| Table II, main rows and controls | `bash scripts/run_paper.sh` | `qc-{occ,od,mkt}-e0.15.json`, plus `qc-{occ,od}-e0.15-shuf.json` |
| Table III, baseline, gate only, erase only, both | `bash scripts/run_paper.sh` | `base` in the main run, `qc-occ-sol.json`, `qc-occ-e0.15-erase-only.json`, `qc-occ-e0.15.json` |
| Table IV, shortlist and dilation | `bash scripts/run_paper.sh` | Main file for k=20/r=0.15, `qc-occ-e0.15-k{5,10,50}.json`, `qc-occ-e{0.10,0.20,0.25,0.30}.json` |
| Table V, other checkpoints | `bash scripts/run_paper.sh` | `qc-occ-e0.15-{kpr_market_SOLIDER,kpr_occ_reid_IN}.json` |
| Table VI, visible-part bins | Quick-start command above | `qc-occ-e0.15.json` → `by_qvis` |
| Table VII, fully visible parts | Feature commands below for each dataset | `occ-features.pt` and `od-features.pt` → standard output |
| Paired intervals, shuffled comparison and held-out selection | Statistics commands below | Standard output |
| Duke without fallback | `python qcreid/stats.py ci results/qc-od-e0.15.json` | Raw absolute scores in archived `base` and `qc`, paired changes on standard output |

The archived QC runs used no fallback. Apply `--min-groups 2` to their per-query records to recover the paper setting. The prompt-only archive contains aggregate results only. The sweep also runs settings without archived JSONs, including erase-only and the additional checkpoints. Some cells in the paper draft are unfilled. The 192-identity pilot is a separate archived observation. Its subset-selection procedure is unavailable in the supplied evaluator.

To evaluate existing PQER weights without retraining:

```bash
python -m pqer.eval_corruption --kpr-repo "$KPR_REPO" --data-root "$DATA_ROOT" \
  --checkpoint "$CKPT_DIR/pqer-reference.pth.tar" --out-dir "$OUT_DIR/pqer" \
  --pqer-weights "$OUT_DIR/pqer/pqer-latest.pt"
```

Optionally append `--features-cache FILE` (or set `FEATURES_CACHE` for the shell script). Each `query` and `gallery` entry must contain, in order, the original embeddings, boolean part visibility, person IDs and camera IDs from the same frozen ImageNet model and full KPR split order. With no cache the evaluator encodes both original splits. It checks query IDs and cameras, renderer parity and the original mAP. The corruption report compares KPR to clean KPR and PQER to KPR under the same corruption. Its `ci95` resamples identities (4,000 draws, seed 2026).

For Table VII, inspect embedding visibility on both splits:

```bash
for pair in 'occ occluded_reid kpr_occ_reid_SOLIDER' 'od occluded_duke kpr_occ_duke_SOLIDER'; do
  read -r tag dataset ckpt <<< "$pair"
  python qcreid/kpr_setup.py "$KPR_REPO" "$DATA_ROOT" "$CKPT_DIR/$ckpt.pth.tar" \
    "$OUT_DIR/$tag-features.pt" --dataset "$dataset"
  python qcreid/visibility_stats.py "$OUT_DIR/$tag-features.pt"
done
```

## QC JSON and statistics

| Field | Meaning |
|---|---|
| `n`, `dataset`, `checkpoint` | Count of scored queries with a valid match, dataset and checkpoint |
| `topk`, `erase`, `dilate` | Shortlist length, pixel erasing flag and dilation fraction |
| `min_groups`, `prompt_gate`, `shuffle_gate` | Fallback threshold, candidate prompt gating and shuffled control flags. Older archives omit some flags. |
| `base`, `qc`, `fuse` | Each holds `rank1` and `mAP` as fractions. Multiply by 100 for the tables. |
| `by_qvis` | Number of queries and each ranking's Rank-1 by visible embedding-part count, excluding foreground |
| `per_query` | Parallel arrays in query order. `qvis` counts visible embedding parts and `ngroups` counts active prompt groups in the gate used. |
| `per_query.{base,qc,fuse}_{ap,r1}` | `base_ap`, `qc_ap`, `fuse_ap` are average precision per query. `base_r1`, `qc_r1`, `fuse_r1` record a correct first match. |

```bash
python qcreid/stats.py ci results/qc-occ-e0.15.json --min-groups 2
python qcreid/stats.py ci results/qc-occ-e0.25.json --min-groups 2
python qcreid/stats.py ci results/qc-od-e0.15.json --min-groups 2
python qcreid/stats.py ci results/qc-occ-e0.15.json --vs results/qc-occ-e0.15-shuf.json --min-groups 2
python qcreid/stats.py heldout results/qc-occ-e0.15.json results/qc-occ-e0.25.json --min-groups 2
python qcreid/stats.py heldout results/qc-od-e0.15.json results/qc-od-e0.25.json --min-groups 2
python qcreid/stats.py ci results/qc-occ-e0.15-erase-only.json --min-groups 2
python qcreid/stats.py ci results/qc-occ-e0.15-kpr_occ_reid_IN.json --vs results/qc-occ-e0.15-kpr_occ_reid_IN-shuf.json --min-groups 2
python qcreid/stats.py ci results/qc-occ-e0.15-kpr_market_SOLIDER.json --vs results/qc-occ-e0.15-kpr_market_SOLIDER-shuf.json --min-groups 2
```

The archived ablation files were produced without the fallback (`min_groups` 0); `--min-groups 2` applies it from `per_query`, which is how the paper's ablation tables are computed.

`ci` reports paired percentage-point changes using 1,000 query bootstrap draws, seed 0. With `--vs`, it compares QC scores across aligned runs. Each run uses its own gate count for fallback. `heldout` draws 200 half splits with seed 0, selects the radius and score maximizing Rank-1 + mAP on one half, and reports the mean gain and sample standard deviation on the other. Supply runs with identical query ordering.

## Results

### QC retrieval

Rank-1 / mAP (%), re-encoded score, r=0.15 and two-group fallback. The shortlist has 20 images on both occluded datasets and 10 on Market.

| Dataset | KPR | QC | Shuffled |
|---|---:|---:|---:|
| Occluded-REID | 84.8 / 82.6 | **86.4** / 82.3 | 84.0 / 80.4 |
| Occluded-Duke | 84.3 / 75.1 | 84.3 / 75.0 | 83.8 / 74.6 |
| Market-1501 | 96.9 / 93.2 | 96.9 / 93.2 | — |

On Occluded-REID the main setting gains 1.60 Rank-1 points (95% CI [+0.50, +2.80]) and loses 0.30 mAP points. Fusing at r=0.25 gives 86.10 / 82.81. Held-out selection gives **+1.18 Rank-1** (SD 0.51) and **+0.06 mAP** (SD 0.34). Occluded-Duke has 208 queries without detected target keypoints. Without fallback, erasing around unsupported groups lowers Rank-1 / mAP to **83.53 / 74.55**. The gallery composition differs across benchmarks: KPR predicts all parts visible in 98.4% of the Occluded-REID gallery and 21.5% of the Occluded-Duke gallery.

### Ablations

Occluded-REID, Rank-1 / mAP (%), re-encoded score, two-group fallback applied with `stats.py`. Default k=20, r=0.15.

| Setting | Rank-1 / mAP |
|---|---:|
| KPR | 84.8 / 82.56 |
| Prompt gating only (no fallback) | 85.0 / 82.56 |
| Erasing only | 86.4 / 82.22 |
| Both (QC) | 86.4 / 82.26 |
| k = 5 / 10 / 50 | 86.0 / 82.68, 86.5 / 82.33, 86.5 / 82.19 |
| r = 0.10 / 0.20 / 0.25 / 0.30 | 86.5 / 82.41, 86.2 / 82.21, 85.7 / 81.97, 85.5 / 82.01 |

Erasing carries the whole gain; prompt gating adds nothing once the regions are erased.

| Other checkpoint | KPR | QC | Shuffled |
|---|---:|---:|---:|
| `kpr_market_SOLIDER` | 84.8 / 80.13 | 84.4 / 79.40 | 83.8 / 78.25 |
| `kpr_occ_reid_IN` | 81.7 / 74.68 | 82.3 / 74.52 | 80.3 / 72.96 |

The gain over the baseline does not transfer: it is not significant on the ImageNet model (+0.6 Rank-1, 95% CI [-0.6, +1.8]) and negative in mAP on the second SOLIDER model (-0.73, CI [-1.19, -0.25]). QC still beats the shuffled control on both (+2.0 Rank-1 / +1.56 mAP and +0.6 / +1.14).

### PQER prompt corruption

Market-1501 mAP (%) on all 3,368 queries with original gallery prompts. Clean ImageNet KPR Rank-1 is **95.87%**. Each offset condition moves half the valid joints in expectation. In the mixed condition, dropping is sampled independently. Block removal chooses the upper or lower half of each crop by normalized vertical position.

| Query target keypoints | Seeds | KPR | +PQER |
|---|---|---:|---:|
| Original | Clean | 89.58 | 89.53 |
| Gaussian offsets, sigma=0.05 | 101, 102, 103 | 89.51 | 89.46 |
| Gaussian offsets, sigma=0.03 + 20% dropped | 101, 102, 103 | 89.50 | 89.47 |
| Upper or lower half removed | 101 | 89.42 | 89.38 |
| All target keypoints removed | 101 | 89.28 | — |

On the archived pilot, jittered landmarks had mean normalized error 0.061282 before refinement and 0.061239 afterwards. The smaller coordinate error did not translate to higher retrieval mAP. [Pilot measurements](results/pqer/pilot-192ids.json)

## Compute and troubleshooting

- **Runtime.** With k=20 on one A100 40 GB, the QC pipeline took about four minutes on Occluded-REID and half an hour on Occluded-Duke. Stage 2 batches candidate-query pairs. Disk throughput and worker memory affect runtime.
- **Out of memory.** For DataLoader worker exhaustion, pass `--workers 2` or `--workers 4` to the reranker. On Windows, `--workers 0` avoids spawning workers for QC. For GPU memory pressure, lower QC's `--batch-size`.
- **Windows paths.** The upstream Occluded-REID loader splits paths on forward slashes. QC normalizes the glob results in memory. It also supplies the dataset metadata needed to build the released model.
- **SOLIDER configuration.** For a missing `semantic_weight`, run QC through `qc_rerank.py` or `kpr_setup.py`. Setup restores the checkpoint's SOLIDER settings and input normalization.
- **Shell scripts.** Use Bash and LF line endings. If a checkout converted the scripts to CRLF, convert them back to LF before running.
- **Unexpected PQER baseline.** Check the ImageNet Market checkpoint, annotation directories and original loader order. A SOLIDER checkpoint or a cache from the QC protocol changes the experiment.

## Limitations

The Rank-1 gain is small and concentrated on Occluded-REID. Occluded-Duke shows no gain, and the main setting trades some mAP for Rank-1. Gallery occlusion and training domain both differ between the two benchmarks. QC depends on the pose estimator for query visibility and candidate erasure locations. The two-group fallback was chosen post hoc after observing the Duke failure. The gain is model-dependent: two other released KPR checkpoints show no significant improvement over their baselines. Experiments cover KPR and require extra inference for each shortlisted candidate.

## Citation

[Paper link pending publication.]

```bibtex
@misc{qc_reid,
  author = {Authors to be announced},
  title = {Seeing What the Query Sees: Query-Conditioned Gallery Re-encoding with Promptable Person Re-Identification Models},
  year = {2026}
}
```

## License and acknowledgements

The repository code uses the MIT License. KPR is distributed separately under the Hippocratic License 3.0. Its source, model weights and datasets are obtained from their respective distributors. [MIT License](LICENSE) · [KPR license](https://github.com/VlSomers/keypoint_promptable_reidentification#license)

KPR provides the promptable encoder and benchmark annotations, SOLIDER the human-centric pretrained backbone, OpenPifPaf the pose estimates, and PGFA the Occluded-Duke construction. [KPR](https://github.com/VlSomers/keypoint_promptable_reidentification) · [SOLIDER](https://github.com/tinyvision/SOLIDER) · [OpenPifPaf](https://github.com/openpifpaf/openpifpaf) · [PGFA](https://github.com/lightas/Occluded-DukeMTMC-Dataset)
