# Seeing What the Query Sees

Query-conditioned gallery re-encoding (QC) for occluded person re-identification, on top of a frozen
[KPR](https://github.com/VlSomers/keypoint_promptable_reidentification) model (ECCV 2024). No training is needed.

1. KPR ranks the gallery as usual.
2. The query's keypoints tell which body-part groups it shows (head, arms, legs, torso).
3. For the top-k candidates, the other groups are hidden: their image regions are blanked and their prompt channels removed.
4. The same model re-encodes the candidates, which are then re-ranked.

The repository also contains PQER, the keypoint-refinement module of our proposal, which brought no gain (KPR is almost insensitive to keypoint precision).

## Results

Rank-1 / mAP (%), released KPR models, k = 20, r = 0.15, fallback below 2 visible groups.

| Dataset | KPR | + QC | Shuffled control |
|---|---:|---:|---:|
| Occluded-REID | 84.8 / 82.6 | **86.4** / 82.3 | 84.0 / 80.4 |
| Occluded-Duke | 84.3 / 75.1 | 84.3 / 75.0 | 83.8 / 74.6 |
| Market-1501 (k = 10) | 96.9 / 93.2 | 96.9 / 93.2 | — |

Occluded-REID: +1.6 Rank-1, 95% CI [+0.5, +2.8]. All per-query results are in [`results/`](results).

## Setup

```bash
git clone https://github.com/VlSomers/keypoint_promptable_reidentification.git kpr
git -C kpr checkout e3e6ee2ffb74fd86a39518ce9a25ff91fbd973fa
conda create -n kpr python=3.10 pytorch==1.13.0 torchvision==0.14.0 pytorch-cuda=11.7 -c pytorch -c nvidia -y
conda activate kpr
(cd kpr && pip install -r requirements.txt && python setup.py develop)
```

**Data.** Market-1501, Occluded-REID and Occluded-Duke under one `DATA_ROOT`, with the
[KPR keypoint and mask annotations](https://github.com/VlSomers/keypoint_promptable_reidentification#download-annotations-for-existing-datasets).

**Checkpoints.** Released KPR weights from the [KPR page](https://github.com/VlSomers/keypoint_promptable_reidentification#download-the-pre-trained-models);
the main model is `kpr_occ_reid_SOLIDER.pth.tar`. Mirrors and our two Occluded-Duke fine-tunes:

| File | Note | Link |
|---|---|---|
| `kpr_occ_duke_SOLIDER.pth.tar` | released KPR model (mirror) | [Drive](https://drive.google.com/file/d/1CbFCEZKDdR3lgPX3p6YciQDe0gllNSE4/view?usp=sharing) |
| `od-base-s1.pth.tar` | our fine-tune, baseline: 83.62 / 74.52 | [Drive](https://drive.google.com/file/d/17AYfqViD91YKI_cWCsGZ6EVJs7YI2_XZ/view?usp=sharing) |
| `od-vt-s1.pth.tar` | our fine-tune, visibility transfer: 83.85 / 75.03 | [Drive](https://drive.google.com/file/d/14bolwhQZf72HCD38_y0sjCINJX7Pot3V/view?usp=sharing) |

## Run

```bash
python qcreid/qc_rerank.py kpr $DATA_ROOT weights/kpr_occ_reid_SOLIDER.pth.tar out.json \
    --dataset occluded_reid --erase --dilate 0.15 --min-groups 2
python qcreid/stats.py ci out.json --min-groups 2        # paired bootstrap CI
```

All paper experiments: `bash scripts/run_paper.sh` (QC) and `bash scripts/run_pqer.sh` (PQER), with
`KPR_REPO`, `DATA_ROOT`, `CKPT_DIR` and `OUT_DIR` set. One A100 takes about 4 minutes for Occluded-REID.

## Demo (CPU)

```bash
export QC_KPR_REPO=kpr QC_DATA=$DATA_ROOT QC_CKPT=weights/kpr_occ_reid_SOLIDER.pth.tar
python demo/check_stage1.py   # caches stage-1 features once (~25 min), prints Rank-1 / mAP
python demo/app.py            # http://127.0.0.1:7860, 10-20 s per query
```

[Demo video](https://drive.google.com/file/d/1XtGzSS-gXoS7Jwg1HVERxokMf_WsD7rn/view?usp=sharing)

## Layout

```text
qcreid/   qc_rerank.py (QC), kpr_setup.py (model + loaders), stats.py (CIs, held-out), visibility_stats.py
pqer/     PQER module, Stage-A training and corruption evaluation
demo/     Gradio demo and the qualitative figure of the paper
scripts/  run_paper.sh, run_pqer.sh
results/  per-query JSONs of every run in the paper
```

## License

MIT for this code. KPR, its weights and the datasets keep their own licenses
([KPR: Hippocratic License 3.0](https://github.com/VlSomers/keypoint_promptable_reidentification#license)).

Group 15, Computer Vision final project, University of Science, VNU-HCM:
Nguyễn Hoàng Phát, Lê Minh Quí, Nguyễn Minh Khoa.
