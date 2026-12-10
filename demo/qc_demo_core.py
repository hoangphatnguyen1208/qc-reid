"""QC demo engine: runs the released KPR model and query-conditioned re-encoding on CPU.

The model and data loaders come from qcreid/kpr_setup.py (unchanged KPR code, patched in memory only).
Stage-1 features of all query and gallery images are computed once and cached.

Paths (environment variables, with defaults):
  QC_KPR_REPO  KPR source checkout           (default: demo/source)
  QC_DATA      folder containing Occluded_REID (default: demo/data)
  QC_CKPT      released kpr_occ_reid_SOLIDER.pth.tar (default: demo/weights/kpr_occ_reid_SOLIDER.pth.tar)
"""
import json
import os
import sys
_ARGV = list(sys.argv)  # kpr_setup overwrites sys.argv
import runpy
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO_QC = next(p for p in (HERE.parent / "qcreid", HERE.parent / "qc-reid" / "qcreid") if p.exists())
KPR_SRC = Path(os.environ.get("QC_KPR_REPO", HERE / "source"))
DATA = Path(os.environ.get("QC_DATA", HERE / "data"))
_default_ckpt = HERE / "weights" / "kpr_occ_reid_SOLIDER.pth.tar"
if not _default_ckpt.exists():
    _default_ckpt = HERE.parent / "cluster-archive" / "weights" / "kpr_occ_reid_SOLIDER.pth.tar"
CKPT = Path(os.environ.get("QC_CKPT", _default_ckpt))
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
GROUPS = ["head", "left arm", "right arm", "left leg", "right leg", "torso"]  # last 6 prompt channels
TOPK, DILATE, GATE_THR, MIN_GROUPS = 20, 0.15, 0.1, 2

sys.argv = [str(REPO_QC / "kpr_setup.py"), str(KPR_SRC), str(DATA), str(CKPT), str(Path(tempfile.gettempdir()) / "unused.pt"),
            "--dataset", "occluded_reid", "--batch-size", "16", "--workers", "0", "--cpu", "--setup-only"]
_g = runpy.run_path(str(REPO_QC / "kpr_setup.py"), run_name="extract_setup")
engine, model, cfg, loaders = _g["engine"], _g["model"], _g["cfg"], _g["loaders"]
extract_test_embeddings = _g["extract_test_embeddings"]
TEST_EMB = cfg.model.kpr.test_embeddings
os.chdir(HERE)
q_ds = loaders["query"].dataset
g_ds = loaders["gallery"].dataset
MEAN = torch.tensor(cfg.data.norm_mean).view(3, 1, 1)
STD = torch.tensor(cfg.data.norm_std).view(3, 1, 1)


def _forward(data, gate=None):
    images, masks, prompts, keypoints, pids, cams = engine.parse_data_for_eval(data)
    nch = prompts.shape[1]
    part = list(range(nch - 6, nch))
    erased = images
    if gate is not None:
        prompts = prompts.clone()
        gt = gate.to(prompts.dtype)[:, :, None, None]
        heat = prompts[:, part]
        inv = ((heat * (1 - gt)).amax(1, keepdim=True) > 0.1).float()
        vis = ((heat * gt).amax(1, keepdim=True) > 0.1).float()
        k = max(3, int(DILATE * heat.shape[-1]) | 1)
        inv = F.max_pool2d(inv, k, 1, k // 2)
        vis = F.max_pool2d(vis, k // 2 | 1, 1, (k // 2 | 1) // 2)
        er = F.interpolate(inv * (1 - vis), size=images.shape[-2:], mode="nearest") > 0.5
        erased = images.clone().masked_fill(er, 0.0)
        prompts[:, part] *= gt
    emb, vis, _, _ = extract_test_embeddings(
        model(erased, target_masks=masks, prompt_masks=prompts, keypoints_xyc=keypoints, cam_label=cams), TEST_EMB)
    return emb.float(), vis.bool(), prompts, erased


@torch.inference_mode()
def _encode(loader, name):
    E, V, P, C, PM = [], [], [], [], []
    t0 = time.time()
    for i, data in enumerate(loader):
        emb, vis, prompts, _ = _forward(data)
        E.append(emb); V.append(vis)
        P.append(torch.as_tensor(data["pid"])); C.append(torch.as_tensor(data["camid"]))
        PM.append(prompts.flatten(2).amax(-1).float())
        if i % 10 == 0:
            print(f"[{name}] batch {i}/{len(loader)}  {time.time() - t0:.0f}s", flush=True)
    return dict(E=torch.cat(E), V=torch.cat(V), P=torch.cat(P).numpy(), C=torch.cat(C).numpy(), PM=torch.cat(PM))


def load_features():
    f = CACHE / f"stage1-{CKPT.stem}.pt"
    if f.exists():
        return torch.load(f)
    feats = {"query": _encode(loaders["query"], "query"), "gallery": _encode(loaders["gallery"], "gallery")}
    torch.save(feats, f)
    return feats


FEATS = load_features()
Q, G = FEATS["query"], FEATS["gallery"]
_qrows = q_ds.dataset.data("query")
QUERY_NAMES = [Path(_qrows[i]["img_path"]).name for i in q_ds.indices]


def score(fq, vq, fg, vg):
    fq, fg = F.normalize(fq, dim=-1), F.normalize(fg, dim=-1)
    d = (2 - 2 * (fg * fq[None]).sum(-1)).clamp_min(0).sqrt()
    v = (vg & vq[None]).float()
    n = v.sum(-1)
    return torch.where(n > 0, -(d * v).sum(-1) / n.clamp_min(1), torch.full_like(n, -1e9))


def to_rgb(t):
    """Normalized (3,H,W) tensor -> uint8 HxWx3 array."""
    return ((t.cpu() * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def item(subset, i):
    return subset[i]


def gate_of(i):
    pm = Q["PM"][i]
    return (pm[-6:] > GATE_THR).float()


@torch.inference_mode()
def run_query(i, topk=TOPK):
    """Full QC for query i. Returns a dict with rankings, images and timings."""
    t0 = time.time()
    s = score(Q["E"][i], Q["V"][i], G["E"], G["V"]).numpy()
    s[(G["P"] == Q["P"][i]) & (G["C"] == Q["C"][i])] = -np.inf
    cand = np.argsort(-s)[:topk]
    t_stage1 = time.time() - t0
    gate = gate_of(i)
    t1 = time.time()
    batch = [g_ds[int(j)] for j in cand]
    data = torch.utils.data.default_collate(batch)
    emb, vis, _, erased = _forward(data, gate=gate[None].expand(len(cand), -1))
    s_new = score(Q["E"][i], Q["V"][i], emb, vis).numpy()
    fallback = int(gate.sum()) < MIN_GROUPS
    if fallback:
        s_new = s[cand]
    t_stage2 = time.time() - t1
    order_new = np.argsort(-s_new)
    qd = q_ds[i]
    return {
        "query_img": to_rgb(qd["image"]), "query_pid": int(Q["P"][i]),
        "visible": [GROUPS[k] for k in range(6) if gate[k] > 0], "hidden": [GROUPS[k] for k in range(6) if gate[k] == 0],
        "fallback": fallback,
        "base": [(to_rgb(batch[k]["image"]), int(G["P"][cand[k]]), float(s[cand[k]])) for k in range(topk)],
        "erased": [to_rgb(erased[k]) for k in range(topk)],
        "qc": [(to_rgb(batch[k]["image"]), int(G["P"][cand[k]]), float(s_new[k])) for k in order_new],
        "t_stage1": t_stage1, "t_stage2": t_stage2, "n_gallery": len(G["P"]),
    }


if __name__ == "__main__":
    r = run_query(QUERY_NAMES.index(_ARGV[1]) if len(_ARGV) > 1 else 0)
    print(json.dumps({k: v for k, v in r.items() if k in ("query_pid", "visible", "hidden", "fallback", "t_stage1", "t_stage2", "n_gallery")}))
    print("base top5", [b[1] for b in r["base"][:5]], "qc top5", [b[1] for b in r["qc"][:5]])
