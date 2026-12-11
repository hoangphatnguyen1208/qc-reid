"""Query-conditioned gallery re-encoding (QC) on a frozen KPR model.

Stage 1 ranks the gallery as usual. Stage 2 re-encodes each query's top-k candidates with the body-part
groups the query does not show removed (prompt channels zeroed and, with --erase, image regions blanked),
then re-ranks them. Writes Rank-1/mAP for base, qc and their mean (fuse), plus per-query records.

Usage: python qc_rerank.py KPR_REPO DATA_ROOT CKPT OUT.json --dataset occluded_reid --erase --dilate 0.15 --min-groups 2
"""
import argparse
import json
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("data_root")
ap.add_argument("checkpoint")
ap.add_argument("out")
ap.add_argument("--dataset", default="occluded_reid")
ap.add_argument("--topk", type=int, default=20)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--gate-thr", type=float, default=0.1)
ap.add_argument("--erase", action="store_true", help="blank the regions of groups the query does not show")
ap.add_argument("--dilate", type=float, default=0.25, help="erase dilation r, fraction of the image width")
ap.add_argument("--shuffle-gate", action="store_true", help="control: use a random other query's visibility")
ap.add_argument("--no-prompt-gate", action="store_true", help="ablation: erase only, keep the full prompt")
ap.add_argument("--min-groups", type=int, default=0, help="fallback below this many visible groups (paper: 2)")
args = ap.parse_args()

here = Path(__file__).resolve().parent
out_path = Path(args.out).resolve()
sys.argv = [str(here / "kpr_setup.py"), args.repo, args.data_root, args.checkpoint, str(Path(tempfile.gettempdir()) / "unused.pt"),
            "--dataset", args.dataset, "--batch-size", str(args.batch_size), "--workers", str(args.workers),
            "--setup-only"]
g = runpy.run_path(str(here / "kpr_setup.py"), run_name="extract_setup")
engine, model, cfg, loaders = g["engine"], g["model"], g["cfg"], g["loaders"]
extract_test_embeddings = g["extract_test_embeddings"]
TEST_EMB = cfg.model.kpr.test_embeddings


def forward(data, gate=None):
    images, masks, prompts, keypoints, pids, cams = engine.parse_data_for_eval(data)
    if gate is not None:
        prompts = prompts.clone()
        gt = gate.to(prompts.device, prompts.dtype)[:, :, None, None]
        if args.erase:
            heat = prompts[:, PART_CH]
            inv = ((heat * (1 - gt)).amax(1, keepdim=True) > 0.1).float()
            vis = ((heat * gt).amax(1, keepdim=True) > 0.1).float()
            k = max(3, int(args.dilate * heat.shape[-1]) | 1)
            inv = F.max_pool2d(inv, k, 1, k // 2)
            vis = F.max_pool2d(vis, k // 2 | 1, 1, (k // 2 | 1) // 2)
            er = F.interpolate((inv * (1 - vis)), size=images.shape[-2:], mode="nearest") > 0.5
            images = images.clone().masked_fill(er.to(images.device), 0.0)
        if not args.no_prompt_gate:
            prompts[:, PART_CH] *= gt
    emb, vis, _, _ = extract_test_embeddings(
        model(images, target_masks=masks, prompt_masks=prompts, keypoints_xyc=keypoints, cam_label=cams), TEST_EMB)
    return emb.float(), vis.bool(), prompts


@torch.inference_mode()
def encode(loader):
    E, V, P, C, PM = [], [], [], [], []
    for i, data in enumerate(loader):
        emb, vis, prompts = forward(data)
        E.append(emb.cpu()); V.append(vis.cpu())
        P.append(torch.as_tensor(data["pid"])); C.append(torch.as_tensor(data["camid"]))
        PM.append(prompts.flatten(2).amax(-1).float().cpu())
        if i % 20 == 0:
            print("encode batch", i, "/", len(loader), flush=True)
    return torch.cat(E), torch.cat(V), torch.cat(P).numpy(), torch.cat(C).numpy(), torch.cat(PM)


def score(fq, vq, fg, vg):
    """KPR score (higher = more similar): -mean euclid distance over co-visible parts. fq (P,D), fg (M,P,D)."""
    fq, fg = F.normalize(fq, dim=-1), F.normalize(fg, dim=-1)
    d = (2 - 2 * (fg * fq[None]).sum(-1)).clamp_min(0).sqrt()       # (M,P)
    v = (vg & vq[None]).float()
    n = v.sum(-1)
    return torch.where(n > 0, -(d * v).sum(-1) / n.clamp_min(1), torch.full_like(n, -1e9))


def ap_r1(order, same):
    hits = same[order]
    if not hits.any():
        return None
    pos = np.flatnonzero(hits)
    return float(np.mean((np.arange(len(pos)) + 1) / (pos + 1))), bool(hits[0])


qE, qV, qP, qC, qPM = encode(loaders["query"])
gE, gV, gP, gC, _ = encode(loaders["gallery"])
nch = qPM.shape[1]
# the 6 part groups (head, l_arm, r_arm, l_leg, r_leg, torso) are the last 6 prompt channels
PART_CH = list(range(nch - 6, nch))
assert nch >= 7, nch
gate_all = (qPM[:, PART_CH] > args.gate_thr).float()                     # (Q,6)
print("mean visible groups per query", float(gate_all.sum(1).mean()), flush=True)
if args.shuffle_gate:
    gate_all = gate_all[torch.randperm(len(gate_all), generator=torch.Generator().manual_seed(0))]

gal_ds = loaders["gallery"].dataset
nq = len(qP)
base_scores, cand = [], []
for i in range(nq):
    s = score(qE[i], qV[i], gE, gV).numpy()
    junk = (gP == qP[i]) & (gC == qC[i])
    s[junk] = -np.inf
    base_scores.append(s)
    cand.append(np.argsort(-s)[: args.topk])


class Pairs(torch.utils.data.Dataset):
    def __init__(self, cand):
        self.items = [(qi, gi) for qi, c in enumerate(cand) for gi in c]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        qi, gi = self.items[k]
        d = gal_ds[int(gi)]
        d["qi"] = qi
        d["gi"] = int(gi)
        return d


pair_loader = torch.utils.data.DataLoader(Pairs(cand), batch_size=args.batch_size, shuffle=False,
                                          num_workers=args.workers)
new_emb, new_vis = {}, {}
with torch.inference_mode():
    for b, data in enumerate(pair_loader):
        qi, gi = data.pop("qi"), data.pop("gi")
        emb, vis, _ = forward(data, gate=gate_all[qi])
        for k in range(len(qi)):
            new_emb[(int(qi[k]), int(gi[k]))] = emb[k].cpu()
            new_vis[(int(qi[k]), int(gi[k]))] = vis[k].cpu()
        if b % 50 == 0:
            print("re-encode batch", b, "/", len(pair_loader), flush=True)

rows = []
for i in range(nq):
    s, c = base_scores[i], cand[i]
    valid = np.isfinite(s)
    same = (gP == qP[i]) & valid
    base_order = np.argsort(-s)
    base_order = base_order[np.isfinite(s[base_order])]
    fg = torch.stack([new_emb[(i, int(j))] for j in c])
    vg = torch.stack([new_vis[(i, int(j))] for j in c])
    s_new = score(qE[i], qV[i], fg, vg).numpy()
    if gate_all[i].sum() < args.min_groups:
        s_new = s[c]  # fallback: keep the base scores
    res = {"qvis": int(qV[i, 1:].sum()), "ngroups": int(gate_all[i].sum())}
    for name, sc in (("base", s[c]), ("qc", s_new), ("fuse", 0.5 * (s[c] + s_new))):
        top = c[np.argsort(-sc)]
        order = np.concatenate([top, base_order[~np.isin(base_order, top)]])
        r = ap_r1(order, same)
        if r is None:
            break
        res[f"{name}_ap"], res[f"{name}_r1"] = r
    else:
        rows.append(res)

summary = {"n": len(rows), "topk": args.topk, "erase": args.erase, "dilate": args.dilate, "dataset": args.dataset, "checkpoint": args.checkpoint,
           "min_groups": args.min_groups, "prompt_gate": not args.no_prompt_gate}
for name in ("base", "qc", "fuse"):
    summary[name] = {"rank1": float(np.mean([r[f"{name}_r1"] for r in rows])),
                     "mAP": float(np.mean([r[f"{name}_ap"] for r in rows]))}
by = {}
for b in sorted({r["qvis"] for r in rows}):
    m = [r for r in rows if r["qvis"] == b]
    by[f"qvis{b}"] = {"n": len(m), **{f"{name}_r1": float(np.mean([r[f"{name}_r1"] for r in m]))
                                      for name in ("base", "qc", "fuse")}}
summary["by_qvis"] = by
summary["per_query"] = {k: [r[k] for r in rows] for k in rows[0]}
summary["shuffle_gate"] = args.shuffle_gate
out_path.write_text(json.dumps(summary, indent=1))
print(json.dumps({k: summary[k] for k in ("n", "base", "qc", "fuse")}), flush=True)
