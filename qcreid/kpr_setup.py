"""Build a released KPR checkpoint and its query/gallery loaders; optionally save the test features.

Usage: python kpr_setup.py KPR_REPO DATA_ROOT CKPT OUT.pt --dataset occluded_reid [--cpu] [--setup-only]
"""
import argparse
import glob as _glob
import os
import sys
import tempfile
from pathlib import Path

import torch
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("data_root")
ap.add_argument("checkpoint")
ap.add_argument("out")
ap.add_argument("--dataset", default="occluded_reid", choices=["occluded_reid", "market1501", "occluded_duke"])
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--workers", type=int, default=0)
ap.add_argument("--setup-only", action="store_true", help="build model and loaders only (when imported)")
args = ap.parse_args()

repo = Path(args.repo).resolve()
args.checkpoint = str(Path(args.checkpoint).resolve())
sys.path.insert(0, str(repo))
os.chdir(repo)
torch.set_num_threads(max(1, os.cpu_count() or 1))

from torchreid.data.datasets.image import occluded_reid  # noqa: E402

# Patches applied in memory only (upstream code is not modified):
# the parser splits paths on "/", but glob returns backslashes on Windows;
_orig_glob = _glob.glob
occluded_reid.glob = type(sys)("glob_posix")
occluded_reid.glob.glob = lambda pattern: [p.replace("\\", "/") for p in _orig_glob(pattern)]
# Occluded-REID has no train split, and the released model uses six camera embeddings.
occluded_reid.OccludedReID.train_dir = "whole_body_images"
occluded_reid.OccludedReID.cam_num = 6

from torchreid.scripts import builder  # noqa: E402
from torchreid.scripts.builder import build_config, build_torchreid_model_engine  # noqa: E402
from torchreid.utils.tools import extract_test_embeddings  # noqa: E402

_orig_dm = builder.build_datamanager


def _datamanager(cfg):
    dm = _orig_dm(cfg)
    dm._num_train_pids = N_CLS  # classifier size of the checkpoint
    return dm


builder.build_datamanager = _datamanager

base = yaml.safe_load((repo / "configs/kpr/imagenet/kpr_market_test.yaml").read_text())
base["data"].update(sources=[args.dataset], targets=[args.dataset], root=str(Path(args.data_root).resolve()),
                    workers=args.workers, transforms=[], save_dir=str(Path(tempfile.gettempdir()) / "kpr-local"))
base["model"].update(load_weights=args.checkpoint, load_config=True, pretrained=False, save_model_flag=False)
base["test"].update(visrank=False, rerank=False, batch_size=16, vis_embedding_projection=False)
# Restore what load_config does not: input normalization and SOLIDER/backbone sub-configs.
saved = torch.load(args.checkpoint, map_location="cpu")
if "config" in saved:
    sc = saved["config"]
    base["data"].update(norm_mean=list(sc.data.norm_mean), norm_std=list(sc.data.norm_std))
    for k in ("solider", "promptable_trans"):
        if k in sc.model:
            base["model"][k] = {a: (list(b) if isinstance(b, tuple) else b)
                                for a, b in sc.model[k].items() if not hasattr(b, "items")}
N_CLS = next(v.shape[0] for k, v in saved["state_dict"].items()
             if k.endswith("global_identity_classifier.classifier.weight"))
base["project"] = {"name": "qc-local", "job_id": os.getpid(),
                   "logger": {"use_wandb": False, "use_tensorboard": False, "matplotlib_show": False}}
cfg_file = Path(tempfile.gettempdir()) / f"kpr-local-{os.getpid()}.yaml"
cfg_file.write_text(yaml.safe_dump(base, sort_keys=False))

cfg = build_config(config_path=str(cfg_file))
cfg.use_gpu = torch.cuda.is_available() and not args.cpu
engine, model = build_torchreid_model_engine(cfg)
# On GPU the builder wraps the model in DataParallel; load into the bare module.
res = getattr(model, "module", model).load_state_dict(
    {k.removeprefix("module."): v for k, v in saved["state_dict"].items()}, strict=False)
assert not res.missing_keys, res.missing_keys[:10]
del saved
model.eval().requires_grad_(False)
assert (cfg.data.height, cfg.data.width) == (384, 128)
print("device", "cuda" if cfg.use_gpu else "cpu", "| classes", N_CLS, "| norm", base["data"]["norm_mean"], flush=True)


def make_loader(loader, mode, min_pid):
    """Fixed-order loader without junk identities (Market-1501 also drops its distractors, pid 0)."""
    ds = loader.dataset
    idx = [i for i, s in enumerate(ds.data(mode)) if s["pid"] >= min_pid]
    return torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=args.batch_size,
                                       shuffle=False, num_workers=args.workers)


split = engine.test_loader[args.dataset]
min_pid = 1 if args.dataset == "market1501" else 0
loaders = {name: make_loader(split[name], name, min_pid) for name in ("query", "gallery")}


@torch.inference_mode()
def collect(loader):
    cols = [[], [], [], []]
    for i, data in enumerate(loader):
        images, masks, prompts, keypoints, pids, cams = engine.parse_data_for_eval(data)
        emb, vis, _, _ = extract_test_embeddings(
            model(images, target_masks=masks, prompt_masks=prompts, keypoints_xyc=keypoints, cam_label=cams),
            cfg.model.kpr.test_embeddings)
        for c, v in zip(cols, (emb, vis, pids, cams)):
            c.append(torch.as_tensor(v).cpu())
        if i % 10 == 0:
            print("batch", i, "/", len(loader), flush=True)
    return [torch.cat(c) for c in cols]


if not args.setup_only:
    torch.save({name: collect(loader) for name, loader in loaders.items()}, args.out)
    print("saved", args.out, flush=True)
