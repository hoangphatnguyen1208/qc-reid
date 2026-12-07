"""Build released KPR checkpoints and extract query and gallery features."""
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
ap.add_argument("--limit", type=int, default=0, help="debug: stop after N batches per split")
ap.add_argument("--dataset", default="occluded_reid", choices=["occluded_reid", "market1501", "occluded_duke"])
ap.add_argument("--cap", type=int, default=0,
                help="keep at most N images per identity in gallery/train (query kept whole); 0 = all")
ap.add_argument("--with-train", action="store_true", help="also extract the train split")
ap.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--workers", type=int, default=0)
ap.add_argument("--setup-only", action="store_true", help="build model and loaders only (for import)")
ap.add_argument("--no-sie", action="store_true", help="inference without the SIE camera embedding")
ap.add_argument("--sie-mean", action="store_true",
                help="inference with the mean of the learned camera embeddings (camera-agnostic SIE)")
args = ap.parse_args()

repo = Path(args.repo).resolve()
args.data_root = str(Path(args.data_root).resolve())
args.checkpoint = str(Path(args.checkpoint).resolve())
args.out = str(Path(args.out).resolve())
sys.path.insert(0, str(repo))
os.chdir(repo)
torch.set_num_threads(max(1, os.cpu_count() or 1))

from torchreid.data.datasets.image import occluded_reid  # noqa: E402

# The dataset parser splits paths on "/"; glob returns backslashes on Windows.
_orig_glob = _glob.glob
occluded_reid.glob = type(sys)("glob_posix")
occluded_reid.glob.glob = lambda pattern: [p.replace("\\", "/") for p in _orig_glob(pattern)]
# Occluded-ReID has no train split; the data manager only needs the attribute to exist.
occluded_reid.OccludedReID.train_dir = "whole_body_images"
# Match the six camera embeddings used during training.
occluded_reid.OccludedReID.cam_num = 6

if args.no_sie:
    from torchreid.models import promptable_transformer_backbone as _ptb  # noqa: E402
    _ptb.PromptableTransformerBackbone._cam_embed = lambda self, x, c, v: x
    print("SIE camera embedding disabled", flush=True)
if args.sie_mean:
    from torchreid.models import promptable_transformer_backbone as _ptb  # noqa: E402

    def _mean_cam_embed(self, x, c, v):
        if self.sie_embed is None:
            return x
        e = self.sie_xishu * self.sie_embed.mean(0)
        return x + (e.view(1, 1, 1, -1) if x.dim() == 4 else e.view(1, 1, -1))
    _ptb.PromptableTransformerBackbone._cam_embed = _mean_cam_embed
    print("SIE camera embedding replaced by its mean", flush=True)
from torchreid.scripts import builder  # noqa: E402
from torchreid.scripts.builder import build_config, build_torchreid_model_engine  # noqa: E402

_orig_dm = builder.build_datamanager


def _market_shaped_datamanager(cfg):
    dm = _orig_dm(cfg)
    dm._num_train_pids = N_CLS  # identities of the checkpoint's training set (classifier size)
    return dm


builder.build_datamanager = _market_shaped_datamanager
from torchreid.utils.tools import extract_test_embeddings  # noqa: E402

base = yaml.safe_load((repo / "configs/kpr/imagenet/kpr_market_test.yaml").read_text())
base["data"].update(sources=[args.dataset], targets=[args.dataset],
                    root=str(Path(args.data_root).resolve()), workers=args.workers, transforms=[],
                    save_dir=str(Path(tempfile.gettempdir()) / "kpr-local"))
base["model"].update(load_weights=str(Path(args.checkpoint).resolve()), load_config=True,
                     pretrained=False, save_model_flag=False)
base["test"].update(visrank=False, rerank=False, batch_size=16, vis_embedding_projection=False)
# input normalization is not part of model.kpr: take it from the checkpoint (SOLIDER uses 0.5/0.5)
_saved = torch.load(args.checkpoint, map_location="cpu")
if "config" in _saved:
    _sc = _saved["config"]
    base["data"].update(norm_mean=list(_sc.data.norm_mean), norm_std=list(_sc.data.norm_std))
    # model sub-configs that load_config does not restore (e.g. SOLIDER semantic_weight)
    for _k in ("solider", "promptable_trans"):
        if _k in _sc.model:
            base["model"][_k] = {a: (list(b) if isinstance(b, tuple) else b)
                                 for a, b in _sc.model[_k].items() if not hasattr(b, "items")}
N_CLS = next(v.shape[0] for k, v in _saved["state_dict"].items() if k.endswith("global_identity_classifier.classifier.weight"))
print("checkpoint classes", N_CLS, flush=True)
del _saved
print("norm", base["data"]["norm_mean"], flush=True)
base["project"] = {"name": "openset-local", "job_id": os.getpid(),
                   "logger": {"use_wandb": False, "use_tensorboard": False, "matplotlib_show": False}}
cfg_file = Path(tempfile.gettempdir()) / f"kpr-local-{os.getpid()}.yaml"
cfg_file.write_text(yaml.safe_dump(base, sort_keys=False))

cfg = build_config(config_path=str(cfg_file))
cfg.use_gpu = torch.cuda.is_available() and not args.cpu
print("device", "cuda" if cfg.use_gpu else "cpu", flush=True)
engine, model = build_torchreid_model_engine(cfg)
ckpt = torch.load(args.checkpoint, map_location="cpu")
# On GPU the builder wraps the model in DataParallel; load into the bare module either way.
res = getattr(model, "module", model).load_state_dict(
    {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}, strict=False)
print("missing", len(res.missing_keys), "unexpected", len(res.unexpected_keys), flush=True)
assert len(res.missing_keys) == 0, res.missing_keys[:10]
del ckpt
model.eval().requires_grad_(False)
assert (cfg.data.height, cfg.data.width) == (384, 128)
print("test_embeddings", list(cfg.model.kpr.test_embeddings), flush=True)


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
        if args.limit and i + 1 >= args.limit:
            break
    return [torch.cat(c) for c in cols]


import numpy as np  # noqa: E402


def capped_loader(loader, mode, cap, drop_background):
    """DataLoader over a fixed subset: at most `cap` images per identity (seeded), in file order."""
    ds = loader.dataset
    pids = np.array([s["pid"] for s in ds.data(mode)])
    keep = pids >= (1 if drop_background else 0)
    if cap > 0:
        rng = np.random.default_rng(0)
        chosen = np.zeros(len(pids), bool)
        for p in np.unique(pids[keep]):
            idx = np.flatnonzero(keep & (pids == p))
            chosen[rng.permutation(idx)[:cap]] = True
        keep = chosen
    idx = np.flatnonzero(keep).tolist()
    print(mode, "keeping", len(idx), "of", len(pids), flush=True)
    return torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=args.batch_size,
                                       shuffle=False, num_workers=args.workers)


split = engine.test_loader[args.dataset]
loaders = {"query": capped_loader(split["query"], "query", 0, args.dataset == "market1501"),
           "gallery": capped_loader(split["gallery"], "gallery", args.cap, args.dataset == "market1501")}


def _run():
    if args.with_train:
        loaders["train"] = capped_loader(engine.train_loader, "train", args.cap, False)
    features = {name: collect(loader) for name, loader in loaders.items()}
    for name, rows in features.items():
        print(name, tuple(rows[0].shape), "visible dtype", rows[1].dtype, flush=True)
    tmp = Path(args.out).with_suffix(".partial")
    torch.save(features, tmp)
    tmp.replace(args.out)
    print("saved", args.out, flush=True)


if not args.setup_only:
    _run()
