"""Shared frozen KPR setup, corruption and prompt rendering."""
import argparse
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from .model import PromptRefiner


def arguments(description, evaluation=False):
    parser = argparse.ArgumentParser(description=description)
    for name in ("kpr-repo", "data-root", "checkpoint", "out-dir"):
        parser.add_argument("--" + name, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--workers", type=int, default=2)
    if evaluation:
        parser.add_argument("--pqer-weights", type=Path, required=True)
        parser.add_argument("--features-cache", type=Path)
    return parser.parse_args()


class Experiment:
    def __init__(self, args):
        if not torch.cuda.is_available():
            raise RuntimeError("The Market-1501 experiment requires CUDA.")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(args.kpr_repo))
        from torchreid.scripts.builder import build_config, build_torchreid_model_engine
        from torchreid.utils.tools import extract_test_embeddings
        from yacs.config import CfgNode

        self.embeddings = extract_test_embeddings
        args.out_dir.mkdir(parents=True, exist_ok=True)
        cfg = build_config(
            config_path=str(args.kpr_repo / "configs/kpr/imagenet/kpr_market_test.yaml"),
            config=CfgNode({
                "use_gpu": True,
                "model": {"load_weights": str(args.checkpoint)},
                "data": {"root": str(args.data_root), "workers": args.workers,
                         "transforms": [], "save_dir": str(args.out_dir / "kpr")},
                "test": {"visrank": False, "vis_embedding_projection": False},
                "project": {"logger": {"use_wandb": False, "use_tensorboard": False,
                                       "matplotlib_show": False}},
            }),
        )
        self.engine, self.model = build_torchreid_model_engine(cfg)
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        actual = getattr(self.model, "module", self.model)
        actual.load_state_dict({k.removeprefix("module."): v for k, v in checkpoint["state_dict"].items()})
        self.model.eval().requires_grad_(False)
        assert (cfg.data.height, cfg.data.width) == (384, 128)
        assert cfg.model.kpr.keypoints.prompt_preprocess == "cck6"
        assert cfg.model.kpr.keypoints.prompt_masks == "keypoints_gaussian"
        self.cfg = cfg
        loaders = self.engine.test_loader["market1501"]
        self.query, self.gallery = loaders["query"], loaders["gallery"]
        self.refiner = PromptRefiner().cuda()
        self.scale = torch.tensor([cfg.data.width, cfg.data.height], device="cuda")
        self.types_by_joint = torch.arange(17, device="cuda")
        self.adjacency = torch.zeros(17, 17, dtype=torch.bool, device="cuda")
        for a, b in [(0,1),(0,2),(1,3),(2,4),(3,5),(4,6),(5,6),(5,7),(7,9),(6,8),
                     (8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]:
            self.adjacency[a,b] = self.adjacency[b,a] = True

    def inputs(self, data):
        landmarks = data["keypoints_xyc"].cuda().float()
        confidence = landmarks[...,2]
        points = landmarks[...,:2] / self.scale
        return points, confidence, confidence.gt(self.cfg.model.kpr.keypoints.vis_thresh)

    def corrupt(self, points, valid, generator, sigma, training):
        moved = (torch.rand(valid.shape, generator=generator).cuda() < 0.5) & valid
        if training:
            moved &= (torch.rand((len(points), 1), generator=generator).cuda() < 0.5)
            sigma = torch.tensor([0.01, 0.03, 0.05])[torch.randint(3,(len(points),1,1),generator=generator)].cuda()
        displacement = torch.randn(points.shape, generator=generator).cuda() * sigma
        changed = ((points + displacement * moved.unsqueeze(-1)) * self.scale).minimum(self.scale - 1).clamp_min(0) / self.scale
        return changed, moved

    def predict(self, data, points, confidence, valid):
        return self.refiner(data["image"].cuda(), points, confidence, valid, self.types_by_joint.expand_as(valid),
                       torch.ones_like(valid), self.adjacency.expand(len(points), -1, -1))

    def render(self, data, points, confidence, quality, pixel_coordinates=False):
        original = data["prompt_masks"]
        pixel = (points if pixel_coordinates else points * self.scale).cpu().double().numpy()
        confidence = confidence.cpu().numpy()
        quality = quality.cpu().numpy()
        masks = []
        size = (self.cfg.data.width, self.cfg.data.height)
        for index, coords in enumerate(pixel):
            keypoints = np.column_stack((coords, confidence[index]))
            heatmaps = self.query.dataset.keypoints_to_prompt_masks(keypoints, size, size)
            heatmaps *= quality[index, :, None, None]
            parts = self.query.dataset.prompt_preprocess[0].apply_to_mask(torch.from_numpy(heatmaps))
            masks.append(self.query.dataset.prompt_preprocess[1].apply_to_mask(torch.cat((original[index, 1:2], parts))))
        return torch.stack(masks)

    @torch.no_grad()
    def verify_renderer(self):
        for data in islice(self.query, 16):
            # Use original float64 coordinates for exact pixel discretization.
            landmarks = data["keypoints_xyc"].cuda().double()
            rendered = self.render(data, landmarks[..., :2], landmarks[..., 2],
                              torch.ones_like(landmarks[..., 2]), pixel_coordinates=True)
            torch.testing.assert_close(rendered, data["prompt_masks"], atol=1e-6, rtol=0)
        print("RENDERER_PARITY_PASSED", flush=True)
