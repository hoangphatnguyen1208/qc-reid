"""Train Stage A and measure the clean and diagnostic query conditions."""
import json
import types

import numpy as np
import torch

from .experiment import Experiment, arguments
from .model import supervision_loss


def main():
    args = arguments(__doc__)
    exp = Experiment(args)
    engine, cfg = exp.engine, exp.cfg
    query, gallery = exp.query, exp.gallery
    refiner = exp.refiner
    optimizer = torch.optim.AdamW(refiner.parameters(), lr=0.001, weight_decay=0.0001)
    rng = np.random.default_rng(42)
    holdout = set(rng.choice(np.unique([row["pid"] for row in engine.train_loader.dataset.train]), 100, replace=False).tolist())

    def train():
        generator = torch.Generator().manual_seed(42)
        for epoch in range(1, 4):
            refiner.train()
            history = []
            for data in engine.train_loader:
                points, confidence, valid = exp.inputs(data)
                fit = torch.tensor([int(pid) not in holdout for pid in data["pid"]], device="cuda")
                supervised = valid & (confidence >= 0.7) & fit[:, None]
                if not supervised.any():
                    continue
                changed, _ = exp.corrupt(points, valid, generator, None, True)
                corrected, quality = exp.predict(data, changed, confidence, valid)
                offset, reliability = supervision_loss(corrected, quality, points, supervised)
                loss = offset + reliability
                assert torch.isfinite(loss)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append(float(loss.detach()))
            print("STAGE_A", epoch, len(history), float(np.mean(history)), flush=True)
            torch.save({"model": refiner.state_dict(), "optimizer": optimizer.state_dict(),
                        "epoch": epoch}, args.out_dir / "pqer-latest.pt")

    condition = "original"
    seed = 101
    gallery_features = None

    @torch.no_grad()
    def extract(self, loader):
        nonlocal gallery_features
        if loader is gallery and gallery_features is not None:
            return gallery_features
        feature_batches, visibility_batches, ids, cameras = [], [], [], []
        generator = torch.Generator().manual_seed(seed)
        for data in loader:
            images, masks, prompts, keypoints, pids, camids = self.parse_data_for_eval(data)
            assert prompts is not None
            if loader is query and condition != "original":
                landmarks = data["keypoints_xyc"].cuda().double()
                original_points = landmarks[..., :2] / exp.scale
                points, confidence, valid = exp.inputs(data)
                if condition != "pqer-original":
                    points, moved = exp.corrupt(points, valid, generator, 0.03, False)
                    original_points = torch.where(moved[...,None], points.double(), original_points)
                quality = torch.ones_like(confidence)
                if condition == "oracle-drop":
                    quality = (~moved).float()
                elif condition.startswith("pqer"):
                    corrected, predicted = exp.predict(data, points, confidence, valid)
                    if condition != "pqer-confidence":
                        original_points = corrected
                    if condition != "pqer-offset":
                        quality = predicted
                prompts = exp.render(data, original_points, confidence, quality)
            self.writer.test_batch_timer.start()
            features, visible, _, _ = exp.embeddings(
                self.model(images.cuda(), target_masks=masks.cuda() if masks is not None else None,
                           prompt_masks=prompts.cuda(), keypoints_xyc=keypoints, cam_label=camids),
                cfg.model.kpr.test_embeddings)
            self.writer.test_batch_timer.stop()
            feature_batches.append(features.cpu())
            visibility_batches.append(visible.cpu())
            ids.extend(pids)
            cameras.extend(camids)
        features = torch.cat(feature_batches)
        result = features, np.asarray(ids), np.asarray(cameras), torch.cat(visibility_batches), torch.empty(len(ids),0), None, {}
        if loader is gallery:
            gallery_features = result
        return result

    engine._feature_extraction = types.MethodType(extract, engine)
    exp.verify_renderer()
    results = []
    for condition in ("original", "noise", "oracle-drop", "train", "pqer-confidence",
                      "pqer-offset", "pqer-full", "pqer-original"):
        if condition == "train":
            train()
            refiner.eval()
            continue
        cmc, mean_ap, _, _ = engine._evaluate(0, dataset_name="market1501", query_loader=query,
            gallery_loader=gallery, dist_metric=cfg.test.dist_metric, normalize_feature=cfg.test.normalize_feature,
            save_dir=str(args.out_dir), rerank=False)
        result = {"condition": condition, "mAP": float(mean_ap), "rank1": float(cmc[0]), "seed": seed}
        if condition == "original":
            assert abs(result["mAP"] - 0.89580635) < 0.003, result
            assert abs(result["rank1"] - 0.9587292) < 0.003, result
        results.append(result)
        (args.out_dir / "metrics.json").write_bytes(json.dumps(results, indent=2).encode())
        print("PQER_RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
