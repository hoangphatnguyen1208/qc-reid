"""Evaluate seeded query-prompt corruptions on Market-1501."""
from collections import defaultdict
import json

import numpy as np
import torch

from .experiment import Experiment, arguments
from .evaluate import evaluate, summarize


@torch.inference_mode()
def original_features(exp, loader):
    columns = [[], [], [], []]
    for data in loader:
        images, masks, prompts, keypoints, ids, cams = exp.engine.parse_data_for_eval(data)
        out = exp.model(images.cuda(), target_masks=masks.cuda() if masks is not None else None,
                        prompt_masks=prompts.cuda(), keypoints_xyc=keypoints, cam_label=cams)
        features, visible, _, _ = exp.embeddings(out, exp.cfg.model.kpr.test_embeddings)
        for column, batch in zip(columns, (features, visible, ids, cams)):
            column.append(torch.as_tensor(batch).cpu())
    return tuple(torch.cat(column) for column in columns)


def main():
    args = arguments(__doc__, evaluation=True)
    exp = Experiment(args)
    engine, cfg, model, query = exp.engine, exp.cfg, exp.model, exp.query
    # The archived pilot subset selection is unavailable; evaluate the full split.
    exp.verify_renderer()
    saved = torch.load(args.pqer_weights, map_location="cpu")
    exp.refiner.load_state_dict(saved["model"], strict=True)
    exp.refiner.eval()
    if args.features_cache:
        cache = torch.load(args.features_cache, map_location="cpu")
        gallery, base_query = cache["gallery"], cache["query"]
    else:
        gallery = original_features(exp, exp.gallery)
        base_query = original_features(exp, query)
    assert cfg.test.dist_metric == "euclidean" and cfg.test.normalize_feature
    assert engine.dist_combine_strat == "mean"

    conditions = [("jitter", seed) for seed in (101, 102, 103)] + [
        ("mixed", seed) for seed in (101, 102, 103)] + [("block", 101), ("no-positive", 101)]
    generators = {condition: torch.Generator().manual_seed(condition[1]) for condition in conditions}
    collected = defaultdict(lambda: ([], []))
    ids_seen, cams_seen = [], []
    movement = defaultdict(lambda: np.zeros(4))

    def run_forward(data, images, masks, keypoints, cams, points, confidence, quality, label):
        prompts = exp.render(data, points, confidence, quality)
        features, visible, _, _ = exp.embeddings(
            model(images.cuda(), target_masks=masks.cuda() if masks is not None else None,
                  prompt_masks=prompts.cuda(), keypoints_xyc=keypoints, cam_label=cams),
            cfg.model.kpr.test_embeddings)
        collected[label][0].append(features.cpu())
        collected[label][1].append(visible.cpu())

    @torch.inference_mode()
    def extract_variants():
        for index, data in enumerate(query):
            images, masks, _, keypoints, pids, cams = engine.parse_data_for_eval(data)
            ids_seen.extend(pids)
            cams_seen.extend(cams)
            reference = data["keypoints_xyc"].cuda().double()[..., :2] / exp.scale
            points, confidence, valid = exp.inputs(data)
            supervised = valid & (confidence >= .7)
            for kind, seed in conditions:
                generator = generators[kind, seed]
                moved = torch.zeros_like(valid)
                changed = points
                observed = valid
                if kind in {"jitter", "mixed"}:
                    changed, moved = exp.corrupt(points, valid, generator, .05 if kind == "jitter" else .03, False)
                if kind == "mixed":
                    observed = valid & (torch.rand(valid.shape, generator=generator).cuda() >= .2)
                elif kind == "block":
                    upper = torch.rand(len(points), 1, generator=generator).cuda() < .5
                    observed = valid & ((points[...,1] < .5) != upper)
                elif kind == "no-positive":
                    observed = torch.zeros_like(valid)
                weight = (observed | ~valid).float()
                precise = torch.where(moved[...,None], changed.double(), reference)
                run_forward(data, images, masks, keypoints, cams, precise, confidence, weight, (kind, seed, "kpr"))
                if kind == "no-positive":
                    continue
                corrected, quality = exp.predict(data, changed, confidence, observed)
                kept = supervised & observed & moved
                clean_kept = supervised & observed & ~moved
                before = torch.linalg.vector_norm(changed - points, dim=-1)
                after = torch.linalg.vector_norm(corrected - points, dim=-1)
                movement[kind, seed] += [before[kept].sum().item(), after[kept].sum().item(),
                                         kept.sum().item(), after[clean_kept].sum().item() / max(clean_kept.sum().item(), 1)]
                run_forward(data, images, masks, keypoints, cams, corrected, confidence,
                            quality * weight, (kind, seed, "pqer"))
            if index % 10 == 0:
                print("DIRECTION_QUERY_BATCH", index, len(query), flush=True)

    extract_variants()
    ids, cams = torch.as_tensor(ids_seen), torch.as_tensor(cams_seen)
    assert torch.equal(ids, base_query[2]) and torch.equal(cams, base_query[3])
    score = lambda q: evaluate(q, gallery, ("mean",), True, "euclidean")["mean"]
    original = score(base_query)
    assert abs(original[:, 0].mean() - .89580635) < .0002
    report = {"original": summarize(original, original, ids), "conditions": {}}
    for kind, seed in conditions:
        conditions_report = {}
        baseline = None
        for name in ("kpr", "pqer"):
            label = (kind, seed, name)
            if label not in collected:
                continue
            f, v = [torch.cat(rows) for rows in collected.pop(label)]
            values = score((f, v, ids, cams))
            if name == "kpr":
                baseline = values
            conditions_report[name] = summarize(values, baseline if name == "pqer" else original, ids)
        before, after, count, _ = movement[kind, seed]
        if count:
            conditions_report["moved_keypoint_error"] = {"points": int(count), "before": before / count, "after": after / count}
        report["conditions"][f"{kind}:{seed}"] = conditions_report
        (args.out_dir / "prompt-directions.json").write_bytes(json.dumps(report, indent=2).encode())
        print("DIRECTION_RESULT", kind, seed, json.dumps(conditions_report), flush=True)


if __name__ == "__main__":
    main()
