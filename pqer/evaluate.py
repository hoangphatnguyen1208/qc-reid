import numpy as np
import torch
from torch.nn import functional as F

def evaluate(query, gallery, methods, normalize, metric):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    qf, qv, qids, qc = [torch.as_tensor(x, device=device) for x in query]
    gf, gv, gids, gc = [torch.as_tensor(x, device=device) for x in gallery]
    assert qv.dtype == gv.dtype == torch.bool
    if normalize:
        qf, gf = F.normalize(qf, dim=-1), F.normalize(gf, dim=-1)
    results = {method: [] for method in methods}
    for start in range(0, len(qf), 64):
        batch = slice(start, start + 64)
        q = qf[batch]
        dot = torch.einsum("qpd,gpd->pqg", q, gf)
        dist = (q.square().sum(-1).T[:, :, None] - 2 * dot +
                gf.square().sum(-1).T[:, None]).clamp_min(0).sqrt() if metric == "euclidean" else 1 - dot
        valid = qv[batch].T[:, :, None] & gv.T[:, None, :]
        count = valid.sum(0)
        mean = (dist * valid).sum(0) / count.clamp_min(1)
        matches = qids[batch, None] == gids
        excluded = matches & (qc[batch, None] == gc)
        positives = matches & ~excluded
        assert positives.any(1).all()
        positions = torch.arange(1, len(gf) + 1, device=device)
        for method in methods:
            if method == "max":
                score = dist.masked_fill(~valid, -1).amax(0)
            elif method == "foreground":
                score = dist[0].masked_fill(~valid[0], 1e4)
            elif method == "foreground-blend":
                score = torch.where(valid[0], (mean + dist[0]) * .5, mean)
            elif method == "coverage-penalty":
                score = mean + .05 * (1 - count / q.shape[1])
            else:
                assert method == "mean"
                score = mean
            score = score.masked_fill(count == 0, 1e4)
            ranked = score.masked_fill(excluded, float("inf")).argsort(1)
            relevant = positives.gather(1, ranked)
            ap = ((relevant.cumsum(1) / positions) * relevant).sum(1) / relevant.sum(1)
            results[method].append(torch.stack((ap, relevant[:, 0]), 1).cpu().numpy())
    return {m: np.concatenate(rows) for m, rows in results.items()}

def summarize(values, reference, ids):
    unique, indices = np.unique(np.asarray(ids), return_inverse=True)
    delta = (values - reference)[:, 0]
    totals = np.bincount(indices, weights=delta)
    counts = np.bincount(indices)
    draws = np.random.default_rng(2026).integers(len(unique), size=(4000, len(unique)))
    bootstrap = totals[draws].sum(1) / counts[draws].sum(1)
    return {"mAP": float(values[:,0].mean()), "rank1": float(values[:,1].mean()),
            "delta_mAP": float(delta.mean()), "ci95": np.quantile(bootstrap, [.025,.975]).tolist()}
