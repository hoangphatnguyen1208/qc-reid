"""Check that the CPU features reproduce the published Stage-1 numbers (Rank-1 / mAP)."""
import numpy as np
import qc_demo_core as core

r1, aps = [], []
for i in range(len(core.Q["P"])):
    s = core.score(core.Q["E"][i], core.Q["V"][i], core.G["E"], core.G["V"]).numpy()
    s[(core.G["P"] == core.Q["P"][i]) & (core.G["C"] == core.Q["C"][i])] = -np.inf
    o = np.argsort(-s)
    o = o[np.isfinite(s[o])]
    hit = core.G["P"][o] == core.Q["P"][i]
    pos = np.flatnonzero(hit)
    r1.append(hit[0]); aps.append(np.mean((np.arange(len(pos)) + 1) / (pos + 1)))
print(f"STAGE1 Rank-1 {100*np.mean(r1):.2f}  mAP {100*np.mean(aps):.2f}  (cluster: 84.80 / 82.56)")
