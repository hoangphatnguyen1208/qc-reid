import math

import torch
import torch.nn.functional as F
from torch import nn


class PromptRefiner(nn.Module):
    """Predict local coordinate corrections and post-correction reliability."""

    def __init__(self, landmark_types=17, displacement_limit=0.10):
        super().__init__()
        self.displacement_limit = displacement_limit
        layers = []
        for channels_in, channels_out in [(3, 32), (32, 64), (64, 64)]:
            layers.extend([
                nn.Conv2d(channels_in, channels_out, 3, stride=2, padding=1),
                nn.GroupNorm(8, channels_out),
                nn.ReLU(),
            ])
        self.visual = nn.Sequential(*layers)
        self.edge = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32))
        self.landmark_type = nn.Embedding(landmark_types, 8)
        self.trunk = nn.Sequential(nn.Linear(109, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.offset = nn.Linear(128, 2)
        self.confidence = nn.Linear(128, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.confidence.weight)
        nn.init.constant_(self.confidence.bias, math.log(19))
        positions = torch.linspace(-0.05, 0.05, 3)
        y, x = torch.meshgrid(positions, positions, indexing="ij")
        self.register_buffer("local_grid", torch.stack((x, y), dim=-1).reshape(9, 2))

    def forward(self, images, points, confidence, valid, types, is_target, adjacency):
        """Points are [B,N,2] in [0,1]; adjacency [B,N,N] connects same-person joints."""
        sampling_grid = 2 * (points.unsqueeze(2) + self.local_grid) - 1
        sampled = F.grid_sample(self.visual(images), sampling_grid, align_corners=True)
        visual = sampled.mean(dim=-1).transpose(1, 2)

        offsets = points.unsqueeze(1) - points.unsqueeze(2)
        neighbor_conf = confidence[:, None, :, None].expand_as(offsets[..., :1])
        neighbor_valid = valid[:, None, :, None].expand_as(neighbor_conf)
        edges = self.edge(torch.cat((offsets, neighbor_conf, neighbor_valid.to(points.dtype)), dim=-1))
        connected = adjacency.bool() & valid[:, None, :] & valid[:, :, None]
        context = (edges * connected.unsqueeze(-1)).sum(dim=2)
        context = context / connected.sum(dim=2, keepdim=True).clamp_min(1)
        inputs = torch.cat((visual, context, points, confidence.unsqueeze(-1),
                            valid.unsqueeze(-1), self.landmark_type(types),
                            is_target.unsqueeze(-1)), dim=-1)
        hidden = self.trunk(inputs)
        direction = self.offset(hidden).tanh()
        delta = self.displacement_limit * direction / direction.norm(dim=-1, keepdim=True).clamp_min(1)
        corrected = torch.where(valid.unsqueeze(-1), (points + delta).clamp(0, 1), points)
        reliability = self.confidence(hidden).sigmoid().squeeze(-1) * valid
        return corrected, reliability


def supervision_loss(corrected, reliability, reference, supervised):
    """Use high-confidence pseudo-reference points selected by the caller."""
    count = supervised.sum().clamp_min(1)
    valid = supervised.unsqueeze(-1)
    error = torch.where(valid, corrected - reference, torch.zeros_like(corrected))
    offset = F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.01, reduction="none")
    target = torch.exp(-error.detach().square().sum(-1) / (2 * 0.03**2))
    quality = F.binary_cross_entropy(reliability, target, reduction="none")
    return offset.sum() / count, (quality * supervised).sum() / count
