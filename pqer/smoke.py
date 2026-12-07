import argparse
import ast
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
if __package__:
    from .model import PromptRefiner, supervision_loss
else:
    from model import PromptRefiner, supervision_loss


def check_refiner():
    torch.manual_seed(7)
    model = PromptRefiner()
    points = torch.rand(2, 17, 2) * 0.8 + 0.1
    valid = torch.ones(2, 17, dtype=torch.bool)
    valid[:, -1] = False
    adjacency = torch.eye(17, dtype=torch.bool).roll(1, dims=1).expand(2, -1, -1)
    corrected, reliability = model(
        torch.rand(2, 3, 96, 32), points, torch.full((2, 17), 0.9),
        valid, torch.arange(17).expand(2, -1), torch.ones_like(valid), adjacency,
    )
    torch.testing.assert_close(corrected, points)
    torch.testing.assert_close(reliability[valid], torch.full_like(reliability[valid], 0.95))
    assert (reliability[~valid] == 0).all()
    losses = supervision_loss(corrected, reliability, points + 0.02, valid)
    sum(losses).backward()
    for head in (model.offset, model.confidence):
        assert torch.isfinite(head.weight.grad).all() and head.weight.grad.norm() > 0
    print("CPU smoke check passed")


def check_tokenizer(repo):
    """Check forward parity and prompt gradients in an in-memory tokenizer copy."""
    source = repo / "torchreid/models/promptable_transformer_backbone.py"
    tree = ast.parse(source.read_text())
    method = next((node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == '_mask_embed'))

    def load(method):
        scope = {'torch': torch, 'F': F}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(source), 'exec'), scope)
        return scope['_mask_embed']
    original = load(method)
    for node in ast.walk(method):
        if isinstance(node, ast.If):
            node.body = [line for line in node.body if not (isinstance(line, ast.Assign) and any((isinstance(t, ast.Attribute) and t.attr == 'requires_grad' for t in line.targets)))]
    patched = load(method)

    class Tokenizer(nn.Module):

        def __init__(self):
            super().__init__()
            self.masks_prompting = True
            self.disable_inference_prompting = False
            self.pose_encoding_strategy = 'embed_heatmaps_patches'
            self.no_background_token = False
            self.masks_patch_embed = nn.Conv2d(8, 128, 4, stride=4)
            self.requires_grad_(False)
    torch.manual_seed(1)
    tokenizer = Tokenizer()
    h, w = (384, 128)
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    radius = w // 11
    base = (torch.exp(-((x - 43) ** 2 + (y - 71) ** 2) / (2 * ((2 * radius + 1) / 4) ** 2)) * ((x - 43).abs() <= radius) * ((y - 71).abs() <= radius)).float()[None, None]
    grid = torch.stack((2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1), dim=-1)[None]
    offset = nn.Linear(4, 2)
    quality = nn.Linear(4, 1)
    nn.init.zeros_(offset.weight)
    nn.init.zeros_(offset.bias)
    features = torch.ones(1, 4)

    def render(q, delta):
        part = F.grid_sample(base, grid - delta.view(1, 1, 1, 2), align_corners=True) * q.reshape(1, 1, 1, 1)
        negative = torch.zeros_like(part)
        parts = torch.cat([part] + [negative] * 5, dim=1)
        return torch.cat([negative, 1 - parts.sum(1, keepdim=True), parts], dim=1)
    baseline = torch.cat([torch.zeros_like(base), 1 - base, base] + [torch.zeros_like(base)] * 5, dim=1)
    identity = render(torch.ones(1), torch.zeros(1, 2))
    empty = torch.zeros(1, 128, h // 4, w // 4)
    assert torch.allclose(identity, baseline, atol=2e-05, rtol=0)
    assert torch.allclose(original(tokenizer, empty.clone(), baseline, (h, w)), patched(tokenizer, empty.clone(), identity, (h, w)), atol=2e-05, rtol=0)
    prompt = render(quality(features).sigmoid(), offset(features))
    try:
        original(tokenizer, empty.clone(), prompt, (h, w))
    except RuntimeError as exc:
        print('ORIGINAL_BLOCKS_BACKPROP', exc)
    else:
        raise AssertionError('Expected original to reject gradient-bearing prompt')
    tokens = patched(tokenizer, empty.clone(), prompt, (h, w))
    tokens.square().mean().backward()
    for name, head in [('offset', offset), ('confidence', quality)]:
        grad = head.weight.grad.norm().item()
        assert grad > 0
        print(name, grad)
    print('IDENTITY_MAX_ERROR', (identity - baseline).abs().max().item())


def main():
    parser = argparse.ArgumentParser(description="Check the refiner and optional KPR tokenizer on CPU.")
    parser.add_argument("--kpr-repo", type=Path, help="also run tokenizer parity and gradient checks")
    args = parser.parse_args()
    check_refiner()
    if args.kpr_repo:
        check_tokenizer(args.kpr_repo)


if __name__ == "__main__":
    main()
