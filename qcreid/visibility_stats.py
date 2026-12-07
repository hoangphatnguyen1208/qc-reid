"""Summarize body-part visibility in a KPR feature file."""

import argparse

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features")
    splits = torch.load(parser.parse_args().features, map_location="cpu")
    for split, (_, visible, _, _) in splits.items():
        parts = visible[:, 1:].bool()
        all_visible = 100 * parts.all(dim=1).float().mean().item()
        mean_parts = parts.sum(dim=1).float().mean().item()
        print(f"{split}: N={len(parts)}, all parts visible={all_visible:.2f}%, mean visible parts={mean_parts:.2f}")


if __name__ == "__main__":
    main()
