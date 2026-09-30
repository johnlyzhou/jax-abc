"""Inspect one batch from the native ABC training loader."""

import argparse
from pathlib import Path

import torch
from abc_minimal.config import TrainConfig

from datasets.abc_utils import make_dataloaders
from utils import recursive_shape_print


def main():
    """Print sample shapes and prompts without loading a policy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=Path(__file__).resolve().parents[1] / "cache/testing")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    config = TrainConfig(
        cache_root=str(args.cache_root),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_steps=1,
    )
    torch.manual_seed(config.seed)
    train, _, _ = make_dataloaders(config)
    for batch, prompts in train:
        recursive_shape_print(batch, base_name="Batch")
        print("Prompts:", prompts)


if __name__ == "__main__":
    main()
