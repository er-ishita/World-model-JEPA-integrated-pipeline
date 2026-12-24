"""
VAE Dataset
===========
PyTorch Dataset that streams individual frames from saved rollout .npz files.

Design decisions:
  - Lazy loading: only loads a rollout file when a frame from it is requested.
    This keeps memory usage low (~64MB RAM vs ~10GB if all loaded at once).
  - Index mapping: at __init__ we build a flat list of (file_idx, frame_idx)
    pairs so the DataLoader can randomly sample any frame across all rollouts.
  - Augmentation: optional random horizontal flip — the paper doesn't use heavy
    augmentation, but a horizontal flip is safe for CarRacing (left-right symmetric).
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from typing import List, Tuple, Optional
import sys
sys.path.insert(0, str(Path(__file__).parent))
import config as cfg


class RolloutFrameDataset(Dataset):
    """
    Streams individual 64×64×3 frames from all rollout_*.npz files.

    Returns a float32 tensor of shape (3, 64, 64) with values in [0, 1].
    Channel-first ordering required by PyTorch Conv2d.
    """

    def __init__(self, rollout_dir: str, augment: bool = False):
        self.rollout_dir = rollout_dir
        self.augment     = augment

        # Find all rollout files, sorted for reproducibility
        self.files: List[str] = sorted([
            str(p) for p in Path(rollout_dir).glob("rollout_*.npz")
        ])
        if not self.files:
            raise FileNotFoundError(
                f"No rollout_*.npz files found in '{rollout_dir}'.\n"
                f"Run collect_data.py first."
            )

        # Build flat index: list of (file_idx, frame_idx) tuples
        # This avoids loading all data upfront — just peek at the shapes.
        self.index: List[Tuple[int, int]] = []
        self._lengths: List[int] = []

        for file_idx, fpath in enumerate(self.files):
            with np.load(fpath, mmap_mode="r") as data:
                n_frames = data["observations"].shape[0]
            self._lengths.append(n_frames)
            for frame_idx in range(n_frames):
                self.index.append((file_idx, frame_idx))

        # Cache: keep the most recently loaded file in memory to avoid
        # re-opening the same .npz on consecutive frame requests.
        self._cache_file_idx: Optional[int] = None
        self._cache_obs: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.index)

    def _load_file(self, file_idx: int) -> np.ndarray:
        """Load observations from file_idx into cache if not already loaded."""
        if self._cache_file_idx != file_idx:
            with np.load(self.files[file_idx]) as data:
                self._cache_obs = data["observations"].copy()  # (T,64,64,3) uint8
            self._cache_file_idx = file_idx
        return self._cache_obs

    def __getitem__(self, idx: int) -> torch.Tensor:
        file_idx, frame_idx = self.index[idx]
        obs = self._load_file(file_idx)[frame_idx]          # (64,64,3) uint8

        # uint8 [0,255] → float32 [0,1]
        frame = obs.astype(np.float32) / 255.0

        # HWC → CHW (PyTorch convention)
        frame = np.transpose(frame, (2, 0, 1))              # (3,64,64)

        tensor = torch.from_numpy(frame)

        # Augmentation: random horizontal flip (left-right symmetric track)
        if self.augment and torch.rand(1).item() < 0.5:
            tensor = torch.flip(tensor, dims=[2])

        return tensor

    def summary(self) -> None:
        total_frames = len(self.index)
        print(f"RolloutFrameDataset")
        print(f"  Rollout files : {len(self.files)}")
        print(f"  Total frames  : {total_frames:,}")
        print(f"  Avg ep length : {total_frames / len(self.files):.0f} steps")
        print(f"  Augmentation  : {self.augment}")


def make_dataloaders(rollout_dir: str,
                     batch_size: int  = cfg.VAE_BATCH_SIZE,
                     val_split: float = 0.1,
                     num_workers: int = 4,
                     augment: bool    = True
                     ) -> Tuple[DataLoader, DataLoader]:
    """
    Build train and validation DataLoaders from all rollout files.

    Args:
        rollout_dir : directory containing rollout_*.npz files
        batch_size  : frames per batch
        val_split   : fraction of frames held out for validation
        num_workers : DataLoader worker processes
        augment     : apply random horizontal flip to training set

    Returns:
        (train_loader, val_loader)
    """
    full_dataset = RolloutFrameDataset(rollout_dir, augment=False)
    full_dataset.summary()

    n_total = len(full_dataset)
    n_val   = int(n_total * val_split)
    n_train = n_total - n_val

    train_ds, val_ds = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    # Enable augmentation on train subset only
    if augment:
        train_ds.dataset.augment = True   # type: ignore

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    print(f"\n  Train frames  : {n_train:,}  ({len(train_loader)} batches)")
    print(f"  Val frames    : {n_val:,}  ({len(val_loader)} batches)")
    print(f"  Batch size    : {batch_size}")

    return train_loader, val_loader