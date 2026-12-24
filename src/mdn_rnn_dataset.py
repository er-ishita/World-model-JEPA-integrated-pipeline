"""
MDN-RNN Dataset
===============
Loads sequences of (z_t, a_t, z_{t+1}) from VAE-encoded rollout files.

Two-stage pipeline:
  1. extract_latents.py  — runs all rollout frames through the trained VAE
                           encoder and saves (z, a, r, done) .npz files
  2. This dataset        — loads those latent sequences and slices them into
                           fixed-length chunks for BPTT training

Sequence format for training:
  Input  : z[0:T],   a[0:T]   — what the LSTM sees
  Target : z[1:T+1]           — what the MDN must predict (shifted by 1)

The SequenceDataset returns chunks of length seq_len + 1 so we can always
form (input[:-1], target[1:]) pairs inside the training loop.
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from typing import Tuple, List, Optional
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg


# ── Step 1: Extract latents from rollouts ─────────────────────────────────────

def extract_latents(rollout_dir: str, latent_dir: str,
                    vae_ckpt: str, device: torch.device,
                    batch_size: int = 64) -> None:
    """
    Encode every rollout's frames through the trained VAE encoder and save
    (z, a, r, done) sequences as latent_*.npz files.

    This only needs to run once. Skip if latent files already exist.

    Args:
        rollout_dir : directory with rollout_*.npz (raw frames)
        latent_dir  : directory to write latent_*.npz files
        vae_ckpt    : path to trained VAE checkpoint
        device      : torch device
        batch_size  : frames to encode at once (fit to GPU VRAM)
    """
    from vae import VAE

    os.makedirs(latent_dir, exist_ok=True)

    rollout_files = sorted(Path(rollout_dir).glob("rollout_*.npz"))
    if not rollout_files:
        raise FileNotFoundError(f"No rollout files in {rollout_dir}")

    # Check which latent files are already done
    existing = set(Path(latent_dir).glob("latent_*.npz"))
    existing_ids = {p.stem.replace("latent_", "") for p in existing}

    todo = [p for p in rollout_files
            if p.stem.replace("rollout_", "") not in existing_ids]

    if not todo:
        print(f"  All {len(rollout_files)} latent files already extracted. Skipping.")
        return

    print(f"  Extracting latents for {len(todo)}/{len(rollout_files)} rollouts...")

    # Load VAE
    ckpt  = torch.load(vae_ckpt, map_location=device)
    model = VAE(latent_size=cfg.LATENT_SIZE).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    for rollout_path in tqdm(todo, desc="Encoding frames", unit="rollout"):
        idx = rollout_path.stem.replace("rollout_", "")
        save_path = os.path.join(latent_dir, f"latent_{idx}.npz")

        data = np.load(rollout_path)
        obs  = data["observations"]    # (T, 64, 64, 3) uint8
        acts = data["actions"]         # (T, 3) float32
        rews = data["rewards"]         # (T,)
        done = data["dones"]           # (T,)

        T = obs.shape[0]
        zs = []

        # Encode in batches to avoid OOM
        for start in range(0, T, batch_size):
            end   = min(start + batch_size, T)
            batch = obs[start:end].astype(np.float32) / 255.0  # (B,64,64,3)
            batch = torch.from_numpy(batch).permute(0, 3, 1, 2).to(device)  # BCHW

            with torch.no_grad():
                z = model.encode(batch)   # (B, latent_size)

            zs.append(z.cpu().numpy())

        zs = np.concatenate(zs, axis=0).astype(np.float32)  # (T, latent_size)

        np.savez_compressed(
            save_path,
            z=zs,
            actions=acts,
            rewards=rews,
            dones=done,
        )

    print(f"  Done. Latent files saved to {latent_dir}/")


# ── Dataset ───────────────────────────────────────────────────────────────────

class LatentSequenceDataset(Dataset):
    """
    Slices latent rollouts into fixed-length sequences for BPTT.

    Each item is a dict:
        z      : (seq_len, latent_size)   — input latents
        a      : (seq_len, action_size)   — input actions
        z_next : (seq_len, latent_size)   — target next latents (z shifted +1)

    Building the index:
      For a rollout of length T and seq_len S, we get floor((T-1)/S) chunks.
      The -1 ensures we always have a next latent for the final timestep.
      Chunks do NOT overlap (stride = seq_len) to keep sequences independent.
    """

    def __init__(self, latent_dir: str, seq_len: int = cfg.MDRNN_SEQ_LEN):
        self.latent_dir = latent_dir
        self.seq_len    = seq_len

        self.files: List[str] = sorted(Path(latent_dir).glob("latent_*.npz"))
        if not self.files:
            raise FileNotFoundError(
                f"No latent_*.npz files in '{latent_dir}'.\n"
                f"Run extract_latents() first."
            )
        self.files = [str(f) for f in self.files]

        # Build flat index: (file_idx, start_frame)
        self.index: List[Tuple[int, int]] = []
        self._file_lengths: List[int] = []

        for file_idx, fpath in enumerate(self.files):
            with np.load(fpath, mmap_mode="r") as d:
                T = d["z"].shape[0]
            self._file_lengths.append(T)
            # Each chunk: [start : start+seq_len+1], need +1 for the target
            n_chunks = (T - 1) // seq_len
            for chunk in range(n_chunks):
                self.index.append((file_idx, chunk * seq_len))

        # Simple LRU cache (last loaded file)
        self._cache_idx: Optional[int] = None
        self._cache: Optional[dict]    = None

    def __len__(self) -> int:
        return len(self.index)

    def _load(self, file_idx: int) -> dict:
        if self._cache_idx != file_idx:
            raw = np.load(self.files[file_idx])
            self._cache = {k: raw[k].copy() for k in raw.files}
            self._cache_idx = file_idx
        return self._cache

    def __getitem__(self, idx: int) -> dict:
        file_idx, start = self.index[idx]
        d     = self._load(file_idx)
        end   = start + self.seq_len + 1   # +1 to have a target for last step

        z    = d["z"][start:end]            # (seq_len+1, Z)
        a    = d["actions"][start:end]      # (seq_len+1, A)

        return {
            "z":      torch.from_numpy(z[:-1]).float(),   # (seq_len, Z)
            "a":      torch.from_numpy(a[:-1]).float(),   # (seq_len, A)
            "z_next": torch.from_numpy(z[1:]).float(),    # (seq_len, Z)
        }

    def summary(self) -> None:
        n_seq = len(self.index)
        total_steps = n_seq * self.seq_len
        print(f"LatentSequenceDataset")
        print(f"  Latent files    : {len(self.files)}")
        print(f"  Sequences       : {n_seq:,}")
        print(f"  Total steps     : {total_steps:,}")
        print(f"  Seq len (BPTT)  : {self.seq_len}")


def make_mdrnn_dataloaders(latent_dir: str,
                           seq_len:    int   = cfg.MDRNN_SEQ_LEN,
                           batch_size: int   = cfg.MDRNN_BATCH_SIZE,
                           val_split:  float = 0.1,
                           num_workers: int  = 4
                           ) -> Tuple[DataLoader, DataLoader]:
    """
    Build train/val DataLoaders of latent sequences.
    """
    ds = LatentSequenceDataset(latent_dir, seq_len=seq_len)
    ds.summary()

    n_val   = max(1, int(len(ds) * val_split))
    n_train = len(ds) - n_val

    train_ds, val_ds = random_split(
        ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    print(f"\n  Train sequences : {n_train:,}  ({len(train_loader)} batches)")
    print(f"  Val sequences   : {n_val:,}  ({len(val_loader)} batches)")
    print(f"  Batch size      : {batch_size}")

    return train_loader, val_loader