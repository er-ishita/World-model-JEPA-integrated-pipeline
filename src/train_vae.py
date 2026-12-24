"""
Step 2 — VAE Trainer
=====================
Trains the VAE on collected rollout frames.

Training loop:
  For each epoch:
    1. Train: forward → vae_loss → backward → Adam step
    2. Validate: forward pass, no gradients
    3. Save checkpoint if val_loss improved
    4. Log metrics to logs/vae_metrics.csv
    5. Save reconstruction grid to logs/vae_recon_epoch_N.png

Usage:
  python src/train_vae.py                         # uses config.py defaults
  python src/train_vae.py --epochs 20 --lr 3e-4   # override
  python src/train_vae.py --resume                # continue from checkpoint
"""

import os
import sys
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg
from vae import VAE, vae_loss
from vae_dataset import make_dataloaders


# ── Visualisation ──────────────────────────────────────────────────────────────

def save_reconstruction_grid(model: VAE, val_loader, device: torch.device,
                              save_path: str, n_samples: int = 8) -> None:
    """
    Save a side-by-side grid of original vs reconstructed frames.
    Top row: originals. Bottom row: reconstructions.
    Requires matplotlib.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    model.eval()
    batch = next(iter(val_loader))[:n_samples].to(device)

    with torch.no_grad():
        x_hat, _, _ = model(batch)

    originals = batch.cpu().numpy()      # (N,3,64,64) float [0,1]
    recons    = x_hat.cpu().numpy()

    fig, axes = plt.subplots(2, n_samples, figsize=(n_samples * 2, 4))
    for i in range(n_samples):
        axes[0, i].imshow(np.transpose(originals[i], (1, 2, 0)))
        axes[0, i].axis("off")
        axes[1, i].imshow(np.clip(np.transpose(recons[i], (1, 2, 0)), 0, 1))
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("Original", fontsize=8)
    axes[1, 0].set_ylabel("Recon",    fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()


# ── One epoch ─────────────────────────────────────────────────────────────────

def run_epoch(model: VAE, loader, optimizer, device: torch.device,
              train: bool, kl_tolerance: float) -> dict:
    model.train(train)
    total_loss_sum = recon_sum = kl_sum = 0.0
    n_batches = len(loader)

    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        pbar = tqdm(loader, desc="  train" if train else "  val  ",
                    leave=False, unit="batch")
        for x in pbar:
            x = x.to(device, non_blocking=True)

            x_hat, mu, log_var = model(x)
            loss, recon, kl = vae_loss(x, x_hat, mu, log_var, kl_tolerance)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss_sum += loss.item()
            recon_sum      += recon.item()
            kl_sum         += kl.item()

            pbar.set_postfix({
                "loss": f"{loss.item():.1f}",
                "recon": f"{recon.item():.1f}",
                "kl": f"{kl.item():.2f}",
            })

    return {
        "loss":  total_loss_sum / n_batches,
        "recon": recon_sum      / n_batches,
        "kl":    kl_sum         / n_batches,
    }


# ── Main training loop ─────────────────────────────────────────────────────────

def train_vae(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  VAE Training")
    print(f"  Device       : {device}")
    if device.type == "cuda":
        print(f"  GPU          : {torch.cuda.get_device_name(0)}")
    print(f"  Latent size  : {cfg.LATENT_SIZE}")
    print(f"  Epochs       : {args.epochs}")
    print(f"  LR           : {args.lr}")
    print(f"  Batch size   : {args.batch_size}")
    print(f"  KL tolerance : {cfg.KL_TOLERANCE}")
    print(f"{'='*60}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader = make_dataloaders(
        rollout_dir=args.rollout_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment=True,
    )
    print()

    # ── Model ─────────────────────────────────────────────────────────────────
    model = VAE(latent_size=cfg.LATENT_SIZE).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                  patience=3)

    start_epoch = 1
    best_val_loss = float("inf")

    # ── Resume from checkpoint ────────────────────────────────────────────────
    if args.resume and os.path.exists(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["val_loss"]
        print(f"  Resumed from epoch {ckpt['epoch']}  "
              f"(best val loss: {best_val_loss:.2f})\n")

    # ── CSV logger ────────────────────────────────────────────────────────────
    os.makedirs(args.log_dir, exist_ok=True)
    csv_path = os.path.join(args.log_dir, "vae_metrics.csv")
    csv_exists = os.path.exists(csv_path) and args.resume

    csv_file = open(csv_path, "a" if csv_exists else "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "epoch", "train_loss", "train_recon", "train_kl",
        "val_loss",  "val_recon",  "val_kl",  "lr", "time_s"
    ])
    if not csv_exists:
        writer.writeheader()

    # ── Training loop ─────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        print(f"Epoch {epoch:3d}/{args.epochs}")

        train_metrics = run_epoch(model, train_loader, optimizer, device,
                                  train=True, kl_tolerance=cfg.KL_TOLERANCE)
        val_metrics   = run_epoch(model, val_loader,   optimizer, device,
                                  train=False, kl_tolerance=cfg.KL_TOLERANCE)

        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]

        # LR scheduler step on val loss
        scheduler.step(val_metrics["loss"])

        # Print epoch summary
        print(f"  train → loss: {train_metrics['loss']:8.2f}  "
              f"recon: {train_metrics['recon']:8.2f}  "
              f"kl: {train_metrics['kl']:6.2f}")
        print(f"  val   → loss: {val_metrics['loss']:8.2f}  "
              f"recon: {val_metrics['recon']:8.2f}  "
              f"kl: {val_metrics['kl']:6.2f}  "
              f"[{elapsed:.0f}s]")

        # Save best checkpoint
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save({
                "epoch":     epoch,
                "model":     model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_loss":  best_val_loss,
                "config": {
                    "latent_size": cfg.LATENT_SIZE,
                    "img_size":    cfg.IMG_SIZE,
                }
            }, args.ckpt)
            print(f"  ✓ Saved best checkpoint (val_loss={best_val_loss:.2f})")

        # Save latest checkpoint (always — safe to interrupt)
        latest_ckpt = args.ckpt.replace("best.pt", "latest.pt")
        torch.save({
            "epoch":     epoch,
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_loss":  val_metrics["loss"],
        }, latest_ckpt)

        # Log CSV
        writer.writerow({
            "epoch":       epoch,
            "train_loss":  round(train_metrics["loss"],  4),
            "train_recon": round(train_metrics["recon"], 4),
            "train_kl":    round(train_metrics["kl"],    4),
            "val_loss":    round(val_metrics["loss"],    4),
            "val_recon":   round(val_metrics["recon"],   4),
            "val_kl":      round(val_metrics["kl"],      4),
            "lr":          lr_now,
            "time_s":      round(elapsed, 1),
        })
        csv_file.flush()

        # Save reconstruction grid every 2 epochs
        if epoch % 2 == 0 or epoch == 1:
            grid_path = os.path.join(args.log_dir,
                                     f"vae_recon_epoch_{epoch:03d}.png")
            save_reconstruction_grid(model, val_loader, device, grid_path)
            print(f"  → Saved reconstruction grid: {grid_path}")

        print()

    csv_file.close()

    print(f"{'='*60}")
    print(f"  Training complete!")
    print(f"  Best val loss : {best_val_loss:.2f}")
    print(f"  Checkpoint    : {args.ckpt}")
    print(f"  Metrics CSV   : {csv_path}")
    print(f"{'='*60}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the World Models VAE")
    parser.add_argument("--rollout-dir",  default=cfg.ROLLOUT_DIR)
    parser.add_argument("--ckpt",         default=cfg.VAE_CKPT)
    parser.add_argument("--log-dir",      default=cfg.LOG_DIR)
    parser.add_argument("--epochs",       type=int,   default=cfg.VAE_EPOCHS)
    parser.add_argument("--lr",           type=float, default=cfg.VAE_LR)
    parser.add_argument("--batch-size",   type=int,   default=cfg.VAE_BATCH_SIZE)
    parser.add_argument("--num-workers",  type=int,   default=4)
    parser.add_argument("--resume",       action="store_true")
    args = parser.parse_args()

    train_vae(args)
