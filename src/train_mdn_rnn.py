"""
Step 3 — MDN-RNN Trainer
=========================
Phase A: Extract latents — encode all rollout frames with the trained VAE.
Phase B: Train MDN-RNN   — minimise NLL of next latent under predicted mixture.

BPTT (Backprop Through Time):
  We truncate gradients at seq_len=32 steps (config default).
  The hidden state is detached between chunks so gradients don't explode
  over full episodes — standard practice for training LSTMs on long sequences.

Usage:
  python src/train_mdn_rnn.py                        # full pipeline
  python src/train_mdn_rnn.py --skip-extract         # skip if latents already done
  python src/train_mdn_rnn.py --epochs 20 --resume   # continue training
"""

import os
import sys
import argparse
import csv
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg
from mdn_rnn import MDNRNN, mdn_loss
from mdn_rnn_dataset import extract_latents, make_mdrnn_dataloaders


LATENT_DIR = "data/latents"


# ── One epoch ──────────────────────────────────────────────────────────────────

def run_epoch(model: MDNRNN, loader, optimizer,
              device: torch.device, train: bool,
              grad_clip: float) -> float:
    model.train(train)
    total_loss = 0.0
    n_batches  = len(loader)

    ctx = torch.enable_grad() if train else torch.no_grad()
    desc = "  train" if train else "  val  "

    with ctx:
        pbar = tqdm(loader, desc=desc, leave=False, unit="batch")
        for batch in pbar:
            z      = batch["z"].to(device, non_blocking=True)       # (B,T,Z)
            a      = batch["a"].to(device, non_blocking=True)       # (B,T,A)
            z_next = batch["z_next"].to(device, non_blocking=True)  # (B,T,Z)

            # Forward — no initial hidden (zeros implicitly)
            pi, mu, sigma, _ = model(z, a)

            loss = mdn_loss(pi, mu, sigma, z_next)

            if train:
                optimizer.zero_grad()
                loss.backward()
                # Gradient clipping prevents LSTM exploding gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"nll": f"{loss.item():.3f}"})

    return total_loss / n_batches


# ── Main training loop ─────────────────────────────────────────────────────────

def train_mdn_rnn(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  MDN-RNN Training")
    print(f"  Device        : {device}")
    if device.type == "cuda":
        print(f"  GPU           : {torch.cuda.get_device_name(0)}")
    print(f"  Hidden size   : {cfg.HIDDEN_SIZE}")
    print(f"  Num mixtures  : {cfg.NUM_MIXTURES}")
    print(f"  Seq len       : {cfg.MDRNN_SEQ_LEN}")
    print(f"  Epochs        : {args.epochs}")
    print(f"  LR            : {args.lr}")
    print(f"{'='*60}\n")

    # ── Phase A: Extract latents ───────────────────────────────────────────────
    if not args.skip_extract:
        print("Phase A — Extracting latents from rollouts...")
        extract_latents(
            rollout_dir=args.rollout_dir,
            latent_dir=LATENT_DIR,
            vae_ckpt=args.vae_ckpt,
            device=device,
        )
        print()
    else:
        print("Phase A — Skipped (--skip-extract)\n")

    # ── Phase B: Train MDN-RNN ─────────────────────────────────────────────────
    print("Phase B — Training MDN-RNN...")
    train_loader, val_loader = make_mdrnn_dataloaders(
        latent_dir=LATENT_DIR,
        seq_len=cfg.MDRNN_SEQ_LEN,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print()

    model     = MDNRNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    start_epoch   = 1
    best_val_loss = float("inf")

    # Resume
    if args.resume and os.path.exists(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch   = ckpt["epoch"] + 1
        best_val_loss = ckpt["val_loss"]
        print(f"  Resumed from epoch {ckpt['epoch']}  "
              f"(best val NLL: {best_val_loss:.4f})\n")

    # CSV logger
    os.makedirs(args.log_dir, exist_ok=True)
    csv_path  = os.path.join(args.log_dir, "mdn_rnn_metrics.csv")
    csv_exists = os.path.exists(csv_path) and args.resume
    csv_file   = open(csv_path, "a" if csv_exists else "w", newline="")
    writer     = csv.DictWriter(csv_file,
                                fieldnames=["epoch", "train_nll", "val_nll",
                                            "lr", "time_s"])
    if not csv_exists:
        writer.writeheader()

    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        print(f"Epoch {epoch:3d}/{args.epochs}")

        train_nll = run_epoch(model, train_loader, optimizer, device,
                              train=True,  grad_clip=args.grad_clip)
        val_nll   = run_epoch(model, val_loader,   optimizer, device,
                              train=False, grad_clip=args.grad_clip)

        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]
        scheduler.step(val_nll)

        print(f"  train NLL : {train_nll:.4f}  |  "
              f"val NLL : {val_nll:.4f}  |  "
              f"lr : {lr_now:.2e}  [{elapsed:.0f}s]")

        if val_nll < best_val_loss:
            best_val_loss = val_nll
            torch.save({
                "epoch":     epoch,
                "model":     model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_loss":  best_val_loss,
                "config": {
                    "latent_size":  cfg.LATENT_SIZE,
                    "action_size":  cfg.ACTION_SIZE,
                    "hidden_size":  cfg.HIDDEN_SIZE,
                    "num_mixtures": cfg.NUM_MIXTURES,
                }
            }, args.ckpt)
            print(f"  ✓ Saved best checkpoint (val_nll={best_val_loss:.4f})")

        # Always save latest
        latest = args.ckpt.replace("best.pt", "latest.pt")
        torch.save({"epoch": epoch, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_loss": val_nll}, latest)

        writer.writerow({
            "epoch":     epoch,
            "train_nll": round(train_nll, 6),
            "val_nll":   round(val_nll,   6),
            "lr":        lr_now,
            "time_s":    round(elapsed, 1),
        })
        csv_file.flush()
        print()

    csv_file.close()

    print(f"{'='*60}")
    print(f"  Training complete!")
    print(f"  Best val NLL  : {best_val_loss:.4f}")
    print(f"  Checkpoint    : {args.ckpt}")
    print(f"  Metrics CSV   : {csv_path}")
    print(f"{'='*60}\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the World Models MDN-RNN")
    parser.add_argument("--rollout-dir",  default=cfg.ROLLOUT_DIR)
    parser.add_argument("--vae-ckpt",     default=cfg.VAE_CKPT)
    parser.add_argument("--ckpt",         default=cfg.MDRNN_CKPT)
    parser.add_argument("--log-dir",      default=cfg.LOG_DIR)
    parser.add_argument("--epochs",       type=int,   default=cfg.MDRNN_EPOCHS)
    parser.add_argument("--lr",           type=float, default=cfg.MDRNN_LR)
    parser.add_argument("--batch-size",   type=int,   default=cfg.MDRNN_BATCH_SIZE)
    parser.add_argument("--grad-clip",    type=float, default=cfg.MDRNN_GRAD_CLIP)
    parser.add_argument("--num-workers",  type=int,   default=4)
    parser.add_argument("--skip-extract", action="store_true",
                        help="Skip latent extraction (use if already done)")
    parser.add_argument("--resume",       action="store_true")
    args = parser.parse_args()

    train_mdn_rnn(args)
