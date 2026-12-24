"""
Step 4 — Controller Trainer (CMA-ES)
======================================
Trains the Controller using CMA-ES (Covariance Matrix Adaptation Evolution
Strategy) — a gradient-free optimiser.

Why CMA-ES instead of gradient descent?
  - The reward signal from the environment is not differentiable.
  - CMA-ES is highly effective in low-dimensional spaces (867 params here).
  - It naturally handles noisy fitness evaluations (stochastic environment).
  - The paper uses it directly; no modifications needed.

How CMA-ES works (one generation):
  1. Sample  : draw pop_size candidate parameter vectors from N(μ, σ²C)
  2. Evaluate: roll each candidate out in the real environment, get reward
  3. Update  : fit a new Gaussian to the top candidates (weighted mean + covariance)
  4. Repeat until reward target or max generations reached

Parallelism:
  Each candidate is evaluated in a separate process using multiprocessing.
  With pop_size=64 and n_rollouts=16 per candidate, a generation requires
  64×16 = 1024 environment episodes. Parallelism makes this tractable.

Usage:
  python src/train_controller.py                         # full training
  python src/train_controller.py --pop-size 16           # smaller for quick test
  python src/train_controller.py --resume                # continue from checkpoint
  python src/train_controller.py --render --eval-only    # watch a trained agent
"""

import os
import sys
import argparse
import csv
import time
import pickle
from pathlib import Path
from multiprocessing import Pool
from functools import partial

import numpy as np
import torch
import cma

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg
from vae import VAE
from mdn_rnn import MDNRNN
from controller import Controller, evaluate_controller


# ── Worker: evaluate one candidate in a subprocess ────────────────────────────

def _worker_evaluate(params: np.ndarray,
                     vae_ckpt:   str,
                     mdrnn_ckpt: str,
                     n_rollouts: int,
                     max_steps:  int) -> float:
    """
    Standalone worker function for multiprocessing.
    Each worker loads its own copy of VAE + MDN-RNN (can't share CUDA across
    processes), sets the controller params, runs rollouts, returns reward.

    Returns NEGATIVE reward because CMA-ES minimises by default.
    """
    device = torch.device("cpu")    # workers always run on CPU (multi-process)

    # Load models (each worker loads its own copy)
    vae = VAE(latent_size=cfg.LATENT_SIZE).to(device)
    vae_state = torch.load(vae_ckpt, map_location=device)
    vae.load_state_dict(vae_state["model"])
    vae.eval()

    mdn_rnn = MDNRNN().to(device)
    mdn_state = torch.load(mdrnn_ckpt, map_location=device)
    mdn_rnn.load_state_dict(mdn_state["model"])
    mdn_rnn.eval()

    ctrl = Controller()
    ctrl.set_params(params)

    reward = evaluate_controller(
        controller=ctrl,
        vae=vae,
        mdn_rnn=mdn_rnn,
        n_rollouts=n_rollouts,
        max_steps=max_steps,
        device=device,
        render=False,
    )

    return -reward   # CMA-ES minimises → negate reward


# ── CMA-ES training loop ───────────────────────────────────────────────────────

def train_controller(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  Controller Training (CMA-ES)")
    print(f"  VAE ckpt       : {args.vae_ckpt}")
    print(f"  MDN-RNN ckpt   : {args.mdrnn_ckpt}")
    print(f"  Population     : {args.pop_size}")
    print(f"  Rollouts/eval  : {args.n_rollouts}")
    print(f"  Workers        : {args.workers}")
    print(f"  Target reward  : {args.target}")
    print(f"  Max gens       : {args.max_iter}")
    print(f"{'='*60}\n")

    # Verify checkpoints exist
    for ckpt_path, name in [(args.vae_ckpt, "VAE"), (args.mdrnn_ckpt, "MDN-RNN")]:
        if not os.path.exists(ckpt_path):
            print(f"  ERROR: {name} checkpoint not found: {ckpt_path}")
            print(f"  Train {name} first, then run this script.")
            return

    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # ── Initialise controller & CMA-ES ────────────────────────────────────────
    ctrl = Controller()
    n_params = ctrl.param_count
    print(f"  Controller parameters: {n_params}\n")

    # CMA-ES options
    cma_opts = {
        "popsize":         args.pop_size,
        "maxiter":         args.max_iter,
        "tolx":            1e-6,         # stop if step size < this
        "tolfun":          1e-6,         # stop if fitness change < this
        "verbose":         -9,           # suppress CMA-ES internal logging
        "seed":            42,
    }

    # Starting point: either loaded checkpoint or fresh zeros
    start_params  = ctrl.get_params()
    start_sigma   = args.sigma0
    best_reward   = -float("inf")
    start_gen     = 0
    cmaes_state   = None

    cma_ckpt_path = args.ckpt.replace("best.pt", "cmaes_state.pkl")

    if args.resume and os.path.exists(cma_ckpt_path):
        print("  Resuming CMA-ES state from checkpoint...")
        with open(cma_ckpt_path, "rb") as f:
            saved = pickle.load(f)
        start_params = saved["mean"]
        start_sigma  = saved["sigma"]
        best_reward  = saved["best_reward"]
        start_gen    = saved["generation"]
        print(f"  Resumed from generation {start_gen}  "
              f"(best reward: {best_reward:.1f})\n")

    # Initialise CMA-ES solver
    es = cma.CMAEvolutionStrategy(start_params, start_sigma, cma_opts)

    if args.resume and os.path.exists(cma_ckpt_path):
        # Restore internal CMA state (mean, covariance, etc.)
        with open(cma_ckpt_path, "rb") as f:
            saved = pickle.load(f)
        if "cma_state" in saved and saved["cma_state"] is not None:
            es = saved["cma_state"]

    # ── CSV logger ─────────────────────────────────────────────────────────────
    csv_path   = os.path.join(args.log_dir, "controller_metrics.csv")
    csv_exists = os.path.exists(csv_path) and args.resume
    csv_file   = open(csv_path, "a" if csv_exists else "w", newline="")
    writer     = csv.DictWriter(csv_file, fieldnames=[
        "generation", "mean_reward", "max_reward", "min_reward",
        "best_ever", "sigma", "time_s"
    ])
    if not csv_exists:
        writer.writeheader()

    # ── Worker function with fixed model paths ─────────────────────────────────
    worker_fn = partial(
        _worker_evaluate,
        vae_ckpt=args.vae_ckpt,
        mdrnn_ckpt=args.mdrnn_ckpt,
        n_rollouts=args.n_rollouts,
        max_steps=args.max_steps,
    )

    print(f"  Starting evolution...\n")

    # ── Evolution loop ─────────────────────────────────────────────────────────
    generation = start_gen

    while not es.stop():
        t0 = time.time()
        generation += 1

        # 1. Ask CMA-ES for a population of candidate parameter vectors
        candidates = es.ask()                         # list of pop_size arrays

        # 2. Evaluate all candidates (parallel)
        if args.workers > 1:
            with Pool(processes=args.workers) as pool:
                neg_rewards = pool.map(worker_fn, candidates)
        else:
            neg_rewards = [worker_fn(c) for c in candidates]

        rewards = [-r for r in neg_rewards]           # back to positive

        # 3. Tell CMA-ES the fitnesses (it expects minimisation values)
        es.tell(candidates, neg_rewards)

        # ── Stats ──────────────────────────────────────────────────────────────
        mean_r = np.mean(rewards)
        max_r  = np.max(rewards)
        min_r  = np.min(rewards)
        sigma  = es.sigma
        elapsed = time.time() - t0

        print(f"Gen {generation:4d}  |  "
              f"mean: {mean_r:7.1f}  max: {max_r:7.1f}  min: {min_r:7.1f}  |  "
              f"σ: {sigma:.4f}  [{elapsed:.0f}s]")

        # ── Save best controller ────────────────────────────────────────────────
        if max_r > best_reward:
            best_reward = max_r
            best_idx    = int(np.argmax(rewards))
            ctrl.set_params(candidates[best_idx])
            torch.save({
                "generation":  generation,
                "params":      candidates[best_idx],
                "best_reward": best_reward,
                "config": {
                    "input_size":  cfg.CTRL_INPUT_SIZE,
                    "action_size": cfg.ACTION_SIZE,
                }
            }, args.ckpt)
            # Also save as PyTorch state dict for easy loading
            torch.save(ctrl.state_dict(),
                       args.ckpt.replace("best.pt", "best_state_dict.pt"))
            print(f"  ✓ New best: {best_reward:.1f}  (saved)")

        # ── Checkpoint CMA-ES state (for resuming) ────────────────────────────
        with open(cma_ckpt_path, "wb") as f:
            pickle.dump({
                "mean":        es.mean.copy(),
                "sigma":       es.sigma,
                "best_reward": best_reward,
                "generation":  generation,
                "cma_state":   es,
            }, f)

        # ── CSV log ────────────────────────────────────────────────────────────
        writer.writerow({
            "generation":  generation,
            "mean_reward": round(mean_r,    2),
            "max_reward":  round(max_r,     2),
            "min_reward":  round(min_r,     2),
            "best_ever":   round(best_reward, 2),
            "sigma":       round(sigma,      6),
            "time_s":      round(elapsed,    1),
        })
        csv_file.flush()

        # ── Early stopping ─────────────────────────────────────────────────────
        if best_reward >= args.target:
            print(f"\n  Target reward {args.target} reached at generation {generation}!")
            break

    csv_file.close()

    print(f"\n{'='*60}")
    print(f"  Evolution complete!")
    print(f"  Generations run  : {generation}")
    print(f"  Best reward ever : {best_reward:.1f}")
    print(f"  Checkpoint       : {args.ckpt}")
    print(f"  Metrics CSV      : {csv_path}")
    print(f"{'='*60}\n")

    return best_reward


# ── Evaluation / watch mode ────────────────────────────────────────────────────

def eval_controller(args):
    """Load a trained controller and watch it drive."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae = VAE(latent_size=cfg.LATENT_SIZE).to(device)
    vae.load_state_dict(torch.load(args.vae_ckpt, map_location=device)["model"])

    mdn_rnn = MDNRNN().to(device)
    mdn_rnn.load_state_dict(
        torch.load(args.mdrnn_ckpt, map_location=device)["model"])

    ctrl = Controller()
    ckpt = torch.load(args.ckpt, map_location=device)
    ctrl.set_params(ckpt["params"])

    print(f"\nEvaluating controller (generation {ckpt['generation']}, "
          f"best reward {ckpt['best_reward']:.1f})")

    rewards = []
    for i in range(args.n_eval):
        r = evaluate_controller(ctrl, vae, mdn_rnn,
                                n_rollouts=1,
                                max_steps=args.max_steps,
                                device=device,
                                render=args.render)
        rewards.append(r)
        print(f"  Episode {i+1}: reward = {r:.1f}")

    print(f"\n  Mean reward: {np.mean(rewards):.1f} ± {np.std(rewards):.1f}")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train/evaluate the World Models Controller with CMA-ES")

    # Shared args
    parser.add_argument("--vae-ckpt",   default=cfg.VAE_CKPT)
    parser.add_argument("--mdrnn-ckpt", default=cfg.MDRNN_CKPT)
    parser.add_argument("--ckpt",       default=cfg.CONTROLLER_CKPT)
    parser.add_argument("--log-dir",    default=cfg.LOG_DIR)
    parser.add_argument("--max-steps",  type=int, default=cfg.MAX_STEPS)

    # Training args
    parser.add_argument("--pop-size",   type=int,   default=cfg.CTRL_POP_SIZE)
    parser.add_argument("--n-rollouts", type=int,   default=cfg.CTRL_N_SAMPLES)
    parser.add_argument("--max-iter",   type=int,   default=cfg.CTRL_MAX_ITER)
    parser.add_argument("--sigma0",     type=float, default=cfg.CTRL_SIGMA0)
    parser.add_argument("--target",     type=float, default=cfg.CTRL_TARGET)
    parser.add_argument("--workers",    type=int,   default=cfg.NUM_WORKERS)
    parser.add_argument("--resume",     action="store_true")

    # Eval args
    parser.add_argument("--eval-only",  action="store_true")
    parser.add_argument("--render",     action="store_true")
    parser.add_argument("--n-eval",     type=int, default=5)

    args = parser.parse_args()

    if args.eval_only:
        eval_controller(args)
    else:
        train_controller(args)
