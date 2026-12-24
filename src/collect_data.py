"""
Step 1 — Data Collection
========================
Collects random rollouts from CarRacing-v3 using a Brownian motion policy.

Why Brownian (not pure random)?
  Pure random action sampling produces very jittery, unrealistic driving that
  poorly covers the track distribution. Brownian motion (small correlated
  increments) mimics smoother human-like steering, giving the VAE and MDN-RNN
  a more useful training distribution.

Each rollout is saved as a compressed .npz file containing:
  observations : (T, 64, 64, 3)  uint8 — resized RGB frames
  actions      : (T, 3)          float32 — [steer, gas, brake]
  rewards      : (T,)            float32
  dones        : (T,)            bool

Usage:
  python src/collect_data.py                    # uses config.py defaults
  python src/collect_data.py --rollouts 100     # quick test
  python src/collect_data.py --workers 8        # more parallelism
"""

import os
import argparse
import numpy as np
from pathlib import Path
from multiprocessing import Pool
from functools import partial
from tqdm import tqdm
import gymnasium as gym
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).parent))
import config as cfg


# ── Frame preprocessing ────────────────────────────────────────────────────────

def preprocess_frame(obs: np.ndarray) -> np.ndarray:
    """
    Resize a raw CarRacing frame (96×96×3) → (64×64×3) uint8.
    The car + track stay clearly visible at 64px.
    """
    img = Image.fromarray(obs)
    img = img.resize((cfg.IMG_SIZE, cfg.IMG_SIZE), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)


# ── Brownian motion action policy ─────────────────────────────────────────────

class BrownianPolicy:
    """
    Smooth random policy: actions follow a Brownian walk clipped to [-1, 1].
    Each component is updated by a small Gaussian increment each step.

    Why better than action_space.sample()?
      Produces temporally correlated actions → the agent steers smoothly
      rather than jittering randomly. This gives the VAE/MDN-RNN a realistic
      distribution of driving behaviour to learn from.
    """
    def __init__(self, action_size: int = 3, sigma: float = 0.3):
        self.action = np.zeros(action_size, dtype=np.float32)
        self.sigma  = sigma
        self.action_size = action_size

    def sample(self) -> np.ndarray:
        # Brownian step: action += N(0, sigma)
        self.action += np.random.randn(self.action_size).astype(np.float32) * self.sigma
        # Clip steering to [-1,1], gas/brake to [0,1]
        self.action[0] = np.clip(self.action[0], -1.0,  1.0)   # steer
        self.action[1] = np.clip(self.action[1],  0.0,  1.0)   # gas
        self.action[2] = np.clip(self.action[2],  0.0,  1.0)   # brake
        return self.action.copy()


# ── Single rollout ─────────────────────────────────────────────────────────────

def collect_single_rollout(rollout_idx: int, save_dir: str, max_steps: int,
                            sigma: float) -> dict:
    """
    Run one episode in CarRacing-v3 with the Brownian policy.
    Returns a dict with metadata (length, total_reward).
    Saves the rollout to <save_dir>/rollout_<idx:05d>.npz
    """
    save_path = os.path.join(save_dir, f"rollout_{rollout_idx:05d}.npz")
    if os.path.exists(save_path):
        return {"idx": rollout_idx, "skipped": True}

    env = gym.make(cfg.ENV_NAME, render_mode=None)
    obs, _ = env.reset()
    policy = BrownianPolicy(action_size=cfg.ACTION_SIZE, sigma=sigma)

    observations, actions, rewards, dones = [], [], [], []

    for _ in range(max_steps):
        frame = preprocess_frame(obs)
        action = policy.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        observations.append(frame)
        actions.append(action)
        rewards.append(reward)
        dones.append(done)

        if done:
            break

    env.close()

    observations = np.array(observations, dtype=np.uint8)
    actions      = np.array(actions,      dtype=np.float32)
    rewards      = np.array(rewards,      dtype=np.float32)
    dones        = np.array(dones,        dtype=bool)

    np.savez_compressed(
        save_path,
        observations=observations,
        actions=actions,
        rewards=rewards,
        dones=dones,
    )

    return {
        "idx":          rollout_idx,
        "length":       len(observations),
        "total_reward": float(rewards.sum()),
        "skipped":      False,
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def collect_data(num_rollouts: int, save_dir: str, max_steps: int,
                 num_workers: int, sigma: float):
    os.makedirs(save_dir, exist_ok=True)

    worker_fn = partial(
        collect_single_rollout,
        save_dir=save_dir,
        max_steps=max_steps,
        sigma=sigma,
    )

    print(f"\n{'='*60}")
    print(f"  Collecting {num_rollouts} rollouts → {save_dir}")
    print(f"  Max steps / rollout : {max_steps}")
    print(f"  Brownian σ          : {sigma}")
    print(f"  Workers             : {num_workers}")
    print(f"{'='*60}\n")

    results = []
    if num_workers > 1:
        with Pool(processes=num_workers) as pool:
            for result in tqdm(
                pool.imap_unordered(worker_fn, range(num_rollouts)),
                total=num_rollouts,
                desc="Collecting rollouts",
                unit="ep",
            ):
                results.append(result)
    else:
        for idx in tqdm(range(num_rollouts), desc="Collecting rollouts", unit="ep"):
            results.append(worker_fn(idx))

    # ── Summary ────────────────────────────────────────────────────────────────
    new_rollouts  = [r for r in results if not r.get("skipped")]
    skip_count    = len(results) - len(new_rollouts)
    total_frames  = sum(r["length"]       for r in new_rollouts)
    avg_reward    = np.mean([r["total_reward"] for r in new_rollouts]) if new_rollouts else 0.0
    avg_len       = np.mean([r["length"]       for r in new_rollouts]) if new_rollouts else 0.0

    print(f"\n{'='*60}")
    print(f"  Done!")
    print(f"  New rollouts collected : {len(new_rollouts)}")
    print(f"  Skipped (exist)        : {skip_count}")
    print(f"  Total frames           : {total_frames:,}")
    print(f"  Avg episode length     : {avg_len:.0f} steps")
    print(f"  Avg episode reward     : {avg_reward:.1f}")
    print(f"  Saved to               : {save_dir}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect CarRacing rollouts")
    parser.add_argument("--rollouts", type=int,  default=cfg.NUM_ROLLOUTS)
    parser.add_argument("--max-steps", type=int, default=cfg.MAX_STEPS)
    parser.add_argument("--workers",  type=int,  default=cfg.NUM_WORKERS)
    parser.add_argument("--sigma",    type=float,default=cfg.BROWNIAN_SIGMA)
    parser.add_argument("--save-dir", type=str,  default=cfg.ROLLOUT_DIR)
    args = parser.parse_args()

    collect_data(
        num_rollouts=args.rollouts,
        save_dir=args.save_dir,
        max_steps=args.max_steps,
        num_workers=args.workers,
        sigma=args.sigma,
    )
