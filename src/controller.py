"""
Step 4 — C Model: Controller
==============================
A deliberately minimal linear policy that maps [z_t, h_t] → action.

Why so simple?
  The paper's key insight is that V and M do all the heavy lifting:
    - V compresses the visual world into z (32-dim)
    - M maintains temporal context in h (256-dim)
  The controller only needs to learn WHAT to do given rich representations.
  A linear layer (288 → 3) has just 867 parameters — small enough to be
  optimised by CMA-ES without gradient information.

Architecture:
  Input  : [z_t ∥ h_t]  — concat of VAE latent (32) + LSTM hidden (256) = 288
  Output : 3 actions     — [steering, gas, brake]
  Activation:
    steering : tanh  → [-1, 1]
    gas      : sigmoid → [0, 1]
    brake    : sigmoid → [0, 1]

Parameter count:
  W : (288, 3) = 864
  b : (3,)     = 3
  Total: 867 parameters   ← entire controller fits in a single vector

CMA-ES interface:
  The controller exposes get_params() / set_params() to read and write the
  flat parameter vector that CMA-ES manipulates during evolution.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg


class Controller(nn.Module):
    """
    Linear controller: [z, h] → action.

    The paper uses a single fully-connected layer with no hidden layers.
    This keeps the search space small for CMA-ES (867 params vs millions
    for a deep network).
    """

    def __init__(self,
                 input_size:  int = cfg.CTRL_INPUT_SIZE,   # 288
                 action_size: int = cfg.ACTION_SIZE):       # 3
        super().__init__()
        self.input_size  = input_size
        self.action_size = action_size

        self.fc = nn.Linear(input_size, action_size)

        # Initialise weights small — CMA-ES explores from here
        nn.init.xavier_uniform_(self.fc.weight, gain=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z : VAE latent,       (B, latent_size)  or (latent_size,)
            h : LSTM hidden state, (B, hidden_size) or (hidden_size,)
        Returns:
            action : (B, 3) or (3,)  — [steering, gas, brake]
        """
        x = torch.cat([z, h], dim=-1)   # (B, 288) or (288,)
        raw = self.fc(x)                # (B, 3)

        # Apply per-output activations matching CarRacing's action space
        steering = torch.tanh(raw[..., 0:1])    # [-1, 1]
        gas      = torch.sigmoid(raw[..., 1:2]) # [0, 1]
        brake    = torch.sigmoid(raw[..., 2:3]) # [0, 1]

        return torch.cat([steering, gas, brake], dim=-1)

    # ── CMA-ES parameter interface ─────────────────────────────────────────────

    def get_params(self) -> np.ndarray:
        """
        Flatten all parameters into a 1-D numpy array.
        CMA-ES treats this as the individual's "genome".
        """
        params = []
        for p in self.parameters():
            params.append(p.data.cpu().numpy().ravel())
        return np.concatenate(params)

    def set_params(self, flat_params: np.ndarray) -> None:
        """
        Load a flat numpy parameter vector back into the model.
        Called by CMA-ES to evaluate a candidate solution.
        """
        flat = torch.from_numpy(flat_params).float()
        idx  = 0
        with torch.no_grad():
            for p in self.parameters():
                n    = p.numel()
                p.copy_(flat[idx : idx + n].reshape(p.shape))
                idx += n

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ── Rollout evaluation ─────────────────────────────────────────────────────────

def evaluate_controller(controller: Controller,
                         vae,
                         mdn_rnn,
                         n_rollouts: int = cfg.CTRL_N_SAMPLES,
                         max_steps:  int = cfg.MAX_STEPS,
                         device:     torch.device = torch.device("cpu"),
                         render:     bool = False) -> float:
    """
    Evaluate a controller by running it in the real CarRacing environment.
    Returns the mean cumulative reward across n_rollouts episodes.

    How it works each step:
      1. Encode current frame → z  (VAE encoder)
      2. Get current h from LSTM hidden state
      3. Controller([z, h]) → action
      4. Step environment with action
      5. Update LSTM: (z, action) → new h for next step

    The LSTM hidden state h is carried across timesteps, giving the
    controller temporal context (e.g. "I just turned left").

    Args:
        controller : Controller to evaluate
        vae        : trained VAE (frozen)
        mdn_rnn    : trained MDN-RNN (frozen)
        n_rollouts : number of episodes to average over
        max_steps  : episode length cap
        device     : torch device
        render     : show the environment window (slow)
    Returns:
        mean_reward : float
    """
    import gymnasium as gym
    from PIL import Image

    controller.eval()
    vae.eval()
    mdn_rnn.eval()

    render_mode = "human" if render else None
    total_rewards = []

    for _ in range(n_rollouts):
        env = gym.make(cfg.ENV_NAME, render_mode=render_mode)
        obs, _ = env.reset()

        # Initialise LSTM hidden state (zeros)
        hidden = mdn_rnn.init_hidden(batch_size=1, device=device)
        episode_reward = 0.0

        for _ in range(max_steps):
            # 1. Preprocess frame
            frame = np.array(
                Image.fromarray(obs).resize(
                    (cfg.IMG_SIZE, cfg.IMG_SIZE), Image.BILINEAR
                ),
                dtype=np.float32
            ) / 255.0                                           # (64,64,3)

            # 2. Encode frame → z
            frame_t = torch.from_numpy(frame).permute(2, 0, 1)  # (3,64,64)
            frame_t = frame_t.unsqueeze(0).to(device)           # (1,3,64,64)

            with torch.no_grad():
                z = vae.encode(frame_t)                         # (1, 32)

            # 3. Extract h (cell state ignored by controller)
            h = hidden[0].squeeze(0)                            # (1, 256)

            # 4. Controller → action
            with torch.no_grad():
                action = controller(z, h)                       # (1, 3)
            action_np = action.squeeze(0).cpu().numpy()         # (3,)

            # 5. Step environment
            obs, reward, terminated, truncated, _ = env.step(action_np)
            episode_reward += reward
            done = terminated or truncated

            # 6. Update LSTM hidden state with (z, action)
            z_t = z.unsqueeze(1)                                # (1,1,32)
            a_t = action.unsqueeze(1)                           # (1,1,3)
            with torch.no_grad():
                _, _, _, hidden = mdn_rnn(z_t, a_t, hidden)

            if done:
                break

        env.close()
        total_rewards.append(episode_reward)

    return float(np.mean(total_rewards))


# ── Quick sanity check ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    ctrl = Controller()
    print(f"Controller")
    print(f"  Input size   : {ctrl.input_size}")
    print(f"  Output size  : {ctrl.action_size}")
    print(f"  Parameters   : {ctrl.param_count}")

    # Forward pass
    z = torch.randn(4, cfg.LATENT_SIZE)
    h = torch.randn(4, cfg.HIDDEN_SIZE)
    a = ctrl(z, h)
    print(f"\nForward pass (batch=4)")
    print(f"  [z, h] shape  : {torch.cat([z,h], dim=-1).shape}")
    print(f"  action shape  : {a.shape}")
    print(f"  action range  : steer={a[:,0].min():.2f}..{a[:,0].max():.2f}  "
          f"gas={a[:,1].min():.2f}..{a[:,1].max():.2f}  "
          f"brake={a[:,2].min():.2f}..{a[:,2].max():.2f}")

    # CMA-ES interface
    params = ctrl.get_params()
    print(f"\nCMA-ES interface")
    print(f"  get_params() shape : {params.shape}")
    print(f"  param vector norm  : {np.linalg.norm(params):.4f}")

    # Round-trip check
    ctrl2 = Controller()
    ctrl2.set_params(params)
    params2 = ctrl2.get_params()
    print(f"  set/get round-trip : {'OK' if np.allclose(params, params2) else 'FAIL'}")

    # Single-step no-batch
    z1 = torch.randn(cfg.LATENT_SIZE)
    h1 = torch.randn(cfg.HIDDEN_SIZE)
    a1 = ctrl(z1, h1)
    print(f"\n  Single-step (no batch) action : {a1.detach().numpy().round(3)}")