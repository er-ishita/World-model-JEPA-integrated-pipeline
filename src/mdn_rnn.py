"""
Step 3 — M Model: MDN-RNN (Mixed Density Network + LSTM)
==========================================================
Predicts the distribution over next latent states given current latent + action.

Architecture:
  Input  : [z_t, a_t]  — concatenated latent (32) + action (3) = 35-dim
  LSTM   : hidden_size=256, 1 layer
  Output : MDN head → (π, μ, σ) for a mixture of 5 Gaussians over z_{t+1}

Why a Mixture of Gaussians?
  A single Gaussian would force unimodal predictions — but the future is
  genuinely multimodal (e.g. a corner ahead could resolve left OR right).
  A mixture lets the model maintain multiple hypotheses simultaneously.
  The paper uses 5 components; each component has its own mean, std, and
  mixing coefficient π (softmax-normalised).

MDN output dimensions:
  π  : (B, T, num_mixtures)             — mixture weights (softmax)
  μ  : (B, T, num_mixtures, latent_size) — component means
  σ  : (B, T, num_mixtures, latent_size) — component stds (exp to enforce >0)

Loss:
  Negative log-likelihood of z_{t+1} under the predicted mixture:
  -log Σ_k  π_k · N(z_{t+1} | μ_k, σ_k)
  Computed stably via log-sum-exp trick.

Usage:
  from mdn_rnn import MDNRNN
  model = MDNRNN().to(device)
  # Training forward (returns sequence of MDN params)
  pi, mu, sigma, hidden = model(z_seq, a_seq)
  # Single-step inference
  pi, mu, sigma, hidden = model(z_t, a_t, hidden)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg

# Type alias for LSTM hidden state
HiddenState = Tuple[torch.Tensor, torch.Tensor]


# ── MDN head ──────────────────────────────────────────────────────────────────

class MDNHead(nn.Module):
    """
    Takes LSTM output → produces MDN parameters (π, μ, σ).

    Linear projection from hidden_size → num_mixtures * (1 + 2*latent_size)
      - 1           per mixture : logit for π (mixing coefficient)
      - latent_size per mixture : μ (mean of that Gaussian component)
      - latent_size per mixture : log σ (log std, exponentiated to get σ > 0)
    """
    def __init__(self, hidden_size: int, latent_size: int, num_mixtures: int):
        super().__init__()
        self.latent_size  = latent_size
        self.num_mixtures = num_mixtures

        # One linear layer for all MDN parameters
        out_dim = num_mixtures * (1 + 2 * latent_size)
        self.fc = nn.Linear(hidden_size, out_dim)

    def forward(self, h: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            h : LSTM output, shape (B, T, hidden_size) or (B, hidden_size)
        Returns:
            pi    : (B, T, K)      mixture weights, sum to 1
            mu    : (B, T, K, Z)   component means
            sigma : (B, T, K, Z)   component stds (> 0)
        where K = num_mixtures, Z = latent_size
        """
        squeeze = h.dim() == 2
        if squeeze:
            h = h.unsqueeze(1)      # (B, 1, H) for uniform handling

        B, T, _ = h.shape
        K, Z = self.num_mixtures, self.latent_size

        out = self.fc(h)            # (B, T, K*(1+2Z))

        # Split into π logits, μ, log σ
        pi_logits = out[..., :K]                          # (B, T, K)
        mu        = out[..., K : K + K*Z]                # (B, T, K*Z)
        log_sigma = out[..., K + K*Z :]                  # (B, T, K*Z)

        # Reshape μ and σ
        mu        = mu.view(B, T, K, Z)
        log_sigma = log_sigma.view(B, T, K, Z)

        # π: softmax over mixtures → probabilities summing to 1
        pi = F.softmax(pi_logits, dim=-1)                # (B, T, K)

        # σ: exp(log σ) guarantees positivity; clamp for numerical stability
        sigma = torch.exp(log_sigma).clamp(min=1e-4, max=10.0)  # (B, T, K, Z)

        if squeeze:
            pi    = pi.squeeze(1)       # (B, K)
            mu    = mu.squeeze(1)       # (B, K, Z)
            sigma = sigma.squeeze(1)    # (B, K, Z)

        return pi, mu, sigma


# ── MDN-RNN ───────────────────────────────────────────────────────────────────

class MDNRNN(nn.Module):
    """
    LSTM + MDN head for world modelling.

    The LSTM consumes the sequence [z_t, a_t] and produces hidden states h_t.
    The MDN head converts h_t → distribution parameters for z_{t+1}.

    Supports:
      - Full sequence forward (training): pass (z, a) of shape (B, T, *)
      - Single-step (inference):          pass (z, a) of shape (B, 1, *) or (B, *)
        with explicit hidden state for autoregressive rollout
    """
    def __init__(self,
                 latent_size:  int = cfg.LATENT_SIZE,
                 action_size:  int = cfg.ACTION_SIZE,
                 hidden_size:  int = cfg.HIDDEN_SIZE,
                 num_mixtures: int = cfg.NUM_MIXTURES):
        super().__init__()
        self.latent_size  = latent_size
        self.action_size  = action_size
        self.hidden_size  = hidden_size
        self.num_mixtures = num_mixtures

        # LSTM input: concatenated [z, a]
        self.lstm = nn.LSTM(
            input_size=latent_size + action_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )

        self.mdn_head = MDNHead(hidden_size, latent_size, num_mixtures)

    def forward(self,
                z: torch.Tensor,
                a: torch.Tensor,
                hidden: Optional[HiddenState] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, HiddenState]:
        """
        Args:
            z      : latent vectors,  (B, T, latent_size) or (B, latent_size)
            a      : actions,         (B, T, action_size) or (B, action_size)
            hidden : optional LSTM state (h_n, c_n) each (1, B, hidden_size)
        Returns:
            pi, mu, sigma : MDN parameters for z_{t+1}
            hidden        : updated LSTM state for next step
        """
        # Handle unbatched single-step input
        if z.dim() == 2:
            z = z.unsqueeze(1)    # (B, 1, Z)
            a = a.unsqueeze(1)    # (B, 1, A)

        # Concatenate latent and action along feature dim
        x = torch.cat([z, a], dim=-1)          # (B, T, Z+A)

        lstm_out, hidden = self.lstm(x, hidden) # lstm_out: (B, T, H)

        pi, mu, sigma = self.mdn_head(lstm_out) # MDN parameters

        return pi, mu, sigma, hidden

    def init_hidden(self, batch_size: int,
                    device: torch.device) -> HiddenState:
        """Initialise LSTM hidden state to zeros."""
        h = torch.zeros(1, batch_size, self.hidden_size, device=device)
        c = torch.zeros(1, batch_size, self.hidden_size, device=device)
        return (h, c)

    @torch.no_grad()
    def sample_next_latent(self, pi: torch.Tensor, mu: torch.Tensor,
                           sigma: torch.Tensor) -> torch.Tensor:
        """
        Sample z_{t+1} from the predicted mixture distribution.
        Used during dream rollouts / controller evaluation in the world model.

        Args:
            pi    : (B, K)    mixture weights
            mu    : (B, K, Z) component means
            sigma : (B, K, Z) component stds
        Returns:
            z_next : (B, Z)   sampled next latent
        """
        # Accept (B, K, Z) single-step or (B, T, K, Z) sequence
        if mu.dim() == 4:
            pi, mu, sigma = pi[:, -1], mu[:, -1], sigma[:, -1]
        B, K, Z = mu.shape

        # 1. Sample which component to use (categorical over π)
        mix_idx = torch.multinomial(pi, num_samples=1).squeeze(1)  # (B,)

        # 2. Gather the chosen component's μ and σ
        mix_idx_exp = mix_idx.view(B, 1, 1).expand(B, 1, Z)
        mu_sel    = mu.gather(1, mix_idx_exp).squeeze(1)    # (B, Z)
        sigma_sel = sigma.gather(1, mix_idx_exp).squeeze(1) # (B, Z)

        # 3. Sample from N(μ_k, σ_k)
        eps = torch.randn_like(mu_sel)
        return mu_sel + sigma_sel * eps                      # (B, Z)


# ── MDN-RNN Loss ──────────────────────────────────────────────────────────────

def mdn_loss(pi: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor,
             z_next: torch.Tensor) -> torch.Tensor:
    """
    Negative log-likelihood of z_next under the predicted Gaussian mixture.

    NLL = -log Σ_k  π_k · N(z_next | μ_k, σ_k)

    Computed using the log-sum-exp trick for numerical stability:
      log Σ_k exp(log π_k + log N(...))

    log N(x | μ, σ) = -0.5 * [(x-μ)²/σ² + 2·log σ + log(2π)]

    Args:
        pi     : (B, T, K)       mixture weights
        mu     : (B, T, K, Z)    component means
        sigma  : (B, T, K, Z)    component stds
        z_next : (B, T, Z)       ground-truth next latent
    Returns:
        scalar loss (mean over batch and time)
    """
    B, T, K, Z = mu.shape

    # Expand z_next to match mixture shape: (B, T, 1, Z) → (B, T, K, Z)
    z_next_exp = z_next.unsqueeze(2).expand_as(mu)

    # Log probability under each Gaussian component: (B, T, K, Z)
    log_prob_per_dim = (
        -0.5 * ((z_next_exp - mu) / sigma).pow(2)
        - sigma.log()
        - 0.5 * torch.log(torch.tensor(2 * torch.pi, device=mu.device))
    )

    # Sum log probs over latent dims (independence assumption): (B, T, K)
    log_prob = log_prob_per_dim.sum(dim=-1)

    # Add log mixture weights: (B, T, K)
    log_pi = torch.log(pi.clamp(min=1e-8))
    log_mixture = log_pi + log_prob

    # Log-sum-exp over mixtures → (B, T), then negate for NLL
    nll = -torch.logsumexp(log_mixture, dim=-1)

    return nll.mean()


# ── Quick sanity check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    model = MDNRNN().to(device)
    total = sum(p.numel() for p in model.parameters())
    lstm  = sum(p.numel() for p in model.lstm.parameters())
    mdn   = sum(p.numel() for p in model.mdn_head.parameters())
    print(f"MDN-RNN Parameters")
    print(f"  LSTM     : {lstm:,}")
    print(f"  MDN head : {mdn:,}")
    print(f"  Total    : {total:,}")

    B, T = 4, 32
    z = torch.randn(B, T, cfg.LATENT_SIZE).to(device)
    a = torch.randn(B, T, cfg.ACTION_SIZE).to(device)

    pi, mu, sigma, hidden = model(z, a)
    print(f"\nForward pass (B={B}, T={T})")
    print(f"  pi shape    : {pi.shape}")       # (4, 32, 5)
    print(f"  mu shape    : {mu.shape}")       # (4, 32, 5, 32)
    print(f"  sigma shape : {sigma.shape}")    # (4, 32, 5, 32)
    print(f"  h shape     : {hidden[0].shape}")# (1, 4, 256)

    # Loss on the NEXT timestep's latents (shift by 1)
    z_next = z[:, 1:, :]
    loss   = mdn_loss(pi[:, :-1], mu[:, :-1], sigma[:, :-1], z_next)
    print(f"\n  MDN NLL loss : {loss.item():.4f}")

    # Single-step inference
    z1 = torch.randn(B, cfg.LATENT_SIZE).to(device)
    a1 = torch.randn(B, cfg.ACTION_SIZE).to(device)
    pi1, mu1, sigma1, h1 = model(z1, a1, hidden)
    z_sampled = model.sample_next_latent(pi1, mu1, sigma1)
    print(f"\n  Single-step z_sampled : {z_sampled.shape}")  # (4, 32)
    print(f"  π sum check           : {pi1.sum(dim=-1).mean():.4f}")  # should be 1.0