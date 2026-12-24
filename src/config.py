"""
World Models (Ha & Schmidhuber, 2018) — Central Config
All hyperparameters and paths live here. Edit this file to tune the project.
"""

# ── Paths ──────────────────────────────────────────────────────────────────────
ROLLOUT_DIR      = "data/rollouts"
VAE_CKPT         = "checkpoints/vae/best.pt"
MDRNN_CKPT       = "checkpoints/mdn_rnn/best.pt"
CONTROLLER_CKPT  = "checkpoints/controller/best.pt"
LOG_DIR          = "logs"

# ── Environment ────────────────────────────────────────────────────────────────
ENV_NAME         = "CarRacing-v3"
ACTION_SIZE      = 3          # [steering, gas, brake] — all continuous
IMG_SIZE         = 64         # frames resized to 64×64

# ── Data Collection ────────────────────────────────────────────────────────────
NUM_ROLLOUTS     = 500        # total random rollouts to collect
MAX_STEPS        = 1000       # max steps per rollout
BROWNIAN_SIGMA   = 0.3        # std for Brownian action noise (paper default)
NUM_WORKERS      = 4          # parallel workers for data collection

# ── VAE ────────────────────────────────────────────────────────────────────────
LATENT_SIZE      = 32         # z dimension (paper: 32)
VAE_LR           = 1e-4
VAE_BATCH_SIZE   = 32
VAE_EPOCHS       = 10
KL_TOLERANCE     = 0.5        # free bits — KL clamped above this per dim

# ── MDN-RNN ────────────────────────────────────────────────────────────────────
HIDDEN_SIZE      = 256        # LSTM hidden state size (paper: 256)
NUM_MIXTURES     = 5          # number of Gaussian mixture components
MDRNN_LR         = 1e-3
MDRNN_BATCH_SIZE = 32
MDRNN_SEQ_LEN    = 32         # BPTT sequence length
MDRNN_EPOCHS     = 10
MDRNN_GRAD_CLIP  = 1.0

# ── Controller ─────────────────────────────────────────────────────────────────
# Input dim = LATENT_SIZE + HIDDEN_SIZE = 288
CTRL_INPUT_SIZE  = LATENT_SIZE + HIDDEN_SIZE   # 288
CTRL_N_SAMPLES   = 16         # rollouts per CMA-ES candidate evaluation
CTRL_POP_SIZE    = 64         # CMA-ES population size
CTRL_TARGET      = 900        # stop training once this score is reached
CTRL_MAX_ITER    = 200        # max CMA-ES generations
CTRL_SIGMA0      = 0.1        # CMA-ES initial step size