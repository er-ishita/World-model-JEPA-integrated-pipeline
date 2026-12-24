# World Models with I-JEPA for CarRacing-v3

Can a driving agent learn a more useful visual representation by matching a pretrained vision model? This project adds an **I-JEPA alignment loss** to the [World Models](https://worldmodels.github.io/) architecture and tests how its weight (γ) affects driving reward in Gymnasium's [CarRacing-v3](https://gymnasium.farama.org/environments/box2d/car_racing/).

**[Open the full pipeline notebook](notebooks/world_model_jepa.ipynb)** · [Results](#results) · [Setup](#setup) · [Baseline scripts](#baseline-scripts)

## Results

**γ = 100 achieved the highest mean reward in the 200-rollout sweep: 342.0 ± 208.7.** The strongest linear probe in that sweep was γ = 0.5, not γ = 100. Recovering more of the teacher's features did not consistently translate into better driving.

| Experiment | Rollouts | γ | Tag | Mean reward | Reward SD | Probe R² |
|---:|---:|---:|:---|---:|---:|---:|
| 1 | 2,000 | 0.5 | `g0_5` | 642.9 | 187.5 | −0.027 |
| 2 | 200 | 10 | `g10` | 32.8 | 29.8 | 0.297 |
| 3 | 200 | 50 | `g50` | 5.4 | 54.5 | 0.313 |
| 4 | 200 | 100 | `g100` | **342.0** | 208.7 | 0.308 |
| 5 | 200 | 200 | `g200` | −23.5 | 18.7 | 0.312 |
| 6 | 200 | 150 | `g150` | 37.5 | 39.5 | 0.315 |
| 7 | 200 | 0.5 | `g0_5` | 112.4 | 48.9 | **0.322** |

### Training budgets

| Runs | Rollouts × max steps | VAE epochs | MDN-RNN epochs | CMA-ES generations |
|:---|---:|---:|---:|---:|
| Initial run (1) | 2,000 × 1,000 | 20 | 40 | 70 |
| Reduced sweep (2–7) | 200 × 600 | 8 | 12 | 20 |

The initial run took over 100 hours, so the sweep used fewer frames and shorter training. Experiment 1 had the highest overall reward, but its larger budget prevents a direct comparison with the sweep. Experiment 7 repeats γ = 0.5 at the smaller budget.

The notebook reports mean and standard deviation of episode returns over 20 evaluation episodes. **Probe R²** measures how well ridge regression predicts cached I-JEPA embeddings from VAE encoder means. The probe uses up to 4,000 frames in order, fitting on the first 80% and scoring on the remaining 20%. This is a frame split, not a separate set of unseen tracks.

**Next experiment:** train γ = 100 at the larger rollout budget and compare it with γ = 0.5 under matched conditions. The current sweep does not establish an optimal γ or an improvement over a no-alignment baseline.

## How the pipeline works

1. **Collect rollouts.** Store 64 × 64 RGB frames and continuous steering, gas and brake actions.
2. **Cache visual targets.** Freeze Meta's [I-JEPA ViT-H/14](https://huggingface.co/facebook/ijepa_vith14_1k) and average its patch tokens into a 1,280-dimensional target per frame.
3. **Train the VAE.** Encode each frame as a 32-dimensional latent vector. A projection head predicts the teacher embedding from that vector.
4. **Learn dynamics.** An MDN-RNN predicts a mixture of five Gaussians for the next latent state given the current latent, action and recurrent memory.
5. **Train and evaluate the controller.** CMA-ES optimizes a linear controller that uses the latent vector and the 256-dimensional recurrent state. The teacher is not needed to drive.

The VAE objective is

$$
\mathcal{L} = \mathcal{L}_{\mathrm{reconstruction}} + D_{\mathrm{KL}} + \gamma\,\mathcal{L}_{\mathrm{JEPA}}.
$$

The alignment term is mean squared error between the normalized projection and teacher target. Its weighted contribution was small in the initial γ = 0.5 run, motivating the larger weights in the sweep.

## Setup

From the repository root, create a Python 3.11 environment:

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux/macOS. For GPU training, install the appropriate [PyTorch build](https://pytorch.org/get-started/locally/) first. Then run:

```bash
python -m pip install -r requirements.txt
jupyter lab notebooks/world_model_jepa.ipynb
```

Select the environment's kernel and run the notebook from top to bottom. The first cache pass downloads the pretrained weights from Hugging Face. CUDA is recommended; the notebook falls back to CPU. Lower `JBATCH` if embedding extraction exceeds GPU memory.

### Running another experiment

- The notebook defaults to γ = 100 and the reduced budget. To try another weight on the same data, change `GAMMA`, rerun the settings cell, then run stages 3–6. Rollouts and teacher targets are shared.
- Artifacts default to `data/wmjepa/`. Set `WMJEPA_WORK` before starting Jupyter to use a different directory. **Use a fresh directory for a new dataset or training budget.** Checkpoints and latents are keyed by γ, so experiments 1 and 7 otherwise share the same tag.
- `MAX_RUNTIME` sets the time budget in seconds (default: 360000). If a stage stops early, restart the kernel and resume that stage before continuing. Only load checkpoints you trust.

## Baseline scripts

The [Python scripts](src/) implement the original World Models pipeline **without I-JEPA**. They use [their own configuration](src/config.py) and do not reproduce the γ sweep. Run them from the repository root in this order:

```bash
python src/collect_data.py
python src/train_vae.py
python src/train_mdn_rnn.py
python src/train_controller.py
python src/train_controller.py --eval-only --n-eval 20
```

Use `--help` on each script for overrides. Baseline rollouts, model checkpoints and logs go to `data/rollouts/`, `checkpoints/` and `logs/`. Generated artifacts and local environments are excluded from Git.

## References

- Ha & Schmidhuber (2018). [World Models](https://arxiv.org/abs/1803.10122).
- Assran et al. (2023). [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243).
