# ViT world model with per-environment SIGReg

Training code for our best submission to the
[Stable World Models Challenge](https://galilai-group.github.io/stable-challenge-world-models/): an action-conditioned
latent world model trained self-supervised on the challenge corpus (frames and actions only, no states, rewards or
pretrained weights). It scored **1.127** on the hidden leaderboard, where the organizers' reference model is 1.0.

This repository contains only what that model uses. `train.py` reproduces the original training run exactly: on CPU
with the same seed, it gives the same losses and the same weights, bit for bit, as the code the submission was trained
with. Loading the submitted checkpoint into `model.py` and exporting it with `export.py` gives a model whose outputs
match the uploaded file exactly.

## Model

The contract: given the last three frames `o[t-10], o[t-5], o[t]` (64×64 RGB) and the next 25 actions, output
`z[:, 0]` (the embedding of the current observation) and `z[:, k]`, the predicted embedding of the observation
`5k` steps later, for k = 1..5. Output width 768.

**Encoder** (`model.Encoder`, 4.9M of the 8.15M parameters)
- Input: the 3 frames stacked as 9 channels, plus 2 coordinate channels (CoordConv).
- Convolutional stem: 3×3 stride-2 conv (11 → 48 channels, 64 → 32 px), 3×3 stride-2 conv (48 → 96, 32 → 16),
  then a 2×2 stride-2 patch embedding (96 → 192, 16 → 8). Each of the 64 tokens covers an 8×8 pixel area.
- Transformer: 4 pre-norm blocks, width 192, 3 heads of 64, MLP 768, learned position embedding.
- Readout: each token reduced to 32 numbers; the 8×8 grid is flattened (2,048 numbers), not pooled, so every
  location keeps its own features.
- Keypoints: a small per-frame CNN gives 8 spatial soft-argmax keypoints per frame (48 coordinates for 3 frames).
- Projection: MLP (2,048 + 48 → 1,024 → 768).
- During training the raw keypoint coordinates are also appended to z (stop-gradient), giving 816 numbers; the
  exported model outputs the first 768.

**Predictor** (`model.Predictor`): `z_{k+1} = z_k + Δ(z_k, a_k)`. The 10-number action chunk is embedded by a
two-layer MLP (width 128). That embedding enters the input layer (816 + 128 → 512) and conditions two residual MLP
blocks (512 → 1,024 → 512, dropout 0.1) through FiLM. The output layer starts at zero, so the untrained predictor is
the identity.

## Training objective

On clips of 8 frames (6 encoder windows at t, t+5, …, t+25) and the 5 action chunks between them, rolling the
predictor out 5 steps from the encoded z₀:

| Term | Weight | What it does |
|---|---|---|
| Prediction MSE | 25 | predicted z_k vs encoded z_k, k = 1..5; no stop-gradient, no EMA target |
| SIGReg, across the batch | 0.5 | pushes the embeddings toward an isotropic Gaussian (Epps–Pulley test on 1,024 random projections) |
| SIGReg, within clips | 0.5 | the same on each clip's deviations from its mean, so the moving agent keeps spread |
| Temporal InfoNCE | 1.0 | each prediction must pick out its own target among all windows in the batch, including its own clip's other times |
| InfoNCE per horizon | 0.5 | ... among the batch's targets at the same horizon |
| Action contrast | 4.0 | the rollout under the true actions must be closer to the real future than rollouts under 15 distractor sequences (7 from other clips, 8 Gaussian perturbations of the truth) |
| Inverse dynamics | 1.0 | a linear head recovers each action chunk from consecutive encoded latents |
| Inverse cycle | 0.5 | the same head recovers it from consecutive predicted latents |

Both SIGReg terms are computed **separately for each environment** (wall and maze, identified by episode length)
and weighted by each environment's share of the batch. The corpus mixes two environments. Computed over the mixed
batch, the regularizer can be satisfied by the spread between environments while one environment's agent collapses
to a point; per-environment computation removes that option.

The InfoNCE temperature is learned (starts at 0.05). The SIGReg terms apply to the 768 learned numbers, not the
keypoint skip.

**Optimization:** AdamW, lr 1e-3, weight decay 1e-4 (matrices only), batch 256, gradient clipping at 1.0, 1,000
warmup steps, then cosine decay to 1% over a 10,000-step schedule. Training stops at step 5,000. Mixed precision
(fp16) on GPU. Weights are kept as an exponential moving average (0.999), and the EMA weights are exported. The
submitted model was trained on all 3,332 corpus episodes in about 22 minutes on one 11 GB GPU.

## Usage

```bash
pip install -r requirements.txt
# train.npz from the challenge (see its README), in a folder, e.g. corpus/
python train.py --corpus corpus --out runs/main                 # the submitted configuration (config.json)
python export.py runs/main/final.pt model.onnx                  # EMA weights, 768 dims, float16 storage (15.8 MiB)
```

Then validate the file with `test_submission.py` from the
[challenge repository](https://github.com/galilai-group/stable-challenge-world-models) before uploading.

Any config entry can be overridden, e.g. `--cfg '{"seed": 1, "val_every": 10}'` (`val_every: 10` holds out every
10th episode). `train.py` saves EMA and online weights every 1,000 steps in `runs/<name>/snaps/`, and `export.py`
takes any of them. On GPU with mixed precision, runs are not bit-reproducible; on CPU they are.

## Files

| File | Contents |
|---|---|
| `model.py` | encoder, predictor, world model, the export wrapper |
| `train.py` | losses and the training loop |
| `data.py` | corpus loading and the clip sampler |
| `export.py` | ONNX export (opset 17) with float16 weight storage |
| `config.json` | the submitted configuration |

## References

- LeWorldModel, Maes et al. 2026 ([arXiv 2603.19312](https://arxiv.org/abs/2603.19312)): end-to-end JEPA world model with SIGReg.
- SIGReg: LeJEPA, Balestriero & LeCun 2025 ([arXiv 2511.08544](https://arxiv.org/abs/2511.08544)).
- Convolutional stem for ViTs: Xiao et al. 2021, *Early Convolutions Help Transformers See Better* ([arXiv 2106.14881](https://arxiv.org/abs/2106.14881)); hybrid ViT, Dosovitskiy et al. 2020 ([arXiv 2010.11929](https://arxiv.org/abs/2010.11929)).
- Width 192 (ViT-Tiny): Touvron et al. 2020, DeiT ([arXiv 2012.12877](https://arxiv.org/abs/2012.12877)).
- Per-location features for planning: DINO-WM, Zhou et al. 2024 ([arXiv 2411.04983](https://arxiv.org/abs/2411.04983)).
- Spatial soft-argmax keypoints: Finn et al. 2015, *Deep Spatial Autoencoders* ([arXiv 1509.06113](https://arxiv.org/abs/1509.06113)).
- Coordinate channels: Liu et al. 2018, CoordConv ([arXiv 1807.03247](https://arxiv.org/abs/1807.03247)).
- FiLM conditioning: Perez et al. 2017 ([arXiv 1709.07871](https://arxiv.org/abs/1709.07871)).
- InfoNCE: van den Oord et al. 2018 ([arXiv 1807.03748](https://arxiv.org/abs/1807.03748)).
