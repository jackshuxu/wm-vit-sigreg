"""Train the world model on the challenge corpus (self-supervised: frames and actions only).

    python train.py --corpus path/to/corpus --out runs/main                       # config.json, as submitted
    python train.py --corpus path/to/corpus --out runs/x --cfg '{"seed": 1}'      # override any config entry

The loss, on clips of 8 frames (6 encoder windows at t, t+5, ..., t+25) and the 5 action chunks between them:
    25   * MSE(predicted z_k, encoded z_k), k = 1..5, rolling out from the encoded z_0
  + 0.5  * SIGReg(z) + 0.5 * SIGReg(z - clip mean of z), each computed separately per environment
  + 0.5  * InfoNCE: each prediction picks its own target among the batch's targets at that horizon
  + 1.0  * temporal InfoNCE: ... among ALL windows of the batch, including its own clip's other times
  + 4.0  * action contrast: the rollout under the true actions must be closer to the real future than rollouts
           of the same start under 15 distractor action sequences
  + 1.0  * inverse dynamics: a linear head recovers each action chunk from consecutive encoded latents
  + 0.5  * inverse cycle: the same head recovers it from consecutive PREDICTED latents
Weights are kept as an exponential moving average (0.999); the EMA weights are what gets exported.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import Corpus, to_model_frames
from model import ADIM, HORIZON, build, count_macs

CONFIG = json.loads((Path(__file__).parent / "config.json").read_text())


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularizer (LeJEPA, arXiv 2511.08544; as used by LeWorldModel, 2603.19312):
    the Epps-Pulley statistic of random 1-D projections of the embeddings against N(0, 1)."""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        w = torch.full((knots,), 2 * dt, dtype=torch.float32)
        w[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", w * window)

    def forward(self, proj):  # proj [T, B, D]
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A / A.norm(p=2, dim=0)
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        return ((err @ self.weights) * proj.size(-2)).mean()


def info_nce(pred, target, temp):
    logits = F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).T / temp
    return F.cross_entropy(logits, torch.arange(len(pred), device=pred.device))


def action_candidates(actions, m):
    """[B, 5, 10] true chunks -> [B, m, 5, 10] distractors: half are other samples' sequences, half are Gaussian
    perturbations of the truth (sigma 0.05 to 1.0 times the action std 0.64), clipped to the sample's action range."""
    b = actions.shape[0]
    n_other = m // 2
    shift = torch.randint(1, b, (b, n_other), device=actions.device)
    other = actions[(torch.arange(b, device=actions.device)[:, None] + shift) % b]
    sig = torch.tensor([0.05, 0.1, 0.25, 0.5, 1.0], device=actions.device)[
        torch.randint(0, 5, (b, m - n_other), device=actions.device)] * 0.64
    lim = actions.abs().flatten(1).max(1).values.view(b, 1, 1, 1)
    pert = actions[:, None] + sig[..., None, None] * torch.randn(b, m - n_other, *actions.shape[1:],
                                                                 device=actions.device)
    pert = torch.maximum(torch.minimum(pert, lim), -lim)
    return torch.cat([other, pert], 1)


def action_nce(pred_true, pred_neg, target, temp):
    """Cross-entropy of the true-action rollout against the distractor rollouts, scored by the mean squared distance
    to the real future latents over the horizon. pred_true [B, K, D], pred_neg [B, M, K, D], target [B, K, D]."""
    d_true = (pred_true - target).pow(2).mean((-1, -2))[:, None]
    d_neg = (pred_neg - target[:, None]).pow(2).mean((-1, -2))
    logits = -torch.cat([d_true, d_neg], 1) / temp
    return F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=logits.device))


def losses(model, inv_head, frames_u8, actions, cfg, sigreg, nce_scale, env):
    frames = to_model_frames(frames_u8)  # [B, 8, 3, 64, 64]
    b = frames.shape[0]
    target = model.encoder.encode_seq(frames)  # [B, 6, D]: the windows at t, t+5, ..., t+25
    with torch.autocast(target.device.type, enabled=False):
        target = target.float()
        actions = actions.float()
        z0, tgt = target[:, 0], target[:, 1:]
        pred = model.rollout(z0, actions)[:, 1:]  # [B, 5, D]
        out = {}
        temp = (1.0 / nce_scale.float().exp()).clamp(0.01, 1.0)  # learned InfoNCE temperature
        out["temp"] = temp.detach()
        out["pred"] = F.mse_loss(pred, tgt)
        # SIGReg on the learned dims (not the keypoint skip), across the batch and on within-clip deviations, each
        # computed within one environment and weighted by its share of the batch
        tr = target[..., :cfg["dim"]]
        dv = tr - tr.mean(1, keepdim=True)
        if cfg.get("sig_per_env", True):
            groups = [env == v for v in (0, 1) if int((env == v).sum()) > 1]
        else:  # ablation: one SIGReg over the mixed batch
            groups = [torch.ones_like(env, dtype=torch.bool)]

        def sg(x):
            return sum(sigreg(x[g].transpose(0, 1)) * g.float().mean() for g in groups)
        out["sigreg"] = sg(tr)
        out["sigreg_t"] = sg(dv)
        loss = cfg["w_pred"] * out["pred"] + cfg["lam"] * out["sigreg"] + cfg["lam_t"] * out["sigreg_t"]
        out["nce"] = sum(info_nce(pred[:, k], target[:, k + 1], temp) for k in range(HORIZON)) / HORIZON
        loss = loss + cfg["w_nce"] * out["nce"]
        p = F.normalize(pred.flatten(0, 1), dim=-1)  # row i*5 + (k-1)
        t = F.normalize(target.flatten(0, 1), dim=-1)  # row i*6 + k
        labels = (torch.arange(b, device=p.device)[:, None] * (HORIZON + 1)
                  + torch.arange(1, HORIZON + 1, device=p.device)[None]).flatten()
        out["nce_t"] = F.cross_entropy(p @ t.T / temp, labels)
        loss = loss + cfg["w_nce_t"] * out["nce_t"]
        m = cfg["act_neg"]
        cand = action_candidates(actions, m)
        rn = model.rollout(z0.repeat_interleave(m, 0), cand.flatten(0, 1))[:, 1:].view(b, m, HORIZON, -1)
        out["act"] = action_nce(pred, rn, tgt, cfg["act_temp"])
        loss = loss + cfg["w_act"] * out["act"]
        zs = torch.cat([z0[:, None], pred], 1)  # z0 and the 5 predicted latents
        out["inv_cycle"] = F.mse_loss(inv_head(torch.cat([zs[:, :-1], zs[:, 1:]], -1).flatten(0, 1)),
                                      actions.flatten(0, 1))
        loss = loss + cfg["w_inv_cycle"] * out["inv_cycle"]
        out["inv"] = F.mse_loss(inv_head(torch.cat([target[:, :-1], target[:, 1:]], -1).flatten(0, 1)),
                                actions.flatten(0, 1))
        loss = loss + cfg["w_inv"] * out["inv"]
        out["loss"] = loss
    return out


def lr_at(step, cfg):
    """Linear warmup, then cosine decay to min_lr_frac over `steps` (training may stop earlier, at `stop_at`)."""
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    p = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    lo = cfg["lr"] * cfg["min_lr_frac"]
    return lo + (cfg["lr"] - lo) * 0.5 * (1 + math.cos(math.pi * p))


def prefetch(gen, depth=4):
    """Run the batch generator in a background thread."""
    q = queue.Queue(depth)
    threading.Thread(target=lambda: [q.put(x) for x in gen], daemon=True).start()
    while True:
        yield q.get()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="folder holding train.npz (or the file itself)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="{}", help="JSON overrides of config.json")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = dict(CONFIG)
    cfg.update(json.loads(args.cfg))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cfg.json").write_text(json.dumps(cfg, indent=1))
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else
                                       "mps" if torch.backends.mps.is_available() else "cpu"))
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model = build(cfg)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, "
          f"MACs/sample {count_macs(model) / 1e6:.1f}M", flush=True)
    model.to(dev)
    zdim = model.predictor.out.out_features  # dim + the keypoint skip
    inv_head = nn.Linear(2 * zdim, ADIM).to(dev)  # linear inverse-dynamics head (z_t, z_t+1) -> action chunk
    sigreg = SIGReg(cfg["sig_knots"], cfg["sig_proj"]).to(dev)
    nce_scale = nn.Parameter(torch.tensor(math.log(1.0 / cfg["nce_temp"]), device=dev))  # log 1 / temperature
    params = list(model.parameters()) + list(inv_head.parameters()) + [nce_scale]
    opt = torch.optim.AdamW([{"params": [p for p in params if p.ndim >= 2], "weight_decay": cfg["wd"]},
                             {"params": [p for p in params if p.ndim < 2], "weight_decay": 0}], lr=cfg["lr"])
    use_amp = cfg["amp"] and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = copy.deepcopy(model).eval()

    corpus = Corpus(args.corpus, device=dev)
    ids = np.arange(len(corpus.lengths))
    train_eps = ids if cfg["val_every"] <= 0 else ids[ids % cfg["val_every"] != 0]  # every val_every-th held out
    print(f"train episodes {len(train_eps)}", flush=True)
    it = prefetch(corpus.sampler(train_eps, cfg["batch"], seed=cfg["seed"] * 1000))
    env_t = torch.as_tensor(corpus.env, device=dev)

    log = open(out / "train_log.jsonl", "a")
    t0, agg, step = time.time(), {}, 0
    model.train()
    while step < (cfg["stop_at"] or cfg["steps"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        fr, act, ep = next(it)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            L = losses(model, inv_head, fr, act, cfg, sigreg, nce_scale, env_t[ep])
        opt.zero_grad(set_to_none=True)
        scaler.scale(L["loss"]).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            d = min(cfg["ema"], (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        for k, v in L.items():
            agg[k] = agg.get(k, 0.0) + float(v.detach())
        step += 1
        if step % cfg["log_every"] == 0:
            rec = {k: v / cfg["log_every"] for k, v in agg.items()}
            rec.update(step=step, lr=lr_at(step, cfg), gnorm=float(gn), sps=cfg["log_every"] / (time.time() - t0))
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            agg, t0 = {}, time.time()
            if not all(math.isfinite(v) for k, v in rec.items() if k in L):
                raise SystemExit("non-finite loss")
        if cfg["snap_every"] and step % cfg["snap_every"] == 0:
            (out / "snaps").mkdir(exist_ok=True)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "step": step, "cfg": cfg},
                       out / "snaps" / f"step{step:06d}.pt")
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "step": step, "cfg": cfg}, out / "final.pt")
    print(f"done: {out / 'final.pt'} (step {step}); export with: python export.py {out / 'final.pt'} model.onnx")


if __name__ == "__main__":
    main()
