"""The training corpus (train.npz from the challenge) and the clip sampler.

A training clip is 8 frames at offsets -10, -5, 0, 5, ..., 25 environment steps from a random time t, with the 25
actions a[t], ..., a[t+24] grouped into 5 chunks of 5 steps. Its 6 windows of 3 consecutive frames are the encoder
inputs at t, t+5, ..., t+25.
"""

from __future__ import annotations

import os

import numpy as np
import torch

SPAN_BACK, SPAN_FWD, SKIP, HORIZON = 10, 25, 5, 5
OFFS = np.arange(-SPAN_BACK, SPAN_FWD + 1, SKIP)  # 8 frame offsets: -10, -5, 0, 5, ..., 25


class Corpus:
    """Loads train.npz (frames uint8 [N, 64, 64, 3], actions float32 [N, 2], offsets int64 [E + 1]) into memory."""

    def __init__(self, root, device="cpu"):
        path = os.path.join(root, "train.npz") if os.path.isdir(root) else root
        print("loading frames into memory ...", flush=True)
        with np.load(path) as z:
            frames, actions, self.offsets = z["frames"], z["actions"], np.asarray(z["offsets"])
        self.lengths = np.diff(self.offsets)
        self.env = (self.lengths == 100).astype(np.int64)  # 0 = wall (50-step episodes), 1 = maze (100-step)
        self.device = torch.device(device)
        self.frames = torch.from_numpy(np.ascontiguousarray(frames))  # kept in host memory
        self.actions = torch.from_numpy(np.ascontiguousarray(actions)).to(self.device)
        print(f"frames {tuple(self.frames.shape)}, {len(self.lengths)} episodes", flush=True)

    def sampler(self, episodes, batch, seed=0):
        """Yields (frames uint8 [B, 8, 64, 64, 3], actions [B, 5, 10], episode ids [B]) forever. Episodes are drawn
        uniformly, then t uniformly in [10, T - 26]."""
        g = np.random.default_rng(seed)
        episodes = np.asarray(episodes)
        offs = torch.as_tensor(OFFS, device=self.device)
        ar = torch.arange(SPAN_FWD, device=self.device)
        while True:
            e = g.choice(episodes, batch)
            lo, hi = SPAN_BACK, self.lengths[e] - 1 - SPAN_FWD
            t = lo + (g.random(batch) * (hi - lo + 1)).astype(np.int64)
            base = torch.as_tensor(self.offsets[e] + t, device=self.device)
            rows = base[:, None] + offs[None]
            fr = self.frames[rows.to(self.frames.device)]
            fr = (fr.pin_memory() if self.device.type == "cuda" else fr).to(self.device, non_blocking=True)
            act = self.actions[base[:, None] + ar[None]].reshape(batch, HORIZON, 2 * SKIP)
            yield fr, act, torch.as_tensor(e, device=self.device)


def to_model_frames(u8):
    """uint8 [..., 64, 64, 3] -> float [..., 3, 64, 64] in [0, 1]."""
    return u8.float().div(255).movedim(-1, -3)
