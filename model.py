"""The world model: (frames [B, 3, 3, 64, 64] in [0, 1], actions [B, 5, 10]) -> z [B, 6, D].

z[:, 0] is the encoder's embedding of the last three frames (it never sees the actions); z[:, k] is the predictor
rolled out k steps, each step consuming one chunk of 5 environment actions (so z[:, k] uses actions[:, :k] only).

Encoder: a ViT over the 3 stacked frames with a convolutional stem, a per-frame keypoint branch, and a flattened
per-location readout. Predictor: residual MLP blocks with FiLM conditioning on the action chunk.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

HIST, SKIP, HORIZON, SIZE, ACTION_DIM = 3, 5, 5, 64, 2
ADIM = ACTION_DIM * SKIP  # one action chunk: 5 environment steps of (x, y)


def coord_grid(n, device, dtype):
    a = torch.linspace(-1, 1, n, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(a, a, indexing="ij")
    return xx, yy


class SpatialSoftArgmax(nn.Module):
    """[B, K, H, W] -> [B, K, 2]: expected (x, y) under a per-channel spatial softmax with a learned temperature."""

    def __init__(self, k):
        super().__init__()
        self.log_temp = nn.Parameter(torch.zeros(k))

    def forward(self, x):
        b, k, h, w = x.shape
        p = torch.softmax((x * self.log_temp.exp().view(1, k, 1, 1)).flatten(2), -1).view(b, k, h, w)
        xx, yy = coord_grid(h, x.device, x.dtype)
        return torch.stack([(p * xx).sum((2, 3)), (p * yy).sum((2, 3))], -1)


class MHA(nn.Module):
    """Multi-head self-attention with explicit matmuls (exports cleanly to ONNX opset 17)."""

    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.h, self.dh = heads, dim_head
        self.qkv = nn.Linear(dim, 3 * heads * dim_head, bias=False)
        self.out = nn.Linear(heads * dim_head, dim)

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        att = torch.softmax((q @ k.transpose(-1, -2)) * self.dh ** -0.5, -1)
        return self.out((att @ v).transpose(1, 2).reshape(b, n, self.h * self.dh))


class ViTBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp):
        super().__init__()
        self.n1, self.attn = nn.LayerNorm(dim), MHA(dim, heads, dim_head)
        self.n2, self.mlp = nn.LayerNorm(dim), nn.Sequential(nn.Linear(dim, mlp), nn.GELU(), nn.Linear(mlp, dim))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class Encoder(nn.Module):
    """Three stacked RGB frames (9 channels) + 2 coordinate channels -> embedding.

    Conv stem: 3x3 stride-2 (11 -> 48 ch, 64 -> 32 px), 3x3 stride-2 (48 -> 96 ch, 32 -> 16 px), then a 2x2 stride-2
    patch embedding (96 -> 192 ch, 16 -> 8): 64 tokens of width 192, plus a learned position embedding. Four
    pre-norm transformer blocks (3 heads of 64). Each token is reduced to `bottleneck` numbers and the 8x8 grid is
    flattened (not pooled), so every location keeps its own features. A light per-frame CNN produces `kp` spatial
    soft-argmax keypoints per frame; their coordinates join the flattened grid in a two-layer projection to `dim`.
    The raw keypoint coordinates are also appended to the embedding (stop-gradient, `kp_skip`) for the predictor and
    the losses; the exported model drops them and outputs the first `dim` numbers only.
    """

    def __init__(self, dim=768, vit_dim=192, vit_depth=4, bottleneck=32, kp=8, kp_skip=True, kp_skip_scale=1.0,
                 dim_head=64, stem="conv"):
        super().__init__()
        self.kp_skip, self.kp_skip_scale = kp_skip and kp > 0, kp_skip_scale
        cin, d = HIST * 3 + 2, vit_dim
        if stem == "patch":  # ablation: plain ViT patch embedding, non-overlapping 8x8 patches
            self.stem = nn.Conv2d(cin, d, 8, stride=8)
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(cin, d // 4, 3, stride=2, padding=1), nn.GroupNorm(8, d // 4), nn.GELU(),  # 64 -> 32
                nn.Conv2d(d // 4, d // 2, 3, stride=2, padding=1), nn.GroupNorm(8, d // 2), nn.GELU(),  # 32 -> 16
                nn.Conv2d(d // 2, d, 2, stride=2))  # 16 -> 8
        self.pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.blocks = nn.ModuleList([ViTBlock(d, d // 64, dim_head, 4 * d) for _ in range(vit_depth)])
        self.norm = nn.LayerNorm(d)
        self.bott = nn.Linear(d, bottleneck)
        self.kp = kp
        feat = bottleneck * 64
        if kp:
            self.kp_net = nn.Sequential(
                nn.Conv2d(3 + 2, 32, 4, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU(),  # 32x32
                nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
                nn.Conv2d(32, kp, 3, padding=1),
            )
            self.ssm = SpatialSoftArgmax(kp)
            feat += HIST * kp * 2
        self.proj = nn.Sequential(nn.Linear(feat, 1024), nn.GELU(), nn.Linear(1024, dim))
        self.drop = nn.Dropout(0.0)

    def _proj(self, x):
        return self.proj[2](self.drop(self.proj[1](self.proj[0](x))))

    def keypoints(self, frames):
        """[N, 3, 64, 64] single frames -> [N, kp * 2] keypoint coordinates."""
        n = frames.shape[0]
        xx, yy = coord_grid(SIZE, frames.device, frames.dtype)
        coords = torch.stack([xx, yy]).unsqueeze(0).expand(n, 2, SIZE, SIZE)
        return self.ssm(self.kp_net(torch.cat([frames - 0.5, coords], 1))).reshape(n, -1) * 4.0

    def trunk(self, frames):
        """[B, 3, 3, 64, 64] -> [B, 64 * bottleneck] flattened per-location features."""
        b = frames.shape[0]
        x = frames.reshape(b, HIST * 3, SIZE, SIZE) - 0.5
        xx, yy = coord_grid(SIZE, x.device, x.dtype)
        coords = torch.stack([xx, yy]).unsqueeze(0).expand(b, 2, SIZE, SIZE)
        t = self.stem(torch.cat([x, coords], 1)).flatten(2).transpose(1, 2) + self.pos  # [b, 64, d], row-major cells
        for blk in self.blocks:
            t = blk(t)
        return self.bott(self.norm(t)).flatten(1)

    def forward(self, frames):
        b = frames.shape[0]
        f = self.trunk(frames)
        if self.kp:
            k = self.keypoints(frames.reshape(b * HIST, 3, SIZE, SIZE)).reshape(b, -1)
            z = self._proj(torch.cat([f, k], 1))
            return torch.cat([z, k.detach() * self.kp_skip_scale], 1) if self.kp_skip else z
        return self._proj(f)

    def encode_seq(self, frames):
        """[B, F, 3, 64, 64] -> [B, F - 2, D]: every window of 3 consecutive frames (keypoints computed once per frame)."""
        b, n = frames.shape[:2]
        m = n - HIST + 1
        w = torch.stack([frames[:, k:k + HIST] for k in range(m)], 1).flatten(0, 1)
        f = self.trunk(w).view(b, m, -1)
        if self.kp:
            k = self.keypoints(frames.flatten(0, 1)).view(b, n, -1)
            kw = torch.cat([k[:, j:j + m] for j in range(HIST)], -1)  # window k gets frames k, k+1, k+2
            z = self._proj(torch.cat([f, kw], -1))
            return torch.cat([z, kw.detach() * self.kp_skip_scale], -1) if self.kp_skip else z
        return self._proj(f)


class FiLMBlock(nn.Module):
    """Residual MLP block whose LayerNorm output is scaled and shifted by the action embedding (zero-initialized)."""

    def __init__(self, dim, hidden, cond, drop=0.0, film=True):
        super().__init__()
        self.film = film  # ablation: film=False drops the per-block action conditioning (action enters the input only)
        self.drop = nn.Dropout(drop)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mod = nn.Linear(cond, 2 * dim)
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h, c):
        x = self.norm(h)
        if self.film:
            s, t = self.mod(c).chunk(2, -1)
            x = x * (1 + s) + t
        return h + self.fc2(self.drop(F.gelu(self.fc1(x))))


class Predictor(nn.Module):
    """z_{k+1} = z_k + Delta(z_k, a_k). The action chunk is embedded once; the embedding enters the input layer and
    conditions every block through FiLM. The output layer starts at zero, so the untrained predictor is the identity."""

    def __init__(self, dim, width=512, hidden=1024, depth=2, cond=128, drop=0.1, film=True):
        super().__init__()
        self.act = nn.Sequential(nn.Linear(ADIM, cond), nn.GELU(), nn.Linear(cond, cond), nn.GELU())
        self.inp = nn.Linear(dim + cond, width)
        self.blocks = nn.ModuleList([FiLMBlock(width, hidden, cond, drop, film) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z, a):
        c = self.act(a)
        h = self.inp(torch.cat([z, c], -1))
        for blk in self.blocks:
            h = blk(h, c)
        return z + self.out(self.out_norm(h))


class WorldModel(nn.Module):
    def __init__(self, encoder, predictor):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor

    def rollout(self, z, actions):
        """z [B, D], actions [B, K, 10] -> [B, K + 1, D] (z, then K predicted steps)."""
        out = [z]
        for k in range(actions.shape[1]):
            z = self.predictor(z, actions[:, k])
            out.append(z)
        return torch.stack(out, 1)

    def forward(self, frames, actions):
        return self.rollout(self.encoder(frames), actions)


class Exported(nn.Module):
    """The submitted model: the world model's output restricted to the first `keep` dims (drops the keypoint skip)."""

    def __init__(self, model, keep):
        super().__init__()
        self.m, self.keep = model, keep

    def forward(self, frames, actions):
        return self.m(frames, actions)[..., :self.keep]


def count_macs(model: nn.Module) -> float:
    """Multiply-accumulates per sample (conv + linear layers), measured with hooks on one random sample."""
    macs = [0]

    def conv_hook(m, i, o):
        macs[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def lin_hook(m, i, o):
        macs[0] += o.numel() * m.in_features

    hs = [m.register_forward_hook(conv_hook if isinstance(m, nn.Conv2d) else lin_hook)
          for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model.eval()(torch.rand(1, HIST, 3, SIZE, SIZE), torch.randn(1, HORIZON, ADIM))
    for h in hs:
        h.remove()
    return macs[0]


def build(cfg):
    enc = Encoder(cfg["dim"], vit_dim=cfg["vit_dim"], vit_depth=cfg["vit_depth"], bottleneck=cfg["bottleneck"],
                  kp=cfg["kp"], kp_skip=cfg["kp_skip"], kp_skip_scale=cfg["kp_skip_scale"],
                  stem=cfg.get("stem", "conv"))
    zdim = cfg["dim"] + (HIST * cfg["kp"] * 2 if enc.kp_skip else 0)  # width of z during training
    pred = Predictor(zdim, width=cfg["pred_width"], hidden=cfg["pred_hidden"], depth=cfg["pred_depth"],
                     cond=cfg["pred_cond"], drop=cfg["pred_drop"], film=cfg.get("pred_film", True))
    return WorldModel(enc, pred)
