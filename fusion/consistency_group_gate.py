"""ConsistencyGroupGate (CGG): P4 residual gate with grouped spatial gates and an
RGB-radar consistency prior.

Drop-in successor of ResidualGatedFusion (layer 23 of C11 / p2rsa_full).
Inputs : [base, enhanced, rgb_p4, radar_p4]
         base     = Concat+C2f P4 branch (layer 20)
         enhanced = CTF-Stable + 1x1 Conv branch (layer 22)
         rgb_p4, radar_p4 = backbone P4 features (layers 6, 13)
Output : base + g * (enhanced - base), channels = base.

Changes over ResidualGatedFusion, each switchable for ablation:
  1. grouped spatial gate: the single spatial logit map becomes G maps, one per
     channel group (groups=1 reproduces the legacy single map).
  2. consistency prior: per-group cosine agreement between projected RGB and
     radar P4 features adds a learned term to the spatial logits, so the CTF
     residual can be admitted where the two modalities agree and held back where
     they disagree (consistency=False removes it).

Identity initialisation: every output conv is zero-weight; the spatial bias is
logit(init_gate) and the channel/consistency heads output 0. At step 0 the gate is
the constant init_gate everywhere, exactly as ResidualGatedFusion at step 0.

The agreement map is a learned feature-similarity cue. It is not a calibrated
probability that radar is correct.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ConsistencyGroupGate"]


class ConsistencyGroupGate(nn.Module):
    """Args:
    channels: channels of base / enhanced (P4 fused width).
    c_rgb, c_radar: channels of the backbone RGB / radar P4 features.
    reduction: hidden width divisor, as in ResidualGatedFusion.
    init_gate: initial gate value in (0, 1).
    groups: spatial gate groups over channels (1 = legacy single map).
    consistency: enable the RGB-radar agreement prior.
    """

    def __init__(
        self,
        channels: int,
        c_rgb: int,
        c_radar: int,
        reduction: int = 4,
        init_gate: float = 0.1,
        groups: int = 4,
        consistency: bool = True,
    ) -> None:
        super().__init__()
        if channels <= 0 or reduction <= 0:
            raise ValueError(f"channels/reduction must be positive, got {channels}/{reduction}")
        if not 0.0 < init_gate < 1.0:
            raise ValueError(f"init_gate must be in (0, 1), got {init_gate}")
        if groups <= 0 or channels % groups:
            raise ValueError(f"channels={channels} must be divisible by groups={groups}")
        self.c, self.g = int(channels), int(groups)
        self.use_cons = bool(consistency)
        self.record = False  # set True at eval to keep gates / agreement for visualisation
        self.last = {}

        hidden = max(channels // reduction, 8)
        logit = math.log(init_gate / (1.0 - init_gate))

        # Spatial branch: legacy trunk, G output maps instead of 1.
        self.spatial_pw = nn.Conv2d(2 * channels, hidden, 1, bias=False)
        self.spatial_bn = nn.BatchNorm2d(hidden)
        self.spatial_act = nn.SiLU(inplace=True)
        self.spatial_pred = nn.Conv2d(hidden, self.g, 3, padding=1, bias=True)
        nn.init.zeros_(self.spatial_pred.weight)
        nn.init.constant_(self.spatial_pred.bias, logit)

        # Channel branch: identical to legacy (avg pool only).
        self.channel_fc1 = nn.Conv2d(2 * channels, hidden, 1, bias=True)
        self.channel_act = nn.SiLU(inplace=True)
        self.channel_fc2 = nn.Conv2d(hidden, channels, 1, bias=True)
        nn.init.zeros_(self.channel_fc2.weight)
        nn.init.zeros_(self.channel_fc2.bias)

        if self.use_cons:
            d = max(hidden // self.g, 8) * self.g
            self.proj_rgb = nn.Conv2d(c_rgb, d, 1, bias=False)
            self.proj_radar = nn.Conv2d(c_radar, d, 1, bias=False)
            # G agreement maps -> G spatial logit corrections.
            self.cons_pred = nn.Conv2d(self.g, self.g, 3, padding=1, bias=True)
            nn.init.zeros_(self.cons_pred.weight)
            nn.init.zeros_(self.cons_pred.bias)

    def _agreement(self, rgb: torch.Tensor, radar: torch.Tensor) -> torch.Tensor:
        """Per-group cosine similarity in FP32, (N,G,H,W) in [-1, 1]."""
        a = self.proj_rgb(rgb).float()
        b = self.proj_radar(radar).float()
        n, d, h, w = a.shape
        a = F.normalize(a.view(n, self.g, d // self.g, h, w), dim=2, eps=1e-6)
        b = F.normalize(b.view(n, self.g, d // self.g, h, w), dim=2, eps=1e-6)
        return (a * b).sum(dim=2)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 4:
            raise TypeError("ConsistencyGroupGate expects [base, enhanced, rgb_p4, radar_p4]")
        base, enhanced, rgb, radar = x
        if base.shape != enhanced.shape or base.ndim != 4:
            raise ValueError(f"base/enhanced must be equal BCHW, got {base.shape} vs {enhanced.shape}")
        if rgb.shape[-2:] != base.shape[-2:] or radar.shape[-2:] != base.shape[-2:]:
            raise ValueError("rgb_p4 / radar_p4 spatial size must match base")

        delta = enhanced - base
        cond = torch.cat((base, delta), dim=1)
        spatial = self.spatial_pred(self.spatial_act(self.spatial_bn(self.spatial_pw(cond))))  # N,G,H,W
        channel = self.channel_fc2(self.channel_act(self.channel_fc1(F.adaptive_avg_pool2d(cond, 1))))  # N,C,1,1

        agree = None
        if self.use_cons:
            agree = self._agreement(rgb, radar)
            spatial = spatial + self.cons_pred(agree.to(spatial.dtype))

        if self.g > 1:
            spatial = spatial.repeat_interleave(self.c // self.g, dim=1)
        gate = torch.sigmoid(spatial + channel)

        if self.record:
            self.last = {"gate": gate.detach(), "agree": None if agree is None else agree.detach()}
        return base + gate * delta
