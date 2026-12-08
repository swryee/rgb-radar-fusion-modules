"""ReliableSpatialAlign (RSA): reliability-aware, coarse-to-fine RGB-guided radar alignment.

Drop-in successor of C11 SpatialAlign at P2. Inputs: [radar_p2, rgb_p2, radar_p3, rgb_p3].
Output: aligned and reliability-modulated radar_p2 (channels = radar_p2).

Three changes over C11 SpatialAlign, each switchable for ablation:
  1. coarse-to-fine: a coarse offset is estimated at P3 (2x receptive field, 2x reach),
     upsampled to P2, then refined at P2. C11 can only reach +-3 P2 cells.
  2. grouped offsets: radar channels are split into G groups, each with its own offset
     (G=1 reproduces a single shared field as in C11).
  3. reliability modulation: per-group map m = 2*sigmoid(z) in (0, 2) scales the aligned
     radar, so the model can suppress radar where alignment is unreliable and amplify
     it where it is consistent with RGB.

Identity initialisation: all output convs start at zero, so offset = 0 and m = 1. At
step 0 the module returns radar_p2 unchanged, which is exactly what C11 SpatialAlign
returns at step 0. The new model therefore starts from the same function as C11.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ReliableSpatialAlign"]


def _conv_bn_relu(c1: int, c2: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c1, c2, 3, padding=1, bias=False), nn.BatchNorm2d(c2), nn.ReLU(inplace=True))


def _base_grid(h: int, w: int, device) -> torch.Tensor:
    gy, gx = torch.meshgrid(
        torch.linspace(-1, 1, h, device=device, dtype=torch.float32),
        torch.linspace(-1, 1, w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack((gx, gy), dim=-1)  # H,W,2


def _warp(x: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Warp x (N,C,H,W) by pixel offsets (N,2,H,W). align_corners=True, so 1 px = 2/(size-1)."""
    n, _, h, w = x.shape
    sx = 2.0 / max(w - 1, 1)
    sy = 2.0 / max(h - 1, 1)
    off = torch.stack((offset[:, 0] * sx, offset[:, 1] * sy), dim=-1)  # N,H,W,2
    grid = _base_grid(h, w, x.device).unsqueeze(0) + off.float()
    out = F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out.to(x.dtype)
class ReliableSpatialAlign(nn.Module):
    """RGB-guided coarse-to-fine grouped alignment with reliability modulation.

    Args:
        c_radar2, c_rgb2: channels of radar / RGB features at P2 (stride 4).
        c_radar3, c_rgb3: channels of radar / RGB features at P3 (stride 8).
        max_offset: max |offset| per stage, in cells of that stage (C11 used 3 at P2).
        groups: number of offset/reliability groups over radar channels (1 = shared field).
        coarse: enable the P3 coarse stage (False = single-stage P2, like C11).
        reliability: enable the reliability map (False = pure warp, like C11).
    """

    def __init__(
        self,
        c_radar2: int,
        c_rgb2: int,
        c_radar3: int,
        c_rgb3: int,
        max_offset: float = 3.0,
        groups: int = 4,
        coarse: bool = True,
        reliability: bool = True,
    ) -> None:
        super().__init__()
        if c_radar2 % groups:
            raise ValueError(f"c_radar2={c_radar2} must be divisible by groups={groups}")
        if max_offset <= 0:
            raise ValueError(f"max_offset must be positive, got {max_offset}")
        self.c, self.g = int(c_radar2), int(groups)
        self.max_offset = float(max_offset)
        self.use_coarse, self.use_rel = bool(coarse), bool(reliability)
        self.record = False  # set True at eval to keep offsets / reliability for visualisation
        self.last = {}

        if self.use_coarse:
            h3 = max((c_radar3 + c_rgb3) // 4, 16)
            self.coarse_net = nn.Sequential(_conv_bn_relu(c_radar3 + c_rgb3, h3), nn.Conv2d(h3, 2 * self.g, 3, padding=1))
            nn.init.zeros_(self.coarse_net[-1].weight)
            nn.init.zeros_(self.coarse_net[-1].bias)

        h2 = max((c_radar2 + c_rgb2) // 4, 16)
        self.fine_trunk = nn.Sequential(_conv_bn_relu(c_radar2 + c_rgb2, h2), _conv_bn_relu(h2, h2))
        self.fine_offset = nn.Conv2d(h2, 2 * self.g, 3, padding=1)
        nn.init.zeros_(self.fine_offset.weight)
        nn.init.zeros_(self.fine_offset.bias)
        if self.use_rel:
            self.rel = nn.Conv2d(h2, self.g, 3, padding=1)
            nn.init.zeros_(self.rel.weight)
            nn.init.zeros_(self.rel.bias)  # m = 2*sigmoid(0) = 1 -> identity

    def _grouped_warp(self, radar: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        n, c, h, w = radar.shape
        x = radar.reshape(n * self.g, c // self.g, h, w)
        o = offset.reshape(n * self.g, 2, h, w)
        return _warp(x, o).reshape(n, c, h, w)

    def _grouped_warp_field(self, field: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        """Resample a per-group 2-channel field (N,2G,H,W) at p + offset_g(p)."""
        n, _, h, w = field.shape
        f = field.reshape(n * self.g, 2, h, w)
        o = offset.reshape(n * self.g, 2, h, w)
        return _warp(f, o).reshape(n, 2 * self.g, h, w)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 4:
            raise TypeError("ReliableSpatialAlign expects [radar_p2, rgb_p2, radar_p3, rgb_p3]")
        r2, i2, r3, i3 = x
        if r2.shape[-2:] != i2.shape[-2:] or r3.shape[-2:] != i3.shape[-2:]:
            raise ValueError("radar/RGB spatial size mismatch within a level")
        n, _, h, w = r2.shape
        b = self.max_offset

        if self.use_coarse:
            h3, w3 = r3.shape[-2:]
            oc = torch.tanh(self.coarse_net(torch.cat((r3, i3), 1)).float()) * b      # N,2G,h3,w3 in P3 cells
            oc = F.interpolate(oc, size=(h, w), mode="bilinear", align_corners=True)
            # P3 cells -> P2 cells per axis, under the align_corners=True convention used by _warp
            sx = (w - 1) / max(w3 - 1, 1)
            sy = (h - 1) / max(h3 - 1, 1)
            scale = oc.new_tensor([sx, sy]).repeat(self.g).view(1, 2 * self.g, 1, 1)
            oc = oc * scale
            r2_c = self._grouped_warp(r2, oc)
        else:
            oc = r2.new_zeros((n, 2 * self.g, h, w), dtype=torch.float32)
            r2_c = r2

        feat = self.fine_trunk(torch.cat((r2_c, i2), 1))
        of = torch.tanh(self.fine_offset(feat).float()) * b
        if self.use_coarse:
            # Exact composition of the two warps: r2_c(p) = r2(p + oc(p)), out(p) = r2_c(p + of(p))
            # => out(p) = r2(p + of(p) + oc(p + of(p))). oc is resampled at p + of(p), then the
            # original radar is resampled once (avoids double bilinear blur of the features).
            oc_at = self._grouped_warp_field(oc, of)
            offset = of + oc_at
        else:
            offset = of
        out = self._grouped_warp(r2, offset)

        if self.use_rel:
            m = 2.0 * torch.sigmoid(self.rel(feat).float())                            # N,G,H,W in (0,2)
            out = out * m.repeat_interleave(self.c // self.g, dim=1).to(out.dtype)
        else:
            m = None

        if self.record:
            self.last = {"offset": offset.detach(), "coarse": oc.detach(), "fine": of.detach(),
                         "rel": None if m is None else m.detach()}
        return out
