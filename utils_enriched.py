"""
utils_enriched.py — Feature-enriched backbones.

핵심: 현재 NN은 canonical xyz(3) + mask(1) = 4채널만 봄.
여기서는 forward 내부에서 velocity / accel / jerk / speed / accel_mag 를
계산해 채널로 추가 → 작은 네트워크가 명시적 motion descriptor를 받음.

augmentation(rotate_z)은 xyz만 회전 → derivative는 forward 안에서 재계산되므로
회전 일관성 자동 보장 (vel = diff(rotated_xyz) = rotated(diff(xyz))).

입력: (B, T, 4) [canonical xyz + mask]  (기존 attach_mask_zero 출력 그대로)
enricher 통과 후: (B, T, 13)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils_nn import HybridBackbone, DeepCNNBackbone


class FeatureEnricher(nn.Module):
    """(B, T, 4) [xyz+mask] -> (B, T, 13) enriched motion features."""
    OUT_CH = 13

    def forward(self, x):
        xyz = x[..., :3]                                  # (B, T, 3)
        mask = x[..., 3:4]
        B, T, _ = xyz.shape
        # velocity (frame t - t-1), pad first with 0
        vel = torch.zeros_like(xyz)
        vel[:, 1:] = xyz[:, 1:] - xyz[:, :-1]
        # acceleration
        acc = torch.zeros_like(xyz)
        acc[:, 2:] = vel[:, 2:] - vel[:, 1:-1]
        # jerk
        jerk = torch.zeros_like(xyz)
        jerk[:, 3:] = acc[:, 3:] - acc[:, 2:-1]
        # scalar magnitudes
        speed = torch.norm(vel, dim=-1, keepdim=True)            # (B, T, 1)
        acc_mag = torch.norm(acc, dim=-1, keepdim=True)
        jerk_mag = torch.norm(jerk, dim=-1, keepdim=True)
        # curvature proxy: perp accel / speed
        # acc parallel to vel:
        vhat = vel / (speed + 1e-8)
        acc_par = (acc * vhat).sum(-1, keepdim=True)             # (B, T, 1)
        # output: xyz(3) + vel(3) + acc(3) + speed + acc_mag + jerk_mag + mask? -> count
        # xyz3 + vel3 + acc3 = 9; + speed + acc_mag + jerk_mag + acc_par = 13 (mask dropped to keep 13)
        # keep mask too -> 14. To stay at 13 we drop jerk vec, keep magnitudes.
        return torch.cat([xyz, vel, acc, speed, acc_mag, jerk_mag, acc_par], dim=-1)  # 3+3+3+1+1+1+1 = 13


class EnrichedBackbone(nn.Module):
    """FeatureEnricher + inner backbone (in_ch=13)."""
    def __init__(self, inner_cls, **kwargs):
        super().__init__()
        self.enricher = FeatureEnricher()
        self.inner = inner_cls(in_ch=FeatureEnricher.OUT_CH, **kwargs)
        self.feat_dim = self.inner.feat_dim

    def forward(self, x):           # x: (B, T, 4)
        return self.inner(self.enricher(x))


class EnrichedHybrid(EnrichedBackbone):
    def __init__(self, **kwargs):
        super().__init__(HybridBackbone, **kwargs)


class EnrichedDeepCNN(EnrichedBackbone):
    def __init__(self, **kwargs):
        super().__init__(DeepCNNBackbone, **kwargs)
