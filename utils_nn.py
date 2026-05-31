"""
utils_nn.py — Shared NN utilities for mosquito prediction.
Used by predict_transformer.py, predict_mixer.py, etc.

제공:
  - 데이터 로딩 / canonical frame / 증강 / TTA
  - EMA, Snapshot ensembling 가능한 학습 루프
  - 공유 SSLHead, TaskHead
  - SSL pretrain 함수 (backbone 클래스를 인자로 받음)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "open"
R_HIT = 0.01
DT = 0.04
T_PRED = 0.08
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Data
# ============================================================
def load_xyz(csv_path: Path):
    df = pd.read_csv(csv_path).sort_values(["id", "timestep_ms"])
    ids = df["id"].unique()
    xyz = df[["x", "y", "z"]].to_numpy().reshape(len(ids), 11, 3).astype(np.float32)
    return ids, xyz


def load_pred(name: str, ids, kind: str):
    fname = f"train_pred_{name}.csv" if kind == "train" else f"submission_{name}.csv"
    p = ROOT / fname
    if not p.exists():
        return None
    df = pd.read_csv(p).set_index("id").loc[ids]
    return df[["x", "y", "z"]].to_numpy().astype(np.float32)


# ============================================================
# Geometry
# ============================================================
def ca_base(xyz):
    v1 = (xyz[:, -1, :] - xyz[:, -2, :]) / DT
    v2 = (xyz[:, -2, :] - xyz[:, -3, :]) / DT
    a = (v1 - v2) / DT
    return xyz[:, -1, :] + v1 * T_PRED + 0.5 * a * T_PRED ** 2


def heading_angle(xyz, n_points=3):
    """마지막 n_points로 선형회귀 → 0ms 시점의 속도 방향.
    n=3 (기본): 기존 동작 호환. n=5: 더 안정 (노이즈 robust)."""
    n = n_points
    last_n = xyz[:, -n:, :2]                           # (N, n, 2)
    t = (np.arange(-(n - 1), 1).astype(np.float32)) * DT  # (n,)
    t_c = t - t.mean()
    y_c = last_n - last_n.mean(axis=1, keepdims=True)
    cov = (t_c[None, :, None] * y_c).sum(axis=1)       # (N, 2)
    var = max(float((t_c ** 2).sum()), 1e-9)
    v = cov / var                                       # (N, 2) 속도
    small = np.linalg.norm(v, axis=1) < 1e-4
    if small.any():
        v_fb = (xyz[:, -1, :2] - xyz[:, -2, :2]) / DT
        v[small] = v_fb[small]
    return np.arctan2(v[:, 1], v[:, 0]).astype(np.float32)


def savgol_smooth(xyz, window_length=5, polyorder=2):
    """xyz: (N, T, 3) — Savitzky-Golay 필터로 시간축 노이즈 제거."""
    from scipy.signal import savgol_filter
    return savgol_filter(
        xyz, window_length=window_length, polyorder=polyorder, axis=1
    ).astype(np.float32)


def rotate_z(arr, theta):
    c, s = np.cos(theta), np.sin(theta)
    R = np.zeros((len(theta), 3, 3), dtype=np.float32)
    R[:, 0, 0] = c; R[:, 0, 1] = -s
    R[:, 1, 0] = s; R[:, 1, 1] = c
    R[:, 2, 2] = 1.0
    if arr.ndim == 3:
        return np.einsum("nij,ntj->nti", R, arr).astype(np.float32)
    return np.einsum("nij,nj->ni", R, arr).astype(np.float32)


def to_canonical(xyz, heading_n=3):
    origin = xyz[:, -1, :].copy()
    rel = xyz - origin[:, None, :]
    theta = heading_angle(xyz, n_points=heading_n)
    return rotate_z(rel, -theta), origin, theta


def from_canonical(p, origin, theta):
    return rotate_z(p, theta) + origin


def attach_mask_zero(x_t):
    B, T, _ = x_t.shape
    return torch.cat([x_t, torch.zeros(B, T, 1, device=x_t.device, dtype=x_t.dtype)], dim=-1)


# ============================================================
# Shared heads
# ============================================================
class SSLHead(nn.Module):
    def __init__(self, feat_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 3),
        )

    def forward(self, h):  # h: (B, T, feat_dim)
        return self.net(h)


class TaskHead(nn.Module):
    def __init__(self, feat_dim, head=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Linear(feat_dim * 2, head), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head, head), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head, 3),
        )

    def forward(self, h):  # h: (B, T, feat_dim)
        return self.net(torch.cat([h[:, -1, :], h.mean(dim=1)], dim=-1))


class CombinedModel(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        return self.head(self.backbone(x))


# ============================================================
# Reusable backbones
# ============================================================
class HybridBackbone(nn.Module):
    """3-layer 1D-CNN + 2-layer Bi-GRU. predict_nn.py와 동일 사양."""
    def __init__(self, in_ch=4, d_cnn=64, d_gru=64, dropout=0.1):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_ch, d_cnn, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(d_cnn, d_cnn, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(d_cnn, d_cnn, kernel_size=3, padding=1), nn.GELU(),
        )
        self.gru = nn.GRU(in_ch, d_gru, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=dropout)
        self.feat_dim = d_cnn + 2 * d_gru

    def forward(self, x):  # x: (B, T, in_ch)
        cnn = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        gru, _ = self.gru(x)
        return torch.cat([cnn, gru], dim=-1)


class _CNNBlock(nn.Module):
    """Pre-norm residual 1D-CNN block with optional dilation."""
    def __init__(self, ch, kernel=3, dilation=1, dropout=0.15):
        super().__init__()
        pad = (kernel // 2) * dilation
        self.norm1 = nn.LayerNorm(ch)
        self.conv1 = nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation)
        self.norm2 = nn.LayerNorm(ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, ch)
        residual = x
        h = self.norm1(x).transpose(1, 2)
        h = F.gelu(self.conv1(h)).transpose(1, 2)
        h = self.drop(h)
        h = self.norm2(h).transpose(1, 2)
        h = F.gelu(self.conv2(h)).transpose(1, 2)
        return residual + h


class DeepCNNBackbone(nn.Module):
    """4-layer pre-norm residual 1D-CNN (no recurrence).
    HybridBackbone(CNN+GRU)와 다른 inductive bias — stacking 다양성 기여."""
    def __init__(self, in_ch=4, d_hidden=96, n_blocks=4, dropout=0.15):
        super().__init__()
        self.input_proj = nn.Linear(in_ch, d_hidden)
        dilations = [1, 1, 2, 1]
        self.blocks = nn.ModuleList([
            _CNNBlock(d_hidden, kernel=3,
                      dilation=dilations[i % len(dilations)], dropout=dropout)
            for i in range(n_blocks)
        ])
        self.final_ln = nn.LayerNorm(d_hidden)
        self.feat_dim = d_hidden

    def forward(self, x):
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.final_ln(h)


# ============================================================
# EMA
# ============================================================
class EMA:
    def __init__(self, model: nn.Module, decay=0.999):
        self.decay = decay
        self.shadow = {n: p.detach().clone()
                       for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    def get_state(self):
        return {n: v.clone() for n, v in self.shadow.items()}

    @torch.no_grad()
    def apply_to(self, model):
        backup = {}
        for n, p in model.named_parameters():
            if n in self.shadow:
                backup[n] = p.detach().clone()
                p.copy_(self.shadow[n])
        return backup

    @torch.no_grad()
    def restore(self, model, backup):
        for n, p in model.named_parameters():
            if n in backup:
                p.copy_(backup[n])


# ============================================================
# SSL Pretrain (model-agnostic)
# ============================================================
def ssl_pretrain(backbone_cls, all_canon, *,
                 epochs=60, batch=256, lr=2e-3, wd=1e-4,
                 mask_ratio=0.25, seed=42, in_ch=4):
    """all_canon: (N, 11, 3) — train+test canonical trajectories."""
    print(f"[SSL] {backbone_cls.__name__}  N={len(all_canon)}  epochs={epochs}")
    torch.manual_seed(seed); np.random.seed(seed)
    backbone = backbone_cls().to(DEVICE)
    head = SSLHead(backbone.feat_dim).to(DEVICE)
    opt = torch.optim.AdamW(list(backbone.parameters()) + list(head.parameters()),
                            lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X = torch.from_numpy(all_canon).to(DEVICE)
    N, T, _ = X.shape
    n_mask = max(1, int(mask_ratio * (T - 1)))

    for ep in range(epochs):
        backbone.train(); head.train()
        perm = torch.randperm(N, device=DEVICE)
        running = 0.0
        for i in range(0, N, batch):
            idx = perm[i:i + batch]
            xb = X[idx]; b = xb.size(0)
            scores = torch.rand(b, T - 1, device=DEVICE)
            kth = torch.kthvalue(scores, n_mask, dim=1, keepdim=True).values
            mask = torch.zeros(b, T, device=DEVICE)
            mask[:, :-1] = (scores <= kth).float()
            xyz_masked = xb * (1 - mask.unsqueeze(-1))
            x_in = torch.cat([xyz_masked, mask.unsqueeze(-1)], dim=-1)
            pred = head(backbone(x_in))
            err = (pred - xb).pow(2).sum(dim=-1)
            loss = (err * mask).sum() / (mask.sum() + 1e-8)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(backbone.parameters()) + list(head.parameters()), 1.0)
            opt.step()
            running += loss.item() * b
        sch.step()
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  ep{ep:3d}  recon_mse={running/N:.4f}")
    return {n: p.detach().clone() for n, p in backbone.state_dict().items()}


# ============================================================
# Augmentation
# ============================================================
def augment_batch(rel_canon, resid_canon, rng,
                  jitter_deg=15, use_reflect=True, noise_std_m=0.0):
    B = rel_canon.shape[0]
    jitter = rng.uniform(-jitter_deg, jitter_deg, size=B) * np.pi / 180
    rel_aug = rotate_z(rel_canon, jitter)
    resid_aug = rotate_z(resid_canon[:, None, :], jitter)[:, 0, :]
    if use_reflect:
        flip = rng.random(B) < 0.5
        rel_aug[flip, :, 1] *= -1
        resid_aug[flip, 1] *= -1
    if noise_std_m > 0:
        noise = rng.normal(0, noise_std_m, size=rel_aug.shape).astype(np.float32)
        noise[:, -1, :] = 0  # 마지막 점(원점)은 0 유지
        rel_aug = rel_aug + noise
    return rel_aug, resid_aug


def hit_rate(p, t):
    return (np.linalg.norm(p - t, axis=1) <= R_HIT).mean()


# ============================================================
# TTA
# ============================================================
def tta_predict(model: CombinedModel, rel_canon,
                jitters_deg=(-15, -10, -5, 0, 5, 10, 15)):
    model.eval()
    preds = []
    with torch.no_grad():
        for j in jitters_deg:
            ang = np.full(len(rel_canon), j * np.pi / 180, dtype=np.float32)
            rel_j = rotate_z(rel_canon, ang)
            x_in = attach_mask_zero(torch.from_numpy(rel_j).to(DEVICE))
            r = model(x_in).cpu().numpy()
            r_back = rotate_z(r[:, None, :], -ang)[:, 0, :]
            preds.append(r_back)
    return np.mean(preds, axis=0)


# ============================================================
# Training: EMA + Snapshot per phase
# ============================================================
def train_fold_snapshot(backbone_cls, ssl_init_state,
                        rel_tr, R_tr, rel_va, R_va,
                        base_va_canon, origin_va, theta_va, Y_va,
                        seed, fold_id, *,
                        n_phases=3, epochs_per_phase=70, batch=256,
                        lr=1.5e-3, wd=1e-4, ema_decay=0.999,
                        jitter_deg=15, use_reflect=True,
                        sample_weights=None, noise_std_m=0.0,
                        loss_fn_override=None):
    """
    EMA + phase-based snapshots. 각 phase는 cosine schedule 한 cycle.
    각 phase의 끝에 'EMA 기준 best val_hit 시점'의 state를 snapshot으로 저장.
    sample_weights: (n_tr,) 샘플별 loss 가중치. None이면 uniform L1.
    return: backbone_cls, snapshots
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 100 * fold_id)

    backbone = backbone_cls().to(DEVICE)
    if ssl_init_state is not None:
        backbone.load_state_dict(ssl_init_state)
    head = TaskHead(backbone.feat_dim).to(DEVICE)
    model = CombinedModel(backbone, head)
    ema = EMA(model, decay=ema_decay)
    loss_fn = nn.L1Loss()
    weighted = sample_weights is not None
    if weighted:
        sample_weights = sample_weights.astype(np.float32)
    n_tr = len(rel_tr)
    snapshots = []

    for phase in range(n_phases):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_per_phase)
        best_hit_phase = -1.0
        best_snap = None

        for ep in range(epochs_per_phase):
            model.train()
            perm = rng.permutation(n_tr)
            running = 0.0
            for i in range(0, n_tr, batch):
                idx = perm[i:i + batch]
                xb_np, yb_np = augment_batch(
                    rel_tr[idx], R_tr[idx], rng,
                    jitter_deg, use_reflect, noise_std_m)
                xb = attach_mask_zero(torch.from_numpy(xb_np).to(DEVICE))
                yb = torch.from_numpy(yb_np).to(DEVICE)
                pred = model(xb)
                if loss_fn_override is not None:
                    loss = loss_fn_override(pred, yb)
                elif weighted:
                    wb = torch.from_numpy(sample_weights[idx]).to(DEVICE)
                    abs_err = (pred - yb).abs().mean(dim=-1)  # (B,)
                    loss = (abs_err * wb).sum() / wb.sum()
                else:
                    loss = loss_fn(pred, yb)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ema.update(model)
                running += loss.item() * len(idx)
            sch.step()

            # ── eval with EMA weights ──
            backup = ema.apply_to(model)
            va_resid = tta_predict(model, rel_va)
            ema.restore(model, backup)
            pred_world = from_canonical(
                base_va_canon + va_resid / 1000.0, origin_va, theta_va)
            h = hit_rate(pred_world, Y_va)

            if h > best_hit_phase:
                best_hit_phase = h
                best_snap = ema.get_state()

            if ep % 10 == 0 or ep == epochs_per_phase - 1:
                print(f"    ph{phase} ep{ep:3d}  loss={running/n_tr:.3f}  "
                      f"val_hit={h:.4f}  best_phase={best_hit_phase:.4f}")

        snapshots.append(best_snap)
        print(f"  phase {phase} done - best val_hit={best_hit_phase:.4f}, "
              f"snapshots so far={len(snapshots)}")

    return backbone_cls, snapshots


def snapshot_predict(backbone_cls, snapshots, rel):
    """All snapshots forward → average. snapshots: list of ema state_dicts."""
    out = None
    for snap_state in snapshots:
        backbone = backbone_cls().to(DEVICE)
        head = TaskHead(backbone.feat_dim).to(DEVICE)
        model = CombinedModel(backbone, head)
        # load EMA shadow into model
        msd = model.state_dict()
        for n, v in snap_state.items():
            if n in msd:
                msd[n] = v
        model.load_state_dict(msd)
        p = tta_predict(model, rel)
        out = p if out is None else (out + p)
    return out / len(snapshots)
