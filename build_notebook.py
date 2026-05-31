"""
build_notebook.py — 제출용 Final_Submission_PB_0.703.ipynb 자동 생성.

구성:
  1. 개요 (PB 0.7030 달성 과정)
  2. Imports & Setup
  3. 데이터 로딩
  4. v_xy2 (HyperPhysics_xy2) 모델 정의
  5. 7-variant 학습 (5 seeds + hp1 + distillation)
  6. 7-variant 평균 (v_xy2_avg7)
  7. 보조 멤버 로딩 (boundary/stack)
  8. 최종 블렌드 — safe_powell weights + v_xy2_avg7 pure swap
  9. 제출 파일 저장
"""
import json
from pathlib import Path

ROOT = Path(".")


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


cells = []

# ============ 개요 ============
cells.append(md("""# 🦟 모기 비행 궤적 예측 — Final Submission (PB 0.7030)

## 성과
- **최종 PB**: 0.7030 (baseline 0.6738 → **+0.0292**)
- **1등**: 0.7033 (gap -0.0003)
- **사용 모델**: v_xy2 7-variant 평균 + safe_powell weights (순수 swap)

## 핵심 전략

### Day 1: v_xy2 도입
- 기존 boundary/stack 파이프라인 0.68 saturated
- **v_xy2 (LB 0.699+ 물리학 노트북)** 도입 — PINN 아키텍처
- 단독 PB 0.6982, 블렌드 PB 0.7008

### Day 2: 7-variant 앙상블
- **5 시드** (42, 7, 17, 23, 999) — variance reduction
- **hp1** (`sh_k=600, sh_thr=0.0105`) — sharper soft-hit loss, OOF 0.6754 (단독 최고)
- **distill** (α=0.7 self-distillation) — 앙상블 지식 흡수, OOF 0.6749
- **v_xy2_avg7** (7-variant 평균) + safe_powell weights **순수 swap** = PB 0.7030

### 핵심 발견
- **L2 Powell search는 OOF overfit** (transfer rate 0.025 → 0.022 떨어짐)
- **순수 멤버 swap (1:1 교체)** 이 transfer rate 보존 → PB 상승

자세한 이론: `THEORY_GUIDE.md`
점수 진행: `SCORE_JOURNEY.md`
"""))

# ============ Imports ============
cells.append(md("## 1. Imports & Setup"))
cells.append(code("""import os, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import KFold
from pathlib import Path

ROOT = Path('.')
DATA_DIR = ROOT / 'open'
R = 0.01

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')
print(f'device: {DEVICE}')
"""))

# ============ 데이터 ============
cells.append(md("## 2. 데이터 로딩"))
cells.append(code("""def load_data():
    labels = pd.read_csv(DATA_DIR / 'train_labels.csv').set_index('id')
    ids = labels.index.tolist()
    Y = labels.loc[ids][['x','y','z']].to_numpy().astype(np.float32)
    tr = pd.read_csv(DATA_DIR / 'train_all.csv').sort_values(['id','timestep_ms'])
    train_xyz = tr[['x','y','z']].to_numpy().reshape(-1, 11, 3).astype(np.float32)
    tids = tr['id'].unique()
    idx_map = {t: i for i, t in enumerate(tids)}
    X = train_xyz[[idx_map[t] for t in ids]]
    te = pd.read_csv(DATA_DIR / 'test_all.csv').sort_values(['id','timestep_ms'])
    test_ids = list(te['id'].unique())
    Xte = te[['x','y','z']].to_numpy().reshape(-1, 11, 3).astype(np.float32)
    return ids, X, Y, test_ids, Xte

ids, X_train, Y, test_ids, X_test = load_data()
print(f'train: {X_train.shape}, test: {X_test.shape}')
"""))

# ============ v_xy2 모델 ============
cells.append(md("""## 3. v_xy2 (HyperPhysics_xy2) 모델

**물리 정보 인코딩 NN** (PINN). 구성:
- 24-dim Frenet local 물리 feature
- 회전 게이트 (theta>1.087 AND speed>0.034)
- Rodrigues 회전 + EMA 평활
- Soft-hit loss + NLL with log_var
- Prior-biased layer (물리 prior에서 출발)
- Sliding window 증강 + theta 5x oversampling

**v_xy2 7-variant 구성**:
| variant | seed | sh_k | sh_thr | 특수 |
|---|---|---|---|---|
| v_xy2 | 42 | 408 | 0.013 | (기본) |
| v_xy2_s7 | 7 | 408 | 0.013 | seed 변경 |
| v_xy2_s17 | 17 | 408 | 0.013 | seed 변경 |
| v_xy2_s23 | 23 | 408 | 0.013 | seed 변경 |
| v_xy2_s999 | 999 | 408 | 0.013 | seed 변경 |
| **v_xy2_hp1** | 11 | **600** | **0.0105** | sharper hit loss |
| **v_xy2_distill** | 55 | 408 | 0.013 | α=0.7 self-distill |
"""))

cells.append(code("""class SlidingWindowDataset(Dataset):
    \"\"\"슬라이딩 윈도우 + 등속 외삽 padding.\"\"\"
    def __init__(self, X, y, min_win=3, mode='extended', device='cpu'):
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        windows = []
        for i in range(len(X)):
            targets = [4,5,6,7,8,9,10,12] if mode == 'extended' else [12,10]
            for tgt in targets:
                end_idx = tgt - 2
                max_w = end_idx + 2 if mode == 'extended' else (12 if tgt == 12 else 10)
                for w in range(min_win, max_w):
                    windows.append((i, w, tgt))
        Xl, yl = [], []
        for i, w, tgt in windows:
            X_orig = Xt[i]; end_idx = tgt - 2
            pts = X_orig[end_idx-w+1:end_idx+1]
            tar = yt[i] if tgt == 12 else X_orig[tgt]
            if w < 11:
                v0 = pts[1] - pts[0]; n_pad = 11 - w
                js = torch.arange(n_pad, 0, -1, dtype=torch.float32)
                pad = pts[0:1] - js.unsqueeze(1) * v0.unsqueeze(0)
                Xp = torch.cat([pad, pts], dim=0)
            else:
                Xp = pts.clone()
            Xl.append(Xp); yl.append(tar)
        self.X_all = torch.stack(Xl).to(device)
        self.y_all = torch.stack(yl).to(device)
        diffs = self.X_all[:, 1:] - self.X_all[:, :-1]
        n1 = diffs[:, 1:].norm(dim=2).clamp(min=1e-8)
        n2 = diffs[:, :-1].norm(dim=2).clamp(min=1e-8)
        cos_t = ((diffs[:, 1:] * diffs[:, :-1]).sum(dim=2) / (n1 * n2)).clamp(-1, 1)
        theta_last = torch.acos(cos_t[:, -1])
        # theta 5x oversampling
        self.theta_weights = (1.0 + 4.0 * (theta_last / 1.0).clamp(0, 1)).cpu().numpy()

    def __len__(self): return len(self.X_all)
    def __getitem__(self, idx): return self.X_all[idx], self.y_all[idx]
"""))

cells.append(code("""def _ema_va_local(diffs_local, alpha, beta):
    \"\"\"학습 가능한 EMA로 속도/가속도 평활.\"\"\"
    B, T, _ = diffs_local.shape
    one_m_a = 1.0 - alpha; one_m_b = 1.0 - beta
    vs = diffs_local.new_empty(B, T, 3)
    v = diffs_local[:, 0]; vs[:, 0] = v
    for t in range(1, T):
        v = alpha * diffs_local[:, t] + one_m_a * v
        vs[:, t] = v
    vl = vs[:, -1]
    ad = vs[:, 1:] - vs[:, :-1]
    a = ad[:, 0]
    for t in range(1, T - 1):
        a = beta * ad[:, t] + one_m_b * a
    return vl, a


def _soft_hit_loss(pred, target, thr=0.013012, k=408.348):
    \"\"\"Soft-hit: 1.3cm 시그모이드 surrogate.\"\"\"
    return (1 - torch.sigmoid(-(torch.norm(pred - target, dim=1) - thr) * k)).mean()


def rodrigues_rotate(v, w):
    \"\"\"Rodrigues 회전 공식.\"\"\"
    theta = w.norm(dim=1, keepdim=True)
    k = w / (theta + 1e-8)
    cos_t = torch.cos(theta); sin_t = torch.sin(theta)
    dot = (v * k).sum(dim=1, keepdim=True)
    cross = torch.cross(k, v, dim=1)
    return v * cos_t + cross * sin_t + k * dot * (1.0 - cos_t)


def extract_features(X, mean_stats=None, std_stats=None, dir_net=None):
    \"\"\"24-dim Frenet local 물리 feature.\"\"\"
    device = X.device
    p_last = X[:, 10]
    diffs = X[:, 1:] - X[:, :-1]
    n1 = diffs[:, 1:].norm(dim=2, keepdim=True) + 1e-8
    n2 = diffs[:, :-1].norm(dim=2, keepdim=True) + 1e-8
    cos_t = ((diffs[:, 1:] * diffs[:, :-1]).sum(dim=2, keepdim=True) / (n1 * n2)).clamp(-1, 1)
    theta_seq = torch.acos(cos_t).squeeze(2)
    theta = theta_seq[:, -1:]
    theta_mean = theta_seq.mean(1, keepdim=True)
    theta_std = theta_seq.std(1, keepdim=True)
    theta_vel = theta_seq[:, -1:] - theta_seq[:, -2:-1]
    theta_acc = theta_seq[:, -1:] - 2 * theta_seq[:, -2:-1] + theta_seq[:, -3:-2]
    theta_trend = theta_seq[:, -1:] - theta_seq[:, -3:].mean(1, keepdim=True)
    if dir_net is not None:
        speed_seq = diffs.norm(dim=2)
        state = torch.cat([speed_seq, theta_seq], dim=1)
        if dir_net[0].in_features == 29:
            z_speed_seq = diffs[:, :, 2].abs()
            state = torch.cat([state, z_speed_seq], dim=1)
        weights = F.softmax(dir_net(state), dim=1)
        v_sm = (diffs * weights.unsqueeze(2)).sum(dim=1)
    else:
        v_sm = (3 * diffs[:, -1] + 2 * diffs[:, -2] + diffs[:, -3]) / 6.0
    fwd = v_sm / (v_sm.norm(dim=1, keepdim=True) + 1e-8)
    up_w = torch.zeros_like(fwd); up_w[:, 2] = 1.0
    up_w[fwd[:, 2].abs() > 0.99] = torch.tensor([0., 1., 0.], device=device)
    right = torch.cross(fwd, up_w, dim=1)
    right = right / (right.norm(dim=1, keepdim=True) + 1e-8)
    up = torch.cross(right, fwd, dim=1)
    up = up / (up.norm(dim=1, keepdim=True) + 1e-8)
    R = torch.stack([fwd, right, up], dim=2)
    v_last = diffs[:, -1]; v_prev1 = diffs[:, -2]
    speed = v_last.norm(dim=1, keepdim=True)
    a_last = v_last - v_prev1
    acc_mag = a_last.norm(dim=1, keepdim=True)
    v_local = torch.matmul(v_last.unsqueeze(1), R).squeeze(1)
    a_local = torch.matmul(a_last.unsqueeze(1), R).squeeze(1)
    X_local = torch.matmul(X - p_last.unsqueeze(1), R)
    p_std_local = X_local.std(1)
    v_local_abs = v_local.abs()
    jerk_g = diffs[:, -1] - 2 * diffs[:, -2] + diffs[:, -3]
    jerk_l = torch.matmul(jerk_g.unsqueeze(1), R).squeeze(1)
    jerk_mag = jerk_g.norm(dim=1, keepdim=True)
    features = torch.cat([
        v_local, a_local, speed, acc_mag,
        theta, theta_mean, theta_std, theta_trend, theta_vel, theta_acc,
        p_std_local, v_local_abs, jerk_l, jerk_mag
    ], dim=1)
    if mean_stats is None or std_stats is None:
        mean_stats = features.mean(0, keepdim=True)
        std_stats = features.std(0, keepdim=True) + 1e-8
    return (features - mean_stats) / std_stats, diffs, p_last, theta, theta_mean, theta_std, theta_seq, R, speed, mean_stats, std_stats


class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(dim, dim))
        self.ln = nn.LayerNorm(dim)
    def forward(self, x): return self.ln(x + self.net(x))


class PriorBiasedLinear(nn.Module):
    \"\"\"출력이 물리 prior에서 출발.\"\"\"
    def __init__(self, in_features, out_features, prior_bias):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.register_buffer('prior_bias', prior_bias.clone().detach())
        with torch.no_grad():
            nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)
    def forward(self, x): return self.linear(x) + self.prior_bias
"""))

cells.append(code("""class HyperPhysics_xy2(nn.Module):
    \"\"\"v_xy2 — 회전 게이트 + EMA + Rodrigues + soft-hit.\"\"\"
    def __init__(self, sh_thr=0.013012, sh_k=408.348044, input_dim=24):
        super().__init__()
        self.sh_thr = sh_thr; self.sh_k = sh_k
        self.mse_w = 129.172037; self.local_w = 0.050941
        self.theta_thr = 1.087618; self.speed_thr = 0.034583
        self.lr = 0.005400; self.wd = 0.005659
        self.register_buffer('mean_stats', torch.zeros(1, input_dim))
        self.register_buffer('std_stats', torch.ones(1, input_dim))
        prior_dir = torch.tensor([-10.] * 7 + [0., 0.693, 1.098])
        self.dir_net = nn.Sequential(
            nn.Linear(29, 24), nn.LayerNorm(24), nn.GELU(),
            PriorBiasedLinear(24, 10, prior_dir))
        prior_ema = torch.zeros(6)
        self.temporal_net = nn.Sequential(
            nn.Linear(9, 32), nn.LayerNorm(32), nn.GELU(),
            PriorBiasedLinear(32, 6, prior_ema))
        prior_dyn = torch.tensor([0.] * 6 + [-4.] * 24)
        self.dynamics_net = nn.Sequential(
            nn.Linear(input_dim, 96), nn.LayerNorm(96), nn.GELU(),
            ResBlock(96), PriorBiasedLinear(96, 30, prior_dyn))
        self.omega_w = nn.Parameter(torch.tensor([0.0, -0.5, -1.0]))
        self.omega_net = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, 48), nn.GELU(),
            nn.Linear(48, 3))
        with torch.no_grad():
            nn.init.normal_(self.omega_net[-1].weight, std=0.01)
            nn.init.zeros_(self.omega_net[-1].bias)
        self.diffusion_net = nn.Sequential(
            nn.Linear(input_dim, 32), nn.LayerNorm(32), nn.GELU(),
            nn.Linear(32, 3))

    def get_features(self, X, mean_stats=None, std_stats=None):
        return extract_features(X, mean_stats, std_stats, self.dir_net)

    @staticmethod
    def _rotation_vector(d_prev, d_curr):
        n_prev = d_prev.norm(dim=1, keepdim=True).clamp(min=1e-8)
        n_curr = d_curr.norm(dim=1, keepdim=True).clamp(min=1e-8)
        d_hat_prev = d_prev / n_prev; d_hat_curr = d_curr / n_curr
        cross = torch.linalg.cross(d_hat_prev, d_hat_curr, dim=1)
        sin_t = cross.norm(dim=1, keepdim=True).clamp(min=1e-8)
        cos_t = (d_hat_prev * d_hat_curr).sum(1, keepdim=True).clamp(-0.9999, 0.9999)
        theta = torch.atan2(sin_t, cos_t)
        speed_gate = torch.sigmoid((n_prev + n_curr) * 500 - 5)
        return cross / sin_t * theta * speed_gate

    def forward(self, features, diffs, p_last, theta, speed, R):
        B = diffs.shape[0]
        ema_raw = self.temporal_net(features[:, 8:17])
        alpha = torch.sigmoid(ema_raw[:, 0:3]) * 0.8 + 0.1
        beta = torch.sigmoid(ema_raw[:, 3:6]) * 0.199 + 0.8
        dyn_raw = self.dynamics_net(features)
        w_v = 2.0 + dyn_raw[:, 0:3]
        w_a = 1.0 + dyn_raw[:, 3:6]
        v_local_abs = features[:, 17:20]
        v_local_abs2 = v_local_abs * v_local_abs
        theta2 = theta * theta
        exp_v = (F.softplus(dyn_raw[:, 6:9]) * v_local_abs +
                 F.softplus(dyn_raw[:, 9:12]) * v_local_abs2 +
                 F.softplus(dyn_raw[:, 12:15]) * theta +
                 F.softplus(dyn_raw[:, 15:18]) * theta2)
        exp_a = (F.softplus(dyn_raw[:, 18:21]) * v_local_abs +
                 F.softplus(dyn_raw[:, 21:24]) * v_local_abs2 +
                 F.softplus(dyn_raw[:, 24:27]) * theta +
                 F.softplus(dyn_raw[:, 27:30]) * theta2)
        diffs_local = torch.matmul(diffs, R)
        vl, al = _ema_va_local(diffs_local, alpha, beta)
        diff_speed = diffs_local.norm(dim=2)
        def rv_masked(ka, kb):
            rv = self._rotation_vector(diffs_local[:, ka], diffs_local[:, kb])
            valid = ((diff_speed[:, ka] > 1e-5) & (diff_speed[:, kb] > 1e-5)).float()
            return rv * valid.unsqueeze(1), valid
        ov1, vm1 = rv_masked(-2, -1)
        ov2, vm2 = rv_masked(-3, -2)
        ov3, vm3 = rv_masked(-4, -3)
        w_logits = self.omega_w.view(1, 3).expand(B, -1)
        masks = torch.stack([vm1, vm2, vm3], dim=1)
        w_logits_masked = w_logits.masked_fill(masks == 0, -1e9)
        w_attn = F.softmax(w_logits_masked, dim=1)
        omega_hist = (w_attn[:, 0].unsqueeze(1) * ov1 +
                      w_attn[:, 1].unsqueeze(1) * ov2 +
                      w_attn[:, 2].unsqueeze(1) * ov3)
        current_speed = speed.view(B, 1)
        omega_speed_gate = torch.sigmoid(current_speed * 500 - 5)
        omega_delta = self.omega_net(features) * omega_speed_gate
        # ★ 회전 게이트
        theta_scalar = theta.view(B, 1)
        theta_gate = torch.sigmoid((theta_scalar - self.theta_thr) * 10)
        speed_gate_strong = torch.sigmoid((current_speed - self.speed_thr) * 200)
        rotation_gate = theta_gate * speed_gate_strong
        omega = (omega_hist + omega_delta) * rotation_gate
        v_rotated = rodrigues_rotate(vl, omega)
        pred_local = (w_v * torch.exp(-exp_v)) * v_rotated + (w_a * torch.exp(-exp_a)) * al
        log_var = self.diffusion_net(features).clamp(min=-5.0, max=5.0)
        pred_global = p_last + torch.einsum('nij,nj->ni', R, pred_local)
        return pred_global, pred_local, log_var

    def compute_loss(self, pp, yr, pred_local=None, yr_local=None, log_var=None):
        sh = _soft_hit_loss(pp, yr, thr=self.sh_thr, k=self.sh_k)
        loss = sh + self.mse_w * F.mse_loss(pp, yr)
        if pred_local is not None and yr_local is not None and log_var is not None:
            squared_error = (pred_local - yr_local) ** 2
            nll_loss = 0.5 * (torch.exp(-log_var) * squared_error + log_var)
            loss = loss + self.local_w * nll_loss.mean()
        return loss
"""))

# ============ 학습 함수 ============
cells.append(md("""## 4. v_xy2 학습 함수

**옵션**: `sh_thr/sh_k` 변경, `distill_target` (soft target for distillation).
"""))

cells.append(code("""def train_v_xy2(X, Y, X_te, seed=42, epochs=25, n_folds=5,
                sh_thr=0.013012, sh_k=408.348044, distill_target=None):
    \"\"\"v_xy2 5-fold OOF 학습.

    Args:
        sh_thr, sh_k: soft-hit hyperparameters
        distill_target: ensemble OOF predictions (None이면 그냥 Y 사용)
    \"\"\"
    set_seed(seed)
    kf = KFold(n_folds, shuffle=True, random_state=seed)
    oof = np.zeros_like(Y); te_acc = np.zeros((len(X_te), 3), np.float32); ng = 0
    for fold, (tri, vli) in enumerate(kf.split(X)):
        print(f'  fold {fold}')
        X_tr, X_val = X[tri], X[vli]
        y_tr, y_val = Y[tri], Y[vli]
        # Distillation: blend Y with ensemble target
        if distill_target is not None:
            y_tr = 0.7 * y_tr + 0.3 * distill_target[tri]
        train_ds = SlidingWindowDataset(X_tr, y_tr, min_win=3, mode='extended', device=DEVICE)
        val_ds = SlidingWindowDataset(X_val, y_val, min_win=11, mode='standard', device=DEVICE)
        sampler = WeightedRandomSampler(train_ds.theta_weights, len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=256, sampler=sampler)
        val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
        model = HyperPhysics_xy2(sh_thr=sh_thr, sh_k=sh_k).to(DEVICE)
        with torch.no_grad():
            _, _, _, _, _, _, _, _, _, mn, st = model.get_features(
                torch.tensor(X_tr, dtype=torch.float32, device=DEVICE))
            model.mean_stats.copy_(mn); model.std_stats.copy_(st)
        opt = torch.optim.AdamW(model.parameters(), lr=model.lr, weight_decay=model.wd)
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
        best_hit, best_state = -1, None
        for ep in range(epochs):
            model.train()
            for Xb, yb in train_loader:
                opt.zero_grad(set_to_none=True)
                ft, df, plt_, tht, _, _, _, Rt, spt, _, _ = model.get_features(Xb, model.mean_stats, model.std_stats)
                pp, pred_local, log_var = model(ft, df, plt_, tht, spt, Rt)
                yr_local = torch.matmul((yb - plt_).unsqueeze(1), Rt).squeeze(1)
                loss = model.compute_loss(pp, yb, pred_local, yr_local, log_var)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sch.step()
            model.eval(); hits = 0
            with torch.no_grad():
                for Xv, yv in val_loader:
                    ft_v, df_v, plt_v, tht_v, _, _, _, Rt_v, spt_v, _, _ = model.get_features(Xv, model.mean_stats, model.std_stats)
                    pp_v, _, _ = model(ft_v, df_v, plt_v, tht_v, spt_v, Rt_v)
                    hits += (torch.norm(pp_v - yv, dim=1) <= R).sum().item()
            vh = hits / len(X_val)
            if vh > best_hit:
                best_hit = vh
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state); model.eval()
        with torch.no_grad():
            Xv_t = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
            ft, df, plt_, tht, _, _, _, Rt, spt, _, _ = model.get_features(Xv_t, model.mean_stats, model.std_stats)
            pp, _, _ = model(ft, df, plt_, tht, spt, Rt)
            oof[vli] = pp.cpu().numpy()
            Xte_t = torch.tensor(X_te, dtype=torch.float32, device=DEVICE)
            for i in range(0, len(Xte_t), 256):
                Xb = Xte_t[i:i+256]
                ft, df, plt_, tht, _, _, _, Rt, spt, _, _ = model.get_features(Xb, model.mean_stats, model.std_stats)
                pp, _, _ = model(ft, df, plt_, tht, spt, Rt)
                te_acc[i:i+256] += pp.cpu().numpy()
        ng += 1
    return oof, te_acc / ng
"""))

# ============ 7-variant 학습 ============
cells.append(md("""## 5. 7-variant 학습

**주의: CPU에서 각 1-3시간**. GPU 권장.
"""))

cells.append(code("""# 5-1. 5 seed 학습
v_xy2_results = {}
for seed in [42, 7, 17, 23, 999]:
    name = 'v_xy2' if seed == 42 else f'v_xy2_s{seed}'
    print(f'\\n=== {name} (seed={seed}) ===')
    oof, te = train_v_xy2(X_train, Y, X_test, seed=seed, epochs=25)
    v_xy2_results[name] = (oof, te)
    print(f'{name} OOF: {(np.linalg.norm(oof-Y, axis=1) <= R).mean():.4f}')
"""))

cells.append(code("""# 5-2. hp1: sh_k=600, sh_thr=0.0105 (sharper hit loss)
print('\\n=== v_xy2_hp1 (sh_k=600, seed=11) ===')
oof_hp1, te_hp1 = train_v_xy2(X_train, Y, X_test, seed=11, epochs=25,
                                sh_thr=0.0105, sh_k=600)
v_xy2_results['v_xy2_hp1'] = (oof_hp1, te_hp1)
print(f'v_xy2_hp1 OOF: {(np.linalg.norm(oof_hp1-Y, axis=1) <= R).mean():.4f}')
"""))

cells.append(code("""# 5-3. distill: 앙상블 OOF를 soft target (α=0.7 hard label)
# (이미 safe_v_xy2_avg4 OOF가 있다고 가정 — 첫 학습 시엔 5-seed avg로 대체)
ensemble_target = np.mean([v_xy2_results[n][0] for n in
                           ['v_xy2', 'v_xy2_s7', 'v_xy2_s17', 'v_xy2_s23', 'v_xy2_s999']], axis=0)

print('\\n=== v_xy2_distill (α=0.7 soft target, seed=55) ===')
oof_dis, te_dis = train_v_xy2(X_train, Y, X_test, seed=55, epochs=25,
                                distill_target=ensemble_target.astype(np.float32))
v_xy2_results['v_xy2_distill'] = (oof_dis, te_dis)
print(f'v_xy2_distill OOF: {(np.linalg.norm(oof_dis-Y, axis=1) <= R).mean():.4f}')
"""))

# ============ v_xy2_avg7 ============
cells.append(md("""## 6. v_xy2_avg7 = 7-variant 평균

variance reduction의 핵심.
"""))

cells.append(code("""# v_xy2_avg7: 7-variant 평균
oof_arr = np.stack([v_xy2_results[n][0] for n in v_xy2_results], axis=0)
te_arr = np.stack([v_xy2_results[n][1] for n in v_xy2_results], axis=0)
oof_avg7 = oof_arr.mean(axis=0)
te_avg7 = te_arr.mean(axis=0)
print(f'v_xy2_avg7 OOF: {(np.linalg.norm(oof_avg7-Y, axis=1) <= R).mean():.4f}')

# 저장
pd.DataFrame({'id': ids, 'x': oof_avg7[:,0], 'y': oof_avg7[:,1], 'z': oof_avg7[:,2]}
            ).to_csv('train_pred_v_xy2_avg7.csv', index=False)
sample = pd.read_csv(DATA_DIR / 'sample_submission.csv')
sub = pd.DataFrame({'id': test_ids, 'x': te_avg7[:,0], 'y': te_avg7[:,1], 'z': te_avg7[:,2]})
sample[['id']].merge(sub, on='id', how='left').to_csv('submission_v_xy2_avg7.csv', index=False)

# 각 variant 개별 저장 (블렌드용)
for name, (oof, te) in v_xy2_results.items():
    pd.DataFrame({'id': ids, 'x': oof[:,0], 'y': oof[:,1], 'z': oof[:,2]}
                ).to_csv(f'train_pred_{name}.csv', index=False)
    sub = pd.DataFrame({'id': test_ids, 'x': te[:,0], 'y': te[:,1], 'z': te[:,2]})
    sample[['id']].merge(sub, on='id', how='left').to_csv(f'submission_{name}.csv', index=False)
print('[save] 7 variants + avg7')
"""))

# ============ 보조 멤버 ============
cells.append(md("""## 7. 보조 멤버 로딩

다음 9개 보조 멤버는 **별도 파이프라인**에서 사전 생성된 CSV 사용:

| 멤버 | 설명 | OOF |
|---|---|---|
| best | 이중 boundary 보정 | 0.6619 |
| candidates_boundary_stack_c15 | 27 후보 + selector + stacking + boundary | 0.6610 |
| candidates_boundary | 단일 boundary | 0.6566 |
| candidates_boundary_v10 | boundary 변형 | 0.6584 |
| candidates_boundary_v9 | boundary 변형 | 0.6575 |
| candidates_boundary_protoselect | proto selector | 0.6447 |
| boundary_disagree_softhit | disagreement softhit | 0.6614 |
| candidates_boundary_heavyaug | heavy augmentation | 0.6530 |
| stack_gt2 | LGBM stack + GT retrieval | 0.6605 |
"""))

cells.append(code("""# 9 보조 멤버 로드 (사전 생성된 CSV 필요)
AUX = ['best', 'candidates_boundary_stack_c15', 'candidates_boundary',
       'candidates_boundary_v10', 'candidates_boundary_v9',
       'candidates_boundary_protoselect', 'boundary_disagree_softhit',
       'candidates_boundary_heavyaug', 'stack_gt2']
sample = pd.read_csv(DATA_DIR / 'sample_submission.csv')
test_id_order = sample['id'].to_numpy()
aux_tr, aux_te = {}, {}
for n in AUX:
    aux_tr[n] = pd.read_csv(f'train_pred_{n}.csv').set_index('id').loc[ids][['x','y','z']].to_numpy()
    aux_te[n] = pd.read_csv(f'submission_{n}.csv').set_index('id').loc[test_id_order][['x','y','z']].to_numpy()
print(f'보조 멤버 {len(aux_tr)}개 로드')
"""))

# ============ 최종 블렌드 ============
cells.append(md("""## 8. 최종 블렌드 — safe_powell weights + v_xy2_avg7 **순수 swap**

**핵심**: L2 Powell search는 OOF만 짜내고 PB transfer rate 떨어짐.
검증된 safe_powell weights 구조 유지 + main member만 1:1 교체:
- `v_xy2_avg` (2-seed) → `v_xy2_avg4` (4-seed) → **`v_xy2_avg7` (7-variant)**
- 다른 weights 그대로
- |w|=1.319 유지 → transfer rate +0.025 보존

| swap 단계 | OOF | PB |
|---|---|---|
| safe_powell (v_xy2_avg) | 0.6754 | 0.7008 |
| safe + v_xy2_avg4 | 0.6767 | 0.7018 |
| **safe + v_xy2_avg7 (최종)** | **0.6787** | **0.7030** |
"""))

cells.append(code("""# safe_powell weights + v_xy2_avg → v_xy2_avg7 순수 swap
SAFE_AVG7_WEIGHTS = {
    'v_xy2_avg7': 0.682,                       # 4-seed → 7-variant로 교체
    'candidates_boundary': -0.130,             # systematic bias 빼기
    'best': 0.123,
    'v_xy2_s7': 0.106,                         # 개별 시드도 추가
    'v_xy2': 0.082,
    'candidates_boundary_heavyaug': 0.043,
    'candidates_boundary_v10': 0.037,
    'stack_gt2': -0.024,
    'boundary_disagree_softhit': 0.024,
    'candidates_boundary_stack_c15': 0.024,
}

# OOF와 test 블렌드
tr_blend = np.zeros((len(ids), 3))
te_blend = np.zeros((len(test_id_order), 3))
total_w = sum(SAFE_AVG7_WEIGHTS.values())
for name, w in SAFE_AVG7_WEIGHTS.items():
    if name in v_xy2_results:
        tr = v_xy2_results[name][0]
        te = v_xy2_results[name][1]
    elif name == 'v_xy2_avg7':
        tr = oof_avg7
        te = te_avg7
    else:
        tr = aux_tr[name]
        te = aux_te[name]
    tr_blend += (w / total_w) * tr
    te_blend += (w / total_w) * te

oof_hit = (np.linalg.norm(tr_blend - Y, axis=1) <= R).mean()
print(f'\\n[safe + v_xy2_avg7 pure swap]')
print(f'  OOF hit: {oof_hit:.4f}')
print(f'  예상 PB: ~0.703 (transfer +0.024)')

# |w|
norm_w = np.array(list(SAFE_AVG7_WEIGHTS.values())) / total_w
print(f'  |w|: {np.abs(norm_w).sum():.3f}')
"""))

# ============ 제출 저장 ============
cells.append(md("## 9. 최종 제출 저장"))

cells.append(code("""# 최종 제출 파일
out = pd.DataFrame({'id': test_id_order, 'x': te_blend[:,0], 'y': te_blend[:,1], 'z': te_blend[:,2]})
sample[['id']].merge(out, on='id', how='left').to_csv('submission_safe_v_xy2_avg7_pure.csv', index=False)
# 학습 OOF도 저장 (참고용)
pd.DataFrame({'id': ids, 'x': tr_blend[:,0], 'y': tr_blend[:,1], 'z': tr_blend[:,2]}
            ).to_csv('train_pred_safe_v_xy2_avg7_pure.csv', index=False)
print('[save] submission_safe_v_xy2_avg7_pure.csv (PB ~0.703)')
"""))

# ============ 마무리 ============
cells.append(md("""---

## 📊 요약

- **v_xy2 7-variant** (5 seeds + sharper hp + distillation) 평균 → variance 감소
- **safe_powell weights 구조 유지 + main member 순수 swap** → PB transfer rate 보존
- **PB 0.7030 달성** (baseline 0.6738 → +0.0292, 1등 0.7033까지 gap -0.0003)

### 핵심 발견
1. **PINN (v_xy2)** 도입이 결정적 — 0.68 → 0.70 한 방
2. **다양성 합주** — 단일 강한 모델보다 7-variant 평균
3. **Self-distillation** — 단일 모델이 앙상블 지식 흡수 (OOF 0.6749)
4. **순수 멤버 swap > L2 search** — transfer rate 보존이 핵심
5. **음수 weight Powell affine** — `candidates_boundary: -0.13`로 systematic bias 제거
"""))

# ============ 노트북 작성 ============
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {
            "name": "python", "version": "3.10",
            "mimetype": "text/x-python", "file_extension": ".py",
            "pygments_lexer": "ipython3",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "nbconvert_exporter": "python",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = ROOT / "Final_Submission_PB_0.703.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"[save] {out_path}")
print(f"  cells: {len(cells)}")
