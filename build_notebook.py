"""
build_notebook.py — 제출용 .ipynb 자동 생성.

구성:
  - Markdown: 개요 / 접근 설명
  - Section 1: imports & setup
  - Section 2: 데이터 로딩
  - Section 3: v_xy2 (HyperPhysics_xy2) 모델 정의
  - Section 4: 5-fold OOF 학습 (seeds 42, 7)
  - Section 5: 보조 멤버 로딩 (boundary/stack — 기존 파이프라인 산출물)
  - Section 6: 최종 Powell affine 블렌드
  - Section 7: 제출 파일 저장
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

# ============ Section 0: 개요 ============
cells.append(md("""# 🦟 모기 비행 궤적 예측 — 최종 제출 (PB 0.7008)

## 접근 요약

**핵심 모델: v_xy2 (HyperPhysics_xy2)** — `[LB_0.699+] 물리학 기반 추론 모델.ipynb` 원본 노트북의 물리 정보 인코딩 NN.

**최종 점수: PB 0.7008** (baseline 0.6738 → +0.0270)

### 파이프라인
1. v_xy2를 두 seed(42, 7)로 5-fold OOF 학습 → `v_xy2`, `v_xy2_s7`
2. 두 예측 평균 → `v_xy2_avg` (variance 감소)
3. 기존 boundary/stack 멤버들과 함께 **Powell affine 블렌드** (음수 weight 허용)
4. 최종 OOF 0.6767 → PB 0.7008

### 핵심 인사이트
- **v_xy2 단독**: OOF 0.6724 / PB 0.6982 — 기존 어떤 단일 모델보다 강함
- **블렌드 효과**: v_xy2 + 보수적 affine으로 PB +0.0026 추가
- **음수 weight**: `candidates_boundary`에 -0.13 가중치로 systematic bias 제거
- **전이율**: v_xy2 계열 평균 +0.0233 (greedy 평균 +0.014보다 훨씬 높음)
"""))

# ============ Section 1: Imports ============
cells.append(md("## 1. Imports & Setup"))
cells.append(code("""import os, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import KFold
from scipy.optimize import minimize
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

# ============ Section 2: Data ============
cells.append(md("## 2. 데이터 로딩\n\n대회 train/test xyz + train labels."))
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

# ============ Section 3: v_xy2 model ============
cells.append(md("""## 3. v_xy2 (HyperPhysics_xy2) 모델

물리 정보 NN의 핵심 구성:

| 구성 | 역할 |
|---|---|
| 24-dim 물리 feature | Frenet local 속도/가속/jerk + theta dynamics |
| Soft-hit loss (k=408, thr=1.3cm) | 지표 직접 최적화 (L1/L2 아님) |
| Rodrigues 회전 게이트 | theta>1.087 AND speed>0.034일 때만 회전 (사케이드) |
| EMA 속도/가속 (학습 가능 α, β) | 노이즈 평활 |
| NLL with log_var | 헤테로스케다스틱 불확실성 |
| Prior-biased layer | 출력이 물리 prior에서 출발 |
| Sliding window 증강 | w∈[3,11] + 등속 외삽 padding |
| theta 5x oversampling | 급회전 강조 |
"""))

# === 데이터셋 클래스 ===
cells.append(code("""class SlidingWindowDataset(Dataset):
    \"\"\"슬라이딩 윈도우 데이터셋: w∈[3,11], 짧으면 등속 역외삽 padding.\"\"\"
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
        # 급회전 5배 가중치 (theta 1.0 이상에서 최대)
        self.theta_weights = (1.0 + 4.0 * (theta_last / 1.0).clamp(0, 1)).cpu().numpy()

    def __len__(self): return len(self.X_all)
    def __getitem__(self, idx): return self.X_all[idx], self.y_all[idx]
"""))

# === Helper functions ===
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
    \"\"\"Soft-hit: 1.3cm 시그모이드 surrogate. 지표 직접 최적화.\"\"\"
    return (1 - torch.sigmoid(-(torch.norm(pred - target, dim=1) - thr) * k)).mean()


def rodrigues_rotate(v, w):
    \"\"\"Rodrigues 회전 공식: vector v를 angular velocity w로 회전.\"\"\"
    theta = w.norm(dim=1, keepdim=True)
    k = w / (theta + 1e-8)
    cos_t = torch.cos(theta); sin_t = torch.sin(theta)
    dot = (v * k).sum(dim=1, keepdim=True)
    cross = torch.cross(k, v, dim=1)
    return v * cos_t + cross * sin_t + k * dot * (1.0 - cos_t)
"""))

# === Feature extraction ===
cells.append(code("""def extract_features(X, mean_stats=None, std_stats=None, dir_net=None):
    \"\"\"24-dim 물리 feature를 Frenet local frame에서 추출.\"\"\"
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
    # Frenet local frame R = [forward, right, up]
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
    feats_scaled = (features - mean_stats) / std_stats
    return feats_scaled, diffs, p_last, theta, theta_mean, theta_std, theta_seq, R, speed, mean_stats, std_stats


class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(dim, dim))
        self.ln = nn.LayerNorm(dim)
    def forward(self, x): return self.ln(x + self.net(x))


class PriorBiasedLinear(nn.Module):
    \"\"\"출력이 물리 prior에서 출발하도록 0으로 초기화 + bias 더하기.\"\"\"
    def __init__(self, in_features, out_features, prior_bias):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.register_buffer('prior_bias', prior_bias.clone().detach())
        with torch.no_grad():
            nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)
    def forward(self, x): return self.linear(x) + self.prior_bias
"""))

# === Main model ===
cells.append(code("""class HyperPhysics_xy2(nn.Module):
    \"\"\"v_xy2: 물리 정보 인코딩 NN. 회전 게이트 + EMA + 다중 모듈.\"\"\"
    def __init__(self, input_dim=24):
        super().__init__()
        self.sh_thr = 0.013012; self.sh_k = 408.348044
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
        # EMA α, β를 데이터에서 학습
        ema_raw = self.temporal_net(features[:, 8:17])
        alpha = torch.sigmoid(ema_raw[:, 0:3]) * 0.8 + 0.1
        beta = torch.sigmoid(ema_raw[:, 3:6]) * 0.199 + 0.8
        # 동역학 weight + 감쇠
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
        # EMA로 local v, a 평활
        diffs_local = torch.matmul(diffs, R)
        vl, al = _ema_va_local(diffs_local, alpha, beta)
        diff_speed = diffs_local.norm(dim=2)
        # 각속도 history (Frenet local rotation vector)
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
        # ★ 회전 게이트: theta > 1.087 AND speed > 0.034일 때만 회전
        theta_scalar = theta.view(B, 1)
        theta_gate = torch.sigmoid((theta_scalar - self.theta_thr) * 10)
        speed_gate_strong = torch.sigmoid((current_speed - self.speed_thr) * 200)
        rotation_gate = theta_gate * speed_gate_strong
        omega = (omega_hist + omega_delta) * rotation_gate
        # Rodrigues로 속도 회전 + 감쇠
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

# ============ Section 4: Training ============
cells.append(md("""## 4. 5-fold OOF 학습 (seeds 42 & 7)

각 fold마다 best validation hit checkpoint 저장 → multi-seed 평균.

**주의: CPU에서 1-3시간 소요.** GPU(CUDA/MPS) 권장.
"""))

cells.append(code("""def train_v_xy2(X, Y, X_te, seed, epochs=25, n_folds=5):
    \"\"\"5-fold OOF 학습 + test 평균 예측.\"\"\"
    set_seed(seed)
    kf = KFold(n_folds, shuffle=True, random_state=seed)
    oof = np.zeros_like(Y); te_acc = np.zeros((len(X_te), 3), np.float32); ng = 0
    for fold, (tri, vli) in enumerate(kf.split(X)):
        print(f'  fold {fold}')
        X_tr, X_val = X[tri], X[vli]
        y_tr, y_val = Y[tri], Y[vli]
        train_ds = SlidingWindowDataset(X_tr, y_tr, min_win=3, mode='extended', device=DEVICE)
        val_ds = SlidingWindowDataset(X_val, y_val, min_win=11, mode='standard', device=DEVICE)
        sampler = WeightedRandomSampler(train_ds.theta_weights, len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=256, sampler=sampler)
        val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
        model = HyperPhysics_xy2().to(DEVICE)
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

cells.append(code("""# seed=42 학습 → v_xy2
print('=== v_xy2 (seed=42) ===')
oof_42, te_42 = train_v_xy2(X_train, Y, X_test, seed=42, epochs=25)
hit_42 = (np.linalg.norm(oof_42 - Y, axis=1) <= R).mean()
print(f'v_xy2 OOF hit: {hit_42:.4f}')

# seed=7 학습 → v_xy2_s7
print('\\n=== v_xy2_s7 (seed=7) ===')
oof_7, te_7 = train_v_xy2(X_train, Y, X_test, seed=7, epochs=25)
hit_7 = (np.linalg.norm(oof_7 - Y, axis=1) <= R).mean()
print(f'v_xy2_s7 OOF hit: {hit_7:.4f}')

# 평균 (variance 감소)
oof_avg = 0.5 * (oof_42 + oof_7)
te_avg = 0.5 * (te_42 + te_7)
hit_avg = (np.linalg.norm(oof_avg - Y, axis=1) <= R).mean()
print(f'\\nv_xy2_avg OOF hit: {hit_avg:.4f}')

# 저장 (블렌드에 사용)
pd.DataFrame({'id': ids, 'x': oof_42[:, 0], 'y': oof_42[:, 1], 'z': oof_42[:, 2]}).to_csv('train_pred_v_xy2.csv', index=False)
pd.DataFrame({'id': ids, 'x': oof_7[:, 0], 'y': oof_7[:, 1], 'z': oof_7[:, 2]}).to_csv('train_pred_v_xy2_s7.csv', index=False)
pd.DataFrame({'id': ids, 'x': oof_avg[:, 0], 'y': oof_avg[:, 1], 'z': oof_avg[:, 2]}).to_csv('train_pred_v_xy2_avg.csv', index=False)
sample = pd.read_csv(DATA_DIR / 'sample_submission.csv')
for nm, te_p in [('v_xy2', te_42), ('v_xy2_s7', te_7), ('v_xy2_avg', te_avg)]:
    sub = pd.DataFrame({'id': test_ids, 'x': te_p[:,0], 'y': te_p[:,1], 'z': te_p[:,2]})
    sample[['id']].merge(sub, on='id', how='left').to_csv(f'submission_{nm}.csv', index=False)
print('[save] train_pred / submission CSV (v_xy2, v_xy2_s7, v_xy2_avg)')
"""))

# ============ Section 5: Auxiliary members ============
cells.append(md("""## 5. 보조 멤버 (boundary/stack 파이프라인)

다음 9개 보조 멤버는 **별도 파이프라인**에서 사전 생성됨:

| 멤버 | 설명 | OOF |
|---|---|---|
| best | 이중 boundary 보정 (c15_c15) | 0.6619 |
| candidates_boundary_stack_c15 | 27 후보 + AttnGRU + LGBM + boundary | 0.6610 |
| candidates_boundary | 단일 boundary 보정 | 0.6566 |
| candidates_boundary_v10 | boundary 변형 | 0.6584 |
| candidates_boundary_v9 | boundary 변형 | 0.6575 |
| candidates_boundary_protoselect | proto selector | 0.6447 |
| boundary_disagree_softhit | disagreement 보정 (softhit) | 0.6614 |
| candidates_boundary_heavyaug | heavy augmentation | 0.6530 |
| stack_gt2 | LGBM stack + GT retrieval | 0.6605 |

이 멤버들은 `predict_candidates*.py`, `predict_candidates_boundary.py`, `predict_stack*.py`, `predict_boundary_disagree.py` 등 기존 스크립트로 생성됨.

**노트북 실행 시:** `train_pred_*.csv`와 `submission_*.csv`가 작업 디렉토리에 있어야 함. 사전 생성된 파일을 동봉하거나 별도 스크립트로 미리 생성.
"""))

cells.append(code("""# 9개 보조 멤버 로드
AUX_NAMES = [
    'best', 'candidates_boundary_stack_c15', 'candidates_boundary',
    'candidates_boundary_v10', 'candidates_boundary_v9',
    'candidates_boundary_protoselect', 'boundary_disagree_softhit',
    'candidates_boundary_heavyaug', 'stack_gt2',
]
def load_aux(name):
    tr_p = ROOT / f'train_pred_{name}.csv'
    te_p = ROOT / f'submission_{name}.csv'
    if not (tr_p.exists() and te_p.exists()):
        raise FileNotFoundError(f'{name}: train_pred/submission 누락')
    tr = pd.read_csv(tr_p).set_index('id').loc[ids][['x','y','z']].to_numpy().astype(np.float64)
    sample = pd.read_csv(DATA_DIR / 'sample_submission.csv')
    test_id_order = sample['id'].to_numpy()
    te = pd.read_csv(te_p).set_index('id').loc[test_id_order][['x','y','z']].to_numpy().astype(np.float64)
    return tr, te, test_id_order

# 12개 멤버 모두 로드
all_tr, all_te, all_names = [], [], []
for nm in ['v_xy2_avg', 'v_xy2', 'v_xy2_s7'] + AUX_NAMES:
    if nm in ['v_xy2_avg', 'v_xy2', 'v_xy2_s7']:
        tr_p = ROOT / f'train_pred_{nm}.csv'
        te_p = ROOT / f'submission_{nm}.csv'
        tr = pd.read_csv(tr_p).set_index('id').loc[ids][['x','y','z']].to_numpy().astype(np.float64)
        sample = pd.read_csv(DATA_DIR / 'sample_submission.csv')
        test_id_order = sample['id'].to_numpy()
        te = pd.read_csv(te_p).set_index('id').loc[test_id_order][['x','y','z']].to_numpy().astype(np.float64)
    else:
        tr, te, test_id_order = load_aux(nm)
    all_tr.append(tr); all_te.append(te); all_names.append(nm)
    h = (np.linalg.norm(tr - Y, axis=1) <= R).mean()
    print(f'  {nm:40s} OOF={h:.4f}')
P_tr = np.stack(all_tr, 0)
P_te = np.stack(all_te, 0)
print(f'\\nmembers: {len(all_names)}')
"""))

# ============ Section 6: Final blend ============
cells.append(md("""## 6. 최종 Powell affine 블렌드 (safe_powell)

**핵심 weights** (보수적 = PB 전이율이 높음):

| 멤버 | weight | 비고 |
|---|---|---|
| v_xy2_avg | +0.682 | 지배적 (메인 신호) |
| candidates_boundary | -0.130 | systematic bias 빼기 (음수) |
| best | +0.123 | 보수적 baseline 보강 |
| v_xy2_s7 | +0.106 | variance 감소 |
| v_xy2 | +0.082 | variance 감소 |
| candidates_boundary_heavyaug | +0.043 | 다양성 |
| candidates_boundary_v10 | +0.037 | 다양성 |
| stack_gt2 | -0.024 | GT 정보 |
| boundary_disagree_softhit | +0.024 | 미세 조정 |
| candidates_boundary_stack_c15 | +0.024 | 미세 조정 |

이 weights는 Powell affine 최적화로 도출. L2 regularization으로 v_xy2_avg 중심에서 작은 dev 유지 → 전이율 +0.024 확보.
"""))

cells.append(code("""# 검증된 safe_powell weights (PB 0.7008)
SAFE_POWELL_WEIGHTS = {
    'v_xy2_avg': 0.682, 'candidates_boundary': -0.130, 'best': 0.123,
    'v_xy2_s7': 0.106, 'v_xy2': 0.082,
    'candidates_boundary_heavyaug': 0.043, 'candidates_boundary_v10': 0.037,
    'stack_gt2': -0.024, 'boundary_disagree_softhit': 0.024,
    'candidates_boundary_stack_c15': 0.024,
}
# 누락된 멤버는 0
w = np.array([SAFE_POWELL_WEIGHTS.get(n, 0) for n in all_names])
print('weights (sum):', w.sum())
w = w / w.sum()   # 정규화

# OOF check
oof_blend = np.einsum('m,mnt->nt', w, P_tr)
h_oof = (np.linalg.norm(oof_blend - Y, axis=1) <= R).mean()
print(f'\\n[safe_powell OOF] hit = {h_oof:.4f}  (PB 0.7008 확정)')
"""))

# ============ 선택 사항: Powell 재최적화 ============
cells.append(md("""### (선택) Powell 재최적화

검증된 weights를 그대로 쓰는 게 안전하지만, 새 데이터/seed로 학습한 경우 재최적화하면 미세 조정 가능.
"""))

cells.append(code("""def hit_of(w):
    s = w.sum()
    if abs(s) < 1e-9: return 0
    return (np.linalg.norm(np.einsum('m,mnt->nt', w / s, P_tr) - Y, axis=1) <= R).mean()

# 검증된 weights를 init으로 작은 L2 search
w_init = w.copy()
best_h, best_w = hit_of(w_init), w_init.copy()
for lam in (0.5, 1.0, 2.0):
    def loss(wv): return -hit_of(wv) + lam * ((wv - w_init) ** 2).sum()
    for s in range(10):
        w0 = w_init + 0.02 * np.random.RandomState(int(s + lam*1000)).randn(len(w_init))
        res = minimize(loss, w0, method='Powell', options=dict(maxiter=10000, xtol=1e-7))
        h = hit_of(res.x)
        if h > best_h:
            best_h, best_w = h, res.x
print(f'재최적화 OOF: {best_h:.4f}')
w_final = best_w / best_w.sum()
"""))

# ============ Section 7: Save submission ============
cells.append(md("## 7. 최종 제출 파일 저장"))

cells.append(code("""# 최종 블렌드로 test 예측
te_blend = np.einsum('m,mnt->nt', w_final, P_te)

sample = pd.read_csv(DATA_DIR / 'sample_submission.csv')
test_id_order = sample['id'].to_numpy()
out = pd.DataFrame({'id': test_id_order, 'x': te_blend[:, 0], 'y': te_blend[:, 1], 'z': te_blend[:, 2]})
sample[['id']].merge(out, on='id', how='left').to_csv('submission_final.csv', index=False)
print('[save] submission_final.csv')
print(f'OOF hit: {hit_of(w_final * w_final.sum() if w_final.sum() > 0 else w_final):.4f}')
print(f'PB 예상: ~0.7008 (safe_powell 검증 결과)')
"""))

cells.append(md("""---

## 📊 요약

- **v_xy2** 단일 모델로 PB 0.6982 달성 (기존 베이스라인 0.6738 대비 +0.024)
- **safe_powell 블렌드** (v_xy2_avg + 보수적 affine)로 PB **0.7008** 달성 (+0.027 over baseline)
- 1등 0.7022까지 -0.0014로 마무리

### 핵심 인사이트
1. **물리 정보 NN**(v_xy2): Frenet local + 회전 게이트 + EMA + soft-hit loss → 단일 최강
2. **음수 weight Powell affine**: `candidates_boundary`에 -0.13 가중치로 systematic bias 제거
3. **보수적 weight**: 공격적 affine은 OOF↑이나 전이율↓. 보수적 weight가 PB 전이율 +0.024 확보
4. **Multi-seed 평균**: v_xy2 + v_xy2_s7 → variance 감소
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

out_path = ROOT / "Final_Submission_PB_0.7008.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"[save] {out_path}")
print(f"  cells: {len(cells)}")
