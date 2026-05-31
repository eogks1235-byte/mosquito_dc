"""
run_v_xy2.py — LB 0.699+ 노트북의 HyperPhysics_xy2 모델을 대회 데이터에 적용.

원본 노트북: [LB_0.699+] 물리학 기반 추론 모델.ipynb
변경:
  - 5-fold OOF (random_state=55)
  - 더 많은 epoch (25/fold)
  - 단일 seed (CPU 시간 절약)
  - 대회 데이터 (open/train_all, test_all)
  - submission + train_pred CSV 저장
"""
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import KFold
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "open"
R = 0.01
N_FOLDS = 5
EPOCHS = 25
BATCH = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {DEVICE}")


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ============================ Dataset ============================
class SlidingWindowDataset(Dataset):
    def __init__(self, X, y, min_win=3, mode="extended", device="cpu"):
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        windows = []
        for i in range(len(X)):
            targets = [4, 5, 6, 7, 8, 9, 10, 12] if mode == "extended" else [12, 10]
            for tgt in targets:
                end_idx = tgt - 2
                max_w = end_idx + 2 if mode == "extended" else (12 if tgt == 12 else 10)
                for w in range(min_win, max_w):
                    windows.append((i, w, tgt))
        Xl, yl = [], []
        for i, w, tgt in windows:
            X_orig = Xt[i]; end_idx = tgt - 2
            pts = X_orig[end_idx - w + 1: end_idx + 1]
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
        self.theta_weights = (1.0 + 4.0 * (theta_last / 1.0).clamp(0, 1)).cpu().numpy()

    def __len__(self): return len(self.X_all)
    def __getitem__(self, idx): return self.X_all[idx], self.y_all[idx]


# ============================ Model utilities ============================
def _ema_va_local(diffs_local, alpha, beta):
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
    return (1 - torch.sigmoid(-(torch.norm(pred - target, dim=1) - thr) * k)).mean()


def extract_features(X, mean_stats=None, std_stats=None, dir_net=None, heading_mode="3step"):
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
    def __init__(self, in_features, out_features, prior_bias):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.register_buffer('prior_bias', prior_bias.clone().detach())
        with torch.no_grad():
            nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)
    def forward(self, x): return self.linear(x) + self.prior_bias


def rodrigues_rotate(v, w):
    theta = w.norm(dim=1, keepdim=True)
    k = w / (theta + 1e-8)
    cos_t = torch.cos(theta); sin_t = torch.sin(theta)
    dot = (v * k).sum(dim=1, keepdim=True)
    cross = torch.cross(k, v, dim=1)
    return v * cos_t + cross * sin_t + k * dot * (1.0 - cos_t)


class HyperPhysics_xy2(nn.Module):
    def __init__(self, input_dim=24, **kwargs):
        super().__init__()
        self.sh_thr = 0.013012; self.sh_k = 408.348044
        self.mse_w = 129.172037; self.local_w = 0.050941
        self.theta_thr = 1.087618; self.speed_thr = 0.034583
        self.lr = 0.005400; self.wd = 0.005659
        self.register_buffer("mean_stats", torch.zeros(1, input_dim))
        self.register_buffer("std_stats", torch.ones(1, input_dim))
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
        current_speed = speed.view(B, 1) if speed is not None else diff_speed[:, -1].unsqueeze(1)
        omega_speed_gate = torch.sigmoid(current_speed * 500 - 5)
        omega_delta = self.omega_net(features) * omega_speed_gate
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


def load_data():
    labels = pd.read_csv(DATA_DIR / "train_labels.csv").set_index("id")
    ids = labels.index.tolist()
    Y = labels.loc[ids][["x", "y", "z"]].to_numpy().astype(np.float32)
    tr = pd.read_csv(DATA_DIR / "train_all.csv").sort_values(["id", "timestep_ms"])
    train_xyz = tr[["x", "y", "z"]].to_numpy().reshape(-1, 11, 3).astype(np.float32)
    tids = tr["id"].unique()
    idx = {t: i for i, t in enumerate(tids)}
    X = train_xyz[[idx[t] for t in ids]]
    te = pd.read_csv(DATA_DIR / "test_all.csv").sort_values(["id", "timestep_ms"])
    test_ids = list(te["id"].unique())
    Xte = te[["x", "y", "z"]].to_numpy().reshape(-1, 11, 3).astype(np.float32)
    return ids, X, Y, test_ids, Xte


def main():
    set_seed(55)
    ids, X, Y, test_ids, Xte = load_data()
    print(f"data: train {X.shape}, test {Xte.shape}")

    kf = KFold(N_FOLDS, shuffle=True, random_state=55)
    oof = np.zeros((len(ids), 3), np.float32)
    te_acc = np.zeros((len(test_ids), 3), np.float32); ng = 0

    # === Distillation: load ensemble OOF predictions (soft target) ===
    # id 순서가 train_labels.csv와 같으니 sort_values('id')로 정렬해서 그대로 사용
    ensemble_oof = pd.read_csv(ROOT / "train_pred_safe_v_xy2_avg4.csv").sort_values("id")[
        ["x", "y", "z"]].to_numpy().astype(np.float32)
    DISTILL_ALPHA = 0.7   # 0.7 * Y + 0.3 * ensemble
    print(f"[distill] ensemble OOF loaded shape={ensemble_oof.shape}, α={DISTILL_ALPHA}")

    for fold, (tri, vli) in enumerate(kf.split(X)):
        print(f"\n=== fold {fold} ===")
        X_tr, X_val = X[tri], X[vli]
        y_tr, y_val = Y[tri], Y[vli]
        # 학습용 타겟 = 0.7 * 실제 라벨 + 0.3 * 앙상블 OOF (자신 fold 데이터에 한해)
        y_tr_distill = DISTILL_ALPHA * y_tr + (1 - DISTILL_ALPHA) * ensemble_oof[tri]

        train_ds = SlidingWindowDataset(X_tr, y_tr_distill, min_win=3, mode="extended", device=DEVICE)
        val_ds = SlidingWindowDataset(X_val, y_val, min_win=11, mode="standard", device=DEVICE)
        sampler = WeightedRandomSampler(train_ds.theta_weights, len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=BATCH, sampler=sampler)
        val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False)

        model = HyperPhysics_xy2().to(DEVICE)
        with torch.no_grad():
            _, _, _, _, _, _, _, _, _, mn, st = model.get_features(
                torch.tensor(X_tr, dtype=torch.float32, device=DEVICE))
            model.mean_stats.copy_(mn); model.std_stats.copy_(st)

        opt = torch.optim.AdamW(model.parameters(), lr=model.lr, weight_decay=model.wd)
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
        best_hit, best_state = -1, None

        for ep in range(EPOCHS):
            model.train(); total = 0
            for Xb, yb in train_loader:
                opt.zero_grad(set_to_none=True)
                ft, df, plt_, tht, _, _, _, Rt, spt, _, _ = model.get_features(Xb, model.mean_stats, model.std_stats)
                pp, pred_local, log_var = model(ft, df, plt_, tht, spt, Rt)
                yr_local = torch.matmul((yb - plt_).unsqueeze(1), Rt).squeeze(1)
                loss = model.compute_loss(pp, yb, pred_local, yr_local, log_var)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(Xb)
            sch.step()
            # val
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
            print(f"  ep{ep:2d} loss={total/len(train_ds):.4f} val_hit={vh:.4f} best={best_hit:.4f}")
        model.load_state_dict(best_state)
        # OOF predict
        model.eval()
        with torch.no_grad():
            Xv_t = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
            ft, df, plt_, tht, _, _, _, Rt, spt, _, _ = model.get_features(Xv_t, model.mean_stats, model.std_stats)
            pp, _, _ = model(ft, df, plt_, tht, spt, Rt)
            oof[vli] = pp.cpu().numpy()
        # test predict
        with torch.no_grad():
            Xte_t = torch.tensor(Xte, dtype=torch.float32, device=DEVICE)
            for i in range(0, len(Xte_t), BATCH):
                Xb = Xte_t[i:i + BATCH]
                ft, df, plt_, tht, _, _, _, Rt, spt, _, _ = model.get_features(Xb, model.mean_stats, model.std_stats)
                pp, _, _ = model(ft, df, plt_, tht, spt, Rt)
                te_acc[i:i + BATCH] += pp.cpu().numpy()
        ng += 1
    te_pred = te_acc / ng
    h_oof = (np.linalg.norm(oof - Y, axis=1) <= R).mean()
    print(f"\n[v_xy2 OOF] hit = {h_oof:.4f}")

    pd.DataFrame({"id": ids, "x": oof[:, 0], "y": oof[:, 1], "z": oof[:, 2]}
                 ).to_csv(ROOT / "train_pred_v_xy2_distill.csv", index=False)
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub = pd.DataFrame({"id": test_ids, "x": te_pred[:, 0], "y": te_pred[:, 1], "z": te_pred[:, 2]})
    sample[["id"]].merge(sub, on="id", how="left").to_csv(ROOT / "submission_v_xy2_distill.csv", index=False)
    print("[save] train_pred_v_xy2_distill.csv / submission_v_xy2_distill.csv")


if __name__ == "__main__":
    main()
