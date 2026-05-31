"""
predict_candidates_boundary.py — PB 0.6822 Algorithm 2: Tiny Correction MLP.

candidates_v2 결과 위에 1cm boundary 근처 tiny correction 학습.
원본 노트북의 "Residual Boundary Tiny Correction MLP" 핵심 차용.

핵심 trick:
  1. Frenet local frame: 진행방향(t) / 수직(n) / binormal(b)
     world xyz보다 motion-aligned가 일반화 우수
  2. Cap 6mm: 큰 보정 금지 (selector를 신뢰)
  3. Zero-init delta head: 학습 초기에 보정 0 → 점진 학습
  4. Boundary weighting: 1cm 경계 sample에 weight ↑↑
  5. LayerNorm + residual MLP block (small signal preservation)
"""
from pathlib import Path
import argparse, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold

from utils_nn import (
    DEVICE, DATA_DIR, ROOT, DT,
    load_xyz, load_pred, hit_rate,
)
from predict_candidates import CANDIDATES, N_CAND, SPEC_MATRIX, make_candidates, motion_terms, sequence_summary

# CLI
parser = argparse.ArgumentParser()
parser.add_argument("--source", default="candidates_v2",
                    help="base model name (e.g., candidates_v2, candidates_v6, stack)")
parser.add_argument("--cap", type=float, default=6.0,
                    help="correction magnitude cap in mm (default 6)")
args, _ = parser.parse_known_args()
SOURCE = args.source
CAP_MM_OVERRIDE = args.cap

src_suf = "" if SOURCE == "candidates_v2" else f"_{SOURCE.replace('candidates_', '')}"
cap_suf = f"_c{int(CAP_MM_OVERRIDE)}" if abs(CAP_MM_OVERRIDE - 6.0) > 0.01 else ""
OUT_SUB = f"submission_candidates_boundary{src_suf}{cap_suf}.csv"
OUT_TR = f"train_pred_candidates_boundary{src_suf}{cap_suf}.csv"

print(f"[device] {DEVICE}")
print(f"[source] {SOURCE}  [cap] {CAP_MM_OVERRIDE}mm → {OUT_SUB}")

R_HIT = 0.01
EPS = 1e-8
N_FOLDS = 5
SEEDS = [42, 1234, 7]
EPOCHS = 100
BATCH = 256
LR = 8e-4
WD = 1e-4
CAP_MM = CAP_MM_OVERRIDE  # CLI에서 override (default 6.0)
BOUNDARY_WIDTH = 0.005  # 5mm
BOUNDARY_ALPHA = 4.0    # 강한 boundary 가중


# ============================================================
# Frenet local frame
# ============================================================
def local_frame(x: np.ndarray, end_idx: int = -1):
    """진행방향 t, 수직 n, binormal b 계산 (PB 0.6822 원본)."""
    if end_idx < 0:
        end_idx = x.shape[1] - 1
    p0 = x[:, end_idx]
    d1 = x[:, end_idx] - x[:, end_idx - 1]
    d2 = x[:, end_idx - 1] - x[:, end_idx - 2]
    acc = d1 - d2

    t = d1 / (np.linalg.norm(d1, axis=1, keepdims=True) + EPS)
    acc_perp = acc - np.sum(acc * t, axis=1, keepdims=True) * t
    n_norm = np.linalg.norm(acc_perp, axis=1, keepdims=True)
    n = acc_perp / (n_norm + EPS)

    # fallback for nearly-straight motion (n 정의 어려움)
    fallback = np.zeros_like(n)
    axis = np.argmin(np.abs(t), axis=1)
    fallback[np.arange(len(x)), axis] = 1.0
    fallback = fallback - np.sum(fallback * t, axis=1, keepdims=True) * t
    fallback /= np.linalg.norm(fallback, axis=1, keepdims=True) + EPS
    n = np.where(n_norm > 1e-6, n, fallback)

    b = np.cross(t, n)
    b /= np.linalg.norm(b, axis=1, keepdims=True) + EPS
    speed = np.linalg.norm(d1, axis=1, keepdims=True)
    return t.astype(np.float32), n.astype(np.float32), b.astype(np.float32), speed.astype(np.float32)


def world_to_local(vec_world, t, n, b):
    """3D world vector → Frenet local components (parallel, normal, binormal)."""
    par = np.sum(vec_world * t, axis=-1, keepdims=True)
    nor = np.sum(vec_world * n, axis=-1, keepdims=True)
    bin_ = np.sum(vec_world * b, axis=-1, keepdims=True)
    return np.concatenate([par, nor, bin_], axis=-1)


def local_to_world(vec_local, t, n, b):
    """Frenet local → world (역변환)."""
    return (vec_local[..., 0:1] * t + vec_local[..., 1:2] * n + vec_local[..., 2:3] * b)


# ============================================================
# Boundary tiny correction MLP
# ============================================================
class BoundaryMLP(nn.Module):
    """입력: selector prediction이 만든 features → 출력: 3D Frenet local correction (cap'd)."""
    def __init__(self, feat_dim, hidden=128, dropout=0.15, cap_mm=CAP_MM):
        super().__init__()
        self.cap_m = cap_mm / 1000.0
        self.block1 = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        # Zero-init delta head (시작점 보정 = 0)
        self.delta_head = nn.Linear(hidden, 3)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, x):
        h = self.block1(x)
        h = h + self.block2(h)         # residual
        delta_raw = self.delta_head(h)
        # Cap via tanh → cap*[par, nor, bin] in local frame
        delta = self.cap_m * torch.tanh(delta_raw)
        return delta


def build_features(selector_pred, candidates, t_basis, n_basis, b_basis, seq_summary):
    """
    selector prediction 위에 tiny correction MLP의 입력:
      - candidates 모두를 Frenet local로 변환한 후 selector pred에서의 거리
      - selector pred 위치 (Frenet local로 변환)
      - sequence summary
    """
    N = selector_pred.shape[0]
    K = candidates.shape[1]
    # Each candidate relative to selector prediction, in Frenet local
    delta_world = candidates - selector_pred[:, None, :]  # (N, K, 3)
    delta_local = np.concatenate([
        np.sum(delta_world * t_basis[:, None, :], axis=-1, keepdims=True),
        np.sum(delta_world * n_basis[:, None, :], axis=-1, keepdims=True),
        np.sum(delta_world * b_basis[:, None, :], axis=-1, keepdims=True),
    ], axis=-1)                       # (N, K, 3)
    # Per-sample summary of candidate spread
    cand_summary = np.concatenate([
        delta_local.mean(axis=1),     # (N, 3)
        delta_local.std(axis=1),      # (N, 3)
        np.abs(delta_local).max(axis=1),  # (N, 3)
        np.linalg.norm(delta_world, axis=-1).mean(axis=1, keepdims=True),
        np.linalg.norm(delta_world, axis=-1).std(axis=1, keepdims=True),
    ], axis=1)                        # (N, 11)
    return np.concatenate([cand_summary, seq_summary], axis=1).astype(np.float32)


def boundary_weight(err_m, threshold=R_HIT, width=BOUNDARY_WIDTH, alpha=BOUNDARY_ALPHA):
    return 1.0 + alpha * np.exp(-((err_m - threshold) / width) ** 2)


def boundary_weight_t(err_m, threshold=R_HIT, width=BOUNDARY_WIDTH, alpha=BOUNDARY_ALPHA):
    return 1.0 + alpha * torch.exp(-((err_m - threshold) / width) ** 2)


# ============================================================
# Train fold
# ============================================================
def train_fold(X_tr, sel_tr, t_tr, n_tr, b_tr, Y_tr,
               X_va, sel_va, t_va, n_va, b_va, Y_va, seed, fold_id):
    torch.manual_seed(seed)
    np.random.seed(seed)
    feat_dim = X_tr.shape[-1]
    model = BoundaryMLP(feat_dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    X_va_t = torch.from_numpy(X_va).to(DEVICE)
    sel_va_t = torch.from_numpy(sel_va).to(DEVICE)
    t_va_t = torch.from_numpy(t_va).to(DEVICE)
    n_va_t = torch.from_numpy(n_va).to(DEVICE)
    b_va_t = torch.from_numpy(b_va).to(DEVICE)
    Y_va_arr = Y_va

    n = len(X_tr)
    rng = np.random.default_rng(seed + fold_id * 17)
    best_hit = -1.0
    best_state = None

    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(n)
        running = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            x = torch.from_numpy(X_tr[idx]).to(DEVICE)
            sel = torch.from_numpy(sel_tr[idx]).to(DEVICE)
            tt = torch.from_numpy(t_tr[idx]).to(DEVICE)
            nn_ = torch.from_numpy(n_tr[idx]).to(DEVICE)
            bb = torch.from_numpy(b_tr[idx]).to(DEVICE)
            y = torch.from_numpy(Y_tr[idx]).to(DEVICE)

            delta_local = model(x)
            # local → world
            delta_world = (delta_local[..., 0:1] * tt
                           + delta_local[..., 1:2] * nn_
                           + delta_local[..., 2:3] * bb)
            pred = sel + delta_world
            err = (pred - y).pow(2).sum(dim=-1).clamp(min=1e-10).sqrt()
            w = boundary_weight_t(err.detach())
            loss = (err * w).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item() * len(idx)
        sch.step()

        # val
        model.eval()
        with torch.no_grad():
            delta_local_v = model(X_va_t)
            delta_world_v = (delta_local_v[..., 0:1] * t_va_t
                             + delta_local_v[..., 1:2] * n_va_t
                             + delta_local_v[..., 2:3] * b_va_t)
            pred_v = sel_va_t + delta_world_v
            pred_v_np = pred_v.cpu().numpy()
        h = hit_rate(pred_v_np, Y_va_arr)
        if h > best_hit:
            best_hit = h
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if ep % 10 == 0 or ep == EPOCHS - 1:
            print(f"    ep{ep:3d}  loss={running/n:.4f}  val_hit={h:.4f}  best={best_hit:.4f}")

    model.load_state_dict(best_state)
    return model


def predict_with(model, X, sel, t, n, b):
    model.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(X).to(DEVICE)
        sel_t = torch.from_numpy(sel).to(DEVICE)
        t_t = torch.from_numpy(t).to(DEVICE)
        n_t = torch.from_numpy(n).to(DEVICE)
        b_t = torch.from_numpy(b).to(DEVICE)
        delta_local = model(x_t)
        delta_world = (delta_local[..., 0:1] * t_t
                       + delta_local[..., 1:2] * n_t
                       + delta_local[..., 2:3] * b_t)
        pred = sel_t + delta_world
    return pred.cpu().numpy()


# ============================================================
# Main
# ============================================================
def main():
    print("[load]")
    train_ids, train_xyz = load_xyz(DATA_DIR / "train_all.csv")
    test_ids, test_xyz = load_xyz(DATA_DIR / "test_all.csv")
    labels = pd.read_csv(DATA_DIR / "train_labels.csv").set_index("id")
    Y = labels.loc[train_ids][["x", "y", "z"]].to_numpy().astype(np.float32)

    # Selector predictions (source arg로 결정)
    sel_tr_world = load_pred(SOURCE, train_ids, "train")
    sel_te_world = load_pred(SOURCE, test_ids, "test")
    if sel_tr_world is None or sel_te_world is None:
        raise SystemExit(f"{SOURCE} CSV 없음. 먼저 해당 모델 학습하세요.")
    print(f"  source ({SOURCE}) train hit: {hit_rate(sel_tr_world, Y):.4f}")

    # Frenet basis
    t_tr, n_tr, b_tr, _ = local_frame(train_xyz)
    t_te, n_te, b_te, _ = local_frame(test_xyz)

    # Candidates (for delta features)
    cand_tr = make_candidates(train_xyz)
    cand_te = make_candidates(test_xyz)

    # sequence summary
    seq_tr = sequence_summary(train_xyz).astype(np.float32)
    seq_te = sequence_summary(test_xyz).astype(np.float32)

    # Build features
    X_tr = build_features(sel_tr_world, cand_tr, t_tr, n_tr, b_tr, seq_tr)
    X_te = build_features(sel_te_world, cand_te, t_te, n_te, b_te, seq_te)
    print(f"  feature dim: {X_tr.shape[1]}")

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof = sel_tr_world.copy()
    test_pred_accum = np.zeros((len(test_ids), 3), dtype=np.float32)
    n_groups = 0

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_tr)):
        print(f"\n── fold {fold} ──")
        fold_va = np.zeros((len(va_idx), 3), dtype=np.float32)
        for seed in SEEDS:
            print(f"  seed={seed}")
            model = train_fold(
                X_tr[tr_idx], sel_tr_world[tr_idx],
                t_tr[tr_idx], n_tr[tr_idx], b_tr[tr_idx],
                Y[tr_idx],
                X_tr[va_idx], sel_tr_world[va_idx],
                t_tr[va_idx], n_tr[va_idx], b_tr[va_idx],
                Y[va_idx],
                seed=seed, fold_id=fold,
            )
            va_p = predict_with(model, X_tr[va_idx], sel_tr_world[va_idx],
                                t_tr[va_idx], n_tr[va_idx], b_tr[va_idx])
            te_p = predict_with(model, X_te, sel_te_world, t_te, n_te, b_te)
            fold_va += va_p / len(SEEDS)
            test_pred_accum += te_p
            n_groups += 1
        oof[va_idx] = fold_va

    test_pred = test_pred_accum / n_groups

    hit = hit_rate(oof, Y)
    err = np.linalg.norm(oof - Y, axis=1).mean() * 1000

    # 보정 효과 측정
    sel_hit = hit_rate(sel_tr_world, Y)
    correction_norm = np.linalg.norm(oof - sel_tr_world, axis=1).mean() * 1000
    print(f"\n[Candidates Boundary oof] hit={hit:.4f}, err={err:.3f}mm")
    print(f"  selector_v2 was: {sel_hit:.4f}")
    print(f"  gain from correction: {hit - sel_hit:+.4f}")
    print(f"  avg correction magnitude: {correction_norm:.3f}mm  (cap={CAP_MM}mm)")

    sub = pd.DataFrame({"id": test_ids,
                        "x": test_pred[:, 0], "y": test_pred[:, 1], "z": test_pred[:, 2]})
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub = sample[["id"]].merge(sub, on="id", how="left")
    sub.to_csv(ROOT / OUT_SUB, index=False)
    print(f"[save] {OUT_SUB}")
    pd.DataFrame({"id": train_ids,
                  "x": oof[:, 0], "y": oof[:, 1], "z": oof[:, 2]}
                 ).to_csv(ROOT / OUT_TR, index=False)
    print(f"[save] {OUT_TR}")


if __name__ == "__main__":
    main()
