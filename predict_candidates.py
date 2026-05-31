"""
predict_candidates.py — Physics Ladder candidate selector (PB 0.6822 approach).

핵심 아이디어 (원본 코드 분석):
  1. 좌표 직접 회귀 X
  2. 물리 기반 후보 28개 생성 (Basic / Frenet / Turn / Jerk / Latency family)
  3. NN selector가 sample별로 후보 가중치 학습 (softmax)
  4. Soft prediction = weighted average of 28 candidates

우리 기존 NN과 근본 차이:
  - 기존: NN이 좌표/잔차 출력 → noise 식별기로 변질 가능
  - 신규: NN이 28개 후보 중 선택 → 물리 anchor가 안전망

reference: PB_0.6822 코드공유.ipynb
"""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold

from utils_nn import (
    DEVICE, DATA_DIR, ROOT, DT,
    load_xyz, load_pred,
    hit_rate,
)

print(f"[device] {DEVICE}")

R_HIT = 0.01
EPS = 1e-8
N_FOLDS = 5
SEEDS = [42, 1234]
EPOCHS = 60
BATCH = 256
LR = 2e-3
WD = 1e-4


# ============================================================
# 후보 정의 (원본 28개)
# ============================================================
@dataclass(frozen=True)
class CandidateSpec:
    name: str
    d1: float
    par: float
    perp: float
    d2: float = 0.0
    jerk: float = 0.0
    time_scale: float = 1.0


CANDIDATES = [
    CandidateSpec("p0_2d1", 2.00, 0.00, 0.00),
    CandidateSpec("acc_2d1_040", 2.00, 0.40, 0.40),
    CandidateSpec("acc_2d1_050", 2.00, 0.50, 0.50),
    CandidateSpec("acc_2d1_056", 1.98, 0.56, 0.56),
    CandidateSpec("acc_2d1_060", 2.00, 0.60, 0.60),
    CandidateSpec("frenet_best", 1.98, 0.96, -0.08),
    CandidateSpec("frenet_par090_perp000", 1.98, 0.90, 0.00),
    CandidateSpec("frenet_par100_perp000", 1.98, 1.00, 0.00),
    CandidateSpec("frenet_par100_perp_neg010", 2.00, 1.00, -0.10),
    CandidateSpec("frenet_par090_perp020", 1.96, 0.90, 0.20),
    CandidateSpec("frenet_par080_perp020", 2.02, 0.80, 0.20),
    CandidateSpec("frenet_par110_perp_neg020", 1.94, 1.10, -0.20),
    CandidateSpec("frenet_fast_par100", 2.06, 1.00, -0.08),
    CandidateSpec("frenet_slow_par100", 1.90, 1.00, -0.08),
    CandidateSpec("jerk_small_pos", 1.98, 0.80, -0.05, jerk=0.08),
    CandidateSpec("jerk_small_neg", 1.98, 0.80, -0.05, jerk=-0.08),
    CandidateSpec("frenet_par070_perp_neg020", 1.98, 0.70, -0.20),
    CandidateSpec("frenet_par120_perp_neg020", 1.98, 1.20, -0.20),
    CandidateSpec("frenet_par120_perp020", 1.98, 1.20, 0.20),
    CandidateSpec("frenet_fast_par120_perp_neg020", 2.08, 1.20, -0.20),
    CandidateSpec("frenet_slow_par070_perp020", 1.86, 0.70, 0.20),
    CandidateSpec("latency_short_frenet_best_085", 1.98, 0.96, -0.08, time_scale=0.85),
    CandidateSpec("latency_short_frenet_best_092", 1.98, 0.96, -0.08, time_scale=0.92),
    CandidateSpec("latency_long_frenet_best_108", 1.98, 0.96, -0.08, time_scale=1.08),
    CandidateSpec("latency_long_frenet_best_115", 1.98, 0.96, -0.08, time_scale=1.15),
    CandidateSpec("latency_long_turn_neg_110", 1.98, 1.10, -0.20, time_scale=1.10),
    CandidateSpec("latency_short_turn_pos_090", 1.96, 0.90, 0.20, time_scale=0.90),
]
N_CAND = len(CANDIDATES)
print(f"N candidates: {N_CAND}")

# spec matrix (N_CAND, 6) for feature input
SPEC_MATRIX = np.array(
    [[s.d1, s.par, s.perp, s.d2, s.jerk, s.time_scale] for s in CANDIDATES],
    dtype=np.float32,
)


# ============================================================
# Candidate generation (원본 make_candidates 그대로)
# ============================================================
def motion_terms(x: np.ndarray, end_idx: int):
    p0 = x[:, end_idx]
    d1 = x[:, end_idx] - x[:, end_idx - 1]
    d2 = x[:, end_idx - 1] - x[:, end_idx - 2]
    acc = d1 - d2
    return p0, d1, acc


def make_candidates(x: np.ndarray, end_idx: int = -1, horizon: int = 2) -> np.ndarray:
    """x: (N, 11, 3) → candidates (N, N_CAND, 3)"""
    if end_idx < 0:
        end_idx = x.shape[1] - 1
    p0, d1, acc = motion_terms(x, end_idx)
    d2 = x[:, end_idx - 1] - x[:, end_idx - 2]
    prev_acc = d2 - (x[:, end_idx - 2] - x[:, end_idx - 3])
    jerk = acc - prev_acc

    tangent = d1 / (np.linalg.norm(d1, axis=1, keepdims=True) + EPS)
    acc_par = np.sum(acc * tangent, axis=1, keepdims=True) * tangent
    acc_perp = acc - acc_par

    v_scale = horizon / 2.0
    acc_scale = (horizon / 2.0) ** 2

    preds = []
    for spec in CANDIDATES:
        sv = v_scale * spec.time_scale
        sa = acc_scale * (spec.time_scale ** 2)
        preds.append(
            p0
            + spec.d1 * sv * d1
            + spec.d2 * sv * d2
            + spec.par * sa * acc_par
            + spec.perp * sa * acc_perp
            + spec.jerk * sa * jerk
        )
    return np.stack(preds, axis=1).astype(np.float32)


# ============================================================
# Per-candidate features (selector 입력용)
# ============================================================
def make_candidate_features(x: np.ndarray, candidates: np.ndarray, end_idx: int = -1, horizon: int = 2):
    """
    각 후보별 features:
      - 후보까지 parallel/perpendicular distance (normalized)
      - 후보 spec values
      - sequence summary features (replicated per candidate)
    return: (N, N_CAND, F) feature tensor
    """
    if end_idx < 0:
        end_idx = x.shape[1] - 1
    N = x.shape[0]
    p0, d1, _ = motion_terms(x, end_idx)
    tangent = d1 / (np.linalg.norm(d1, axis=1, keepdims=True) + EPS)
    delta = candidates - p0[:, None, :]  # (N, K, 3)
    par = np.sum(delta * tangent[:, None, :], axis=2, keepdims=True)
    perp = np.linalg.norm(
        delta - par * tangent[:, None, :], axis=2, keepdims=True
    )
    dist = np.linalg.norm(delta, axis=2, keepdims=True)
    speed = np.linalg.norm(d1, axis=1, keepdims=True)[:, None, :]
    scale = np.maximum(speed * float(horizon), EPS)

    spec = np.repeat(SPEC_MATRIX[None, :, :], N, axis=0)  # (N, K, 6)

    # sequence summary features (per sample, replicated to K candidates)
    seq = sequence_summary(x).astype(np.float32)         # (N, S)
    seq_replicated = np.repeat(seq[:, None, :], N_CAND, axis=1)  # (N, K, S)

    return np.concatenate([
        par / scale, perp / scale, dist / scale, spec, seq_replicated
    ], axis=2).astype(np.float32)


def sequence_summary(x: np.ndarray) -> np.ndarray:
    """샘플당 sequence 요약 통계 (속도/가속도/jerk/heading 등)"""
    vel = np.diff(x, axis=1) / DT
    speed = np.linalg.norm(vel, axis=2)
    acc = np.diff(vel, axis=1) / DT
    acc_mag = np.linalg.norm(acc, axis=2)
    jerk = np.diff(acc, axis=1) / DT
    jerk_mag = np.linalg.norm(jerk, axis=2)
    v_norm = vel / (np.linalg.norm(vel, axis=2, keepdims=True) + EPS)
    cos_turn = np.einsum("ntj,ntj->nt", v_norm[:, :-1, :], v_norm[:, 1:, :])
    return np.column_stack([
        speed.mean(axis=1), speed.std(axis=1), speed[:, -1], speed[:, -3:].mean(axis=1),
        acc_mag.mean(axis=1), acc_mag.max(axis=1), acc_mag[:, -1],
        jerk_mag.mean(axis=1), jerk_mag.max(axis=1),
        cos_turn.mean(axis=1), cos_turn.min(axis=1),
    ])


# ============================================================
# Selector model
# ============================================================
class CandidateSelector(nn.Module):
    """각 후보에 score 출력 → softmax weight → soft prediction."""
    def __init__(self, feat_dim, hidden=128, dropout=0.2):
        super().__init__()
        self.score_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, cand_feats, candidates):
        """
        cand_feats: (B, K, F) per-candidate features
        candidates: (B, K, 3) physics predictions
        returns: (B, 3) soft prediction
        """
        scores = self.score_head(cand_feats).squeeze(-1)  # (B, K)
        weights = F.softmax(scores, dim=1)                 # (B, K)
        soft_pred = (weights.unsqueeze(-1) * candidates).sum(dim=1)  # (B, 3)
        return soft_pred, weights


def boundary_weight(err_m, threshold=R_HIT, width=0.008):
    """1cm boundary 근처 샘플에 가중치 ↑ (PB 0.6822 핵심 trick)."""
    return 1.0 + 2.0 * np.exp(-((err_m - threshold) / width) ** 2)


# ============================================================
# Train one fold
# ============================================================
def train_fold(cand_feats_tr, cand_tr, Y_tr,
               cand_feats_va, cand_va, Y_va, seed, fold_id):
    torch.manual_seed(seed)
    np.random.seed(seed)
    feat_dim = cand_feats_tr.shape[-1]
    model = CandidateSelector(feat_dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    cf_va_t = torch.from_numpy(cand_feats_va).to(DEVICE)
    c_va_t = torch.from_numpy(cand_va).to(DEVICE)
    Y_va_arr = Y_va

    n = len(cand_feats_tr)
    rng = np.random.default_rng(seed + fold_id * 17)
    best_hit = -1.0
    best_state = None

    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(n)
        running = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            cf = torch.from_numpy(cand_feats_tr[idx]).to(DEVICE)
            c = torch.from_numpy(cand_tr[idx]).to(DEVICE)
            y = torch.from_numpy(Y_tr[idx]).to(DEVICE)
            pred, _ = model(cf, c)
            err = (pred - y).pow(2).sum(dim=-1).clamp(min=1e-10).sqrt()  # 3D dist
            # boundary weighting
            err_np = err.detach().cpu().numpy()
            w = torch.from_numpy(boundary_weight(err_np)).to(DEVICE)
            loss = (err * w).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item() * len(idx)
        sch.step()

        # val
        model.eval()
        with torch.no_grad():
            pred_va, _ = model(cf_va_t, c_va_t)
            pred_va_np = pred_va.cpu().numpy()
        h = hit_rate(pred_va_np, Y_va_arr)
        if h > best_hit:
            best_hit = h
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if ep % 10 == 0 or ep == EPOCHS - 1:
            print(f"    ep{ep:3d}  loss={running/n:.4f}  val_hit={h:.4f}  best={best_hit:.4f}")

    model.load_state_dict(best_state)
    return model


def predict_with(model, cand_feats, candidates):
    model.eval()
    with torch.no_grad():
        cf = torch.from_numpy(cand_feats).to(DEVICE)
        c = torch.from_numpy(candidates).to(DEVICE)
        pred, weights = model(cf, c)
    return pred.cpu().numpy(), weights.cpu().numpy()


# ============================================================
# Main
# ============================================================
def main():
    print("[load]")
    train_ids, train_xyz = load_xyz(DATA_DIR / "train_all.csv")
    test_ids, test_xyz = load_xyz(DATA_DIR / "test_all.csv")
    labels = pd.read_csv(DATA_DIR / "train_labels.csv").set_index("id")
    Y = labels.loc[train_ids][["x", "y", "z"]].to_numpy().astype(np.float32)

    print("\n[candidates] 생성 중...")
    cand_tr = make_candidates(train_xyz)
    cand_te = make_candidates(test_xyz)
    print(f"  cand shape: {cand_tr.shape}")

    # Oracle: 정답에 가장 가까운 후보 선택했을 때 hit
    dists_or = np.linalg.norm(cand_tr - Y[:, None, :], axis=2)
    best_per_sample = dists_or.min(axis=1)
    oracle_hit = (best_per_sample <= R_HIT).mean()
    print(f"  ★ candidate oracle (perfect selection) hit: {oracle_hit:.4f}")
    print(f"  ★ 이 값이 우리 selector의 이론적 최대")

    # 각 후보 단독 hit
    print(f"\n  단일 후보 hit:")
    cand_hits = []
    for k, spec in enumerate(CANDIDATES):
        h = (np.linalg.norm(cand_tr[:, k, :] - Y, axis=1) <= R_HIT).mean()
        cand_hits.append((spec.name, h))
    cand_hits.sort(key=lambda x: -x[1])
    for name, h in cand_hits[:5]:
        print(f"    {name:>32s}: {h:.4f}")

    print("\n[candidate features]")
    cf_tr = make_candidate_features(train_xyz, cand_tr)
    cf_te = make_candidate_features(test_xyz, cand_te)
    print(f"  feature dim per candidate: {cf_tr.shape[-1]}")

    # K-fold
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof_pred = np.zeros_like(Y)
    test_pred_accum = np.zeros((len(test_ids), 3), dtype=np.float32)
    n_groups = 0

    for fold, (tr_idx, va_idx) in enumerate(kf.split(cf_tr)):
        print(f"\n── fold {fold} ──")
        fold_va = np.zeros((len(va_idx), 3), dtype=np.float32)
        for seed in SEEDS:
            print(f"  seed={seed}")
            model = train_fold(
                cf_tr[tr_idx], cand_tr[tr_idx], Y[tr_idx],
                cf_tr[va_idx], cand_tr[va_idx], Y[va_idx],
                seed=seed, fold_id=fold,
            )
            va_p, _ = predict_with(model, cf_tr[va_idx], cand_tr[va_idx])
            te_p, _ = predict_with(model, cf_te, cand_te)
            fold_va += va_p / len(SEEDS)
            test_pred_accum += te_p
            n_groups += 1
        oof_pred[va_idx] = fold_va

    test_pred = test_pred_accum / n_groups

    hit = hit_rate(oof_pred, Y)
    err = np.linalg.norm(oof_pred - Y, axis=1).mean() * 1000
    print(f"\n[Candidates Selector oof] hit={hit:.4f}, err={err:.3f}mm")
    print(f"  oracle was {oracle_hit:.4f} (theoretical max)")
    print(f"  gap: {oracle_hit - hit:.4f}")

    sub = pd.DataFrame({"id": test_ids,
                        "x": test_pred[:, 0], "y": test_pred[:, 1], "z": test_pred[:, 2]})
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub = sample[["id"]].merge(sub, on="id", how="left")
    sub.to_csv(ROOT / "submission_candidates.csv", index=False)
    print("[save] submission_candidates.csv")
    pd.DataFrame({"id": train_ids,
                  "x": oof_pred[:, 0], "y": oof_pred[:, 1], "z": oof_pred[:, 2]}
                 ).to_csv(ROOT / "train_pred_candidates.csv", index=False)
    print("[save] train_pred_candidates.csv")


if __name__ == "__main__":
    main()
