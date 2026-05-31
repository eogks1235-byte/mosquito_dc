"""
predict_stack.py — Stacking meta-learner.

가중평균(ensemble) 대신 LightGBM 메타러너로 모델을 결합.
샘플별로 다른 가중치가 적용됨 → 비행 패턴에 따라 가장 좋은 모델 자동 선택.

입력 피처 (per sample):
  - 4개 base 모델의 (x, y, z) 예측 = 12
  - 모델 간 disagreement (예측 쌍별 L2 거리) = C(4,2) = 6
  - 원본 trajectory 요약 (speed mean/std/last, accel mean/last) = ~10
  → 총 ~28 피처

타겟: 실제 라벨 (각 축 독립으로 학습)

KFold:
  - train_pred_*.csv  는 이미 OOF (각 base 모델이 5-fold로 만든 것)
  - 메타러너도 5-fold CV로 학습 → 누수 없음
  - test 예측은 submission_*.csv 를 입력으로 사용
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import lightgbm as lgb

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "open"
R_HIT = 0.01
DT = 0.04
T_PRED = 0.08
N_FOLDS = 5
SEEDS = [42, 7, 1234]

# 0.65 이상만 stack에 포함 (약한 모델은 LGBM 혼란 유발)
NAMES = ["lgbm_v2",                              # 0.6478
         "nn", "nn_big", "mixer",                # 0.61~0.63
         "candidates", "candidates_v2",          # 0.62~0.65
         "candidates_boundary",                  # 0.6566
         "candidates_boundary_v6",               # 0.6451
         "candidates_boundary_stack",            # 0.6607  cap=6
         "candidates_boundary_stack_c3",         # 0.6609  cap=3
         "candidates_boundary_stack_c10",        # 0.6605  cap=10
         "candidates_boundary_stack_c15",        # 0.6611  cap=15
         "candidates_v6",                        # 0.6398
         "multistep",                            # 40ms × 2 recursive
         "knn",                                  # raw KNN
         "metric_knn"]                           # NEW: deep KNN (metric learning)


def load_xyz(csv_path: Path):
    df = pd.read_csv(csv_path).sort_values(["id", "timestep_ms"])
    ids = df["id"].unique()
    xyz = df[["x", "y", "z"]].to_numpy().reshape(len(ids), 11, 3).astype(np.float32)
    return ids, xyz


def trajectory_summary(xyz: np.ndarray) -> np.ndarray:
    """원본 시퀀스 요약 피처."""
    vel = np.diff(xyz, axis=1) / DT
    speed = np.linalg.norm(vel, axis=2)
    acc = np.diff(vel, axis=1) / DT
    acc_mag = np.linalg.norm(acc, axis=2)
    feats = np.column_stack([
        speed.mean(axis=1), speed.std(axis=1),
        speed[:, -1], speed[:, -3:].mean(axis=1),
        acc_mag.mean(axis=1), acc_mag.std(axis=1),
        acc_mag[:, -1], acc_mag[:, -3:].mean(axis=1),
        xyz[:, -1, 2],  # 마지막 z (높이)
        (xyz[:, -1, :] - xyz[:, 0, :]).reshape(-1, 3).sum(axis=1),  # 총 변위
    ]).astype(np.float32)
    return feats


def pairwise_disagree(preds_list):
    """모델 예측 쌍별 L2 거리. preds_list: [(N,3), (N,3), ...]"""
    n_models = len(preds_list)
    feats = []
    for i in range(n_models):
        for j in range(i + 1, n_models):
            feats.append(np.linalg.norm(preds_list[i] - preds_list[j], axis=1))
    return np.column_stack(feats).astype(np.float32)


def build_features(preds_list, xyz):
    """preds_list: [(N,3) × M models],  xyz: (N,11,3)"""
    pred_flat = np.concatenate(preds_list, axis=1).astype(np.float32)  # (N, M*3)
    disagree = pairwise_disagree(preds_list)                            # (N, C(M,2))
    summary = trajectory_summary(xyz)                                   # (N, ~10)
    return np.concatenate([pred_flat, disagree, summary], axis=1)


def eval_hit(pred, true):
    d = np.linalg.norm(pred - true, axis=1)
    return (d <= R_HIT).mean(), d.mean()


def main():
    labels = pd.read_csv(DATA_DIR / "train_labels.csv")
    train_id_order = labels["id"].to_numpy()
    Y = labels[["x", "y", "z"]].to_numpy().astype(np.float32)

    train_ids, train_xyz = load_xyz(DATA_DIR / "train_all.csv")
    test_ids, test_xyz = load_xyz(DATA_DIR / "test_all.csv")
    # train ids 정렬 일치
    assert list(train_ids) == list(train_id_order) or set(train_ids) == set(train_id_order), \
        "train ids 불일치"
    # 라벨 순서에 맞춰 train_xyz 재정렬
    if list(train_ids) != list(train_id_order):
        id_to_idx = {tid: i for i, tid in enumerate(train_ids)}
        train_xyz = train_xyz[[id_to_idx[t] for t in train_id_order]]
        train_ids = train_id_order

    # ── 존재하는 base 모델만 수집 ──
    names = []
    tr_preds = []
    te_preds = []
    for n in NAMES:
        tr_p = ROOT / f"train_pred_{n}.csv"
        te_p = ROOT / f"submission_{n}.csv"
        if not (tr_p.exists() and te_p.exists()):
            print(f"  [skip] {n}: 파일 없음")
            continue
        tr_df = pd.read_csv(tr_p).set_index("id").loc[train_id_order]
        te_df = pd.read_csv(te_p).set_index("id")
        tr_preds.append(tr_df[["x", "y", "z"]].to_numpy().astype(np.float32))
        names.append(n)
        te_preds.append(te_df)
        h, _ = eval_hit(tr_preds[-1], Y)
        print(f"  {n:10s} train hit = {h:.4f}")

    if len(names) < 2:
        raise SystemExit("stacking에 쓸 base 모델이 2개 미만입니다.")

    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    test_id_order = sample["id"].to_numpy()
    te_preds = [df.loc[test_id_order][["x", "y", "z"]].to_numpy().astype(np.float32)
                for df in te_preds]
    # test_xyz를 sample 순서로 정렬
    id_to_idx_te = {tid: i for i, tid in enumerate(test_ids)}
    test_xyz = test_xyz[[id_to_idx_te[t] for t in test_id_order]]
    test_ids = test_id_order

    # ── feature matrix ──
    X_tr = build_features(tr_preds, train_xyz)
    X_te = build_features(te_preds, test_xyz)
    print(f"  feature dim: {X_tr.shape[1]}")

    # ★ Best-base anchor + 다중 consensus를 feature로 추가 ★
    # 실험적으로 weighted mean anchor가 stack 하락 유발 확인 (best 0.6524 → wmean 0.6312).
    # anchor는 best base에 두고, weighted mean / median 등 합의 정보는 feature로 추가.
    preds_arr_tr = np.stack(tr_preds, axis=0)
    preds_arr_te = np.stack(te_preds, axis=0)
    hits_per_base = np.array([eval_hit(p, Y)[0] for p in tr_preds])
    best_idx = int(np.argmax(hits_per_base))
    ens_mean_tr = tr_preds[best_idx].copy()   # ★ best base = anchor
    ens_mean_te = te_preds[best_idx].copy()
    target_resid_mm = (Y - ens_mean_tr) * 1000.0

    # 가중평균 / 중앙값 — feature로 사용 (LGBM이 활용)
    raw_w = np.maximum(hits_per_base - 0.4, 0) ** 2
    if raw_w.sum() < 1e-6:
        raw_w = np.ones_like(hits_per_base)
    weights = (raw_w / raw_w.sum()).astype(np.float32)
    weighted_mean_tr = np.einsum("m,mnt->nt", weights, preds_arr_tr).astype(np.float32)
    weighted_mean_te = np.einsum("m,mnt->nt", weights, preds_arr_te).astype(np.float32)
    median_tr = np.median(preds_arr_tr, axis=0).astype(np.float32)
    median_te = np.median(preds_arr_te, axis=0).astype(np.float32)
    spread_tr = (preds_arr_tr.max(axis=0) - preds_arr_tr.min(axis=0)).astype(np.float32)
    spread_te = (preds_arr_te.max(axis=0) - preds_arr_te.min(axis=0)).astype(np.float32)

    # consensus feature를 X_tr / X_te 에 concat
    X_tr = np.concatenate([X_tr, weighted_mean_tr, median_tr, spread_tr], axis=1).astype(np.float32)
    X_te = np.concatenate([X_te, weighted_mean_te, median_te, spread_te], axis=1).astype(np.float32)
    print(f"  feature dim (with consensus): {X_tr.shape[1]}")

    print(f"  anchor [mean]:           hit={eval_hit(preds_arr_tr.mean(axis=0), Y)[0]:.4f}")
    print(f"  anchor [median]:         hit={eval_hit(median_tr, Y)[0]:.4f}")
    print(f"  anchor [weighted hit^4]: hit={eval_hit(weighted_mean_tr, Y)[0]:.4f}")
    print(f"  anchor [best={names[best_idx]:>8s}]: hit={hits_per_base[best_idx]:.4f}  ★ 사용")
    print(f"  weights: {dict(zip(names, weights.round(3).tolist()))}")
    print(f"  residual stats (mm): mean={target_resid_mm.mean(axis=0).round(2)}  "
          f"std={target_resid_mm.std(axis=0).round(2)}, "
          f"|max|={np.abs(target_resid_mm).max():.1f}")

    # ── stacking 학습: LGBM hyperparam GRID SEARCH ──
    # 잔차는 mm 단위 small signal — 정규화/트리 깊이 다양하게 시도
    PRESETS = [
        # 매우 보수적
        dict(learning_rate=0.01, num_leaves=7,  min_data_in_leaf=300,
             max_depth=3, feature_fraction=0.5, lambda_l2=20.0, lambda_l1=1.0),
        # 보수적 (기존 기본값)
        dict(learning_rate=0.015, num_leaves=15, min_data_in_leaf=150,
             max_depth=4, feature_fraction=0.6, lambda_l2=10.0, lambda_l1=0.5),
        # 중간
        dict(learning_rate=0.02, num_leaves=31, min_data_in_leaf=100,
             max_depth=5, feature_fraction=0.7, lambda_l2=5.0, lambda_l1=0.3),
        # 적극적
        dict(learning_rate=0.025, num_leaves=63, min_data_in_leaf=60,
             max_depth=6, feature_fraction=0.8, lambda_l2=2.0, lambda_l1=0.1),
        # 변형 1: 작은 트리 + 약한 정규화
        dict(learning_rate=0.01, num_leaves=15, min_data_in_leaf=80,
             max_depth=4, feature_fraction=0.7, lambda_l2=3.0, lambda_l1=0.2),
        # 변형 2: 큰 트리 + 강한 정규화
        dict(learning_rate=0.02, num_leaves=63, min_data_in_leaf=150,
             max_depth=5, feature_fraction=0.5, lambda_l2=15.0, lambda_l1=1.0),
    ]
    BASE_PARAMS = dict(
        objective="regression_l1",
        bagging_fraction=0.8, bagging_freq=5,
        min_gain_to_split=0.001,
        verbose=-1, n_jobs=-1,
    )

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    def train_preset(preset):
        oof_mm = np.zeros_like(Y)
        te_mm = np.zeros((len(test_ids), 3), dtype=np.float32)
        full_params = {**BASE_PARAMS, **preset}
        for axis_i in range(3):
            for seed in SEEDS:
                p = dict(full_params, seed=seed,
                         bagging_seed=seed, feature_fraction_seed=seed)
                for fold, (tr_idx, va_idx) in enumerate(kf.split(X_tr)):
                    dtr = lgb.Dataset(X_tr[tr_idx], target_resid_mm[tr_idx, axis_i])
                    dva = lgb.Dataset(X_tr[va_idx],
                                      target_resid_mm[va_idx, axis_i], reference=dtr)
                    model = lgb.train(
                        p, dtr, num_boost_round=5000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(150, verbose=False),
                                   lgb.log_evaluation(0)])
                    oof_mm[va_idx, axis_i] += model.predict(
                        X_tr[va_idx], num_iteration=model.best_iteration) / len(SEEDS)
                    te_mm[:, axis_i] += model.predict(
                        X_te, num_iteration=model.best_iteration) / (len(SEEDS) * N_FOLDS)
        return oof_mm, te_mm

    best_hit = -1.0
    best_oof_resid_mm = None
    best_te_resid_mm = None
    best_preset_idx = -1
    print(f"\n[grid search] {len(PRESETS)} LGBM presets")
    for idx, preset in enumerate(PRESETS):
        print(f"\n── preset {idx}: {preset}")
        oof_mm_p, te_mm_p = train_preset(preset)
        pred_tr_p = ens_mean_tr + oof_mm_p / 1000.0
        hit_p = eval_hit(pred_tr_p, Y)[0]
        print(f"  preset {idx} oof hit = {hit_p:.4f}")
        if hit_p > best_hit:
            best_hit = hit_p
            best_oof_resid_mm = oof_mm_p
            best_te_resid_mm = te_mm_p
            best_preset_idx = idx
    print(f"\n[best preset] idx={best_preset_idx}, hit={best_hit:.4f}")
    print(f"  params: {PRESETS[best_preset_idx]}")

    # ── 최종: best preset의 결과 사용 ──
    oof = ens_mean_tr + best_oof_resid_mm / 1000.0
    te_pred = ens_mean_te + best_te_resid_mm / 1000.0

    hit, err = eval_hit(oof, Y)
    print(f"\n[stack oof] hit={hit:.4f}, err={err*1000:.3f}mm")

    base_best = max(eval_hit(p, Y)[0] for p in tr_preds)
    print(f"  cf. best single base: {base_best:.4f}  →  stacking gain: {hit - base_best:+.4f}")
    print(f"  cf. ensemble mean:    {eval_hit(ens_mean_tr, Y)[0]:.4f}")

    sub = pd.DataFrame({"id": test_ids,
                        "x": te_pred[:, 0], "y": te_pred[:, 1], "z": te_pred[:, 2]})
    sub.to_csv(ROOT / "submission_stack.csv", index=False)
    print("[save] submission_stack.csv")

    pd.DataFrame({"id": train_ids,
                  "x": oof[:, 0], "y": oof[:, 1], "z": oof[:, 2]}
                 ).to_csv(ROOT / "train_pred_stack.csv", index=False)
    print("[save] train_pred_stack.csv")


if __name__ == "__main__":
    main()
