"""
predict_stack_gt2.py — 기존 stack에 GT 멤버 + spread feature 정공법 추가.

기존 predict_stack 구조 그대로 + NAMES에 gt_retrieval/selector_gt 추가
+ gt_spread를 sample-level feature로 concat.
메타러너(LGBM)에 GT 정보를 직접 노출 → 0.661 위로 올라가는지 정직 평가.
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

NAMES = [
    "lgbm_v2", "nn", "nn_big", "mixer",
    "candidates", "candidates_v2",
    "candidates_boundary", "candidates_boundary_v6",
    "candidates_boundary_stack", "candidates_boundary_stack_c3",
    "candidates_boundary_stack_c10", "candidates_boundary_stack_c15",
    "candidates_v6", "multistep", "knn", "metric_knn",
    "gt_retrieval", "selector_gt",     # NEW
]


def load_xyz(p):
    df = pd.read_csv(p).sort_values(["id", "timestep_ms"])
    ids = df["id"].unique()
    return ids, df[["x", "y", "z"]].to_numpy().reshape(len(ids), 11, 3).astype(np.float32)


def trajectory_summary(xyz):
    vel = np.diff(xyz, axis=1) / DT
    speed = np.linalg.norm(vel, axis=2)
    acc = np.diff(vel, axis=1) / DT
    acc_mag = np.linalg.norm(acc, axis=2)
    return np.column_stack([
        speed.mean(1), speed.std(1), speed[:, -1], speed[:, -3:].mean(1),
        acc_mag.mean(1), acc_mag.std(1), acc_mag[:, -1], acc_mag[:, -3:].mean(1),
        xyz[:, -1, 2],
        (xyz[:, -1, :] - xyz[:, 0, :]).reshape(-1, 3).sum(1),
    ]).astype(np.float32)


def pairwise(preds):
    n = len(preds); out = []
    for i in range(n):
        for j in range(i + 1, n):
            out.append(np.linalg.norm(preds[i] - preds[j], axis=1))
    return np.column_stack(out).astype(np.float32)


def eval_hit(p, y):
    d = np.linalg.norm(p - y, axis=1)
    return (d <= R_HIT).mean(), d.mean()


def main():
    labels = pd.read_csv(DATA_DIR / "train_labels.csv")
    train_id_order = labels["id"].to_numpy()
    Y = labels[["x", "y", "z"]].to_numpy().astype(np.float32)

    train_ids, train_xyz = load_xyz(DATA_DIR / "train_all.csv")
    test_ids, test_xyz = load_xyz(DATA_DIR / "test_all.csv")
    if list(train_ids) != list(train_id_order):
        id_to_idx = {t: i for i, t in enumerate(train_ids)}
        train_xyz = train_xyz[[id_to_idx[t] for t in train_id_order]]
        train_ids = train_id_order

    names, tr_preds, te_dfs = [], [], []
    for n in NAMES:
        trp = ROOT / f"train_pred_{n}.csv"
        tep = ROOT / f"submission_{n}.csv"
        if not (trp.exists() and tep.exists()):
            print(f"  [skip] {n}")
            continue
        tr_df = pd.read_csv(trp).set_index("id").loc[train_id_order]
        te_df = pd.read_csv(tep).set_index("id")
        tr_preds.append(tr_df[["x", "y", "z"]].to_numpy().astype(np.float32))
        names.append(n); te_dfs.append(te_df)
        h, _ = eval_hit(tr_preds[-1], Y)
        print(f"  {n:30s} hit={h:.4f}")

    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    test_id_order = sample["id"].to_numpy()
    te_preds = [df.loc[test_id_order][["x", "y", "z"]].to_numpy().astype(np.float32)
                for df in te_dfs]
    id_to_idx_te = {t: i for i, t in enumerate(test_ids)}
    test_xyz_sorted = test_xyz.copy()                          # sorted-by-id order
    test_xyz = test_xyz[[id_to_idx_te[t] for t in test_id_order]]

    # GT spread feature (sample-level confidence)
    spread_tr_raw = np.load(ROOT / "gt_spread_train.npy").astype(np.float32)
    spread_te_raw = np.load(ROOT / "gt_spread_test.npy").astype(np.float32)
    # spread_tr_raw is in label order (gt_retrieval saved with ids=labels.index)
    # spread_te_raw is in sorted test_ids order; reorder to sample order
    spread_te = spread_te_raw[[id_to_idx_te[t] for t in test_id_order]]
    spread_tr = spread_tr_raw                                   # already label order

    # features
    pred_flat_tr = np.concatenate(tr_preds, axis=1)
    pred_flat_te = np.concatenate(te_preds, axis=1)
    dis_tr = pairwise(tr_preds); dis_te = pairwise(te_preds)
    sum_tr = trajectory_summary(train_xyz); sum_te = trajectory_summary(test_xyz)
    X_tr = np.concatenate([pred_flat_tr, dis_tr, sum_tr, spread_tr[:, None]], axis=1)
    X_te = np.concatenate([pred_flat_te, dis_te, sum_te, spread_te[:, None]], axis=1)

    preds_arr_tr = np.stack(tr_preds, 0); preds_arr_te = np.stack(te_preds, 0)
    hits_per = np.array([eval_hit(p, Y)[0] for p in tr_preds])
    best_idx = int(np.argmax(hits_per))
    anchor_tr = tr_preds[best_idx].copy()
    anchor_te = te_preds[best_idx].copy()
    print(f"  anchor = {names[best_idx]} ({hits_per[best_idx]:.4f})")

    raw_w = np.maximum(hits_per - 0.4, 0) ** 2
    weights = (raw_w / raw_w.sum()).astype(np.float32) if raw_w.sum() > 1e-6 else np.ones_like(hits_per) / len(hits_per)
    wmean_tr = np.einsum("m,mnt->nt", weights, preds_arr_tr).astype(np.float32)
    wmean_te = np.einsum("m,mnt->nt", weights, preds_arr_te).astype(np.float32)
    med_tr = np.median(preds_arr_tr, 0).astype(np.float32)
    med_te = np.median(preds_arr_te, 0).astype(np.float32)
    spr_tr = (preds_arr_tr.max(0) - preds_arr_tr.min(0)).astype(np.float32)
    spr_te = (preds_arr_te.max(0) - preds_arr_te.min(0)).astype(np.float32)
    X_tr = np.concatenate([X_tr, wmean_tr, med_tr, spr_tr], axis=1).astype(np.float32)
    X_te = np.concatenate([X_te, wmean_te, med_te, spr_te], axis=1).astype(np.float32)
    print(f"  feature dim = {X_tr.shape[1]}")

    target_resid_mm = (Y - anchor_tr) * 1000.0

    PRESETS = [
        dict(learning_rate=0.015, num_leaves=15, min_data_in_leaf=150, max_depth=4,
             feature_fraction=0.6, lambda_l2=10.0, lambda_l1=0.5),
        dict(learning_rate=0.02, num_leaves=31, min_data_in_leaf=100, max_depth=5,
             feature_fraction=0.7, lambda_l2=5.0, lambda_l1=0.3),
        dict(learning_rate=0.025, num_leaves=63, min_data_in_leaf=60, max_depth=6,
             feature_fraction=0.8, lambda_l2=2.0, lambda_l1=0.1),
        dict(learning_rate=0.01, num_leaves=15, min_data_in_leaf=80, max_depth=4,
             feature_fraction=0.7, lambda_l2=3.0, lambda_l1=0.2),
    ]
    BASE = dict(objective="regression_l1", bagging_fraction=0.8, bagging_freq=5,
                min_gain_to_split=0.001, verbose=-1, n_jobs=-1)
    kf = KFold(N_FOLDS, shuffle=True, random_state=42)

    def train_preset(preset):
        oof_mm = np.zeros_like(Y); te_mm = np.zeros((len(test_ids), 3), np.float32)
        full = {**BASE, **preset}
        for axis_i in range(3):
            for seed in SEEDS:
                p = dict(full, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
                for fold, (tri, vli) in enumerate(kf.split(X_tr)):
                    dtr = lgb.Dataset(X_tr[tri], target_resid_mm[tri, axis_i])
                    dva = lgb.Dataset(X_tr[vli], target_resid_mm[vli, axis_i], reference=dtr)
                    mdl = lgb.train(p, dtr, num_boost_round=4000, valid_sets=[dva],
                                    callbacks=[lgb.early_stopping(150, verbose=False),
                                               lgb.log_evaluation(0)])
                    oof_mm[vli, axis_i] += mdl.predict(X_tr[vli], num_iteration=mdl.best_iteration) / len(SEEDS)
                    te_mm[:, axis_i] += mdl.predict(X_te, num_iteration=mdl.best_iteration) / (len(SEEDS) * N_FOLDS)
        return oof_mm, te_mm

    best_hit, best_oof_mm, best_te_mm, best_idx_p = -1, None, None, -1
    for i, preset in enumerate(PRESETS):
        oof_mm, te_mm = train_preset(preset)
        pred_tr = anchor_tr + oof_mm / 1000.0
        h = eval_hit(pred_tr, Y)[0]
        print(f"  preset {i} oof hit = {h:.4f}")
        if h > best_hit:
            best_hit, best_oof_mm, best_te_mm, best_idx_p = h, oof_mm, te_mm, i

    oof = anchor_tr + best_oof_mm / 1000.0
    te_pred = anchor_te + best_te_mm / 1000.0
    hit, err = eval_hit(oof, Y)
    print(f"\n[STACK_GT2 oof] hit={hit:.4f}, err={err*1000:.3f}mm  (best single 0.6611)")
    pd.DataFrame({"id": train_id_order, "x": oof[:, 0], "y": oof[:, 1], "z": oof[:, 2]}
                 ).to_csv(ROOT / "train_pred_stack_gt2.csv", index=False)
    pd.DataFrame({"id": test_id_order, "x": te_pred[:, 0], "y": te_pred[:, 1], "z": te_pred[:, 2]}
                 ).to_csv(ROOT / "submission_stack_gt2.csv", index=False)
    print("[save] train_pred_stack_gt2.csv / submission_stack_gt2.csv")


if __name__ == "__main__":
    main()
