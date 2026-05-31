"""
final_when_all_done — s23, hp1, distill 모두 완료된 후 최종 블렌드.

전략:
  A. v_xy2_avg5 = 5-seed (42, 7, 17, 999, 23) 평균
  B. v_xy2_avg7 = 7-seed (5 + hp1 + distill) 평균 (가장 강한 단일)
  C. safe_powell weights에서 v_xy2_avg4 → v_xy2_avg5 / avg7 교체
  D. Powell L2 search around C anchor (보수적 dev 유지)
  E. 최고 OOF + 적당한 |w| 변형 2개 저장
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(".")
DATA_DIR = ROOT / "open"
R = 0.01

labels = pd.read_csv(DATA_DIR / "train_labels.csv").set_index("id")
ids = labels.index.tolist()
Y = labels.loc[ids][["x", "y", "z"]].to_numpy().astype(np.float64)
sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
test_id_order = sample["id"].to_numpy()


def load_tr_te(name):
    tr_p = ROOT / f"train_pred_{name}.csv"
    te_p = ROOT / f"submission_{name}.csv"
    if not (tr_p.exists() and te_p.exists()):
        return None, None
    tr = pd.read_csv(tr_p).set_index("id").loc[ids][["x", "y", "z"]].to_numpy().astype(np.float64)
    te = pd.read_csv(te_p).set_index("id").loc[test_id_order][["x", "y", "z"]].to_numpy().astype(np.float64)
    return tr, te


def hit(P): return (np.linalg.norm(P - Y, axis=1) <= R).mean()


# === Step 1: 각 시드 OOF 확인 ===
print("=== Step 1: 모든 v_xy2 시드/변형 OOF ===")
seed_names = ["v_xy2", "v_xy2_s7", "v_xy2_s17", "v_xy2_s999", "v_xy2_s23",
              "v_xy2_hp1", "v_xy2_distill"]
seeds_tr, seeds_te, seeds_loaded = [], [], []
for n in seed_names:
    tr, te = load_tr_te(n)
    if tr is not None:
        seeds_tr.append(tr); seeds_te.append(te); seeds_loaded.append(n)
        print(f"  {n:20s} OOF={hit(tr):.4f}")
    else:
        print(f"  {n:20s} 없음")

# === Step 2: v_xy2_avg5, avg7 평균 ===
print("\n=== Step 2: 다양한 평균 ===")
# avg4 (기존 4-seed)
avg4_tr, avg4_te = load_tr_te("v_xy2_avg4")
if avg4_tr is not None:
    print(f"  v_xy2_avg4 (기존 4-seed) OOF={hit(avg4_tr):.4f}")

# avg5: 5 basic seeds (42, 7, 17, 999, 23)
basic = [n for n in ["v_xy2", "v_xy2_s7", "v_xy2_s17", "v_xy2_s999", "v_xy2_s23"] if n in seeds_loaded]
if len(basic) == 5:
    idx = [seeds_loaded.index(n) for n in basic]
    avg5_tr = np.mean([seeds_tr[i] for i in idx], axis=0)
    avg5_te = np.mean([seeds_te[i] for i in idx], axis=0)
    pd.DataFrame({"id": ids, "x": avg5_tr[:, 0], "y": avg5_tr[:, 1], "z": avg5_tr[:, 2]}
                 ).to_csv(ROOT / "train_pred_v_xy2_avg5.csv", index=False)
    pd.DataFrame({"id": test_id_order, "x": avg5_te[:, 0], "y": avg5_te[:, 1], "z": avg5_te[:, 2]}
                 ).to_csv(ROOT / "submission_v_xy2_avg5.csv", index=False)
    print(f"  v_xy2_avg5 (5-seed)       OOF={hit(avg5_tr):.4f}  [save]")

# avg7: 5 basic + hp1 + distill
if len(seeds_loaded) == 7:
    avg7_tr = np.mean(seeds_tr, axis=0)
    avg7_te = np.mean(seeds_te, axis=0)
    pd.DataFrame({"id": ids, "x": avg7_tr[:, 0], "y": avg7_tr[:, 1], "z": avg7_tr[:, 2]}
                 ).to_csv(ROOT / "train_pred_v_xy2_avg7.csv", index=False)
    pd.DataFrame({"id": test_id_order, "x": avg7_te[:, 0], "y": avg7_te[:, 1], "z": avg7_te[:, 2]}
                 ).to_csv(ROOT / "submission_v_xy2_avg7.csv", index=False)
    print(f"  v_xy2_avg7 (7-variant)    OOF={hit(avg7_tr):.4f}  [save]")

# === Step 3: safe_powell weight structure with avg5/avg7 swap ===
print("\n=== Step 3: safe_powell weights + new avg ===")
boundary_dict = {
    "candidates_boundary": -0.130, "best": 0.123,
    "v_xy2_s7": 0.106, "v_xy2": 0.082,
    "candidates_boundary_heavyaug": 0.043, "candidates_boundary_v10": 0.037,
    "stack_gt2": -0.024, "boundary_disagree_softhit": 0.024,
    "candidates_boundary_stack_c15": 0.024,
}

# 멤버 로드
ALL_NAMES = ["v_xy2_avg4", "v_xy2_avg5", "v_xy2_avg7"] + list(seeds_loaded) + list(boundary_dict.keys())
preds, names = [], []
for n in ALL_NAMES:
    tr, te = load_tr_te(n)
    if tr is None: continue
    if np.isnan(tr).any(): continue
    preds.append(tr); names.append(n)
P = np.stack(preds, 0); M = len(names)


def hit_of(w):
    s = w.sum()
    if abs(s) < 1e-9: return 0
    return (np.linalg.norm(np.einsum("m,mnt->nt", w / s, P) - Y, axis=1) <= R).mean()


# 후보 anchor 만들기
anchors = {}
for main_member in ["v_xy2_avg5", "v_xy2_avg7", "v_xy2_avg4"]:
    if main_member not in names: continue
    d = boundary_dict.copy()
    d[main_member] = 0.682
    w = np.array([d.get(n, 0) for n in names])
    anchors[main_member] = w
    h = hit_of(w); wn = w / w.sum(); abs_w = np.abs(wn).sum()
    print(f"  safe + {main_member}: OOF={h:.4f} |w|={abs_w:.3f}")

# === Step 4: 각 anchor에서 작은 L2 search ===
print("\n=== Step 4: L2 search (각 anchor 별 best) ===")
final_candidates = []
for anchor_name, w_anchor in anchors.items():
    best_h, best_w = hit_of(w_anchor), w_anchor.copy()
    for lam in (0.5, 1.0, 2.0, 5.0):
        def loss(w): return -hit_of(w) + lam * ((w - w_anchor) ** 2).sum()
        for s in range(15):
            w0 = w_anchor + 0.01 * np.random.RandomState(int(s + lam * 1000 + hash(anchor_name) % 1000)).randn(M)
            res = minimize(loss, w0, method="Powell", options=dict(maxiter=20000, xtol=1e-8))
            if hit_of(res.x) > best_h:
                best_h, best_w = hit_of(res.x), res.x
    wn = best_w / best_w.sum(); abs_w = np.abs(wn).sum()
    print(f"  {anchor_name:20s} anchor → OOF={best_h:.4f} |w|={abs_w:.3f}")
    final_candidates.append((anchor_name, best_h, abs_w, best_w))

# === Step 5: 상위 2개 저장 ===
final_candidates.sort(key=lambda z: -z[1])
print("\n=== Step 5: 최종 후보 저장 ===")
te_preds = [pd.read_csv(ROOT / f"submission_{nm}.csv").set_index("id").loc[test_id_order][["x", "y", "z"]].to_numpy()
            for nm in names]
Pte = np.stack(te_preds, 0)

for rank, (anchor_name, h, abs_w, w) in enumerate(final_candidates[:2], 1):
    wn = w / w.sum()
    te_blend = np.einsum("m,mnt->nt", wn, Pte)
    out_name = f"submission_final_morning_v{rank}.csv"
    pd.DataFrame({"id": test_id_order, "x": te_blend[:, 0], "y": te_blend[:, 1], "z": te_blend[:, 2]}
                 ).to_csv(ROOT / out_name, index=False)
    oof = np.einsum("m,mnt->nt", wn, P)
    pd.DataFrame({"id": ids, "x": oof[:, 0], "y": oof[:, 1], "z": oof[:, 2]}
                 ).to_csv(ROOT / f"train_pred_final_morning_v{rank}.csv", index=False)
    print(f"  #{rank} [{anchor_name}] OOF={h:.4f} |w|={abs_w:.3f} → {out_name}")
    print(f"    weights (>2%):")
    for i in np.argsort(-np.abs(wn)):
        if abs(wn[i]) > 0.02:
            print(f"      {names[i]:30s}: {wn[i]:+.3f}")

print("\n=== 정리 ===")
print(f"  현재 PB: 0.7018 (safe_v_xy2_avg4)")
print(f"  1등 PB: 0.7036")
print(f"  최종 후보 PB 예상 (transfer +0.025): {final_candidates[0][1] + 0.025:.4f}")
print(f"  → 차이 vs 1등: {final_candidates[0][1] + 0.025 - 0.7036:+.4f}")
