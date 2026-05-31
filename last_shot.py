"""
last_shot — 마지막 제출용 후보 비교.

v1(PB 0.7002, OOF 0.6796, transfer +0.0206) 분석:
  - 공격적 weights(v_xy2_avg+1.21, v_xy2_s7-0.39)가 전이율 깎음
  - 보수적이면 transfer ↑ → 같은 OOF로 더 높은 PB

테스트할 후보:
  A. v_xy2_avg 단독 (변동 0, 가장 안전)
  B. v1 + v_xy2_avg 50/50 (v1 reset 절반)
  C. v1 + v_xy2 + v_xy2_s7 평균 (variance ↓)
  D. final_07 (PB 검증된 push_vxy2 기반)
  E. v1 + v2 50/50 (두 후보 평균)
  F. v_xy2_avg + boundary 약 0.3만 추가 (보수적 affine)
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
    tr = pd.read_csv(ROOT / f"train_pred_{name}.csv").set_index("id").loc[ids][["x", "y", "z"]].to_numpy().astype(np.float64)
    te = pd.read_csv(ROOT / f"submission_{name}.csv").set_index("id").loc[test_id_order][["x", "y", "z"]].to_numpy().astype(np.float64)
    return tr, te


def hit(P): return (np.linalg.norm(P - Y, axis=1) <= R).mean()


# 모든 강한 후보 로드
m = {}
for name in ["v_xy2", "v_xy2_s7", "v_xy2_avg", "final_v1", "final_v2",
             "final_07", "push_vxy2", "iter_l2_v3"]:
    try:
        m[name] = load_tr_te(name)
        tr, te = m[name]
        print(f"  {name:15s}: OOF={hit(tr):.4f}")
    except FileNotFoundError:
        print(f"  {name:15s}: 없음")

# 후보별 OOF
print("\n=== 단순 선형 블렌드 후보 ===")
candidates = []

# A. v_xy2_avg only
a_tr, a_te = m["v_xy2_avg"]
candidates.append(("A_v_xy2_avg", a_tr, a_te))

# B. v1 + v_xy2_avg 50/50
v1_tr, v1_te = m["final_v1"]
avg_tr, avg_te = m["v_xy2_avg"]
b_tr = 0.5 * v1_tr + 0.5 * avg_tr
b_te = 0.5 * v1_te + 0.5 * avg_te
candidates.append(("B_v1+avg_50:50", b_tr, b_te))

# C. v1 + v_xy2 + v_xy2_s7 평균
vxy2_tr, vxy2_te = m["v_xy2"]
s7_tr, s7_te = m["v_xy2_s7"]
c_tr = (v1_tr + vxy2_tr + s7_tr) / 3
c_te = (v1_te + vxy2_te + s7_te) / 3
candidates.append(("C_v1+v_xy2+s7", c_tr, c_te))

# D. final_07
d_tr, d_te = m["final_07"]
candidates.append(("D_final_07", d_tr, d_te))

# E. v1 + v2 50/50
v2_tr, v2_te = m["final_v2"]
e_tr = 0.5 * v1_tr + 0.5 * v2_tr
e_te = 0.5 * v1_te + 0.5 * v2_te
candidates.append(("E_v1+v2_50:50", e_tr, e_te))

# F. push_vxy2 (PB 0.6998 검증)
f_tr, f_te = m["push_vxy2"]
candidates.append(("F_push_vxy2_확정", f_tr, f_te))

# G. v1 + final_07 50/50
g_tr = 0.5 * v1_tr + 0.5 * d_tr
g_te = 0.5 * v1_te + 0.5 * d_te
candidates.append(("G_v1+final07", g_tr, g_te))

# H. v_xy2 + v_xy2_s7 + v1 + final_07 균등
h_tr = (vxy2_tr + s7_tr + v1_tr + d_tr) / 4
h_te = (vxy2_te + s7_te + v1_te + d_te) / 4
candidates.append(("H_4모델 평균", h_tr, h_te))

# I. 1/3 v1 + 1/3 v2 + 1/3 v_xy2_avg
i_tr = (v1_tr + v2_tr + avg_tr) / 3
i_te = (v1_te + v2_te + avg_te) / 3
candidates.append(("I_v1+v2+avg", i_tr, i_te))

# 출력
print(f"{'후보':25s} {'OOF':>8s}  설명")
for name_c, tr, te in candidates:
    print(f"  {name_c:25s}  {hit(tr):.4f}")

# 가장 안전한 보수적 affine: v_xy2_avg anchor에서 작은 dev L2
print("\n=== 보수적 Powell (v_xy2_avg 중심) ===")
NAMES = [
    "v_xy2_avg", "v_xy2", "v_xy2_s7",
    "best", "candidates_boundary_stack_c15", "candidates_boundary",
    "candidates_boundary_v10", "candidates_boundary_v9",
    "candidates_boundary_protoselect", "boundary_disagree_softhit",
    "candidates_boundary_heavyaug", "stack_gt2",
]
preds_n, names_n = [], []
for n in NAMES:
    if (ROOT / f"train_pred_{n}.csv").exists() and (ROOT / f"submission_{n}.csv").exists():
        a = pd.read_csv(ROOT / f"train_pred_{n}.csv").set_index("id").loc[ids][["x", "y", "z"]].to_numpy().astype(np.float64)
        if not np.isnan(a).any():
            preds_n.append(a); names_n.append(n)
P = np.stack(preds_n, 0); M = len(names_n)
print(f"  members: {M}")

def hit_of(w):
    s = w.sum()
    if abs(s) < 1e-9: return 0
    return (np.linalg.norm(np.einsum("m,mnt->nt", w / s, P) - Y, axis=1) <= R).mean()

# anchor: v_xy2_avg dominant (보수적)
w_init = np.zeros(M)
w_init[names_n.index("v_xy2_avg")] = 0.65
w_init[names_n.index("v_xy2")] = 0.10
w_init[names_n.index("v_xy2_s7")] = 0.10
w_init[names_n.index("candidates_boundary")] = -0.10
w_init[names_n.index("candidates_boundary_v10")] = 0.05
w_init[names_n.index("candidates_boundary_heavyaug")] = 0.05
w_init[names_n.index("best")] = 0.05
print(f"  init OOF = {hit_of(w_init):.4f}")

best_h, best_w = -1, None
for lam in (0.3, 0.5, 1.0, 2.0):
    def loss(w): return -hit_of(w) + lam * ((w - w_init) ** 2).sum()
    for s in range(15):
        w0 = w_init + 0.02 * np.random.RandomState(int(s + lam * 1000)).randn(M)
        res = minimize(loss, w0, method="Powell", options=dict(maxiter=20000, xtol=1e-8))
        h = hit_of(res.x)
        if h > best_h:
            best_h, best_w = h, res.x
print(f"  보수 Powell OOF = {best_h:.4f}")
wn = best_w / best_w.sum()
print("  weights:")
for i in np.argsort(-np.abs(wn)):
    if abs(wn[i]) > 0.02:
        print(f"    {names_n[i]:30s}: {wn[i]:+.3f}")

# 저장
te_preds = [pd.read_csv(ROOT / f"submission_{nm}.csv").set_index("id").loc[test_id_order][["x", "y", "z"]].to_numpy()
            for nm in names_n]
Pte = np.stack(te_preds, 0)
te_blend = np.einsum("m,mnt->nt", wn, Pte)
pd.DataFrame({"id": test_id_order, "x": te_blend[:, 0], "y": te_blend[:, 1], "z": te_blend[:, 2]}
             ).to_csv(ROOT / "submission_safe_powell.csv", index=False)

# 가장 좋은 후보(들) 저장
for nm_c, tr, te in candidates:
    sf = f"submission_{nm_c.replace('+', '_').replace(':', '_')}.csv"
    pd.DataFrame({"id": test_id_order, "x": te[:, 0], "y": te[:, 1], "z": te[:, 2]}
                 ).to_csv(ROOT / sf, index=False)

print("\n[저장] 모든 후보 submission_*.csv")
