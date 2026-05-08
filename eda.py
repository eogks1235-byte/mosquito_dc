"""
EDA: 모기 비행 궤적 데이터 탐색
- 좌표 분포, 속도/가속도 분포
- 등속(constant velocity) 가정의 타당성 검증
- Hit Rate(@1cm) 한계 파악
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "open"
OUT_DIR = ROOT / "eda_out"
OUT_DIR.mkdir(exist_ok=True)

DT = 0.04  # 40ms = 0.04s
R_HIT = 0.01

print("[load] reading merged csvs ...")
train = pd.read_csv(DATA_DIR / "train_all.csv")
labels = pd.read_csv(DATA_DIR / "train_labels.csv")
print(f"  train: {train.shape}, labels: {labels.shape}")

# ─── pivot to (N, 11, 3) array ───────────────────────────────
print("[reshape] -> (N, 11, 3) tensor ...")
train_sorted = train.sort_values(["id", "timestep_ms"])
ids = train_sorted["id"].unique()
xyz = train_sorted[["x", "y", "z"]].to_numpy().reshape(len(ids), 11, 3)
print(f"  xyz shape: {xyz.shape}")

# label aligned to id order
labels_sorted = labels.set_index("id").loc[ids][["x", "y", "z"]].to_numpy()
print(f"  labels shape: {labels_sorted.shape}")

# ─── 좌표 범위 (환경 추정) ─────────────────────────────────
print("\n=== 좌표 범위 ===")
last_pos = xyz[:, -1, :]  # 0ms 시점
for i, name in enumerate(["x (forward)", "y (left)", "z (up)"]):
    v = last_pos[:, i]
    print(f"  {name}: min={v.min():.2f}, max={v.max():.2f}, "
          f"mean={v.mean():.2f}, std={v.std():.2f}")

# ─── 속도(velocity) 분포 ──────────────────────────────────
# v[t] = (xyz[t+1] - xyz[t]) / DT  → shape (N, 10, 3)
vel = np.diff(xyz, axis=1) / DT
speed = np.linalg.norm(vel, axis=2)  # (N, 10)
print("\n=== 속도(speed, m/s) ===")
print(f"  mean: {speed.mean():.3f}, median: {np.median(speed):.3f}")
print(f"  max:  {speed.max():.3f}, p95: {np.percentile(speed, 95):.3f}")
print(f"  min:  {speed.min():.3f}, p5:  {np.percentile(speed, 5):.3f}")

# ─── 가속도(acceleration) 분포 ────────────────────────────
acc = np.diff(vel, axis=1) / DT  # (N, 9, 3)
acc_mag = np.linalg.norm(acc, axis=2)
print("\n=== 가속도(|a|, m/s²) ===")
print(f"  mean: {acc_mag.mean():.3f}, median: {np.median(acc_mag):.3f}")
print(f"  max:  {acc_mag.max():.3f}, p95: {np.percentile(acc_mag, 95):.3f}")

# ─── 등속 가정의 타당성 ───────────────────────────────────
# 마지막 두 시점으로 velocity 추정 → +80ms 외삽 → label과 비교
v_last = (xyz[:, -1, :] - xyz[:, -2, :]) / DT  # (N, 3) m/s
pred_cv = xyz[:, -1, :] + v_last * 0.08  # +80ms
err_cv = np.linalg.norm(pred_cv - labels_sorted, axis=1)
hit_cv = (err_cv <= R_HIT).mean()

print("\n=== 등속(CV) 베이스라인 검증 ===")
print(f"  Hit Rate @ 1cm: {hit_cv:.4f}")
print(f"  Mean error:     {err_cv.mean()*1000:.3f} mm")
print(f"  Median error:   {np.median(err_cv)*1000:.3f} mm")
print(f"  P95 error:      {np.percentile(err_cv, 95)*1000:.3f} mm")

# ─── 등가속(CA) 가정으로 비교 ────────────────────────────
# 마지막 3시점으로 a 추정
v_2 = (xyz[:, -2, :] - xyz[:, -3, :]) / DT
v_1 = (xyz[:, -1, :] - xyz[:, -2, :]) / DT
a_last = (v_1 - v_2) / DT  # (N, 3)
pred_ca = xyz[:, -1, :] + v_1 * 0.08 + 0.5 * a_last * (0.08 ** 2)
err_ca = np.linalg.norm(pred_ca - labels_sorted, axis=1)
hit_ca = (err_ca <= R_HIT).mean()

print("\n=== 등가속(CA) 베이스라인 ===")
print(f"  Hit Rate @ 1cm: {hit_ca:.4f}")
print(f"  Mean error:     {err_ca.mean()*1000:.3f} mm")
print(f"  Median error:   {np.median(err_ca)*1000:.3f} mm")

# ─── 11점 다항식(2차) 외삽 ───────────────────────────────
print("\n=== 다항식 외삽 (deg=2, 전체 11점 사용) ===")
t = np.arange(-400, 1, 40) / 1000.0  # -0.4 ~ 0.0  shape (11,)
assert t.shape == (11,), f"unexpected t shape: {t.shape}"
V = np.vander(t, N=3)              # (11, 3)  for deg 2
M = np.linalg.pinv(V)              # (3, 11)  — closed-form least squares
pred_poly = np.zeros_like(labels_sorted)
t_pred = np.array([0.08 ** 2, 0.08, 1.0])  # evaluate at +80ms
for axis in range(3):
    coefs = M @ xyz[:, :, axis].T  # (3, N)
    pred_poly[:, axis] = t_pred @ coefs
err_poly = np.linalg.norm(pred_poly - labels_sorted, axis=1)
hit_poly = (err_poly <= R_HIT).mean()
print(f"  Hit Rate @ 1cm: {hit_poly:.4f}")
print(f"  Mean error:     {err_poly.mean()*1000:.3f} mm")

# ─── 시각화 ──────────────────────────────────────────────
print("\n[plot] saving figures ...")

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# (a) speed histogram
axes[0, 0].hist(speed.ravel(), bins=80, color="steelblue", alpha=0.85)
axes[0, 0].set_title("Speed distribution (m/s)")
axes[0, 0].set_xlabel("|v|"); axes[0, 0].set_ylabel("count")

# (b) acceleration histogram
axes[0, 1].hist(acc_mag.ravel(), bins=80, color="indianred", alpha=0.85)
axes[0, 1].set_title("Acceleration |a| distribution (m/s²)")
axes[0, 1].set_xlabel("|a|"); axes[0, 1].set_ylabel("count")

# (c) error distributions (CV vs CA vs Poly)
bins = np.linspace(0, 0.05, 80)
axes[1, 0].hist(err_cv,   bins=bins, alpha=0.55, label=f"CV   hit={hit_cv:.3f}")
axes[1, 0].hist(err_ca,   bins=bins, alpha=0.55, label=f"CA   hit={hit_ca:.3f}")
axes[1, 0].hist(err_poly, bins=bins, alpha=0.55, label=f"Poly hit={hit_poly:.3f}")
axes[1, 0].axvline(R_HIT, color="k", ls="--", label="1cm threshold")
axes[1, 0].set_title("Prediction error distribution (m)")
axes[1, 0].set_xlabel("|pred - true|"); axes[1, 0].legend()

# (d) xy scatter of last positions
ax = axes[1, 1]
ax.scatter(last_pos[:, 0], last_pos[:, 1], s=2, alpha=0.3)
ax.set_title("Last-position (0ms) xy distribution")
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")

plt.tight_layout()
fig_path = OUT_DIR / "eda_overview.png"
plt.savefig(fig_path, dpi=120)
print(f"  saved: {fig_path}")

# ─── 요약 표 ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("SUMMARY (train set hit rate @ 1cm)")
print("=" * 50)
print(f"  Constant Velocity  (CV):   {hit_cv:.4f}")
print(f"  Constant Accel     (CA):   {hit_ca:.4f}")
print(f"  Polynomial deg 2 (11pts):  {hit_poly:.4f}")
print(f"\n  → CA, Poly가 CV보다 좋으면 가속/곡률 모델링이 유효")
print(f"  → 1cm 컷이라 mm 단위 잔차 학습이 핵심")
