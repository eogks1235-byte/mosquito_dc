"""
score_journey.py — 세션 전반의 PB 진행 시각화 + v_xy2 영향 분석.
"""
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(".")

# 한글 폰트 (Windows 기본)
try:
    plt.rcParams["font.family"] = "Malgun Gothic"
except Exception:
    pass
plt.rcParams["axes.unicode_minus"] = False

# === 데이터: 제출 순서대로 PB 기록 ===
submissions = [
    # (이름, OOF, PB, 카테고리)
    ("best (c15_c15)", 0.6619, 0.6738, "baseline"),
    ("greedy_aggressive", 0.6651, 0.6776, "greedy"),
    ("greedy_conservative", 0.6640, 0.6772, "greedy"),
    ("greedy_full", 0.6650, 0.6784, "greedy"),
    ("greedy_pure", 0.6645, 0.6794, "greedy"),
    ("pure_pruned", 0.6644, 0.6792, "greedy"),
    ("neg_weight (Powell)", 0.6649, 0.6842, "powell"),
    ("powell_best (dirichlet)", 0.6672, 0.6820, "powell"),
    ("push_70", 0.6673, 0.6807, "powell"),
    ("l2reg", 0.6678, 0.6850, "powell"),
    ("iter_l2", 0.6682, 0.6880, "powell"),
    ("iter_l2_v3", 0.6686, 0.6814, "powell"),
    ("v_xy2 단독", 0.6724, 0.6982, "v_xy2"),
    ("push_vxy2", 0.6772, 0.6998, "v_xy2"),
    ("final_v1", 0.6796, 0.7002, "v_xy2"),
    ("safe_powell ★최종", 0.6767, 0.7008, "v_xy2"),
]

names = [s[0] for s in submissions]
oofs = np.array([s[1] for s in submissions])
pbs = np.array([s[2] for s in submissions])
cats = [s[3] for s in submissions]
xx = np.arange(len(submissions))

cat_color = {"baseline": "#888888", "greedy": "#1f77b4",
             "powell": "#ff7f0e", "v_xy2": "#d62728"}
colors = [cat_color[c] for c in cats]

# ============ Figure 1: PB 추이 ============
fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(xx, pbs, "-o", color="black", linewidth=1.5, markersize=8, zorder=2)
for i, (x_, y_, c_) in enumerate(zip(xx, pbs, colors)):
    ax.scatter(x_, y_, color=c_, s=200, zorder=3, edgecolors="black", linewidth=1.5)
ax.axhline(0.7022, color="red", linestyle="--", alpha=0.7, label="1등 (0.7022)")
ax.axhline(0.70, color="green", linestyle=":", alpha=0.5, label="0.70 목표")
ax.set_xticks(xx)
ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("PB Score", fontsize=12)
ax.set_title("PB 점수 진행 — v_xy2 도입에서 수직상승", fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3)
# v_xy2 영역 강조
v_start = next(i for i, c in enumerate(cats) if c == "v_xy2")
ax.axvspan(v_start - 0.5, len(xx) - 0.5, color="#d62728", alpha=0.08, zorder=1)
ax.text(v_start - 0.4, 0.703, "← v_xy2 도입 (LB 0.699+ 노트북)", fontsize=11,
        color="#d62728", fontweight="bold")
# 0.6982 마킹
ax.annotate("PB 수직상승\n+0.0168 (0.6814→0.6982)", xy=(v_start, 0.6982),
            xytext=(v_start - 3, 0.6920), fontsize=10, color="#d62728",
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5))
# legend (카테고리)
from matplotlib.patches import Patch
handles = [Patch(facecolor=cat_color[c], edgecolor="black", label=c)
           for c in ["baseline", "greedy", "powell", "v_xy2"]]
handles.append(plt.Line2D([0], [0], color="red", linestyle="--", label="1등 0.7022"))
ax.legend(handles=handles, loc="lower right", fontsize=10)
ax.set_ylim(0.665, 0.706)
plt.tight_layout()
plt.savefig(ROOT / "score_journey_pb.png", dpi=120, bbox_inches="tight")
print("[save] score_journey_pb.png")

# ============ Figure 2: OOF vs PB 산점도 + 전이율 ============
fig, ax = plt.subplots(figsize=(11, 8))
transfers = pbs - oofs
for i in range(len(submissions)):
    ax.scatter(oofs[i], pbs[i], color=colors[i], s=200, edgecolors="black",
               linewidth=1.5, zorder=3)
    ax.annotate(names[i], (oofs[i], pbs[i]), fontsize=8, ha="center",
                xytext=(0, 9), textcoords="offset points")
# diagonal lines (transfer 0.02, 0.025)
xrange = np.linspace(oofs.min() - 0.001, oofs.max() + 0.001, 100)
ax.plot(xrange, xrange + 0.020, "k--", alpha=0.3, label="전이 +0.020")
ax.plot(xrange, xrange + 0.025, "k:", alpha=0.5, label="전이 +0.025")
ax.axhline(0.7022, color="red", linestyle="--", alpha=0.5, label="1등 0.7022")
ax.set_xlabel("OOF (out-of-fold hit@1cm)", fontsize=12)
ax.set_ylabel("PB (public leaderboard)", fontsize=12)
ax.set_title("OOF↔PB 관계: v_xy2 도입 후 OOF/PB 둘 다 점프", fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3)
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(ROOT / "score_journey_oof_pb.png", dpi=120, bbox_inches="tight")
print("[save] score_journey_oof_pb.png")

# ============ Figure 3: 전이율 변화 ============
fig, ax = plt.subplots(figsize=(13, 6))
ax.bar(xx, transfers, color=colors, edgecolor="black", linewidth=1)
ax.set_xticks(xx)
ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("전이율 PB - OOF", fontsize=12)
ax.set_title("OOF→PB 전이율: 보수적 affine + v_xy2가 가장 잘 전이", fontsize=13, fontweight="bold")
ax.axhline(0, color="black", linewidth=0.5)
ax.grid(True, alpha=0.3, axis="y")
# 평균선
greedy_mean = np.mean([t for t, c in zip(transfers, cats) if c == "greedy"])
powell_mean = np.mean([t for t, c in zip(transfers, cats) if c == "powell"])
vxy2_mean = np.mean([t for t, c in zip(transfers, cats) if c == "v_xy2"])
ax.axhline(greedy_mean, color="#1f77b4", linestyle="--", alpha=0.5, label=f"greedy 평균 {greedy_mean:.4f}")
ax.axhline(powell_mean, color="#ff7f0e", linestyle="--", alpha=0.5, label=f"powell 평균 {powell_mean:.4f}")
ax.axhline(vxy2_mean, color="#d62728", linestyle="--", alpha=0.5, label=f"v_xy2 평균 {vxy2_mean:.4f}")
ax.legend(loc="upper left", fontsize=10)
plt.tight_layout()
plt.savefig(ROOT / "score_journey_transfer.png", dpi=120, bbox_inches="tight")
print("[save] score_journey_transfer.png")

print(f"\n총 PB 상승: 0.6738 (baseline) → 0.7008 (safe_powell) = +{0.7008-0.6738:.4f}")
print(f"v_xy2 도입으로: 0.6814 → 0.6982 단일 한 방에 +{0.6982-0.6814:.4f}")
print(f"v_xy2 평균 전이율: +{vxy2_mean:.4f}")
print(f"powell 평균 전이율: +{powell_mean:.4f}")
print(f"greedy 평균 전이율: +{greedy_mean:.4f}")
