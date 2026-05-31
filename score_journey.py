"""
score_journey.py — 2일 총력전 PB 진행 시각화 + 핵심 발견 시각화.
"""
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(".")

try:
    plt.rcParams["font.family"] = "Malgun Gothic"
except Exception:
    pass
plt.rcParams["axes.unicode_minus"] = False

# === Day 1 (PB 0.6738 → 0.7008) + Day 2 (→ 0.703) ===
submissions = [
    # (이름, OOF, PB, 카테고리, day)
    ("best (c15_c15)", 0.6619, 0.6738, "baseline", 1),
    ("greedy_aggressive", 0.6651, 0.6776, "greedy", 1),
    ("greedy_conservative", 0.6640, 0.6772, "greedy", 1),
    ("greedy_full", 0.6650, 0.6784, "greedy", 1),
    ("greedy_pure", 0.6645, 0.6794, "greedy", 1),
    ("pure_pruned", 0.6644, 0.6792, "greedy", 1),
    ("neg_weight", 0.6649, 0.6842, "powell", 1),
    ("powell_best", 0.6672, 0.6820, "powell", 1),
    ("push_70", 0.6673, 0.6807, "powell", 1),
    ("l2reg", 0.6678, 0.6850, "powell", 1),
    ("iter_l2", 0.6682, 0.6880, "powell", 1),
    ("iter_l2_v3", 0.6686, 0.6814, "powell", 1),
    ("v_xy2 단독", 0.6724, 0.6982, "v_xy2", 1),
    ("push_vxy2", 0.6772, 0.6998, "v_xy2", 1),
    ("final_v1", 0.6796, 0.7002, "v_xy2", 1),
    ("safe_powell ★1일차 최종", 0.6767, 0.7008, "v_xy2", 1),
    # Day 2
    ("safe_v_xy2_avg4", 0.6767, 0.7018, "ensemble", 2),
    ("middle", 0.6792, 0.7012, "ensemble", 2),
    ("push_0_7026_v1", 0.6801, 0.7014, "ensemble", 2),
    ("final_shot", 0.6810, 0.7014, "ensemble", 2),
    ("final_morning_v1 (L2)", 0.6796, 0.7018, "ensemble", 2),
    ("safe_avg7_pure ★최종", 0.6787, 0.7030, "ensemble", 2),
]

names = [s[0] for s in submissions]
oofs = np.array([s[1] for s in submissions])
pbs = np.array([s[2] for s in submissions])
cats = [s[3] for s in submissions]
days = np.array([s[4] for s in submissions])
xx = np.arange(len(submissions))

cat_color = {"baseline": "#888888", "greedy": "#1f77b4",
             "powell": "#ff7f0e", "v_xy2": "#d62728", "ensemble": "#9467bd"}
colors = [cat_color[c] for c in cats]

# ============ Figure 1: PB 추이 (전체 2일) ============
fig, ax = plt.subplots(figsize=(16, 7))
ax.plot(xx, pbs, "-o", color="black", linewidth=1.5, markersize=8, zorder=2)
for i, (x_, y_, c_) in enumerate(zip(xx, pbs, colors)):
    ax.scatter(x_, y_, color=c_, s=200, zorder=3, edgecolors="black", linewidth=1.5)
ax.axhline(0.7033, color="red", linestyle="--", alpha=0.7, label="1등 0.7033")

# Day 경계
day2_start = next(i for i, d in enumerate(days) if d == 2)
ax.axvline(day2_start - 0.5, color="gray", linestyle=":", alpha=0.5)
ax.text(day2_start - 0.5, 0.706, " Day 2 ", fontsize=10, color="gray",
        ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

ax.set_xticks(xx)
ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("PB Score", fontsize=12)
ax.set_title("PB 진행: baseline 0.6738 → 0.7030 (+0.0292), 1등 0.7033까지 -0.0003",
             fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3)

# 카테고리 영역 강조
v_start = next(i for i, c in enumerate(cats) if c == "v_xy2")
e_start = next(i for i, c in enumerate(cats) if c == "ensemble")
ax.axvspan(v_start - 0.5, e_start - 0.5, color="#d62728", alpha=0.06, zorder=1)
ax.axvspan(e_start - 0.5, len(xx) - 0.5, color="#9467bd", alpha=0.06, zorder=1)

# v_xy2 점프 표시
ax.annotate("v_xy2 도입 (PINN)\n+0.0168 점프", xy=(v_start, 0.6982),
            xytext=(v_start - 3, 0.690), fontsize=9, color="#d62728",
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5))

# 최종 표시
last = len(xx) - 1
ax.annotate(f"최종 0.7030\n(1등까지 -0.0003)", xy=(last, 0.7030),
            xytext=(last - 3, 0.706), fontsize=10, color="#9467bd", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#9467bd", lw=2))

# legend
from matplotlib.patches import Patch
handles = [Patch(facecolor=cat_color[c], edgecolor="black", label=c)
           for c in ["baseline", "greedy", "powell", "v_xy2", "ensemble"]]
handles.append(plt.Line2D([0], [0], color="red", linestyle="--", label="1등 0.7033"))
ax.legend(handles=handles, loc="lower right", fontsize=10)
ax.set_ylim(0.665, 0.711)
plt.tight_layout()
plt.savefig(ROOT / "score_journey_pb.png", dpi=120, bbox_inches="tight")
plt.close()
print("[save] score_journey_pb.png")

# ============ Figure 2: OOF vs PB 산점도 ============
fig, ax = plt.subplots(figsize=(11, 8))
transfers = pbs - oofs
for i in range(len(submissions)):
    ax.scatter(oofs[i], pbs[i], color=colors[i], s=200, edgecolors="black",
               linewidth=1.5, zorder=3)
    short_name = names[i][:18] + ("..." if len(names[i]) > 18 else "")
    ax.annotate(short_name, (oofs[i], pbs[i]), fontsize=7, ha="center",
                xytext=(0, 9), textcoords="offset points")
xrange = np.linspace(oofs.min() - 0.001, oofs.max() + 0.001, 100)
ax.plot(xrange, xrange + 0.020, "k--", alpha=0.3, label="전이 +0.020")
ax.plot(xrange, xrange + 0.025, "k:", alpha=0.5, label="전이 +0.025")
ax.axhline(0.7033, color="red", linestyle="--", alpha=0.5, label="1등 0.7033")
ax.set_xlabel("OOF hit@1cm", fontsize=12)
ax.set_ylabel("PB", fontsize=12)
ax.set_title("OOF↔PB: 보수적 weights일수록 전이율 ↑", fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3)
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(ROOT / "score_journey_oof_pb.png", dpi=120, bbox_inches="tight")
plt.close()
print("[save] score_journey_oof_pb.png")

# ============ Figure 3: 전이율 막대 (카테고리별) ============
fig, ax = plt.subplots(figsize=(15, 6))
ax.bar(xx, transfers, color=colors, edgecolor="black", linewidth=1)
ax.set_xticks(xx)
ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("PB − OOF (전이율)", fontsize=12)
ax.set_title("OOF→PB 전이율: 카테고리/전략별 비교", fontsize=13, fontweight="bold")
ax.axhline(0, color="black", linewidth=0.5)
ax.grid(True, alpha=0.3, axis="y")

# 카테고리별 평균
for cat in ["greedy", "powell", "v_xy2", "ensemble"]:
    mask = [c == cat for c in cats]
    if any(mask):
        m = np.mean([t for t, ok in zip(transfers, mask) if ok])
        ax.axhline(m, color=cat_color[cat], linestyle="--", alpha=0.4,
                   label=f"{cat} 평균 {m:+.4f}")
ax.legend(loc="upper left", fontsize=9)
plt.tight_layout()
plt.savefig(ROOT / "score_journey_transfer.png", dpi=120, bbox_inches="tight")
plt.close()
print("[save] score_journey_transfer.png")

# ============ Figure 4 (NEW): v_xy2 7-variant OOF 분포 ============
fig, ax = plt.subplots(figsize=(11, 6))
variants = [
    ("v_xy2 (seed=42)", 0.6724, "seed"),
    ("v_xy2_s7 (seed=7)", 0.6736, "seed"),
    ("v_xy2_s17 (seed=17)", 0.6747, "seed"),
    ("v_xy2_s23 (seed=23)", 0.6731, "seed"),
    ("v_xy2_s999 (seed=999)", 0.6734, "seed"),
    ("v_xy2_hp1 (sh_k=600)", 0.6754, "tuned"),
    ("v_xy2_distill (α=0.7)", 0.6749, "distill"),
    ("v_xy2_avg7 (평균)", 0.6743, "ensemble"),
    ("safe + avg7 swap ★최종", 0.6787, "final"),
]
v_names = [v[0] for v in variants]
v_oofs = np.array([v[1] for v in variants])
v_types = [v[2] for v in variants]
v_color_map = {"seed": "#d62728", "tuned": "#2ca02c", "distill": "#ff7f0e",
               "ensemble": "#9467bd", "final": "#000000"}
v_colors = [v_color_map[t] for t in v_types]

xx_v = np.arange(len(variants))
bars = ax.bar(xx_v, v_oofs - 0.665, bottom=0.665, color=v_colors,
              edgecolor="black", linewidth=1)
ax.set_xticks(xx_v)
ax.set_xticklabels(v_names, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("OOF hit@1cm", fontsize=12)
ax.set_title("v_xy2 7-variant + 최종 블렌드 OOF — 다양성이 평균을 강화", fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3, axis="y")
ax.axhline(0.6754, color="green", linestyle=":", alpha=0.7, label="hp1 단일 최고 0.6754")
ax.axhline(0.6787, color="black", linestyle="--", alpha=0.7, label="최종 swap 0.6787")
ax.legend(loc="upper left", fontsize=10)
for i, v in enumerate(v_oofs):
    ax.text(i, v + 0.0003, f"{v:.4f}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(ROOT / "v_xy2_variants.png", dpi=120, bbox_inches="tight")
plt.close()
print("[save] v_xy2_variants.png")

print(f"\n총 PB 상승: 0.6738 → 0.7030 = +{0.7030-0.6738:.4f}")
print(f"1등 0.7033까지 gap: -0.0003")
