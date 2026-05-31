"""
cleanup.py — submission_safe_v_xy2_avg7_pure.csv (PB 0.703) 기준 코드/CSV 정리.

KEEP:
  - 데이터: open/
  - 최종 제출: submission_safe_v_xy2_avg7_pure.csv
  - 핵심 학습 스크립트 (실제로 사용된 멤버를 만든 것)
  - 16개 멤버의 train_pred + submission CSV (9 boundary/stack + 7 v_xy2)
  - v_xy2_avg7 (7-variant 평균)
  - 유틸리티 (utils_nn.py)
  - 최종 blend/정리 스크립트
  - 노트북 (참고용)

ARCHIVE:
  - 중간 실험 스크립트 (push_*, conservative_*, middle_*, last_*, final_shot_* 등)
  - 시도된 변형 CSV
  - leak 검사 / 진단 스크립트
"""
from pathlib import Path
import shutil

ROOT = Path(".")
ARCH = ROOT / "archive"
ARCH_SCRIPTS = ARCH / "scripts"
ARCH_CSV = ARCH / "csv"
for d in [ARCH_SCRIPTS, ARCH_CSV]:
    d.mkdir(parents=True, exist_ok=True)

# === KEEP 목록 (safe_v_xy2_avg7_pure 파이프라인 + 의존성) ===
KEEP_SCRIPTS = {
    "cleanup.py", "score_journey.py", "build_notebook.py",
    # v_xy2 학습 (7 variant)
    "run_v_xy2.py", "run_v_xy2_s7.py", "run_v_xy2_s17.py",
    "run_v_xy2_s23.py", "run_v_xy2_s999.py",
    "run_v_xy2_hp1.py", "run_v_xy2_distill.py",
    # 최종 blend (7-variant avg + safe weights swap)
    "final_when_all_done.py",
    # 유틸리티
    "utils_nn.py", "utils_enriched.py",
    # 기존 boundary/stack 파이프라인 (members 생성)
    "predict_candidates.py",
    "predict_candidates_boundary.py",
    "predict_stack.py", "predict_stack_gt2.py",
    "predict_boundary_disagree.py",
    "predict_candidates_v9.py", "predict_candidates_v10.py", "predict_candidates_v10_full.py",
    "predict_candidates_heavyaug.py", "predict_protoselect.py",
    # 데이터 전처리
    "merge_data.py", "eda.py",
}

# safe_v_xy2_avg7_pure 멤버 (16개: 9 boundary/stack + 7 v_xy2 + 1 avg7)
MEMBERS = [
    # 7 v_xy2 variants
    "v_xy2", "v_xy2_s7", "v_xy2_s17", "v_xy2_s23", "v_xy2_s999",
    "v_xy2_hp1", "v_xy2_distill",
    # v_xy2 평균
    "v_xy2_avg7", "v_xy2_avg",
    # 9 boundary/stack (safe_powell weights에 등장)
    "best", "candidates_boundary_stack_c15", "candidates_boundary",
    "candidates_boundary_v10", "candidates_boundary_v9",
    "candidates_boundary_protoselect", "boundary_disagree_softhit",
    "candidates_boundary_heavyaug", "stack_gt2",
]
KEEP_CSV = set()
for m in MEMBERS:
    KEEP_CSV.add(f"train_pred_{m}.csv")
    KEEP_CSV.add(f"submission_{m}.csv")
# 최종 제출 (avg7 + avg5 swap 두 변형 보존)
KEEP_CSV.add("submission_safe_v_xy2_avg7_pure.csv")
KEEP_CSV.add("train_pred_safe_v_xy2_avg7_pure.csv")
KEEP_CSV.add("submission_safe_v_xy2_avg5_pure.csv")
KEEP_CSV.add("train_pred_safe_v_xy2_avg5_pure.csv")
KEEP_CSV.add("submission_safe_v_xy2_avg4.csv")        # 중간 단계 baseline (PB 0.7018)
KEEP_CSV.add("train_pred_safe_v_xy2_avg4.csv")
KEEP_CSV.add("submission_v_xy2_avg4.csv")
KEEP_CSV.add("train_pred_v_xy2_avg4.csv")
KEEP_CSV.add("submission_v_xy2_avg5.csv")
KEEP_CSV.add("train_pred_v_xy2_avg5.csv")
KEEP_CSV.add("submission_safe_powell.csv")            # 1일차 최종 (PB 0.7008)

# === 이동 시작 ===
moved_scripts = 0; moved_csv = 0

# .py 파일
for p in ROOT.glob("*.py"):
    if p.name in KEEP_SCRIPTS:
        continue
    dst = ARCH_SCRIPTS / p.name
    print(f"  archive script: {p.name}")
    shutil.move(str(p), str(dst))
    moved_scripts += 1

# .csv 파일
for p in ROOT.glob("*.csv"):
    if p.name in KEEP_CSV:
        continue
    dst = ARCH_CSV / p.name
    print(f"  archive csv: {p.name}")
    shutil.move(str(p), str(dst))
    moved_csv += 1

# .npy / .pkl
for ext in ("*.npy", "*.pkl"):
    for p in ROOT.glob(ext):
        dst = ARCH_CSV / p.name
        shutil.move(str(p), str(dst))
        moved_csv += 1

print(f"\n[완료]")
print(f"  scripts moved: {moved_scripts}")
print(f"  csv moved: {moved_csv}")
print(f"  archive 위치: {ARCH.absolute()}")

# 정리 후 상태
print(f"\n[남은 파일]")
for p in sorted(ROOT.iterdir()):
    if p.is_dir() and p.name not in {"archive", ".git", ".claude", "__pycache__", "memory"}:
        print(f"  📁 {p.name}/")
    elif p.is_file():
        print(f"  📄 {p.name}")
