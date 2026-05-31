"""
cleanup.py — submission_safe_powell.csv (PB 0.7008) 기준 코드/CSV 정리.

KEEP:
  - 데이터: open/
  - 최종 제출: submission_safe_powell.csv
  - 핵심 학습 스크립트 (실제로 사용된 멤버를 만든 것)
  - 12개 멤버의 train_pred + submission CSV
  - 유틸리티 (utils_nn.py, gt_retrieval.py)
  - 최종 blend 스크립트 (last_shot.py)
  - 노트북 (참고용)

ARCHIVE:
  - 실험 실패 스크립트 (TimesNet/PatchTST/TCN/boost 등)
  - 시도된 변형 CSV
  - leak 검사 / 진단 스크립트
  - 이전 iter 변형들 (safe_powell이 superset)
"""
from pathlib import Path
import shutil

ROOT = Path(".")
ARCH = ROOT / "archive"
ARCH_SCRIPTS = ARCH / "scripts"
ARCH_CSV = ARCH / "csv"
ARCH_LOGS = ARCH / "logs"
for d in [ARCH_SCRIPTS, ARCH_CSV, ARCH_LOGS]:
    d.mkdir(parents=True, exist_ok=True)

# === KEEP 목록 (safe_powell 파이프라인 + 의존성) ===
KEEP_SCRIPTS = {
    # 최종 blend
    "last_shot.py",
    "cleanup.py",                                                # 자기 자신
    # v_xy2 학습 (단일 최강 멤버)
    "run_v_xy2.py", "run_v_xy2_s7.py",
    # 유틸리티
    "utils_nn.py", "utils_enriched.py",
    # 기존 boundary/stack 파이프라인 (members 생성)
    "predict_candidates.py",
    "predict_candidates_boundary.py",
    "predict_stack.py", "predict_stack_gt2.py",
    "predict_boundary_disagree.py",
    # 후보 변형 (v10, v9, heavyaug, protoselect 등이 멤버)
    "predict_candidates_v9.py", "predict_candidates_v10.py", "predict_candidates_v10_full.py",
    "predict_candidates_heavyaug.py", "predict_protoselect.py",
    # 데이터 전처리
    "merge_data.py", "eda.py",
}

# safe_powell 멤버 12개 (train_pred + submission)
MEMBERS = [
    "v_xy2", "v_xy2_s7", "v_xy2_avg",
    "best", "candidates_boundary_stack_c15", "candidates_boundary",
    "candidates_boundary_v10", "candidates_boundary_v9",
    "candidates_boundary_protoselect", "boundary_disagree_softhit",
    "candidates_boundary_heavyaug", "stack_gt2",
]
KEEP_CSV = set()
for m in MEMBERS:
    KEEP_CSV.add(f"train_pred_{m}.csv")
    KEEP_CSV.add(f"submission_{m}.csv")
# 최종 제출
KEEP_CSV.add("submission_safe_powell.csv")
# 데이터 파일은 open/ 안에 있어서 별도 처리 불필요

KEEP_NOTEBOOKS = {
    "[Baseline]_등속 외삽(Constant Velocity) 기반 모기 미래 좌표 예측.ipynb",
    "PB_0.6822 코드공유.ipynb",
    "[LB_0.6+] Neural ODE 기반 예측모델.ipynb",
    "[LB_0.699+] 물리학 기반 추론 모델.ipynb",                # v_xy2 원본
    "README.md",
}

# === 이동 시작 ===
moved_scripts = 0; moved_csv = 0; moved_other = 0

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

# .npy 파일 (gt_spread, domain_ptest 등 실험 부산물)
for p in ROOT.glob("*.npy"):
    dst = ARCH_CSV / p.name
    print(f"  archive npy: {p.name}")
    shutil.move(str(p), str(dst))
    moved_other += 1

# .pkl 파일
for p in ROOT.glob("*.pkl"):
    dst = ARCH_CSV / p.name
    print(f"  archive pkl: {p.name}")
    shutil.move(str(p), str(dst))
    moved_other += 1

# .log 파일
for p in ROOT.glob("*.log"):
    dst = ARCH_LOGS / p.name
    shutil.move(str(p), str(dst))
    moved_other += 1

# 실험 디렉토리 (15277051 GT data, lb_candidates, dense_temporal_07 등)
DIR_KEEP = {"open", "archive", ".git", ".claude", "__pycache__", "memory"}
for d in ROOT.iterdir():
    if not d.is_dir(): continue
    if d.name in DIR_KEEP: continue
    if d.name.startswith("."): continue
    print(f"  archive dir: {d.name}")
    shutil.move(str(d), str(ARCH / d.name))
    moved_other += 1

print(f"\n[완료]")
print(f"  scripts moved: {moved_scripts}")
print(f"  csv moved: {moved_csv}")
print(f"  other(npy/pkl/log/dir) moved: {moved_other}")
print(f"  archive 위치: {ARCH.absolute()}")

# 정리 후 상태
print(f"\n[남은 파일 (clean working dir)]:")
for p in sorted(ROOT.iterdir()):
    if p.is_dir() and p.name not in {"archive", ".git", ".claude", "__pycache__", "memory"}:
        print(f"  📁 {p.name}/")
    elif p.is_file():
        print(f"  📄 {p.name}")
