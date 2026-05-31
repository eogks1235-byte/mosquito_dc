# 🦟 모기 비행 궤적 예측 — Final Submission (PB 0.7030)

> 과거 모기 비행 궤적으로부터 +80ms 미래 위치 예측
> [데이콘 대회 페이지](https://dacon.io/competitions/official/236716/overview/description)

![PB 점수 진행](score_journey_pb.png)

> Baseline 0.6738 → 최종 0.7030 (**+0.0292**). 1등 0.7033까지 **gap -0.0003**.
> Day 1: v_xy2 도입으로 0.68 천장 돌파, Day 2: 7-variant 앙상블로 0.70 돌파.

---

## 1. 대회 개요

LiDAR 기반 표적 탐지에서 **80ms 측정-발사 지연** 동안 모기가 이동 → 미래 위치 예측 필요.

- **입력**: 11점 (-400ms ~ 0ms, 40ms 간격) 3D 좌표
- **출력**: +80ms 시점 3D 좌표
- **평가**: R-Hit@1cm — `||pred - true|| ≤ 0.01m`이면 1, 평균 적중률이 점수

---

## 2. 최종 성적

| | OOF | PB |
|---|---|---|
| **safe_v_xy2_avg7_pure (최종)** | **0.6787** | **0.7030** |
| Baseline 단일 (c15_c15) | 0.6619 | 0.6738 |
| **누적 상승** | **+0.0168** | **+0.0292** |
| 1등 | — | 0.7033 (-0.0003) |

**제출 파일**: `submission_safe_v_xy2_avg7_pure.csv`

---

## 3. 접근 방식 (2일 총력전)

### Day 1: v_xy2 도입 — 0.68 천장 돌파

기존 boundary/stack 파이프라인 0.66-0.68 saturated. **물리 정보 NN (v_xy2)** 도입으로 한 방에 0.6982 단일 달성.

### Day 2: 7-variant 앙상블 — 0.70 돌파

v_xy2 다양화:
- **5 시드** (42, 7, 17, 23, 999) — variance reduction
- **hp1**: `sh_k=600, sh_thr=0.0105` (sharper soft-hit loss) — 단일 최고 OOF 0.6754
- **distill**: α=0.7 self-distillation (앙상블 OOF를 soft target) — OOF 0.6749

→ **v_xy2_avg7** (7-variant 평균) + safe_powell 가중치 구조 **순수 swap** = 최종 0.7030.

![v_xy2 7-variant 비교](v_xy2_variants.png)

> 5개 시드 + sharper loss + distillation. 단일 최고 hp1(0.6754)보다 swap 블렌드(0.6787)가 더 강함.

---

## 4. 적용한 핵심 이론

### 🎯 A. PINN — 물리 정보 NN 아키텍처

순수 ML이 아닌, **모기 비행 동역학을 NN 모듈에 인코딩**.

- 24-dim 물리 feature (Frenet local 속도/가속/jerk + theta dynamics)
- 회전 게이트: `theta>1.087 AND speed>0.034`일 때만 Rodrigues 회전 (saccade 모델링)
- EMA 속도/가속 평활 (학습 가능 α, β)

### 🎯 B. Soft-Hit Loss — 지표 직접 최적화

평가 지표 0/1 → 미분가능 surrogate:
```python
soft_hit = sigmoid(-(distance - thr) * k)
# thr=1.3cm, k=408 (원본) → k=600, thr=1.05cm (hp1: 더 sharper)
```

### 🎯 C. Self-Distillation — 앙상블 지식 압축

```
target = α × Y + (1-α) × ensemble_OOF
```
α=0.7로 단일 모델이 앙상블(safe_v_xy2_avg4) 지식 흡수 → distill 단일 OOF 0.6749 (단독 최고권).

### 🎯 D. Affine Blending with Negative Weights

systematic bias 제거를 위한 음수 weight: `pred = Σ w_m · pred_m`, `Σw_m = 1`, **w_m ∈ ℝ**.

핵심 `candidates_boundary: -0.13` — 보정 멤버 음수 weight로 공유 bias 제거.

### 🎯 E. 순수 멤버 Swap > L2 Powell Search

**대회 마지막 결정적 발견**:
- L2 search로 OOF +0.003 짜내도 PB transfer rate 0.025 → 0.022로 떨어짐 (OOF overfit)
- 반대로 **safe_powell weights 구조 유지 + main member만 1:1 swap** (v_xy2_avg → v_xy2_avg4 → v_xy2_avg7)
- |w| 변화 없음 → transfer rate 그대로 유지 → PB 상승 가능

| | OOF | \|w\| | PB | transfer |
|---|---|---|---|---|
| safe_powell (Day 1) | 0.6767 | 1.319 | 0.7008 | +0.0241 |
| safe + avg4 swap | 0.6767 | 1.319 | 0.7018 | +0.0251 |
| **safe + avg7 swap (최종)** | **0.6787** | **1.319** | **0.7030** | **+0.0243** |
| (참고) Powell L2 변형 | 0.6796 | 1.246 | 0.7018 | +0.0222 (overfit!) |

---

## 5. 전이율 패턴

![전이율 막대](score_journey_transfer.png)

> 카테고리별 OOF→PB 전이율. v_xy2 도입 + 보수적 ensemble이 가장 높음.

![OOF vs PB 산점도](score_journey_oof_pb.png)

> 대각선은 transfer +0.020, +0.025 기준선. 보수적 weights일수록 위쪽 (높은 transfer).

---

## 6. 프로젝트 구조

```
.
├── README.md, LICENSE
├── SCORE_JOURNEY.md             # 점수 진행 + 시각화
├── THEORY_GUIDE.md              # 적용 이론 정리
├── Final_Submission_PB_0.703.ipynb   # 통합 제출 노트북
│
├── [v_xy2 학습 — 7-variant]
│   ├── run_v_xy2.py             # seed=42 (기본)
│   ├── run_v_xy2_s7.py          # seed=7
│   ├── run_v_xy2_s17.py         # seed=17
│   ├── run_v_xy2_s23.py         # seed=23
│   ├── run_v_xy2_s999.py        # seed=999
│   ├── run_v_xy2_hp1.py         # sh_k=600, sh_thr=0.0105, seed=11
│   ├── run_v_xy2_distill.py     # α=0.7 self-distillation, seed=55
│
├── [기존 boundary/stack 파이프라인]
│   ├── predict_candidates.py            # 27 물리 후보 + AttnGRU selector
│   ├── predict_candidates_boundary.py   # boundary 보정
│   ├── predict_candidates_v9/v10/...py  # 변형들
│   ├── predict_boundary_disagree.py     # disagreement 보정
│   ├── predict_stack.py, predict_stack_gt2.py  # LGBM stacking
│   ├── predict_protoselect.py
│
├── [최종 블렌드 + 정리]
│   ├── final_when_all_done.py   # 7-variant 평균 + safe swap + L2 search
│   ├── cleanup.py, score_journey.py, build_notebook.py
│
├── [예측 결과 CSV] (16+ 멤버)
│   ├── train_pred_v_xy2.csv, submission_v_xy2.csv
│   ├── ... (s7, s17, s23, s999, hp1, distill, avg/avg4/avg5/avg7)
│   ├── train_pred_<boundary 멤버 9개>.csv 등
│   └── submission_safe_v_xy2_avg7_pure.csv         # ★ 최종 제출
│
├── [시각화]
│   ├── score_journey_pb.png         # PB 진행 곡선
│   ├── score_journey_oof_pb.png     # OOF↔PB 산점도
│   ├── score_journey_transfer.png   # 카테고리별 전이율
│   ├── v_xy2_variants.png           # 7-variant OOF 비교
│
├── [원본 노트북 — 참고]
│   ├── [Baseline]_등속 외삽... .ipynb
│   ├── PB_0.6822 코드공유.ipynb
│   ├── [LB_0.6+] Neural ODE 기반... .ipynb
│   └── [LB_0.699+] 물리학 기반 추론 모델.ipynb   # v_xy2 원본
│
└── open/                            # 대회 데이터 (.gitignore, 별도 다운로드)
```

---

## 7. 재현 방법

### 환경
- Python 3.10+
- PyTorch (CUDA / MPS 권장; CPU 가능하나 매우 느림)
- numpy, pandas, scikit-learn, lightgbm, scipy

### 데이터
대회 페이지에서 `open/`에 다운로드: `train_all.csv`, `test_all.csv`, `train_labels.csv`, `sample_submission.csv`.

### 실행

```bash
# Option A: 통합 노트북 (권장)
jupyter notebook Final_Submission_PB_0.703.ipynb

# Option B: 단계별 (CPU 기준 총 10-20시간)
# 1) v_xy2 7-variant 학습 (각 1-3시간)
python run_v_xy2.py        # seed=42
python run_v_xy2_s7.py     # seed=7
python run_v_xy2_s17.py    # seed=17
python run_v_xy2_s23.py    # seed=23
python run_v_xy2_s999.py   # seed=999
python run_v_xy2_hp1.py    # sharper hit loss (sh_k=600)
python run_v_xy2_distill.py # self-distillation (α=0.7)

# 2) 보조 멤버 (이미 train_pred/submission CSV 동봉)
# predict_*.py로 재학습 가능, 또는 생략

# 3) 최종 블렌드
python final_when_all_done.py
# → submission_safe_v_xy2_avg7_pure.csv 생성 (별도 swap 스크립트로 생성된 최종)
```

GPU 사용 시 5-10배 빠름.

---

## 8. 핵심 교훈 (다음 대회용)

1. **카테고리 점프**: 점진적 변형으로 정체기면 카테고리 점프 시도. 후처리 탈출 → 새 base 모델 디자인.
2. **손실-지표 정렬**: 표준 손실이 지표와 다르면 surrogate 직접 디자인 (soft-hit).
3. **다양성 합주**: 단일 강한 모델보다 7-variant 평균 (seeds + hp + distill) 이 강함.
4. **순수 swap > L2 search**: 검증된 weights 구조 유지하며 main member만 swap이 transfer 보존.
5. **외부 자원 능동 검색**: SOTA 노트북/Kaggle 적극 활용 (`[LB_0.699+]`가 결정타).

자세한 이론은 [`THEORY_GUIDE.md`](THEORY_GUIDE.md), 점수 진행은 [`SCORE_JOURNEY.md`](SCORE_JOURNEY.md) 참고.

---

## 9. 라이선스

MIT — `LICENSE` 참고.
