# 🦟 모기 비행 궤적 예측 — Final Submission (PB 0.7008)

> 과거 모기 비행 궤적 데이터로부터 미래 위치를 예측하는 AI 모델
> [데이콘 대회 페이지](https://dacon.io/competitions/official/236716/overview/description)

![PB 점수 진행](score_journey_pb.png)

> Baseline 0.6738에서 **0.7008까지 +0.0270 상승**. v_xy2 (LB 0.699+ 물리학 노트북) 도입에서 수직 상승.

---

## 1. 대회 배경

LiDAR 기반 공중 표적 탐지 시스템은 센서 측정과 레이저 발사 사이에 **80ms 고정 지연**이 발생합니다. 이 시간 동안 모기는 다른 위치로 이동하므로, 정확한 명중을 위해 **80ms 후의 위치를 미리 예측**해야 합니다.

### 문제 정의
- **입력**: 과거 400ms 동안 40ms 간격 11개 시점 3D 좌표 (`-400ms ~ 0ms`)
- **출력**: 미래 +80ms 시점 3D 좌표 (x, y, z)
- **평가**: R-Hit@1cm — 예측-실제 거리 ≤ 0.01m이면 1점, 평균 적중률이 최종 점수

```python
def r_hit(pred, true):
    return (np.linalg.norm(pred - true, axis=-1) <= 0.01).mean()
```

---

## 2. 최종 성적

| | 점수 |
|---|---|
| **Public Score (PB)** | **0.7008** |
| Baseline 단일 모델 | 0.6738 (+0.0270 개선) |
| 최종 OOF | 0.6767 |
| OOF→PB 전이율 | +0.0241 |

**제출 파일**: `submission_safe_powell.csv`

---

## 3. 접근 방식

### 3-1. 핵심 모델: v_xy2 (HyperPhysics_xy2)

**물리 정보 인코딩 NN** (PINN, Physics-Informed Neural Network) — 모기 비행 동역학을 NN 모듈로 명시적 인코딩.

핵심 구성:
- **24-dim 물리 feature** (Frenet local frame에서 속도/가속/jerk + theta dynamics)
- **회전 게이트**: `theta > 1.087 AND speed > 0.034`일 때만 Rodrigues 회전 적용 → 사케이드만 모델링
- **EMA 속도/가속 평활**: 학습 가능 α, β
- **Sliding window augmentation**: w∈[3,11] + 등속 외삽 padding으로 데이터 50배 증폭
- **theta-weighted oversampling**: 급회전 샘플 5배 가중치

**단일 모델 PB**: 0.6982 (multi-seed 평균)

### 3-2. 최종 블렌드: safe_powell

12개 멤버의 **Powell affine 최적화 블렌드** (음수 weight 허용).

| 멤버 | weight | 역할 |
|---|---|---|
| v_xy2_avg | +0.682 | 메인 신호 (seed 42 + seed 7 평균) |
| candidates_boundary | **-0.130** | systematic bias 빼기 |
| best (c15_c15) | +0.123 | baseline 보강 |
| v_xy2_s7, v_xy2 | +0.106, +0.082 | variance 감소 |
| boundary 변형 5개 | +미세 | 다양성 |

---

## 4. 적용한 핵심 이론

### 🎯 A. Soft-Hit Loss (지표 직접 최적화)

평가 지표가 0/1 hit@1cm인데 L1/L2로 학습하면 다봉 분포에서 봉 사이 계곡으로 떨어져 다 miss. 지표의 **미분가능 surrogate** 디자인:

```python
soft_hit = sigmoid(-(distance - thr) * k)   # k=408, thr=1.3cm
loss = 1 - soft_hit
```

**효과**: distance ≤ thr이면 출력 ~1, 그 외 ~0. 손실이 지표를 직접 따라감.

### 🎯 B. PINN — 도메인 물리를 NN 모듈에 인코딩

순수 ML 모델 대신, 알려진 물리 양(속도, 가속, 각속도)을 NN 모듈로 분리:
- `temporal_net` → EMA 계수
- `omega_net` → 각속도 보정
- `dynamics_net` → 감쇠 계수

**왜 작동**: 각 모듈이 명시적 의미를 가져 일반화 + 데이터 효율 ↑.

### 🎯 C. Frenet Local Frame + Rodrigues Rotation

진행 방향 기준 local 좌표계로 회전 equivariant 보장:
```
R = [forward | right | up]
local = R^T · world
```
회전은 axis-angle Rodrigues 공식:
```
v_rot = v cosθ + (k × v) sinθ + k(k·v)(1 - cosθ)
```

**효과**: world 좌표 의존성 제거. 모든 환경에 일반화.

### 🎯 D. Affine Blending with Negative Weights

여러 멤버 사이 **systematic bias**를 음수 weight로 제거:
```
pred = Σ w_m · pred_m,   Σw_m = 1,   w_m ∈ ℝ (음수 허용)
```

**왜 작동**: 두 모델이 같은 방향으로 빗나가면 `(A - 0.5B)`가 그 공유 bias를 제거. `candidates_boundary`에 -0.13으로 핵심 보정.

**전이율 비교** (이번 대회):
- positive-only greedy blend: +0.014
- affine + 음수: +0.024 (1.7배)

![전이율 막대](score_journey_transfer.png)

> 카테고리별 OOF→PB 전이율. **v_xy2 계열이 평균 +0.0233**으로 가장 높음 (greedy +0.014의 1.7배). 음수 weight affine이 systematic bias를 제거해 전이율 상승.

### 🎯 E. Conservative Weight = Higher Transfer

**경험칙**: 공격적 affine (큰 magnitude weights) = OOF↑ 그러나 PB 전이율↓. 보수적 weights는 OOF 약간 낮지만 전이율 ↑.

**가설**: 큰 weights는 OOF fold-specific noise에 overfit. 작은 weights는 shared bias만 잡고 노이즈에 둔감.

---

## 5. 점수 진행

| 시기 | 접근 | OOF | PB | 전이율 |
|---|---|---|---|---|
| 시작 | best (c15_c15) | 0.6619 | 0.6738 | +0.012 |
| greedy 계열 | weighted blending | ~0.665 | ~0.678 | +0.014 |
| Powell affine | 음수 weight 도입 | ~0.668 | ~0.685 | +0.017 |
| **v_xy2 도입** | **PINN, soft-hit loss** | **0.6724** | **0.6982** | **+0.026** |
| 최종 (safe_powell) | v_xy2 + 보수적 블렌드 | 0.6767 | **0.7008** | +0.024 |

![OOF vs PB 산점도](score_journey_oof_pb.png)

> OOF↔PB 관계. 대각선 점선은 +0.020, +0.025 전이율 기준선. v_xy2 도입 후(붉은 점) OOF·PB 둘 다 우상단으로 점프. 1등 0.7022 (붉은 가로선)까지 -0.0014.

자세한 분석은 [`SCORE_JOURNEY.md`](SCORE_JOURNEY.md) 참고.

---

## 6. 프로젝트 구조

```
.
├── README.md, LICENSE
├── SCORE_JOURNEY.md             # 점수 진행 분석 + 시각화
├── THEORY_GUIDE.md              # 적용한 이론 전체 정리
├── Final_Submission_PB_0.7008.ipynb   # 통합 제출 노트북
│
├── [v_xy2 학습]
│   ├── run_v_xy2.py             # seed=42 학습
│   ├── run_v_xy2_s7.py          # seed=7 학습
│
├── [기존 boundary/stack 파이프라인]
│   ├── predict_candidates.py             # 27 물리 후보 + AttnGRU selector
│   ├── predict_candidates_boundary.py    # boundary 보정 MLP
│   ├── predict_candidates_v9/v10/...py   # boundary 변형들
│   ├── predict_boundary_disagree.py      # disagreement 보정
│   ├── predict_stack.py, predict_stack_gt2.py  # LGBM stacking
│   ├── predict_protoselect.py
│
├── [최종 블렌드]
│   └── last_shot.py             # Powell affine + safe_powell 생성
│
├── [유틸]
│   ├── utils_nn.py, utils_enriched.py
│   ├── merge_data.py, eda.py
│   ├── cleanup.py, score_journey.py, build_notebook.py
│
├── [예측 결과 CSV] (12 멤버 + 최종)
│   ├── train_pred_v_xy2.csv, submission_v_xy2.csv
│   ├── ... (v_xy2_s7, v_xy2_avg, best, candidates_boundary*, stack_gt2 등)
│   └── submission_safe_powell.csv         # ★ 최종 제출
│
├── [시각화]
│   ├── score_journey_pb.png
│   ├── score_journey_oof_pb.png
│   ├── score_journey_transfer.png
│
├── [원본 노트북 — 참고]
│   ├── [Baseline]_등속 외삽... .ipynb
│   ├── PB_0.6822 코드공유.ipynb
│   ├── [LB_0.6+] Neural ODE 기반... .ipynb
│   └── [LB_0.699+] 물리학 기반 추론 모델.ipynb   # v_xy2 원본
│
└── open/                        # 대회 데이터 (.gitignore, 별도 다운로드)
    ├── train_all.csv, test_all.csv, train_labels.csv
    └── sample_submission.csv
```

---

## 7. 재현 방법

### 환경
- Python 3.10+
- PyTorch (CUDA 또는 MPS 권장; CPU 가능하나 느림)
- numpy, pandas, scikit-learn, lightgbm, scipy

### 데이터 준비
대회 페이지에서 다운로드 후 `open/` 폴더에 배치:
- `open/train_all.csv`, `open/test_all.csv`, `open/train_labels.csv`, `open/sample_submission.csv`

### 실행

```bash
# Option A: 전체 통합 노트북 (권장)
jupyter notebook Final_Submission_PB_0.7008.ipynb

# Option B: 단계별 스크립트
# 1) v_xy2 학습 (2 seeds)
python run_v_xy2.py        # seed=42 → train_pred_v_xy2.csv, submission_v_xy2.csv
python run_v_xy2_s7.py     # seed=7  → train_pred_v_xy2_s7.csv, ...

# 2) (선택) 보조 멤버 재학습 — 이미 CSV 동봉됨
python predict_candidates.py            # candidates_v2
python predict_candidates_boundary.py   # boundary 보정
python predict_candidates_v9.py, v10.py # 변형들
python predict_boundary_disagree.py     # disagreement
python predict_stack_gt2.py             # LGBM stack

# 3) 최종 블렌드
python last_shot.py        # submission_safe_powell.csv 생성
```

### 학습 시간 (CPU 기준)
- v_xy2 (5-fold × 25 epoch): 1~3시간
- v_xy2_s7: 1~3시간
- 보조 멤버 학습: 각 30분~1시간
- 최종 블렌드: 1분

GPU(CUDA/MPS) 사용 시 5~10배 빠름.

---

## 8. 외부 자원

본 솔루션의 v_xy2 모델은 다음 공개 노트북을 기반으로 합니다:
- **`[LB_0.699+] 물리학 기반 추론 모델.ipynb`** (대회 공개 노트북)

자세한 이론 배경은 [`THEORY_GUIDE.md`](THEORY_GUIDE.md) 참고.

---

## 9. 라이선스

MIT — 상세는 `LICENSE` 참고.
