# 모기 대회 점수 진행 기록 (2026-05-30 세션)

**최종 PB 0.7008** (baseline 0.6738 → **+0.0270**, 1등 0.7022 대비 -0.0014)

시각화: `score_journey_pb.png`, `score_journey_oof_pb.png`, `score_journey_transfer.png`

---

## 1. 점수 변화 한눈에

| 시기 | 접근 | OOF | PB | 전이율 |
|---|---|---|---|---|
| 시작 | best (c15_c15) | 0.6619 | 0.6738 | +0.0119 |
| 1단계 | greedy 블렌딩 | ~0.665 | 0.677~0.679 | +0.014 평균 |
| 2단계 | Powell affine + 음수 weight | ~0.668 | 0.681~0.685 | +0.016 평균 |
| 3단계 | L2 iterate | 0.668~0.669 | 0.681~0.688 | 변동 |
| **4단계** | **v_xy2 도입** | **0.672~0.680** | **0.698~0.701** | **+0.023 평균** |

**핵심 점프**: 0.6814 → **0.6982** (단일 v_xy2 한 방에 +0.0168)

---

## 2. 이전 vs 이후 — 무엇이 달랐나

### 이전 (PB 0.68 정체기)

기존 파이프라인:
1. **27 물리 후보뱅크**: 손으로 설계한 Frenet/jerk 외삽 (CA 위에 par/perp/jerk 계수 다양화)
2. **AttnGRU selector**: 27 후보 중 softmax weighted blend
3. **LGBM stacking**: 여러 모델 OOF 위에 메타러너
4. **Boundary correction MLP**: 1cm 경계 근처 미세 보정 (cap 6mm, Frenet local)
5. **Greedy / Powell affine 블렌딩**: 여러 모델 가중평균 (음수 weight 포함)

**한계**: 모든 모델이 비슷한 inductive bias (물리 외삽 + 선형 보정) → 앙상블이 saturated. OOF 0.66~0.67, PB 0.68 천장.

### 이후 (PB 0.70 돌파)

추가된 것: **v_xy2 (HyperPhysics_xy2)** — `[LB_0.699+] 물리학 기반 추론 모델.ipynb`에서 가져온 **물리 정보 인코딩 NN**.

**v_xy2가 기존 모델과 근본적으로 다른 점:**

| 측면 | 기존 모델 | v_xy2 |
|---|---|---|
| 손실 | L1 / L2 거리 | **Soft-hit loss** (1.3cm 시그모이드 surrogate) ← 지표 직접 최적화 |
| 입력 표현 | 11점 raw 좌표 | **24-dim 물리 feature** (Frenet local 속도/가속/jerk + theta dynamics) |
| 회전 | 항상 적용 | **회전 게이트** (theta>1.087 AND speed>0.034일 때만 = 사케이드만) |
| 미래 외삽 | 선형 (CA, jerk) | **Rodrigues 회전 + EMA 속도 감쇠** (학습 가능한 α, β) |
| 데이터 | 11점 고정 | **슬라이딩 윈도우 증강** (w∈[3,11], 등속 외삽 padding) |
| 어려운 케이스 | 균등 | **theta 5배 oversample** (급회전 강조) |
| 불확실성 | 점 추정 | **NLL with log_var** (가우시안 헤테로스케다스틱) |
| 초기화 | 랜덤 | **Prior-biased layer** (출력이 물리 prior에서 출발) |
| Multi-task | 단일 (+80ms만) | **t=4..10, 12 모두** supervision (다중 타임스텝) |

---

## 3. 왜 v_xy2가 점수를 수직상승시켰나 — 이론

### 이론 1: 새로운 inductive bias = 진짜 다양성

기존 27 물리후보 + boundary MLP는 모두 **선형 Taylor 외삽 + 선형 보정** 패턴. v_xy2는 **회전 게이트 + EMA + Rodrigues 비선형 동역학**으로 완전히 다른 구조. 앙상블에 진짜 새 정보를 추가 → blend 전체 ceiling 상승.

### 이론 2: 지표 직접 최적화

기존 모델은 L1/L2 → 가능성 분포의 **평균**(다봉이면 봉 사이 계곡으로 떨어짐). v_xy2의 soft-hit loss는 **1cm 공 안의 확률**을 직접 최대화 → 모드(densest mode)로 commit. 한 점 commit이 metric의 핵심.

### 이론 3: 사케이드 vs 순항 분리

`rotation_gate = sigmoid((theta-1.087)*10) * sigmoid((speed-0.034)*200)` — 큰 회전 + 충분한 속도일 때만 rotation 적용. **사케이드(saccadic turn)를 명시적으로 모델링**해서, 순항 구간은 거의 등속/등가속, 사케이드 구간은 회전 보정. 우리 보정기(disagreement MLP)가 못 잡은 regime-specific 신호를 잡음.

### 이론 4: 데이터 증강 (10x 효과)

슬라이딩 윈도우 w∈[3,11]로 짧은 조각도 학습. 빠진 부분은 **시작 속도로 등속 역외삽 padding**. 다중 target (t=4,5,...,10,12) → 1 sample이 ~8개 학습 페어. 10000 sample이 ~50만 페어로 증폭. CPU에서도 다양한 motion pattern 학습 가능.

### 이론 5: 다중 시드 평균 (variance 감소)

v_xy2 단독 OOF 0.6724. v_xy2_s7 (seed 7) OOF 0.6736. 평균 → variance 감소, 일관성 증가. blend의 핵심 멤버로 사용.

---

## 4. 최종 블렌드 (safe_powell) 구성

`submission_safe_powell.csv` (OOF 0.6767, PB 0.7008)

| 멤버 | weight | 역할 |
|---|---|---|
| v_xy2_avg | **+0.682** | 지배적 (메인 신호) |
| candidates_boundary | **-0.130** | systematic bias 빼기 |
| best (c15_c15) | +0.123 | 보수적 boundary 보정 |
| v_xy2_s7 | +0.106 | variance 줄이기 |
| v_xy2 | +0.082 | variance 줄이기 |
| candidates_boundary_heavyaug | +0.043 | 다양성 |
| candidates_boundary_v10 | +0.037 | 다양성 |
| stack_gt2 | -0.024 | (외부 GT 정보, 작은 weight) |
| boundary_disagree_softhit | +0.024 | 미세 조정 |
| candidates_boundary_stack_c15 | +0.024 | 미세 조정 |

**핵심 패턴**: v_xy2 계열 75% + 음수 weight로 systematic boundary 보정. **보수적 weights**가 공격적 Powell보다 PB 전이가 훨씬 좋음 (보수 +0.024 vs 공격 +0.020).

---

## 5. 더 끌어올릴 길 (다음 시도 거리)

1. **v_xy2 더 많은 seed 평균** (현재 2개 → 5+개) — variance 추가 감소 +0.001~0.002
2. **v_xy2 하이퍼파라미터 튜닝**: theta_thr, speed_thr, sh_thr/sh_k 변동
3. **v_xy2를 더 긴 epoch 학습** (25 → 50+) — 수렴 완전화
4. **GPU 학습**: 더 큰 모델, 더 다양한 fold 분할
5. **Multi-architecture**: v_xy2 + 다른 물리 정보 NN (예: Neural ODE 노트북 응용)
6. **Boundary 보정을 v_xy2 출력 위에 학습** — 잔차 미세 보정 layer

---

## 6. 코드 정리

`cleanup.py` 실행 완료. 남은 핵심 파일:

**스크립트 (15개):**
- `last_shot.py` — 최종 blend 생성
- `cleanup.py`, `score_journey.py` — 정리/분석
- `run_v_xy2.py`, `run_v_xy2_s7.py` — v_xy2 학습 (multi-seed)
- `utils_nn.py`, `utils_enriched.py` — 공통 유틸
- `predict_candidates.py`, `predict_candidates_boundary.py` — 기존 boundary 파이프라인
- `predict_candidates_v9/v10/v10_full/heavyaug/protoselect.py` — boundary 변형 멤버
- `predict_stack.py`, `predict_stack_gt2.py` — stacking
- `predict_boundary_disagree.py` — disagreement 보정
- `merge_data.py`, `eda.py` — 데이터 처리

**CSV (25개):** 12 멤버 train_pred + submission + 최종 safe_powell

**노트북 (4개):** Baseline, PB_0.6822 공유, Neural ODE, **v_xy2 (LB 0.699+)**

**아카이브 (`archive/`):** 실험 실패 스크립트, leak 검사, 시도된 변형, TimesNet/PatchTST/TCN/GT-NN, regime calib, kNN smooth, 이전 iter 변형 등 모두 보존됨 (필요시 복원 가능)
