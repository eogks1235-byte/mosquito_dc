# 점수 진행 기록 — 2일 총력전 (2026-05-30 ~ 2026-05-31)

**최종 PB 0.7030** (baseline 0.6738 → **+0.0292**, 1등 0.7033까지 gap -0.0003)

시각화: `score_journey_pb.png`, `score_journey_oof_pb.png`, `score_journey_transfer.png`, `v_xy2_variants.png`

---

## 1. PB 진행 한눈에

![PB 진행](score_journey_pb.png)

| 시기 | 카테고리 | OOF | PB | 전이율 |
|---|---|---|---|---|
| 시작 | best (c15_c15) | 0.6619 | 0.6738 | +0.0119 |
| Day 1 초반 | greedy 계열 | ~0.665 | 0.677~0.679 | +0.014 |
| Day 1 중반 | Powell affine + 음수 | ~0.668 | 0.681~0.685 | +0.016 |
| **Day 1 후반: v_xy2 도입** | **PINN** | **0.6724** | **0.6982** | **+0.026** |
| Day 1 끝 (safe_powell) | v_xy2 + 보수 blend | 0.6767 | 0.7008 | +0.0241 |
| Day 2: 4-seed avg | safe + v_xy2_avg4 swap | 0.6767 | 0.7018 | +0.0251 |
| Day 2: 멀티 변형 | middle / push / L2 | 0.679~0.681 | 0.7012~0.7018 | +0.022 |
| **Day 2: 7-variant swap** | **safe + v_xy2_avg7 pure** | **0.6787** | **0.7030** | **+0.0243** |

**핵심 점프**:
- **Day 1: 0.6814 → 0.6982** (v_xy2 도입, +0.0168)
- **Day 2: 0.7018 → 0.7030** (7-variant swap, +0.0012)

---

## 2. Day 1: v_xy2 도입의 결정적 한 방

### 정체기 (PB 0.68)

기존 파이프라인:
1. 27 물리 후보뱅크 + AttnGRU selector
2. LGBM stacking
3. boundary 보정 MLP
4. Powell affine 블렌딩

**한계**: 모든 모델이 비슷한 inductive bias → 앙상블 saturated. PB 0.68 천장.

### v_xy2 (HyperPhysics_xy2) 도입

**`[LB_0.699+] 물리학 기반 추론 모델.ipynb`** 발견 + 적용.

핵심 차이:
| 측면 | 기존 모델 | v_xy2 |
|---|---|---|
| 손실 | L1 / L2 | **Soft-hit loss** (1cm 시그모이드 surrogate) |
| 입력 | 11점 raw | **24-dim Frenet local 물리 feature** |
| 회전 | 항상 | **회전 게이트** (theta>1.087 AND speed>0.034일 때만) |
| 미래 외삽 | 선형 | **Rodrigues 회전 + EMA 속도 감쇠** |
| 데이터 | 11점 고정 | **Sliding window** (w∈[3,11], 등속 padding) |
| 어려운 케이스 | 균등 | **theta 5x oversample** |

**결과**: 단독 OOF 0.6724 → PB 0.6982 (+0.0168)

---

## 3. Day 2: 7-variant 앙상블

### v_xy2 7-variant 학습

![v_xy2 7-variant](v_xy2_variants.png)

| variant | 차이 | OOF |
|---|---|---|
| v_xy2 (seed=42) | 기본 | 0.6724 |
| v_xy2_s7 | seed=7 | 0.6736 |
| v_xy2_s17 | seed=17 | **0.6747** |
| v_xy2_s23 | seed=23 | 0.6731 |
| v_xy2_s999 | seed=999 | 0.6734 |
| **v_xy2_hp1** | sh_k=600, sh_thr=0.0105 (sharper) | **0.6754** (단독 최고) |
| **v_xy2_distill** | α=0.7 self-distillation | 0.6749 |

핵심: 각 variant가 다른 에러 패턴 → 평균(`v_xy2_avg7`) variance 감소

### Self-Distillation 효과

**원리**: 앙상블 OOF를 soft target으로 단일 v_xy2 학습
```
target = α × Y + (1-α) × ensemble_OOF,   α=0.7
```

**결과**: distill 단독 OOF **0.6749** — 5개 시드보다 강함. 앙상블 지식이 단일 모델에 압축됨.

### 핵심 발견: 순수 swap > L2 Powell search

| 시도 | OOF | \|w\| | PB | transfer |
|---|---|---|---|---|
| safe_powell (Day 1 끝) | 0.6754 | 1.319 | 0.7008 | +0.0254 |
| safe + v_xy2_avg4 swap | 0.6767 | 1.319 | 0.7018 | +0.0251 |
| middle (L2 search) | 0.6792 | 1.18 | 0.7012 | +0.0220 |
| push (더 공격 Powell) | 0.6801 | 1.50 | 0.7014 | +0.0213 |
| final_morning_v1 (L2) | 0.6796 | 1.246 | 0.7018 | +0.0222 (overfit!) |
| **safe + v_xy2_avg7 swap (최종)** | **0.6787** | **1.319 (동일)** | **0.7030** | **+0.0243** |

**교훈**:
- L2 search로 OOF +0.003 짜내도 PB transfer 떨어짐 (OOF overfit)
- **검증된 weights 구조 유지 + main member만 swap**이 transfer 보존

---

## 4. 전이율 분석

![전이율 막대](score_journey_transfer.png)

카테고리별 평균 전이율:
- greedy: +0.0138
- Powell affine: +0.0162
- v_xy2 도입: +0.0233
- ensemble (Day 2): +0.0220

**전이율은 |w| 작을수록 + 단순 swap일수록 높음.** 공격적 weights로 OOF 짜낸 변형들은 transfer 떨어지는 패턴.

![OOF vs PB](score_journey_oof_pb.png)

대각선은 transfer +0.020 / +0.025 기준선. v_xy2 + 보수적 ensemble이 가장 위쪽.

---

## 5. 5가지 핵심 교훈 (다음 대회용)

### 1. 카테고리 점프

점진적 변형(후처리, 가중치 튜닝)이 정체기면 = **새 카테고리 시도 신호**.

이번 대회: Day 1 정체기에 후처리만 짜내다가, **v_xy2 (다른 카테고리 = PINN)** 도입에서 0.6814 → 0.6982 한 방.

### 2. 손실-지표 정렬 + sharper 변형

평가 지표 0/1 (hit@1cm) → L1/L2 학습은 평균 추정 → 다봉에서 계곡 함정.

**Soft-hit loss**: `sigmoid(-(d - thr) * k)`
- 원본: thr=1.3cm, k=408
- **hp1: thr=1.05cm, k=600** (1cm에 더 가까이, 더 sharp) → OOF 단독 최고

### 3. 다양성 합주 (multi-variant)

5 seeds + 1 hp tuning + 1 distillation = 7-variant. 각 다른 에러 패턴 → 평균(`v_xy2_avg7`) variance 감소.

### 4. Self-Distillation으로 앙상블 지식 압축

앙상블 OOF를 soft target → 단일 모델이 앙상블 지식 흡수.
이번 대회: α=0.7 → distill 단독 OOF 0.6749 (단일 최고권).

### 5. 순수 멤버 swap > L2 search

**transfer rate 보존**이 PB 상승의 핵심.
- L2 search → OOF overfit, transfer 떨어짐
- 검증된 weights 구조 유지 + main member만 swap → transfer 그대로

이번 대회 최종 한 방: `safe_powell` weights에서 `v_xy2_avg4 → v_xy2_avg7` 1:1 swap.
|w|=1.319 그대로 유지 → PB 0.7018 → 0.7030.

---

## 6. 마무리

**총 PB 상승: +0.0292** (baseline 0.6738 → 0.7030)
**1등 0.7033까지 gap: -0.0003**

거의 잡았지만 한 끗 차이. 시간이 조금 더 있었다면:
- v_xy2 시드 1-2개 추가 → variance 추가 감소
- sh_k 값 sweep 더 진행 → 더 좋은 hyperparameter 발견
- 다른 hp1 variant (sh_thr 변형 등) 추가

그래도 이번 대회에서 발견한 **5가지 핵심 교훈은 `THEORY_GUIDE.md`와 메모리에 영구 저장됨** → 다음 대회 더 좋은 출발 가능.
