# 이번 작업에 사용한 이론 정리 — 다음에 재활용용

PB 0.6738 → 0.7008 (+0.027) 달성 과정에서 사용한 핵심 이론들. 각 항목별로 "언제 쓰나", "공식/직관", "구현 핵심"으로 정리.

---

## A. 손실 함수 이론

### A1. Soft-Hit Loss (미분가능 hit metric surrogate)

**언제 쓰나**: 평가 지표가 hit@radius (0/1)인데 L1/L2로 학습하면 다봉 분포에서 봉 사이 계곡으로 떨어져 다 miss. 지표 자체에 가깝게 학습하고 싶을 때.

**공식**:
```
soft_hit(p, y) = sigmoid(-(||p - y|| - thr) * k)
loss = 1 - soft_hit  (최소화)
```
- `thr`: hit 임계값 (예: 1.3cm, 실제 metric은 1cm지만 surrogate라 약간 큰 게 안정적)
- `k`: 시그모이드 sharpness (~400 — 거리 차이를 빠르게 0/1로 saturate)

**직관**: distance ≤ thr이면 출력 ~1, > thr이면 ~0. k가 클수록 binary에 가까워짐. 학습 후반에 미분 정보를 유지하려면 thr 약간 크게.

**구현**:
```python
def _soft_hit_loss(pred, target, thr=0.013, k=408):
    return (1 - torch.sigmoid(-(torch.norm(pred-target, dim=1) - thr) * k)).mean()
```

### A2. Heteroscedastic NLL (불확실성 모델링)

**언제 쓰나**: 샘플마다 예측 난이도가 다를 때. 모델이 "이 샘플 어렵다"고 표시하면 그 샘플 손실 가중치 낮추는 효과.

**공식**:
```
NLL = 0.5 * (exp(-log_var) * (pred - y)² + log_var)
```
- 모델이 `log_var`도 출력 (각 axis별 별도)
- exp(-log_var)는 precision = 1/variance
- log_var 자체에 페널티 → 항상 큰 variance 출력하면 손해

**구현**:
```python
nll = 0.5 * (torch.exp(-log_var) * (pred - y)**2 + log_var)
loss = main_loss + lambda_nll * nll.mean()
```

### A3. Multi-Loss 결합 (weighted)

**언제 쓰나**: 여러 손실 함수가 보완적일 때.

**공식**: `total = soft_hit + w1·MSE + w2·NLL`
- soft_hit: 지표 직접 최적화
- MSE: gradient 안정성 (soft_hit는 saturate되면 gradient 0)
- NLL: 불확실성 regularization

**튜닝**: 각 w_i는 검증셋에서 grid search. v_xy2는 w_MSE=129, w_NLL=0.05 사용.

---

## B. 아키텍처 이론

### B1. Physics-Informed Neural Network (PINN)

**언제 쓰나**: 도메인 물리 법칙이 알려져 있을 때. 순수 ML보다 데이터 효율 + 일반화 우수.

**원리**: NN이 물리 양(속도, 가속, 각속도, ...)을 예측하도록 명시적 모듈 분리.

v_xy2의 분해:
- `temporal_net` → EMA 계수 α, β
- `omega_net` → 각속도 보정
- `dynamics_net` → 속도/가속 감쇠 계수
- `diffusion_net` → 불확실성

**핵심**: 각 모듈이 명시적 물리 의미. 학습 안정 + 디버깅 용이.

### B2. Frenet Local Frame (motion-aligned coordinates)

**언제 쓰나**: 회전/병진 invariance가 중요한 시계열·궤적 문제.

**구성**:
```
forward (f) = 진행방향 단위벡터
right (r)   = f × world_up (정규화)
up (u)      = r × f
R = [f | r | u]  (3x3 회전행렬)
```

**효과**: world 좌표에서 예측하지 않고 motion-aligned 좌표로 예측 → rotation equivariant, 일반화 ↑.

**구현**: 예측 전 `R^T x` 로 local, 예측 후 `R x` 로 world 환원.

### B3. Rodrigues Rotation (3D 회전 closed-form)

**언제 쓰나**: 3D 벡터를 axis-angle로 회전. 미분 가능. SO(3) 매니폴드 다룰 때.

**공식**: 단위 axis k, 각 θ로 v 회전
```
v_rot = v cosθ + (k × v) sinθ + k(k·v)(1 - cosθ)
```

**v_xy2 활용**: 회전 게이트가 켜진 샘플의 속도 벡터를 EMA로 평활된 후 Rodrigues로 한 번 더 회전. 사케이드(급회전) 명시 모델링.

### B4. EMA (Exponential Moving Average) with learnable α

**언제 쓰나**: 시퀀스에서 노이즈 있는 신호를 평활. 학습 가능한 α면 모델이 데이터에서 최적 평활 강도 학습.

**재귀식**:
```
v_t = α * x_t + (1 - α) * v_{t-1}
```
- α 작으면 강한 평활(과거 가중)
- α 크면 최신 입력 우선

**구현 팁**: `α = sigmoid(raw) * 0.8 + 0.1` 같이 0.1~0.9 범위 제한 (안정성).

### B5. Gating (조건부 활성화)

**언제 쓰나**: 특정 조건에서만 보정/추가 동작이 필요할 때. 항상 적용하면 평소엔 노이즈.

v_xy2 회전 게이트:
```
theta_gate  = sigmoid((theta - 1.087) * 10)        # theta > 1.087일 때 ~1
speed_gate  = sigmoid((speed - 0.034) * 200)       # speed > 0.034일 때 ~1
rotation_gate = theta_gate * speed_gate            # 둘 다 만족할 때만
```

**효과**: 순항 구간은 회전 안 함 (등속 외삽), 사케이드만 회전. regime-specific 모델링.

### B6. Prior-Biased Layer (물리 prior에서 출발)

**언제 쓰나**: 잘 알려진 baseline이 있고 NN이 그 위에 residual만 학습하면 될 때.

**구현**:
```python
class PriorBiasedLinear(nn.Module):
    def __init__(self, in_f, out_f, prior_bias):
        self.linear = nn.Linear(in_f, out_f)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.register_buffer('prior_bias', prior_bias)
    def forward(self, x):
        return self.linear(x) + self.prior_bias    # 초기엔 prior 그대로
```

**효과**: 학습 시작 시 출력 = prior. 학습되면서 점진 보정. 발산 위험 ↓.

### B7. Residual Connection + LayerNorm (안정성)

**언제 쓰나**: 깊은 MLP/CNN. gradient 소실 방지.

**공식**: `h_out = LayerNorm(h + Block(h))`

표준이지만 작은 MLP에서도 효과 큼. v_xy2의 ResBlock 사용.

---

## C. 데이터 증강 이론

### C1. Sliding Window Augmentation (시계열 증폭)

**언제 쓰나**: 시계열 데이터가 적을 때. 같은 시계열의 부분 윈도우들을 별도 샘플로.

**v_xy2 적용**:
- 11점 시퀀스에서 길이 w ∈ [3, 11] 짧은 조각들
- 다중 타겟 (t=4, 5, ..., 10, 12) — 짧은 윈도우로 가까운 미래 예측
- 1 sample → ~50개 학습 페어 (50x 증폭)

**주의**: target leakage 없이 잘라야 함. 윈도우 끝 + horizon이 target.

### C2. Constant Velocity (CV) Padding

**언제 쓰나**: 짧은 윈도우를 고정 길이로 맞춰야 할 때. zero padding은 신호 왜곡.

**공식**: 윈도우 시작 속도 `v0 = pts[1] - pts[0]`로 과거 방향 등속 외삽:
```
pad[n_pad - j] = pts[0] - j * v0,   j = 1, 2, ..., n_pad
```

**효과**: NN 입력 분포가 일관됨. zero padding 대비 hit rate ↑.

### C3. Weighted Sampling (어려운 케이스 oversampling)

**언제 쓰나**: 클래스 불균형 또는 특정 케이스가 모델 성능에 critical일 때.

**v_xy2 적용**: theta_last (마지막 step의 회전각)이 큰 샘플 → 가중치 5배
```python
theta_weights = 1.0 + 4.0 * (theta / 1.0).clamp(0, 1)
sampler = WeightedRandomSampler(theta_weights, ...)
```

**효과**: 급회전 샘플이 학습 batch에서 더 자주 등장 → 어려운 케이스에 모델 집중.

---

## D. 앙상블 이론

### D1. Affine Blending with Negative Weights (음수 weight 앙상블)

**언제 쓰나**: 멤버들 사이 systematic bias가 있을 때. 음수 weight로 빼기.

**공식**: `pred = Σ w_m * pred_m`, `Σ w_m = 1`, **w_m ∈ ℝ** (음수 허용)

**왜 작동하나**: 두 모델 A, B가 둘 다 평균적으로 같은 방향으로 빗나가면 (A+B)/2도 같은 방향. A - 0.5B 같은 affine combination은 그 공유 bias를 제거.

**v_xy2 핵심 weight**:
- `candidates_boundary`: -0.130 (systematic over-shoot 빼기)

**전이 효과**: positive-only blend 전이율 +0.014 → affine blend +0.024 (이 대회 기준).

### D2. Variance Reduction via Multi-Seed Averaging

**언제 쓰나**: NN처럼 학습 결과가 random init/shuffle에 따라 달라질 때.

**원리**: 독립 시드의 예측 평균하면 variance가 1/n로 줄어듦 (이론상). 실제론 모델 출력이 어느정도 correlated라 1/n 미만이지만 여전히 개선.

**v_xy2 적용**: seed 42, seed 7로 학습 → 0.5*(pred_42 + pred_7). OOF 0.6724 → 0.6736 (개별 비교).

### D3. Greedy Forward Selection

**언제 쓰나**: 후보 모델 많을 때 빠르게 좋은 조합 찾기. Powell보다 robust (local minima 덜 걸림).

**알고리즘**:
1. seed = 가장 단일 hit 높은 모델, weight 1
2. 매 step: 모든 후보×weight에서 hit 가장 많이 올리는 (member, weight) 선택, 가중치 추가
3. 더 못 올리면 종료

**장점**: 결정론적, 해석 쉬움, baseline에서 어디로 갈지 명확.

### D4. Powell Optimization (derivative-free, non-smooth OK)

**언제 쓰나**: 손실 함수가 미분 불가/비연속 (예: hit metric은 indicator함수, 미분 0). 정수 weight 안 됨.

**원리**: line search를 conjugate direction으로 반복. gradient 없이도 작동.

**구현**: `scipy.optimize.minimize(neg_hit, w0, method='Powell')`

**v_xy2 활용**: greedy 결과를 init으로 Powell이 미세 조정. greedy 0.6650 → Powell 0.6772.

### D5. L2-Regularized Search (anchor 주변에서 미세 조정)

**언제 쓰나**: 검증된 좋은 해(anchor)가 있고 그 주변에서 약간 더 짜내고 싶을 때. 너무 멀리 가면 overfit.

**손실**: `L = -hit(w) + λ * ||w - w_anchor||²`

**λ 튜닝**:
- λ 작음: 자유롭게 search → overfit 위험
- λ 큼: anchor 근처만 → 변화 없음
- 보통 0.05 ~ 1.0 범위 그리드

**효과**: 이번 대회에서 OOF +0.0004 / +0.0006씩 점진 상승 + PB 전이율 유지.

### D6. Conservative weights = higher transfer

**경험칙 (이번 대회 데이터)**:
- 공격적 affine (큰 magnitude weights): OOF↑ 그러나 전이율↓
- 보수적 weights (작은 magnitude, anchor 근처): OOF 약간 낮지만 전이율 높음

**가설**: 큰 weights = OOF fold-specific noise에 overfit. 작은 weights = shared bias만 잡고 noise에 둔감.

**적용**: 마지막 제출은 보수적 변형 선택. 이번 대회에서 PB +0.0006 차이.

---

## E. 학습 최적화 이론

### E1. AdamW + Cosine Schedule + Snapshot

**표준 NN 학습 설정**:
- AdamW: weight decay가 진짜 weight decay로 작동 (Adam의 L2와 다름)
- Cosine annealing: lr 부드럽게 감소
- Snapshot at val best: 각 epoch의 val hit 추적, 최고 시점의 state 저장

### E2. Gradient Clipping

**언제**: 학습 불안정 (loss spike, NaN).
**공식**: `||grad||_2 > c 면 grad * c / ||grad||`. 보통 c=1.0.

### E3. Cross-Validation (5-fold)

**왜 OOF**: train fit 그대로 보면 과적합. CV의 평균 val 성능 = unbiased 추정.
**주의**: random_state 고정 → 재현 가능 + 멤버 간 비교 가능.

### E4. Multi-Task Learning (보조 손실)

**언제**: 메인 타깃과 관련된 보조 타깃이 있을 때.

**v_xy2 적용**: 메인 타깃 t=+80ms 외에 t=+40ms, +20ms 등 중간 시점들 동시 학습. 짧은 미래는 쉽고 noise robustness를 강화.

**손실**: `L = L_main + Σ w_aux * L_aux`

---

## F. 일반적 ML 경험칙 (이번 대회 검증)

### F1. OOF/PB transfer rate를 항상 모니터링

**왜**: OOF가 올라도 PB는 안 따라올 수 있음 (overfit OOF). 전이율 자체가 모델 quality 지표.

**기록**: 매 제출마다 (OOF, PB, transfer = PB - OOF) 표로 누적.

### F2. 단일 강한 모델 > 약한 모델들의 합

**v_xy2 단일 OOF 0.6724** > 기존 시계열 NN 5개 합친 것보다 훨씬 강함. **하나의 잘 디자인된 모델이 결정적.**

### F3. 다양한 inductive bias가 진짜 다양성

비슷한 모델 100개 → 앙상블 saturated. 완전 다른 구조 1개 추가 → 큰 점프. (v_xy2 도입에서 PB +0.0168 점프가 증거).

### F4. Submission 신중 사용 — 사전 OOF로 후보 좁히기

제출 횟수 제한 있을 때, OOF로 top-3 추리고 그중 한두 개만 제출. 매번 다른 weight 변형 제출은 낭비.

### F5. Leak 의심 시 distillation 시도

posthoc_bins (OOF 0.67) 같은 의심 모델이 있으면 LGBM으로 distill 시도. distill 실패하면 leak 확정 → 제외.

---

## 사용 우선순위 (다음 작업 때)

1. **먼저**: OOF 5-fold로 baseline 모델 학습 + 평가
2. **그 다음**: 도메인 물리/구조 정보를 NN에 인코딩 (PINN 패턴)
3. **그 다음**: Soft-loss로 metric 직접 최적화
4. **그 다음**: Multi-seed로 variance 줄이기
5. **마지막**: Affine blending (음수 허용) + L2 regularization으로 미세 조정
6. **항상**: 제출마다 OOF/PB transfer rate 기록 + 보수적 weight 우선

---

## 참고: 이번에 안 통한 것들 (반복 금지)

- 시계열 SOTA (TimesNet, PatchTST, TCN): bare-bones < 표준 boost 적용 후 ↓ (FFT batch-global이 augmentation과 충돌)
- LGBM stack 위에 추가 LGBM stack: 노이즈만 더함
- 시도 횟수 많은 Powell + 너무 큰 perturbation: OOF는 올라도 PB ↓
- Regime calibration / kNN smoothing: best 모델이 이미 잘 calibrated, 추가 보정으로 망침
- GT retrieval 가져와도 selection 못함 (aleatoric 한계)
