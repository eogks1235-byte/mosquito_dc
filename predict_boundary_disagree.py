"""
predict_boundary_disagree.py — ③ 변환가능 14.3%를 노리는 지도학습 보정기.

best 예측(candidates_boundary_stack_c15, OOF 0.661) 위에 3D 보정 delta를 학습.
기존 boundary MLP가 '못 본' 두 정보를 넣는다:
  1) 모델 불일치(disagreement): 강한 모델들이 base에서 어디로 갈리는지 (Frenet local offset)
  2) near-miss 밴드 집중 가중 + 더 큰 cap

selection/density 재조준은 실패 -> 여기선 truth로 지도학습한 보정(regression of correction).
Frenet local frame(t,n,b)에서 보정 (motion-aligned 일반화).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import KFold

from utils_nn import DEVICE, DATA_DIR, ROOT, load_xyz, hit_rate
from predict_candidates import make_candidates, sequence_summary
from predict_candidates_boundary import local_frame

R = 0.01
EPS = 1e-9
N_FOLDS = 5
SEEDS = [42, 1234]
EPOCHS = 90
BATCH = 256
LR = 8e-4
WD = 1e-4
CAP_MM = 14.0
print(f"[device] {DEVICE}")

BASE = "candidates_boundary_stack_c15"
DISAGREE = ["stack", "candidates_v2", "candidates_v6", "lgbm_v2",
            "mixer", "transformer", "specialist_jerk", "multistep"]


def load_one(name, ids, kind):
    fn = f"train_pred_{name}.csv" if kind == "train" else f"submission_{name}.csv"
    p = ROOT / fn
    if not p.exists():
        return None
    df = pd.read_csv(p).set_index("id")
    try:
        a = df.loc[ids][["x", "y", "z"]].to_numpy().astype(np.float64)
    except KeyError:
        return None
    return None if np.isnan(a).any() else a


def to_local(vecs, t, n, b):
    par = (vecs * t[:, None, :]).sum(-1, keepdims=True)
    nor = (vecs * n[:, None, :]).sum(-1, keepdims=True)
    bn = (vecs * b[:, None, :]).sum(-1, keepdims=True)
    return np.concatenate([par, nor, bn], -1)


def build_feats(base, models, cands, t, n, b, seq):
    N = base.shape[0]
    mo = to_local(models - base[:, None, :], t, n, b)        # (N,Mm,3) 불일치
    co = to_local(cands - base[:, None, :], t, n, b)         # (N,K,3)
    cdist = np.linalg.norm(cands - base[:, None, :], axis=-1)
    return np.concatenate([
        mo.reshape(N, -1),                                   # 각 모델 offset (NEW)
        mo.mean(1), mo.std(1),                               # 컨센서스 + 분산
        co.mean(1), co.std(1), np.abs(co).max(1),
        cdist.mean(1, keepdims=True), cdist.std(1, keepdims=True),
        seq,
    ], axis=1).astype(np.float32)


class Corrector(nn.Module):
    def __init__(self, fdim, hidden=128, dropout=0.15, cap_mm=CAP_MM):
        super().__init__()
        self.cap = cap_mm / 1000.0
        self.b1 = nn.Sequential(nn.LayerNorm(fdim), nn.Linear(fdim, hidden), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.b2 = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.head = nn.Linear(hidden, 3)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.b1(x); h = h + self.b2(h)
        return self.cap * torch.tanh(self.head(h))


def nearmiss_weight_t(err):
    boundary = torch.exp(-((err - R) / 0.004) ** 2)
    band = ((err > R) & (err <= 0.02)).float()
    return 1.0 + 4.0 * boundary + 2.0 * band


def soft_hit(err, tau=0.0025):
    return torch.sigmoid((R - err) / tau)


def local_to_world_t(dloc, tl, nl, bl):
    return dloc[..., 0:1] * tl + dloc[..., 1:2] * nl + dloc[..., 2:3] * bl


def predict_delta(model, feat, t, n, b):
    model.eval()
    with torch.no_grad():
        dl = model(torch.from_numpy(feat).to(DEVICE))
        tl = torch.from_numpy(t).to(DEVICE); nl = torch.from_numpy(n).to(DEVICE); bl = torch.from_numpy(b).to(DEVICE)
        dw = local_to_world_t(dl, tl, nl, bl)
    return dw.cpu().numpy()


def run(loss_mode):
    train_ids, train_xyz = load_xyz(DATA_DIR / "train_all.csv")
    test_ids, test_xyz = load_xyz(DATA_DIR / "test_all.csv")
    labels = pd.read_csv(DATA_DIR / "train_labels.csv").set_index("id")
    Y = labels.loc[train_ids][["x", "y", "z"]].to_numpy().astype(np.float64)

    base_tr = load_one(BASE, train_ids, "train")
    base_te = load_one(BASE, test_ids, "test")
    have = [nm for nm in DISAGREE if load_one(nm, train_ids, "train") is not None]
    models_tr = np.stack([load_one(nm, train_ids, "train") for nm in have], axis=1)
    print(f"[{loss_mode}] base hit={hit_rate(base_tr, Y):.4f}  disagree={have}")

    t, n, b, _ = local_frame(train_xyz)
    t = t.astype(np.float32); n = n.astype(np.float32); b = b.astype(np.float32)
    cands_tr = make_candidates(train_xyz).astype(np.float64)
    seq_tr = sequence_summary(train_xyz).astype(np.float64)
    feat_tr = build_feats(base_tr, models_tr, cands_tr,
                          t.astype(np.float64), n.astype(np.float64), b.astype(np.float64), seq_tr)

    test_ok = base_te is not None and all(load_one(nm, test_ids, "test") is not None for nm in have)
    if test_ok:
        models_te = np.stack([load_one(nm, test_ids, "test") for nm in have], axis=1)
        tt, tn, tb, _ = local_frame(test_xyz)
        tt = tt.astype(np.float32); tn = tn.astype(np.float32); tb = tb.astype(np.float32)
        cands_te = make_candidates(test_xyz).astype(np.float64)
        seq_te = sequence_summary(test_xyz).astype(np.float64)
        feat_te = build_feats(base_te, models_te, cands_te,
                              tt.astype(np.float64), tn.astype(np.float64), tb.astype(np.float64), seq_te)

    base_tf = base_tr.astype(np.float32); Yf = Y.astype(np.float32)
    oof_delta = np.zeros((len(train_ids), 3), np.float64)
    te_delta = np.zeros((len(test_ids), 3), np.float64) if test_ok else None
    ng_test = 0

    kf = KFold(N_FOLDS, shuffle=True, random_state=42)
    for fold, (tri, vli) in enumerate(kf.split(feat_tr)):
        for seed in SEEDS:
            torch.manual_seed(seed); np.random.seed(seed)
            model = Corrector(feat_tr.shape[1]).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
            rng = np.random.default_rng(seed + fold * 17)
            fva = torch.from_numpy(feat_tr[vli]).to(DEVICE)
            tlv = torch.from_numpy(t[vli]).to(DEVICE); nlv = torch.from_numpy(n[vli]).to(DEVICE); blv = torch.from_numpy(b[vli]).to(DEVICE)
            best_hit, best_state = -1.0, None
            for ep in range(EPOCHS):
                model.train(); perm = rng.permutation(len(tri))
                for i in range(0, len(tri), BATCH):
                    idx = tri[perm[i:i + BATCH]]
                    x = torch.from_numpy(feat_tr[idx]).to(DEVICE)
                    yb = torch.from_numpy(Yf[idx]).to(DEVICE)
                    bb = torch.from_numpy(base_tf[idx]).to(DEVICE)
                    tl = torch.from_numpy(t[idx]).to(DEVICE); nl = torch.from_numpy(n[idx]).to(DEVICE); bl = torch.from_numpy(b[idx]).to(DEVICE)
                    dw = local_to_world_t(model(x), tl, nl, bl)
                    pred = bb + dw
                    err = (pred - yb).pow(2).sum(-1).clamp(min=1e-12).sqrt()
                    if loss_mode == "boundary":
                        loss = (err * nearmiss_weight_t(err.detach())).mean()
                    else:
                        loss = (1 - soft_hit(err)).mean() + 0.05 * err.mean()
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                sch.step()
                model.eval()
                with torch.no_grad():
                    dwv = local_to_world_t(model(fva), tlv, nlv, blv).cpu().numpy()
                h = hit_rate(base_tf[vli] + dwv, Y[vli])
                if h > best_hit:
                    best_hit = h; best_state = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best_state)
            oof_delta[vli] += predict_delta(model, feat_tr[vli], t[vli], n[vli], b[vli]) / len(SEEDS)
            if test_ok:
                te_delta += predict_delta(model, feat_te, tt, tn, tb); ng_test += 1

    oof = base_tr + oof_delta
    h_oof = hit_rate(oof, Y)
    corr_mag = np.linalg.norm(oof_delta, axis=1).mean() * 1000
    print(f"[{loss_mode}] OOF hit={h_oof:.4f}  (base 0.6610, {h_oof-0.6610:+.4f})  보정량={corr_mag:.2f}mm")

    if test_ok:
        test_pred = base_te + te_delta / ng_test
        out = f"submission_boundary_disagree_{loss_mode}.csv"
        sub = pd.DataFrame({"id": test_ids, "x": test_pred[:, 0], "y": test_pred[:, 1], "z": test_pred[:, 2]})
        pd.read_csv(DATA_DIR / "sample_submission.csv")[["id"]].merge(sub, on="id", how="left").to_csv(ROOT / out, index=False)
        pd.DataFrame({"id": train_ids, "x": oof[:, 0], "y": oof[:, 1], "z": oof[:, 2]}
                     ).to_csv(ROOT / f"train_pred_boundary_disagree_{loss_mode}.csv", index=False)
        print(f"  [save] {out}")
    return h_oof


if __name__ == "__main__":
    print("\n##### boundary 가중 손실 #####")
    run("boundary")
    print("\n##### soft-hit 손실 #####")
    run("softhit")
