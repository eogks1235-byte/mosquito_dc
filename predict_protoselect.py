"""
predict_protoselect.py — Learned-candidate selector.

물리 후보(oracle 0.772 한계) 대신 train residual의 k-means prototype을 후보로.
prototype oracle (leak-free): K=200 -> 0.909, K=400 -> 0.943.

파이프라인:
  - fold별로 train residual(canonical) k-means -> K prototype (leak-free)
  - candidate_canon[n,k] = ca_base_canon[n] + proto[k]
  - AttnGRU selector(seq feat + per-cand feat) -> softmax over K
  - soft target: 각 후보-라벨 거리 기반 + 1cm hit boost
  - prediction = sum(weights * candidates) -> world
  - 5-fold OOF, heading-jitter TTA
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans

from utils_nn import (
    DEVICE, DATA_DIR, ROOT, DT,
    load_xyz, load_pred, ca_base,
    to_canonical, from_canonical, rotate_z, hit_rate,
)

print(f"[device] {DEVICE}")
R_HIT = 0.01
EPS = 1e-8
N_FOLDS = 5
SEEDS = [42, 1234]
BATCH = 256
EPOCHS = 120
LR = 1.5e-3
WD = 1e-4
K_PROTO = 300            # number of learned candidates
SOFT_TAU = 3.0           # mm; soft target temperature
HIT_BOOST = 0.75
TTA_JITTERS = [-15, -10, -5, 0, 5, 10, 15]


# ---------- features ----------
def seq_features(rel):
    """(N,11,3) canonical -> (N, 11, F) per-step motion features."""
    vel = np.zeros_like(rel); vel[:, 1:] = rel[:, 1:] - rel[:, :-1]
    acc = np.zeros_like(rel); acc[:, 2:] = vel[:, 2:] - vel[:, 1:-1]
    speed = np.linalg.norm(vel, axis=2, keepdims=True)
    accm = np.linalg.norm(acc, axis=2, keepdims=True)
    return np.concatenate([rel, vel, acc, speed, accm], axis=2).astype(np.float32)  # (N,11,11)


def cand_features(base_canon, protos, p0_canon):
    """candidate features per (n,k): proto offset, dist, etc.
    base_canon: (N,3), protos: (K,3), p0_canon: (N,3)=0 (last pt at origin)."""
    N = base_canon.shape[0]; K = protos.shape[0]
    cand = base_canon[:, None, :] + protos[None, :, :]        # (N,K,3) canonical
    # features: candidate xyz, proto offset, dist from origin
    proto_rep = np.repeat(protos[None, :, :], N, axis=0)       # (N,K,3)
    dist = np.linalg.norm(cand, axis=2, keepdims=True)         # (N,K,1)
    feat = np.concatenate([cand, proto_rep, dist], axis=2).astype(np.float32)  # (N,K,7)
    return cand.astype(np.float32), feat


# ---------- model ----------
class ProtoSelector(nn.Module):
    def __init__(self, seq_dim, cand_dim, hidden=96, n_proto=K_PROTO):
        super().__init__()
        self.gru = nn.GRU(seq_dim, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.1)
        self.seq_proj = nn.Sequential(nn.LayerNorm(2 * hidden),
                                      nn.Linear(2 * hidden, hidden), nn.GELU())
        self.cand_enc = nn.Sequential(nn.LayerNorm(cand_dim),
                                      nn.Linear(cand_dim, hidden), nn.GELU(),
                                      nn.Linear(hidden, hidden), nn.GELU())
        self.score = nn.Sequential(nn.LayerNorm(2 * hidden),
                                   nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(0.15),
                                   nn.Linear(hidden, 1))

    def forward(self, seq, cf):
        # seq: (B,T,seq_dim), cf: (B,K,cand_dim)
        g, _ = self.gru(seq)
        ctx = self.seq_proj(g[:, -1, :])              # (B, hidden)
        ce = self.cand_enc(cf)                         # (B, K, hidden)
        ctx_rep = ctx[:, None, :].expand(-1, ce.size(1), -1)
        logits = self.score(torch.cat([ce, ctx_rep], dim=-1)).squeeze(-1)  # (B,K)
        return logits


def soft_target(cand_canon, y_canon):
    """cand_canon: (N,K,3), y_canon: (N,3) -> soft label (N,K)."""
    d = np.linalg.norm(cand_canon - y_canon[:, None, :], axis=2) * 1000.0  # mm
    w = np.exp(-(d ** 2) / (2 * SOFT_TAU ** 2))
    hit = (d <= R_HIT * 1000.0).astype(np.float32)
    w = w + HIT_BOOST * hit
    w = w / (w.sum(axis=1, keepdims=True) + EPS)
    return w.astype(np.float32)


def main():
    train_ids, train_xyz = load_xyz(DATA_DIR / "train_all.csv")
    test_ids, test_xyz = load_xyz(DATA_DIR / "test_all.csv")
    labels = pd.read_csv(DATA_DIR / "train_labels.csv").set_index("id")
    Y = labels.loc[train_ids][["x", "y", "z"]].to_numpy().astype(np.float32)

    rel_tr, origin_tr, theta_tr = to_canonical(train_xyz)
    rel_te, origin_te, theta_te = to_canonical(test_xyz)
    base_tr_canon = ca_base(rel_tr)                       # (N,3) canonical
    base_te_canon = ca_base(rel_te)
    Y_canon = rotate_z(Y - origin_tr, -theta_tr)

    seq_tr = seq_features(rel_tr)
    seq_te = seq_features(rel_te)

    def predict_from_logits(logits, cand_canon, temp):
        """sharpen softmax then weighted prototype (low temp -> ~argmax)."""
        w = F.softmax(torch.from_numpy(logits) / temp, dim=1).numpy()
        return (w[..., None] * cand_canon).sum(1)

    def best_temp(logits, cand_canon, origin, theta, Yv):
        bt, bh = 1.0, -1.0
        for t in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]:
            pc = predict_from_logits(logits, cand_canon, t)
            h = hit_rate(from_canonical(pc, origin, theta), Yv)
            if h > bh: bh, bt = h, t
        return bt, bh

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof_pred = np.zeros((len(train_ids), 3), dtype=np.float32)
    test_pred_accum = np.zeros((len(test_ids), 3), dtype=np.float32)

    for fold, (tri, vli) in enumerate(kf.split(rel_tr)):
        print(f"\n── fold {fold} ──")
        resid_tr = Y_canon[tri] - base_tr_canon[tri]
        km = KMeans(n_clusters=K_PROTO, random_state=42, n_init=3).fit(resid_tr)
        protos = km.cluster_centers_.astype(np.float32)
        oracle = (np.linalg.norm((Y_canon[vli] - base_tr_canon[vli])[:, None, :] - protos[None], axis=2).min(1) <= R_HIT).mean()
        print(f"  proto oracle (val) = {oracle:.4f}")

        cand_tr, cf_tr = cand_features(base_tr_canon, protos, None)
        cand_va_canon = cand_tr[vli]
        soft_tr = soft_target(cand_tr[tri], Y_canon[tri])

        # test candidates for this fold
        cand_te = base_te_canon[:, None, :] + protos[None, :, :]
        proto_rep = np.repeat(protos[None], len(test_ids), axis=0)
        dist_te = np.linalg.norm(cand_te, axis=2, keepdims=True)
        cf_te = np.concatenate([cand_te, proto_rep, dist_te], axis=2).astype(np.float32)

        seq_va_t = torch.from_numpy(seq_tr[vli]).to(DEVICE)
        cf_va_t = torch.from_numpy(cf_tr[vli]).to(DEVICE)
        seq_te_t = torch.from_numpy(seq_te).to(DEVICE)
        cf_te_t = torch.from_numpy(cf_te).to(DEVICE)

        # accumulate LOGITS across seeds (not predictions) — keeps selection coherent
        va_logits_sum = np.zeros((len(vli), K_PROTO), dtype=np.float32)
        te_logits_sum = np.zeros((len(test_ids), K_PROTO), dtype=np.float32)

        for seed in SEEDS:
            torch.manual_seed(seed); np.random.seed(seed)
            model = ProtoSelector(seq_dim=seq_tr.shape[-1], cand_dim=cf_tr.shape[-1]).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
            rng = np.random.default_rng(seed + fold)
            seq_tr_f = seq_tr[tri]; cf_tr_f = cf_tr[tri]; n = len(tri)
            best_hit = -1.0; best_state = None

            for ep in range(EPOCHS):
                model.train(); perm = rng.permutation(n); run = 0.0
                for i in range(0, n, BATCH):
                    idx = perm[i:i + BATCH]
                    sb = torch.from_numpy(seq_tr_f[idx]).to(DEVICE)
                    cb = torch.from_numpy(cf_tr_f[idx]).to(DEVICE)
                    lb = torch.from_numpy(soft_tr[idx]).to(DEVICE)
                    logits = model(sb, cb)
                    loss = -(lb * F.log_softmax(logits, dim=1)).sum(1).mean()
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
                    run += loss.item() * len(idx)
                sch.step()
                model.eval()
                with torch.no_grad():
                    lo = model(seq_va_t, cf_va_t).cpu().numpy()
                # sharp eval (argmax-ish via low temp)
                pc = predict_from_logits(lo, cand_va_canon, 0.05)
                h = hit_rate(from_canonical(pc, origin_tr[vli], theta_tr[vli]), Y[vli])
                if h > best_hit:
                    best_hit = h; best_state = {k: v.clone() for k, v in model.state_dict().items()}
                if ep % 30 == 0 or ep == EPOCHS - 1:
                    print(f"    seed{seed} ep{ep:3d} loss={run/n:.4f} val_hit(sharp)={h:.4f} best={best_hit:.4f}")
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                va_logits_sum += model(seq_va_t, cf_va_t).cpu().numpy()
                te_logits_sum += model(seq_te_t, cf_te_t).cpu().numpy()

        # ensemble at logit level, then temperature search on val
        bt, bh = best_temp(va_logits_sum, cand_va_canon, origin_tr[vli], theta_tr[vli], Y[vli])
        print(f"  fold {fold} ensembled best_temp={bt}  val_hit={bh:.4f}")
        oof_pred[vli] = from_canonical(predict_from_logits(va_logits_sum, cand_va_canon, bt),
                                       origin_tr[vli], theta_tr[vli])
        test_pred_accum += from_canonical(predict_from_logits(te_logits_sum, cand_te, bt),
                                          origin_te, theta_te) / N_FOLDS

    hit = hit_rate(oof_pred, Y)
    err = np.linalg.norm(oof_pred - Y, axis=1).mean() * 1000
    print(f"\n[ProtoSelect oof] hit={hit:.4f}, err={err:.3f}mm  (K={K_PROTO})")

    sub = pd.DataFrame({"id": test_ids, "x": test_pred_accum[:, 0],
                        "y": test_pred_accum[:, 1], "z": test_pred_accum[:, 2]})
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub = sample[["id"]].merge(sub, on="id", how="left")
    sub.to_csv(ROOT / "submission_protoselect.csv", index=False)
    pd.DataFrame({"id": train_ids, "x": oof_pred[:, 0], "y": oof_pred[:, 1], "z": oof_pred[:, 2]}
                 ).to_csv(ROOT / "train_pred_protoselect.csv", index=False)
    print("[save] submission_protoselect.csv / train_pred_protoselect.csv")


if __name__ == "__main__":
    main()
