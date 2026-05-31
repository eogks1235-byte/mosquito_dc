"""
predict_candidates_heavyaug.py — close the generalization gap via heavy augmentation.

진단: in-sample 0.81(oracle) vs OOF 0.65 = generalization gap (과적합).
oracle(held-out) 0.92이므로 신호는 일반화 가능. augmentation 대폭↑로 암기 막고
일반화 강제 → OOF를 0.65에서 끌어올림.

optimized bank(oracle 0.7718) + AUG_COPIES 2->10 + jitter 강화.
"""
import numpy as np
from pathlib import Path
import optimized_candidates as opt
import predict_candidates as pc

pc.CANDIDATES = opt.CANDIDATES; pc.N_CAND = opt.N_CAND; pc.SPEC_MATRIX = opt.SPEC_MATRIX
print(f"[heavyaug] optimized bank N_CAND={pc.N_CAND}, heavy augmentation")

src_path = Path(__file__).parent / "predict_candidates_v6.py"
src = src_path.read_text(encoding="utf-8")
src = src.replace("candidates_v6", "candidates_heavyaug")
src = src.replace("AUG_COPIES = 2", "AUG_COPIES = 10")
src = src.replace("SPEED_JITTER = 0.10", "SPEED_JITTER = 0.15")
src = src.replace("ACCEL_NOISE = 0.05", "ACCEL_NOISE = 0.08")
src = src.replace("SEEDS = [42, 1234, 7]", "SEEDS = [42, 1234]")  # 2 seeds for time
exec(compile(src, str(src_path), "exec"), {"__name__": "__main__", "__file__": str(src_path)})
