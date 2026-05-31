"""
predict_candidates_v10_full.py — proper build: optimized 60-bank + 5 seeds.

v10(optimized bank, oracle 0.7718)이 selector OOF 최고(0.6535)였음
(greedy 0.81 bank은 selection 더 어려워 0.64). 여기에 seed 5개로 안정화.
"""
import numpy as np
from pathlib import Path
import optimized_candidates as opt
import predict_candidates as pc

pc.CANDIDATES = opt.CANDIDATES; pc.N_CAND = opt.N_CAND; pc.SPEC_MATRIX = opt.SPEC_MATRIX
print(f"[v10_full] optimized bank N_CAND={pc.N_CAND}, 5 seeds")

src_path = Path(__file__).parent / "predict_candidates_v6.py"
src = src_path.read_text(encoding="utf-8")
src = src.replace("candidates_v6", "candidates_v10_full")
src = src.replace("SEEDS = [42, 1234, 7]", "SEEDS = [42, 1234, 7, 2024, 99]")
exec(compile(src, str(src_path), "exec"), {"__name__": "__main__", "__file__": str(src_path)})
