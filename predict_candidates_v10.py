"""
predict_candidates_v10.py — v6 selector trained on OPTIMIZED candidate bank.

optimize_candidate_bank.py 가 greedy로 찾은 45개 후보 (oracle 0.7614 vs 기존 0.7188).
selector가 이 풍부한 bank에서 선택 → OOF 천장 상승 기대.
"""
import numpy as np
from pathlib import Path

# patch CANDIDATES with optimized bank BEFORE v4/v5/v6 import
import predict_candidates as pc
import optimized_candidates as opt

pc.CANDIDATES = opt.CANDIDATES
pc.N_CAND = opt.N_CAND
pc.SPEC_MATRIX = opt.SPEC_MATRIX
print(f"[v10] optimized bank, N_CAND = {pc.N_CAND}  (oracle 0.7614)")

src_path = Path(__file__).parent / "predict_candidates_v6.py"
src = src_path.read_text(encoding="utf-8")
src = src.replace("candidates_v6", "candidates_v10")
exec(compile(src, str(src_path), "exec"), {"__name__": "__main__", "__file__": str(src_path)})
