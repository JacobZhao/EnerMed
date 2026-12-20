# Prescription generation and final search

[Source map](../README.md) · [Generator](generator.py) · [Optimizer](optimizer.py) · [Scoring](../knowledge/README.md)

A prescription is a length-`K` vector of nonnegative shares that sum to one. For a budget of 500, `[0.5, 0.3, 0, 0.1, 0, 0, 0.1]` requests 250 C0 rows, 150 C1 rows, 50 C3 rows and 50 C6 rows. The [sampler](../utils/README.md) determines how many are actually available.

## Exploration

`CandidateGenerator` initializes integer usage counts to zero. `get_anchor_pattern` picks the smallest count, breaking ties by the first index. Each proposal starts with a Dirichlet draw, boosts the anchor, applies the configured floor, keeps the largest `max_nonzero` entries, rounds and renormalizes. Pruning and rounding can erase small weights.

`orthogonal_sampling` selects a random initial pool entry and then compares cosine similarities to prior selections. There is a reproducibility issue worth checking before comparing strategies. `_random_weights` recreates its random generator with the same seed on each call. For a fixed anchor the default pool contains repeated vectors. With the bundled configuration, the first five candidates are all the example above. Separate LLM requests may still return different outcomes.

`update_usage` adds the integer part of `U * total_size`. A shortfall in available rows or rounding during sampling can make actual usage differ.

## Final search

[main.py](../../main.py) and [the strategy runner](../../plot_strategy_radar.py) pass `samples=300` to `search_best_prescription`. It normalizes independent uniform draws, scores each with `knowledge.compute_utility(w, diag(A))` and keeps the highest score. It does not enforce the proposal sparsity cap. The caller rounds the winner to tenths by distributing remaining units to the largest fractional parts.

The printed score belongs to the unrounded vector. It estimates an uncertainty change. It cannot be read as expected MAE reduction. The final search does not call the LLM.

## Quick diagnostic

Run from `EnerMed/` with NumPy installed. The current defaults print `5 1` for candidate count and unique count. A change intended to increase diversity should revisit this observation.

```powershell
python -B -c "import numpy as np; from src.bed.generator import CandidateGenerator; g = CandidateGenerator(7, seed=42); u = g.orthogonal_sampling(0, k=5, candidates=10, max_nonzero=5); print(len(u), len(np.unique(u, axis=0)))"
```
