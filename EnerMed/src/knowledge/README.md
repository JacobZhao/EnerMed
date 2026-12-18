# Belief, uncertainty and trial history

[Source map](../README.md) · [KnowledgeBase](base.py) · [Selection](../bed/README.md)

`A` and `sigma` are separate `K × K` matrices. Rows index the source of training examples. Columns index the pattern being evaluated. History is a list of observed trials.

## Initialization

The callers compute the mean target profile for each label from `Y`. `init_from_series` computes all pairwise DTW distances using `tslearn.metrics.cdist_dtw`. If the import fails it uses Euclidean distances. Each initial entry is `1 / (1 + distance)` and every uncertainty entry starts at 1. These means come from the selected targets, independently of the saved clustering centers.

## What changes in a trial

Given weights `U`, a prediction `predicted_u` and an observation `actual_u`, the implementation computes

```text
delta      = actual_u - predicted_u
A_new      = A + lr * update_scale * outer(U, delta)
decay(U,u) = clip(1 - 0.1 * abs(outer(U, u)), 0.7, 1.0)
sigma_new  = sigma * decay(U, actual_u)
utility    = sum(sigma ** 2) - sum((sigma * decay(U, simulated_u)) ** 2)
```

Here `*` denotes elementwise multiplication or scalar scaling. `compute_utility` works on a temporary matrix. Only `update_sigma` stores the shrinkage. Equal-magnitude positive and negative hypothetical changes give identical utility. The sign matters in the update of `A`.

For example, if `U[0] = 0.5` and C2's observed delta exceeds its prediction by 0.002, the default `lr=1` and `update_scale=100` increase `A[0,2]` by 0.1. That increase encodes a positive residual in the code's MAE convention. The paper defines positive belief entries as expected improvements, so interpreting the raw heatmap requires care.

`update` appends `U`, `actual`, `predicted`, `delta` and `scaled_delta` to history. The next [LLM prompt](../agents/README.md) uses the latest five records.

## Stopping

The loops track `norm(A_new - A_old, "fro")` and require a full window of `convergence_patience` values strictly below `eps` after `min_rounds`. They also enforce `max_rounds`. The class helper `converged` checks a single difference. Under the supplied settings all five rounds run unless an error interrupts execution.
