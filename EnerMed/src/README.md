# Source map and state flow

[Application entry points](../README.md) · [Configuration fields](../config/README.md) · [Paper comparison](../../docs/PAPER.md)

Start with [main.py](../main.py) to trace the state across rounds. For direct imports such as `from src.models.trainer import ModelTrainer`, run Python from `EnerMed/`. The entry scripts add their own directory to the import path when run by filename.

## Trace one round

| Step | Call site | State and result |
| --- | --- | --- |
| Load inputs | [utils](utils/README.md) → `load_clustered_selection` | Read `X`, `Y` and integer labels. Group rows by label. |
| Initialize | [knowledge](knowledge/README.md) → `init_from_series` | Average `Y` by cluster, then build similarity matrix `A` and uncertainty matrix `sigma`. |
| Propose | [bed](bed/README.md) → `get_anchor_pattern`, `orthogonal_sampling` | Use cumulative requested counts to choose an anchor. Produce candidate weight vectors `U`. |
| Simulate | [agents](agents/README.md) → `predict_outcomes` | Send one candidate, the current matrix and up to five previous trials. Receive a list of predicted MAE changes. |
| Select | `KnowledgeBase.compute_utility` | Average scores over valid predictions per candidate. Take the largest mean and retain the first valid prediction for its update. |
| Observe | [models](models/README.md) → `finetune_and_evaluate` | Evaluate, sample rows, fit and evaluate again. Return `(delta, baseline, after)`. |
| Learn | `update`, `update_sigma`, `update_usage` | Update matrix, history, uncertainty and cumulative counts. Append the Frobenius norm of the matrix change to the stopping window. |
| Finish | `search_best_prescription`, `quantize_weights` | Search 300 weight vectors, round the winner to tenths, fit once more and save two plots. |

## Shared conventions

- `K` counts patterns. Cluster IDs run from `0` to `K - 1`. The same ordering applies to `U`, predicted and measured changes, radar axes, and matrix rows and columns.
- `U[i]` is the requested share of examples from source pattern `i`. `A[i, j]` concerns the effect of training on pattern `i` on evaluation pattern `j`.
- `delta[j] = after[j] - baseline[j]` in normalized-load units. A value of `-0.003` means MAE fell by 0.003. It is neither a percentage nor a change in physical power units.
- State lives in memory. A new process starts from the checkpoint, an empty history and zero usage. Plots cannot restore the trainer, history or optimizer.

## When changing a component

[plot_strategy_radar.py](../plot_strategy_radar.py) has its own search loop, model loading, fitting, splitting and quantization code. Check both call sites when editing shared modules. Its probes start from fresh weights. The main loop keeps updated weights. The [offline walkthrough](../README.md) exercises the main loop. Run targeted checks on the other path when changing comparison behavior.
