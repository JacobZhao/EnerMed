# ICAE 2026 paper and repository comparison

[Repository overview](../README.md) · [Root experiments](EXPERIMENTS.md) · [Application](../EnerMed/README.md)

**Paper** — *Fine-tuning Building Load Prediction Model via a Bayesian Experimental Design-based Data Selection Agent*, Yang Deng, Yaohui Liu, Rui Liang, Dafang Zhao, LAU Ka Tai, SE Lok Him and CHEUNG Man Chit. Section and figure numbers below refer to the author-supplied ICAE 2026 manuscript. The PDF is separate from the project.

The research question is whether a small fine-tuning set can improve a building load forecaster while limiting degradation on individual patterns. Sections 3 and 4 separate learning the effects of candidate mixtures from selecting the final mixture. The repository provides an experimental implementation and a smaller working dataset. **The supplied commands do not reproduce Table 1.**

## Trace Figure 3 into the code

| Paper stage | Implementation in this checkout | Consequence for interpretation |
| --- | --- | --- |
| Define load patterns, Section 4 | [Clustering](../clustering.py) runs DTW K-means on z-normalized daily targets. [Selection](../select_top_traces_k7.py) keeps up to 500 near-center profiles per cluster. | The paper combines shape and load summary features for 10 patterns. This workflow uses 7. |
| Initialize the model-specific belief, Section 3.1 | [KnowledgeBase](../EnerMed/src/knowledge/README.md) initializes `A` from similarities between cluster mean targets. | The paper calls the matrix `B`. The source pattern indexes a row and the evaluated pattern indexes a column. |
| Generate prescriptions, step 1 | [CandidateGenerator](../EnerMed/src/bed/README.md) draws weights using NumPy and an underused anchor. | The paper uses LLM proposals. Here the LLM only predicts outcomes. The fixed seed can generate repeated candidates. |
| Simulate outcomes, step 2 | [EnerMedAgent](../EnerMed/src/agents/README.md) sends the current belief, candidate and recent history. | Each returned vector predicts changes in normalized MAE. |
| Score hypothetical outcomes, steps 3–4 | `compute_utility` estimates a drop in the sum of squared entries of `sigma`. The loops average this over parsed responses. | Equation (3) in the paper averages Frobenius changes in the belief matrix. The code uses the Frobenius change of `A` to monitor stopping. |
| Run a trial and observe performance, steps 5–6 | [main.py](../EnerMed/main.py) keeps updating one model. [plot_strategy_radar.py](../EnerMed/plot_strategy_radar.py) reloads the pretrained checkpoint per probe. | The paper discards each probe and fits the final mixture on the original checkpoint. Only the strategy runner follows that reset behavior. |
| Update knowledge, step 7 | `KnowledgeBase.update` applies a weighted residual between the observation and the first accepted prediction. `update_sigma` uses the observation. | The paper describes positive belief entries as beneficial. Positive measured MAE deltas in the code mean worse performance. |
| Choose the final prescription, Section 4 | [search_best_prescription](../EnerMed/src/bed/optimizer.py) scores 300 sampled vectors against `diag(A)`, then the caller quantizes the winner. | The paper uses an LLM to balance aggregate gain and individual degradation. The code uses an uncertainty score. |

## Compare experimental settings

| Dimension | Manuscript, Sections 4–5 | Bundled active workflow |
| --- | --- | --- |
| Data | Building Genome and Pecan Street | Building Genome, Fox education subset |
| Windows | 96 input steps, horizons 24 and 96 | 24 input steps, horizon 24, one channel |
| Data split | Chronological 60% pretrain, 20% fine-tune, 10% validation, 10% test before windowing | Representative selection and remaining windows. Random splits inside the scripts. No equivalent isolated chronological test pool. |
| Forecasters | LSTM, Informer, iTransformer, PatchTST | DLinear, iTransformer and PatchTST. A separate K=5 LSTM experiment exists. There is no Informer implementation here. |
| Trial design | 1,000 samples, 8 candidates, 5 hypothetical outcomes per candidate, GPT-4o | 500 requested rows, 5 candidates, 3 requested outcomes, `qwen-plus` |
| Adaptation | AdamW, learning rate 0.0001, batch 32, 300 updates | Application uses Adam, learning rate 0.0001, batch 64 and 5 epochs. The comparison uses an update budget based on the requested size. |
| Baselines | Zero-shot, Full-FT, Random-FT, Recent-FT, High-error-FT, Generic-Agent | Root C0 demonstration and a strategy plot with baseline, BED, highest-error pattern and pooled random sampling |
| Reporting | Relative MAE reduction and maximum pattern-wise degradation | Absolute MAE by cluster and signed before/after differences. The demo plot uses fixed numbers. |

## Metric directions

For a positive zero-shot MAE `e0` and adapted MAE `e1`, the paper's relative reduction is `100 * (e0 - e1) / e0`. Larger is better. Assess worst degradation by finding the largest relative MAE increase across patterns. Smaller is better. The application instead logs `e1 - e0` for each pattern, where `e0` may already reflect earlier rounds.

For example, going from 0.050 to 0.045 gives a logged change of −0.005 and a 10% relative reduction. Absolute deltas alone cannot supply the paper's percentages. Keep the baseline, evaluation population and aggregation rule with every metric.

## What a reproduction would need

1. Recover both source datasets, the exact temporal boundaries, preprocessing features, fitted preprocessing parameters, window construction and the 10-pattern assignments. The supplied array files omit timestamps and building identifiers.
2. Obtain matched checkpoints for every architecture, dataset and horizon. Preserve a test set inaccessible to selection, and use validation data to decide on prescriptions.
3. Verify independent probe resets, the candidate and final proposal prompts, the paper's utility and the actual number of unique samples delivered to each method. Match the optimizer and update budget.
4. Run the six baselines and EnerMed on the same splits. Retain per-pattern errors, overall errors, run seeds, provider settings and any fallback events before computing Table 1 metrics.

Changing `n_patterns` alone leaves labels, data splits, checkpoints and evaluation behavior unchanged. Keep reproduction work separate from the supplied prototype results.
