# Data sampling, provider transport and preparation scripts

[Source map](../README.md) · [Application data](../../data/README.md) · [Configuration](../../config/README.md)

## Runtime helpers

[**data.py**](data.py) reads `X`, `Y` and `labels` from a trusted selection pickle. `build_cluster_index` maps each integer label to row numbers in the supplied array. When passing a filtered array, map those positions back to the original dataset before using them with a full-dataset `Subset`. See `split_support_eval` and the remapping in [plot_strategy_radar.py](../../plot_strategy_radar.py).

`sample_prescription_indices` rounds weights to one decimal by default, normalizes, truncates requested counts and allocates leftover rows from C0 upward. It uses a seeded NumPy generator to draw without replacement within each cluster. Missing pools are skipped and short pools are capped. Excess demand is never redistributed. Validate nonnegative finite inputs of length `K` and inspect the realized counts before comparing budgets.

[**llm.py**](llm.py) defines `LLMRequest`, `LLMClient` and `parse_llm_vector`. The client uses the Python standard library to POST JSON to `<base_url>/chat/completions`. Defaults allow three retries after the initial attempt for network and other retryable errors, with a 60-second timeout per attempt. HTTP errors are raised immediately with the response body. The [agent guide](../agents/README.md) explains the expected response.

## Standalone preparation tools

These copies have paths relative to the shell working directory. From the repository root, the [root experiment guide](../../../docs/EXPERIMENTS.md) shows how to run them with explicit paths.

| File | Purpose and path considerations |
| --- | --- |
| [clustering.py](clustering.py) | Fit DTW K-means to standardized targets. Defaults use `./data/raw`, `./data/clustered`, `./data/models` and `./data/plots` when run from `EnerMed/`. |
| [k_analysis.py](k_analysis.py) | Estimate silhouette scores across cluster counts using a sample and a precomputed DTW distance matrix. |
| [select_top_traces_k7.py](select_top_traces_k7.py) | Rank profiles by distance to the cluster center and save selected and remaining pools. Output filenames contain `k7` and `top500` even after changing parameters. |
| [plot_cluster_traces.py](plot_cluster_traces.py) and [ranked variant](plot_cluster_traces_ranked.py) | Plot groups in numeric order or by average distance to the center. The ranked default expects a K=100 file. The application ships K=7, so specify matching input, cluster count and output. |
| [dataloader.py](dataloader.py) and [utils.py](utils.py) | Copies of the CSV and daily-window helpers. The loader still expects `./data/processed/Genome` and writes under `./dataset`. Use the [root CSV workflow](../../../data/README.md) for these paths. |
| [train_utils.py](train_utils.py) | A copy of the root training helpers. The application trial loop uses [ModelTrainer](../models/README.md). |
