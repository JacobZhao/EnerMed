# Application data and figures

[Application guide](../README.md) · [Root data schema](../../dataset/README.md) · [Sampling rules](../src/utils/README.md)

The four pickle files here matched the corresponding root `dataset/` files byte for byte at handoff. They are independent copies. The default application reads only `selections/k7_selected_top500.pkl`.

| Relative path | Contents |
| --- | --- |
| `raw/Fox_education_load_nor_24h.pkl` | 40,826 pairs of consecutive 24-hour profiles |
| `clustered/Fox_education_load_nor_24h_with_k7.pkl` | The same pairs plus labels and seven cluster centers |
| `selections/k7_selected_top500.pkl` | 500 examples per pattern, 3,500 total, used for trials |
| `selections/k7_remaining.pkl` | 37,326 examples for root pretraining |

The application derives its prior from mean target profiles in the selection. Replacing a clustering file alone will not change the application's input. To use a new selection, set `data_path` in a [local configuration](../config/README.md) and check that labels, `n_patterns`, checkpoint dimensions and any fallback weights agree.

## Reading the saved plots

| File under `plots/` | Interpretation |
| --- | --- |
| `cluster_centers_k7.png`, `cluster_traces_k7_selected_top500.png` | Clustering and representative profiles used to inspect data preparation |
| `belief_evolution.png` | Snapshots of matrix `A` starting at initialization. Rows represent source patterns and columns represent evaluation patterns. |
| `final_radar_compare.png` | Pattern MAE just before and after the final fit in `main.py`. Smaller radii mean lower errors. |
| `strategy_radar_2x2.png` | Strategy comparison. Check the associated run log for a fallback before assigning the result to an LLM search. |
| `strategy_radar_2x2_demo.png` | Illustration drawn from hard-coded arrays. Exclude it from quantitative results. |

The bundled PNGs alone do not establish the run settings, provider responses or whether a fallback occurred. Save future logs with the corresponding configuration and plots.
