# Daily windows, clusters and selection indices

[CSV preparation](../data/README.md) · [Root experiments](../docs/EXPERIMENTS.md) · [Application snapshot](../EnerMed/data/README.md)

The root workflow uses trusted NumPy arrays stored in Python pickle dictionaries. This inventory describes the bundled K=7 snapshot. The input and target are normalized hourly loads. Timestamps and building names are absent from the pickle dictionaries.

| File or folder | Contents |
| --- | --- |
| `raw/Fox_education_load_nor_24h.pkl` | `X` and `Y` as `float64[40826, 24]`. Each row is a preceding day and its next-day target. |
| `clustered/Fox_education_load_nor_24h_with_k7.pkl` | The same arrays plus `labels` as `int64[40826]` and `cluster_centers` as `float64[7, 24]`. Other bundled K values are 2, 5, 14, 50 and 100. |
| `selections/k7_selected_top500.pkl` | 3,500 rows with labels, centers and `selected_indices`. Used for fine-tuning and evaluation. |
| `selections/k7_remaining.pkl` | 37,326 complementary rows for pretraining. Contains the same `selected_indices` as the selected file. |
| `models/` | Serialized clustering estimators (`.workflow`). Forecasting weights live under [checkpoint](../checkpoint/README.md). |
| `plots/` | Center, trace, silhouette and MAE diagnostic plots. `k_selection/` includes score CSVs. |
| `splits/` | Legacy K=5 Torch dataset split used by the [LSTM experiment](../docs/EXPERIMENTS.md). |

## Check the partition

| Rows | C0 | C1 | C2 | C3 | C4 | C5 | C6 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clustered | 15,333 | 2,181 | 2,123 | 1,172 | 4,446 | 13,249 | 2,322 | 40,826 |
| Selected | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 3,500 |
| Remaining | 14,833 | 1,681 | 1,623 | 672 | 3,946 | 12,749 | 1,822 | 37,326 |

[Clustering](../clustering.py) z-normalizes each **target** profile for DTW K-means. [Selection](../select_top_traces_k7.py) ranks each cluster's z-normalized targets by distance to its center. The saved `X` and `Y` arrays keep the original building-level normalization. The selector uses Euclidean distance when requested or when the DTW import fails.

The `selected_indices` array contains original row IDs grouped by cluster and distance. Both output files are sliced by Boolean masks, preserving original row order. Use `np.sort(selected_indices)` to map rows of the selected file back to the clustered file. Use the mask complement for the remaining file. The array in `k7_remaining.pkl` still identifies the selected rows.

Run this read-only integrity check from the repository root.

```powershell
@'
from pathlib import Path
import pickle
import numpy as np

def read(name):
    return pickle.loads((Path("dataset") / name).read_bytes())

full = read("clustered/Fox_education_load_nor_24h_with_k7.pkl")
selected = read("selections/k7_selected_top500.pkl")
remaining = read("selections/k7_remaining.pkl")
mask = np.zeros(len(full["labels"]), dtype=bool)
mask[selected["selected_indices"]] = True
assert mask.sum() == 3500 and (~mask).sum() == 37326
assert np.array_equal(selected["selected_indices"], remaining["selected_indices"])
assert np.array_equal(np.bincount(selected["labels"]), [500] * 7)
for key in ("X", "Y", "labels"):
    assert np.array_equal(full[key][mask], selected[key])
    assert np.array_equal(full[key][~mask], remaining[key])
print("K=7 partition verified")
'@ | python -B -
```

This verifies disjoint row IDs. Adjacent days can still overlap between inputs and targets. A chronological benchmark requires splitting the time series before constructing windows.
