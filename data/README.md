# Source and processed building data

[Repository home](../README.md) · [Daily pairs and selections](../dataset/README.md) · [Experiment guide](../docs/EXPERIMENTS.md)

This directory belongs to the root data pipeline. The nested [application data directory](../EnerMed/data/README.md) holds prepared arrays and plots.

## Choose the earliest stage you need

| Starting point | Needed for |
| --- | --- |
| `raw/Genome/electricity_cleaned.csv` | Re-extracting individual buildings. This large source CSV is local, ignored by Git and excluded from the handoff archive. |
| `processed/Genome/Fox_education_*.csv` | Rebuilding 24-hour pairs. The repository contains 56 building files. |
| `../dataset/raw/Fox_education_load_nor_24h.pkl` | Clustering. The prepared pickle lets you skip all CSV processing. |

The original input needs a `timestamp` column and hourly building columns such as `Fox_education_Andre`. [dataloader.extract_dataset](../dataloader.py) selects columns whose first two underscore-separated components are `Fox` and `education` and whose missing fraction is at most 3%. The extraction call in the script is commented out.

## Re-extract buildings only if needed

Use an authorized local source file. From the repository root, write to a fresh directory for inspection. This can take time because the extractor rereads the wide CSV for each building.

```powershell
New-Item -ItemType Directory -Path runs/extracted
python -B -c "from dataloader import extract_dataset; extract_dataset('data/raw/Genome/electricity_cleaned.csv', 'runs/extracted')"
```

`read_data` sorts timestamps, builds the hourly table, fills missing entries with zero and attempts to replace zero loads with the value 24 rows earlier. This also affects observed zeros. [utils.normalize](../utils.py) scales each building using its full-series minimum and maximum. Inspect constant series before relying on the result. Time-of-day and weekday indicators are added. The daily boundary is the hour offset with the lowest aggregate load, which can differ from midnight.

## Rebuild the daily pairs

`python -B dataloader.py` always reads `data/processed/Genome/` from the working directory. It does not automatically read `runs/extracted`. To try an alternative processed set, use a separate working copy with the desired files in that directory.

The script calls `get_val_xy(df, 24)` on each building's `nor_load` column, then concatenates buildings. Each input day predicts the next day. The stride is 24 rows, so the target of one pair can also be the input of the next pair. No pair crosses a building boundary. File iteration follows `os.listdir` and can change row order across machines.

**Path detail** — The script writes `dataset/Fox_education_load_nor_24h.pkl`. Clustering defaults to `dataset/raw/Fox_education_load_nor_24h.pkl`. Pass the freshly generated file via `--file_path` to use it. Keep its downstream labels and selection indices together.
