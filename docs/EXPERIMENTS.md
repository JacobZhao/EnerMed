# Root experiment guide

[Home and installation](../README.md) · [Dataset schema](../dataset/README.md) · [Checkpoint formats](../checkpoint/README.md) · [Agent workflow](../EnerMed/README.md)

Run these commands from the repository root with the environment activated. The examples direct new results to ignored `runs/` directories. Pick a new directory for repeat runs. Default output locations in the scripts can overwrite bundled results.

## 1. Inspect the supplied K=7 experiment

```powershell
python -B eval_cluster_radar.py --cpu --save_dir runs/baselines
python -B compare_radar_pre_finetune.py --cpu --save_dir runs/comparison
```

[eval_cluster_radar.py](../eval_cluster_radar.py) loads the pretrained models from `checkpoint/pretrain/` and reports MAE for all seven labels. [compare_radar_pre_finetune.py](../compare_radar_pre_finetune.py) loads the existing C0 checkpoints as well. It produces `runs/comparison/radar_pre_vs_finetune_c0.png`. Neither command trains a model.

The table shows CPU MAE on the supplied selection with the pretrained weights, rounded to five decimals.

| Model | C0 | C1 | C2 | C3 | C4 | C5 | C6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DLinear | 0.02843 | 0.04527 | 0.05207 | 0.04514 | 0.05102 | 0.04423 | 0.05149 |
| iTransformer | 0.02978 | 0.04861 | 0.05579 | 0.04367 | 0.04875 | 0.04474 | 0.05060 |
| PatchTST | 0.02865 | 0.04504 | 0.05335 | 0.04593 | 0.05274 | 0.04479 | 0.04885 |

MAE is in normalized-load units. Check actual cluster counts if a value is zero. The evaluation code returns 0 for a missing cluster. C0 is the first cluster by numeric ID. The script makes no claim that it is the highest-error cluster.

## 2. Check the training path quickly

These commands deliberately use a short training budget. The first 512 rows are a convenience sample. The resulting metrics are useful for checking the pipeline only.

```powershell
python -B pretrain_remaining_models.py --models dlinear --epochs 1 --max_samples 512 --cpu --save_dir runs/small/pretrain
python -B finetune_c0_and_eval.py --models dlinear --epochs 1 --cpu --checkpoint_dir runs/small/pretrain --save_dir runs/small/finetune --plot_dir runs/small/plots
python -B compare_radar_pre_finetune.py --models dlinear --cpu --pretrain_dir runs/small/pretrain --finetune_dir runs/small/finetune --save_dir runs/small/plots
```

Expect two `.pth` files and two PNGs. If you skip pretraining and use the supplied weights instead, omit `--checkpoint_dir` on the fine-tuning command and `--pretrain_dir` on the comparison.

## 3. Train with the full supplied pools

```powershell
python -B pretrain_remaining_models.py --save_dir runs/pretrain
python -B eval_cluster_radar.py --checkpoint_dir runs/pretrain --save_dir runs/before
python -B finetune_c0_and_eval.py --checkpoint_dir runs/pretrain --save_dir runs/finetune --plot_dir runs/after
python -B compare_radar_pre_finetune.py --pretrain_dir runs/pretrain --finetune_dir runs/finetune --save_dir runs/compare
```

[Pretraining](../pretrain_remaining_models.py) reads `dataset/selections/k7_remaining.pkl`. [Fine-tuning](../finetune_c0_and_eval.py) trains only on C0 from `dataset/selections/k7_selected_top500.pkl`. Both use [train_utils.py](../train_utils.py) to shuffle row IDs, hold back 20% for validation, run Adam with L1 loss and save a checkpoint. Pretraining defaults to 20 epochs at 0.001. C0 fine-tuning defaults to 10 epochs at 0.0001. The scripts use CUDA when available unless `--cpu` is supplied.

On CPU, the best-state dictionary in `train_utils.train_one_model` uses `detach().cpu()` without cloning. Those tensors can share storage with the model as later epochs update it. Re-evaluate a saved CPU checkpoint before pairing its metrics with the recorded minimum validation loss.

The post-fit radar covers **all** selected examples, including the C0 training rows. Treat it as a diagnostic of cross-pattern changes. Keep training and evaluation sets separate for held-out comparisons. To use the new weights in the nested application, follow the [config path guide](../EnerMed/config/README.md).

## 4. Rebuild the cluster pools when needed

Start with the supplied raw pairs or generate them from [processed CSVs](../data/README.md). This is the expensive step. The commands explicitly target new directories and use the nested clustering script because its final print statement references the correct argument.

```powershell
python -B EnerMed/src/utils/clustering.py --file_path dataset/raw/Fox_education_load_nor_24h.pkl --k 7 --output_dir runs/rebuild/clustered --model_dir runs/rebuild/models --plot_dir runs/rebuild/centers
python -B select_top_traces_k7.py --file_path runs/rebuild/clustered/Fox_education_load_nor_24h_with_k7.pkl --per_cluster 500 --metric dtw --selection_dir runs/rebuild/selections --plot_dir runs/rebuild/traces
```

- For newly generated pairs, substitute `dataset/Fox_education_load_nor_24h.pkl` as `--file_path` in the first command.
- The root [clustering.py](../clustering.py) writes all three outputs and then tries to print `args.folder`, an undefined argument. If you used it, inspect the files before rerunning a long fit.
- [select_top_traces_k7.py](../select_top_traces_k7.py) uses fixed filenames even if the requested count changes. Check actual labels and counts. Pass `--data_path runs/rebuild/selections/k7_remaining.pkl` to pretraining and `--data_path runs/rebuild/selections/k7_selected_top500.pkl` to evaluation, C0 fine-tuning and comparison.
- Regenerated cluster numbers can identify different shapes. Check the centers before interpreting C0 across runs.

### Optional diagnostics

| Script | Use |
| --- | --- |
| [k_analysis.py](../k_analysis.py) | Evaluate DTW silhouette scores over a sample. Use `--k_min`, `--k_max`, `--sample_size` and `--save_dir`. The saved sweeps peak at K=2. K=7 is the bundled experiment setting. |
| [kmedoids_clustering.py](../kmedoids_clustering.py) | Alternate DTW K-medoids fit. Limit `--fit_sample_size` for large datasets because pairwise distance storage grows quadratically. |
| [plot_cluster_traces.py](../plot_cluster_traces.py) | Plot profiles by cluster, default K=7. |
| [plot_cluster_traces_ranked.py](../plot_cluster_traces_ranked.py) | Order clusters by mean distance to their centers, default K=100. Keep `--file_path`, `--n_clusters` and `--save_path` aligned. |

## Legacy K=5 LSTM experiment

[split.py](../split.py) creates a random 60/20/20 split. [pretrain.py](../pretrain.py) makes a further stratified split inside the first partition. [motivation.py](../motivation.py) fits on the middle partition. [test.py](../test.py) computes per-cluster CV-RMSE and opens an interactive plot. Use the offline checks above for regression testing.

Several paths predate the current layout. If investigating this workflow, stage copies under the expected names in an isolated working directory.

| Filename | Directory expected by scripts | Bundled directory |
| --- | --- | --- |
| `Fox_education_load_nor_24h_with_k5.pkl` | `dataset/` | `dataset/clustered/` |
| `Fox_education_load_nor_24h_with_k5_split.pt` | `dataset/` | `dataset/splits/` |
| `lstm_pretrained_model.pth` | `checkpoint/` | `checkpoint/pretrain/` |
| `lstm_finetuned_model.pth` | `checkpoint/` | `checkpoint/finetune/` |

Check the pretrained path carefully. `motivation.py` proceeds from randomly initialized weights if the file is missing. The serialized split and LSTM checkpoints include Python objects, which depend on the original class definitions. Keep K=5 results separate from K=7 MAE results.
