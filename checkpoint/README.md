# Root experiment checkpoints

[Experiment commands](../docs/EXPERIMENTS.md) · [Model definitions](../model/README.md) · [Application copies](../EnerMed/models/README.md)

For each `<model>` in `dlinear`, `itransformer` and `patchtst`, the repository includes the following files.

| Path | Producer | Consumer |
| --- | --- | --- |
| `pretrain/<model>_pretrained.pth` | [pretrain_remaining_models.py](../pretrain_remaining_models.py) | Baseline evaluation, C0 fine-tuning and comparison |
| `finetune/<model>_finetuned_c0_pretrained.pth` | [finetune_c0_and_eval.py](../finetune_c0_and_eval.py) | [compare_radar_pre_finetune.py](../compare_radar_pre_finetune.py) |
| `plots/<model>_finetuned_c0_radar.png` | C0 fine-tuning | Pattern MAE after adapting on C0 |
| `plots/radar_pre_vs_finetune_c0.png` | Comparison script | Before and after curves for each model |

The comparison loader expects the exact suffix `_finetuned_c0_pretrained.pth`. [save_checkpoint](../train_utils.py) appends `_pretrained.pth` to every supplied name.

## Reading the metadata

The K=7 files contain `model_state_dict`, `config` and `val_loss`. The bundled configurations record 24 input steps, 24 target steps, one channel, batch size 64, validation ratio 0.2 and seed 42. Pretraining records 20 epochs at 0.001. C0 fine-tuning records 10 epochs at 0.0001. The stored validation loss refers to the training script's validation subset. It does not measure held-out performance across all seven patterns.

Inspect a trusted K=7 checkpoint from the repository root without loading it onto a GPU.

```powershell
python -B -c "import torch; s = torch.load('checkpoint/pretrain/dlinear_pretrained.pth', map_location='cpu', weights_only=True); print(s['config'], s['val_loss'])"
```

The legacy `pretrain/lstm_pretrained_model.pth` and `finetune/lstm_finetuned_model.pth` were saved with a Python `args` object. Their scripts use different hard-coded paths. See the [K=5 notes](../docs/EXPERIMENTS.md) before loading them.

Treat these files as reference inputs. Train into a new output directory and point evaluation at it explicitly. The nested application has its own separate copy of the pretrained files.
