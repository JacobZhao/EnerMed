# Forecasting architectures for the root scripts

[Root experiments](../docs/EXPERIMENTS.md) · [Checkpoint formats](../checkpoint/README.md) · [Application trainer](../EnerMed/src/models/README.md)

The three K=7 models accept `[batch, input_steps, channels]` and return `[batch, forecast_steps, channels]`. [TimeSeriesDataset](../train_utils.py) converts the supplied arrays to `float32` and appends one channel. Both sequence lengths are 24 in the stored checkpoints.

| CLI key | File | What happens in a forward pass |
| --- | --- | --- |
| `dlinear` | [dlinear.py](dlinear.py) | A width-7 moving average separates trend and residual. Independent linear heads project both parts per channel and add their forecasts. |
| `itransformer` | [itransformer.py](itransformer.py) | A linear layer embeds each variable's entire history as a token. A transformer encoder and projection predict the horizon. The bundled input has one variable. |
| `patchtst` | [patchtst.py](patchtst.py) | Length-4 patches at stride 4 give six tokens for a 24-step univariate input. A transformer encoder, mean pooling and a linear head produce the forecast. |

Both transformer constructors default to width 128, four heads, three encoder layers and dropout 0.1. A checkpoint's tensor shapes must match the constructor used at loading time.

## Where to make changes

The root scripts each define `build_model` in [pretraining](../pretrain_remaining_models.py), [evaluation](../eval_cluster_radar.py), [C0 fine-tuning](../finetune_c0_and_eval.py) and [comparison](../compare_radar_pre_finetune.py). The nested [application factory](../EnerMed/src/models/trainer.py) imports separate model files. Check all intended consumers when introducing a model or changing constructor arguments.

[**lstm.py**](lstm.py) belongs to the earlier K=5 path. It accepts an `Args` object, constructs an LSTM and uses `squeeze` on its projection. The legacy loader passes daily vectors and the evaluation uses CV-RMSE. Its input layout, checkpoint metadata and metric differ from the K=7 scripts. Passing `--models lstm` to those scripts raises an unknown-model error.
