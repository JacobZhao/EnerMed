# Forecasting models and the trial trainer

[Source map](../README.md) · [Trainer implementation](trainer.py) · [Application checkpoints](../../models/README.md)

`build_model(name, in_len, out_len, channels)` recognizes [dlinear](dlinear.py), [itransformer](itransformer.py) and [patchtst](patchtst.py). The constructors match the [root forecasting architectures](../../../model/README.md). Each tree has its own source files.

## Input contract

`TimeSeriesDataset` converts arrays to `float32` and adds a trailing channel dimension to a 2D input or target. With the supplied data, each batch is `[B, 24, 1]` and forecasts have the same shape as the targets. The trainer derives the dimensions from the first example and loads `state["model_state_dict"]` into that architecture. It uses CUDA when available, otherwise CPU. Its constructor also accepts `device="cpu"` directly.

## Lifecycle of one call

1. `evaluate_baseline` groups the entire loaded dataset by label. `_mae_loader` averages absolute errors, weighting each batch by its size.
2. `finetune_and_evaluate(U)` draws [prescription indices](../utils/README.md) and shuffles them with the configured NumPy seed. With exactly 500 rows and `val_ratio=0.2`, 400 train and 100 validate.
3. A fresh Adam optimizer trains the **existing** model with L1 loss. Validation MAE is calculated each epoch and discarded. There is no best-epoch restore.
4. The same full dataset is evaluated again. The method returns lists `(after - baseline, baseline, after)` ordered by label. It retains the new model weights.

In [main.py](../../main.py) the next round starts from those weights. The trainer does not write a checkpoint. The [strategy comparison](../../plot_strategy_radar.py) uses separate helpers, reloads weights for each trial and evaluates a separate half of the selected examples.

## Checks after a change

Load the intended checkpoint, run one batch and check prediction and target shapes for exact equality. Then check that each result has one finite entry per pattern and that the returned delta equals `after - baseline`. To compare independent probes, create a fresh trainer per probe or use the strategy runner's fresh-model path. Reusing an existing instance changes the experiment.
