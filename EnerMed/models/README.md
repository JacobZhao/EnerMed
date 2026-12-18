# Pretrained application weights

[Trainer](../src/models/README.md) · [Configuration](../config/README.md) · [Root checkpoint producers](../../checkpoint/README.md)

This directory holds binary weights. The network definitions live in [src/models](../src/models/README.md). At handoff, each weight file matched its namesake under `checkpoint/pretrain/`. Training a new root model leaves these copies untouched.

| `model.name` | `model.checkpoint_path` relative to `EnerMed/` | Compatibility |
| --- | --- | --- |
| `itransformer` | `./models/itransformer_pretrained.pth` | Default |
| `patchtst` | `./models/patchtst_pretrained.pth` | 4-step patches, stride 4 |
| `dlinear` | `./models/dlinear_pretrained.pth` | Per-channel projections, kernel size 7 |
| Legacy LSTM | `./models/lstm_pretrained_model.pth` | For the separate root LSTM experiment. The application factory has no LSTM branch. |

The three supported checkpoints use 24 input steps, 24 output steps and one channel. Change the model name and path together. For example, this JSON fragment can be merged into the existing `model` object while retaining its training settings.

```json
{
  "name": "dlinear",
  "checkpoint_path": "./models/dlinear_pretrained.pth"
}
```

For a new checkpoint, inspect its metadata and test a forward pass before starting a provider-backed run. A successful load alone does not verify that the data normalization or pattern definitions match.
