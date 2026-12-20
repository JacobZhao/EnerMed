# Running the EnerMed application

[Repository home](../README.md) · [Configuration](config/README.md) · [Source map](src/README.md) · [Paper comparison](../docs/PAPER.md)

Use the Python environment from the repository README. The examples on this page start at the **repository root**. The nested directory contains the application, its own inputs and three entry points.

| Script | Starting weights and evaluation | What it writes |
| --- | --- | --- |
| [main.py](main.py) | Loads one trainer. Every probe changes the same model. Each baseline reflects the weights immediately before that call. Evaluation covers the full selected pool, including training rows. | Configured radar and belief plots, plus round logs on stdout |
| [plot_strategy_radar.py](plot_strategy_radar.py) | Reloads the checkpoint for each probe and each comparison. Splits each cluster randomly into support and evaluation halves. | `data/plots/strategy_radar_2x2.png` and console metrics |
| [plot_strategy_radar_demo.py](plot_strategy_radar_demo.py) | Plots fixed example numbers. No training, data loading or LLM call. | `data/plots/strategy_radar_2x2_demo.png` |

Output paths above are relative to this directory. Default plots are already present and running a script with those paths will replace them. None of these entry points saves the final trained weights.

## Exercise the loop offline

This PowerShell block runs two short rounds and the final fit with the bundled DLinear checkpoint. It supplies a fixed zero prediction in memory for every LLM request. The real data loader, candidate generator, scoring, optimizer, trainer and plotting functions run. This checks the integration only. The simulated outcomes have no experimental meaning.

```powershell
Push-Location EnerMed
try {
@'
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import main

out = Path(tempfile.mkdtemp(prefix="enermed-check-"))
cfg = main.load_config("config/default.json")
cfg["llm"].update(api_key="offline", base_url="https://example.invalid", n_samples=1)
cfg["model"].update(name="dlinear", checkpoint_path="models/dlinear_pretrained.pth", finetune_epochs=1)
cfg["loop"].update(max_rounds=2, min_rounds=2, convergence_patience=2)
cfg["output"] = {k + "_path": str(out / (k + ".png")) for k in ("radar", "belief")}
reply = {"choices": [{"message": {"content": json.dumps([0.0] * cfg["n_patterns"])}}]}
with patch.object(main, "load_config", return_value=cfg), patch.object(main.LLMClient, "chat", return_value=reply) as chat:
    main.main()
    assert chat.call_count == 2 * cfg["bed"]["candidates"]
assert all(Path(p).stat().st_size > 0 for p in cfg["output"].values())
print("Offline check passed", out)
'@ | python -B -
} finally {
    Pop-Location
}
```

The fixed zero predictions yield `best_utility=0.0000` during the two probes. The measured changes can still be nonzero because the trainer fits a real model. Look for two `[Round ...]` records, `Final prescription (weights)`, two image paths and `Offline check passed`. The temporary directory is printed for inspection. The patch exists only inside this Python process. Running `main.py` directly uses the configured provider.

## Run with a provider

Follow the [configuration guide](config/README.md) to set a private config path, separate output paths and a process environment variable. The default loop makes five candidate requests per round for five rounds. Each request asks for three choices. Actual usage depends on responses and retries.

- `python -B EnerMed/main.py` runs the sequential loop. It honors `ENERMED_CONFIG`. The final radar compares the model immediately before and after the **final** prescription. The belief plot includes round zero.
- `python -B EnerMed/plot_strategy_radar.py` always loads `EnerMed/config/default.json`. It ignores `ENERMED_CONFIG` and writes to a fixed path. Use a disposable copy to preserve the existing figure.
- `python -B EnerMed/plot_strategy_radar_demo.py` redraws the illustrative figure in place.

## Interpret the strategy comparison

The four panels, in reading order, show the checkpoint baseline, BED prescription, the highest-error pattern alone and a uniform random draw from pooled support rows. The label `All-data` refers to a draw capped at `total_size`. With the supplied data there are 250 support rows per pattern, so a single-pattern prescription can supply only 250 of the requested 500 rows. The training budget remains `ceil(total_size / batch_size) * finetune_epochs`, or 40 updates with defaults.

Search and final reporting reuse the evaluation half. Initial pattern means also use the full selection. Treat this as an exploratory comparison. If the log contains `BED search failed`, the script used `bed.fallback_weights` after an exception. The resulting figure still labels the strategy as BED. Record that fallback explicitly.

For a new experiment, retain the sanitized configuration, actual selected counts, provider/model identifier, checkpoint identity, random seeds, console log and both figures. Review logs for provider error text before sharing.
