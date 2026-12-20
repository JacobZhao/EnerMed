# Application configuration

[Application guide](../README.md) · [Runtime code](../main.py) · [Default JSON](default.json)

## Credentials and paths

Keep `llm.api_key` set to JSON `null`. The neighboring `_api_key_help` text explains the placeholders and is ignored by the application. A nonempty string in `api_key` has priority over the environment, including a literal placeholder such as `<YOUR_KEY>`. Neither entry point loads a `.env` file.

| Value in `llm.base_url` | Environment variable used when the JSON key is empty |
| --- | --- |
| Contains the lowercase substring `dashscope` | `DASHSCOPE_API_KEY` |
| Any other endpoint | `OPENAI_API_KEY` |

The supplied endpoint is DashScope in compatible mode. The client appends `/chat/completions`. Verify the destination before setting credentials. For another provider change both `llm.base_url` and `llm.model` in the local JSON. The two JSON fields control the destination and model even when `OPENAI_BASE_URL` or `OPENAI_MODEL` is set.

[main.py](../main.py) takes the config filename from `ENERMED_CONFIG` or uses `EnerMed/config/default.json`. A relative config filename follows the shell working directory. Inside the JSON, relative data, checkpoint and plot paths resolve from `EnerMed/`, even when the config lives elsewhere. [plot_strategy_radar.py](../plot_strategy_radar.py) always opens `default.json` and has its own output path.

## Example provider run

Start from the repository root in PowerShell with the environment activated. The block creates a unique run directory under ignored `runs/`. It prompts for a previously issued DashScope key without placing the value in shell history or JSON. Run it only when you intend to send requests and use provider credits.

```powershell
$run = Join-Path (Get-Location) ("runs/agent-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $run | Out-Null
$cfg = Get-Content -Raw EnerMed/config/default.json | ConvertFrom-Json
$cfg.llm.api_key = $null
$cfg.output.radar_path = Join-Path $run "radar.png"
$cfg.output.belief_path = Join-Path $run "belief.png"
$configPath = Join-Path $run "run.json"
[IO.File]::WriteAllText($configPath, ($cfg | ConvertTo-Json -Depth 8), [Text.UTF8Encoding]::new($false))
$env:ENERMED_CONFIG = $configPath
$secret = Read-Host "DashScope API key" -AsSecureString
try {
    $env:DASHSCOPE_API_KEY = [Net.NetworkCredential]::new("", $secret).Password
    python -B EnerMed/main.py
} finally {
    Remove-Item Env:DASHSCOPE_API_KEY, Env:ENERMED_CONFIG -ErrorAction SilentlyContinue
    $secret.Dispose()
}
```

Use a fresh shell for this example. Cleanup removes both process variables. For a persistent set of non-secret overrides, `EnerMed/config/experiment.local.json` also matches an ignore rule. Only point `ENERMED_CONFIG` at it for runs that should use it.

## What controls the run

| JSON field | Supplied setting | Effect |
| --- | --- | --- |
| `data_path`, `n_patterns` | `./data/selections/k7_selected_top500.pkl`, 7 | Labels must cover 0 through 6. This count also determines vector and matrix dimensions. |
| `total_size` | 500 | Target rows per prescription before the validation split. Sampling caps each pattern at its available size. |
| `llm` | `qwen-plus`, temperature 0, `n_samples=3`, `max_tokens=null` | Requests three choices using `n` and omits the token cap. See [response contract](../src/agents/README.md). |
| `bed` | 5 candidates, pool 10, `min_weight=0`, `max_nonzero=5` | Controls [candidate generation](../src/bed/README.md). `fallback_weights` is used only by the strategy script. |
| `knowledge` | `lr=1`, `eps=0.0003`, `update_scale=100` | Controls the [belief update](../src/knowledge/README.md) and stability test. |
| `trainer.seed` | 42 | Used in NumPy sampling and data splits. Torch shuffling, dropout and provider output can still vary. |
| `model` | `itransformer`, 5 epochs, learning rate 0.0001, batch 64, validation ratio 0.2 | Choose a matching [checkpoint](../models/README.md). |
| `loop` | `max_rounds=5`, `min_rounds=5`, `convergence_patience=5` | Earliest convergence check is at the last round. |
| `output` | `radar_path`, `belief_path` | Set both keys for `main.py`. They are resolved on startup. |

To use newly trained root weights, set `model.name` to the exact model key and `model.checkpoint_path` to a path such as `../runs/pretrain/dlinear_pretrained.pth`. Keep `data_path` aligned with the selection used for that experiment.
