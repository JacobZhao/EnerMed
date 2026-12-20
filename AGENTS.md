# Working on EnerMed

This guide covers the whole repository. Start with [README.md](README.md), read the README nearest the files you will touch and use [the paper comparison](docs/PAPER.md) for research claims. Write handoff documentation in English.

## Find the correct execution path

| Task | Read first | Related code |
| --- | --- | --- |
| Building extraction and daily windows | [data](data/README.md) | `dataloader.py`, `utils.py` |
| Clustering and pool construction | [dataset](dataset/README.md) | `clustering.py`, `select_top_traces_k7.py` |
| Root pretraining, C0 experiment and plots | [experiments](docs/EXPERIMENTS.md), [models](model/README.md), [weights](checkpoint/README.md) | `train_utils.py` and root scripts with `build_model` |
| Sequential prescription search | [application](EnerMed/README.md), [call flow](EnerMed/src/README.md) | `EnerMed/main.py`, `EnerMed/src/` |
| Independent probes and strategy comparison | [application entry points](EnerMed/README.md) | `EnerMed/plot_strategy_radar.py` contains its own loop and fitting helpers |
| Provider, paths or budgets | [config](EnerMed/config/README.md) | `EnerMed/config/default.json`, `EnerMed/src/utils/llm.py` |

Run root scripts from the repository root. Use `python -B EnerMed/main.py` by filename for a configured online run. For interactive `src.*` imports, start in `EnerMed/`. The root `model/` and nested `EnerMed/src/models/` are independent. Likewise `dataset/` and `checkpoint/pretrain/` are distinct from the application's `data/` and `models/`.

## Preserve experiment meaning

- Establish whether the requested change concerns the current prototype or paper reproduction. Document any change to model resets, splits, trial budgets, priors, sampling or metric direction.
- Keep `X`, `Y` and labels row-aligned. A K-pattern selection requires labels `0..K-1`, K-entry vectors and K-by-K beliefs. Rows represent training sources and columns evaluation targets. Negative `after - baseline` means improvement.
- Check requested and realized sample counts separately. A capped cluster can reduce a trial's training set. Compare candidate uniqueness when changing the generator.
- The main trainer mutates its weights across calls. The strategy runner reloads the checkpoint and may use fallback weights. Include this distinction when reporting results.
- Avoid using illustrative plots or C0 training-set metrics as evidence for Table 1. Label mock, fallback and measured results separately.

## Local development and checks

1. Inspect `git status --short` before and after work. Preserve unrelated edits. Some IDE files, bytecode, figures and checkpoints are tracked in the original repository. Use `python -B` and separate output paths such as `runs/check/`.
2. Keep secrets out of source, patches, logs, prompts and examples. Leave `llm.api_key` null. Avoid displaying historical config contents. Use the [release checklist](docs/RELEASE.md) for exports.
3. Prefer offline checks for routine edits. A real provider run sends experiment history and may incur costs. Use it only when the task calls for it. Load pickle and Torch files only from a trusted source.
4. Select the smallest relevant check from the table. Report commands, observations and untested paths. Preserve the original data and weights during routine checks.

| Scope | Check |
| --- | --- |
| Data | Run the [partition assertions](dataset/README.md). For a new selection, update expected counts and validate both masks. |
| Forecasting | `python -B eval_cluster_radar.py --cpu --models dlinear --save_dir runs/check`. Compare the seven values with [reference values](docs/EXPERIMENTS.md). For a model change, include that model. |
| Training and file compatibility | Run the [short pretraining and C0 sequence](docs/EXPERIMENTS.md) into fresh directories. |
| Agent, BED or belief | Use the [two-round offline check](EnerMed/README.md) and [candidate diagnostic](EnerMed/src/bed/README.md). Check vector length, finite values and matrix shapes. |
| Documentation or configuration | Resolve relative links from each Markdown file, validate JSON, review commands and run `git diff --check`. Avoid printing credential-bearing diffs. |

There is no dedicated automated suite in this snapshot. Root `test.py` is the legacy LSTM evaluation script. Keep directory READMEs, defaults and commands in sync when behavior changes.
