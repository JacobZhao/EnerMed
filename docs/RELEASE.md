# Handoff and public release checklist

[Repository home](../README.md) · [Credential setup](../EnerMed/config/README.md) · [Offline verification](../EnerMed/README.md)

## Before sharing the original checkout

The original repository history contains a provider credential in an earlier version of `EnerMed/config/default.json`. The sanitized version leaves `llm.api_key` null and includes a short explanation. A later commit with an empty key does not remove the earlier version.

1. Revoke or rotate the old key with its issuing provider. Supply the replacement only through the appropriate environment variable. The placeholder in `_api_key_help` is documentation.
2. Keep the original history private. For a fresh public project, start from a reviewed, history-free export of the sanitized files in an empty directory outside the original repository. Publishing the existing branch or changing its visibility would expose older revisions.
3. If an existing shared remote must keep its history, coordinate remediation with the repository owner and collaborators. Review [GitHub's guidance on removing sensitive data](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository) before rewriting shared history. A separate export does not clean any existing remote or clone.
4. Review what can be redistributed. The full handoff includes processed building records, pickle datasets, clustering estimators, figures and model weights. Use a source-only export if those artifacts should stay private. Decide separately how to share authorized inputs, the manuscript and licensing information.

## What belongs in each export

| Contents | Source only | Full handoff |
| --- | --- | --- |
| Python source, English Markdown, sanitized default JSON and `.gitignore` | Included | Included |
| Processed CSVs, prepared arrays, models, checkpoints, plots and score tables | Omitted | Included |
| Git metadata and history, local config overrides, environment files, IDE files, bytecode, virtual environments and run directories | Omitted | Omitted |
| Source `electricity_cleaned.csv`, provider credentials and manuscript PDF | Omitted | Omitted |

The source-only version supports code review and the [candidate generator diagnostic](../EnerMed/src/bed/README.md). For the [first CPU evaluation](../README.md), supply `dataset/selections/k7_selected_top500.pkl` and `checkpoint/pretrain/dlinear_pretrained.pth` in their original paths. The [offline agent walkthrough](../EnerMed/README.md) expects the corresponding application paths under `EnerMed/data/selections/` and `EnerMed/models/`. The full version already provides these files.

## Verify a fresh export

Extract the chosen archive into an empty directory and enter its top-level folder. Before initializing Git, check that there is no `.git` directory or enclosing working tree. From PowerShell, verify the configuration without printing any secret.

```powershell
Test-Path -LiteralPath .git
git rev-parse --show-toplevel
python -B -c "import json, pathlib; d = json.loads(pathlib.Path('EnerMed/config/default.json').read_text(encoding='utf-8')); assert d['llm']['api_key'] is None; print('No inline API key')"
```

The first command should print `False`. The second should report that the folder is outside a Git repository. If it prints an enclosing path, extract elsewhere. Review hidden files and scan the export for credentials before sharing. For a **new** local repository, initialize only inside the extracted folder.

```powershell
git init -b main
git status --short --untracked-files=all
git add --dry-run .
```

Review the proposed paths. Keep local overrides in `runs/` or `EnerMed/config/*.local.json`. Ignore rules affect untracked files and do not remove previously committed material. The commands above do not contact a remote.
