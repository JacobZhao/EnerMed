# LLM outcome simulator

[Source map](../README.md) · [EnerMedAgent](enermed_agent.py) · [HTTP client and parser](../utils/llm.py)

`EnerMedAgent` predicts how a proposed mix might affect per-pattern MAE. [Candidate generation](../bed/README.md) and [scoring](../knowledge/README.md) happen in Python.

## Request and response

1. `build_prompt` supplies a Chinese system message and a JSON user message containing `belief_matrix`, `candidates`, `history[-5:]` and output instructions. The active loops send one candidate as a nested list. The prompt carries aggregate experiment state and excludes raw load windows.
2. `predict_outcomes` submits one chat request per candidate. `llm.n_samples` becomes the request field `n`. The configured provider must support the requested options.
3. Each `choices[i].message.content` should contain a numeric JSON array of exactly `K` entries in C0 through C(K-1) order. The sign is **after MAE minus baseline MAE**. A plausible seven-pattern response is

```json
[-0.003, 0.001, 0.0, -0.002, 0.004, 0.0, 0.001]
```

For this example C0 improves and C4 worsens. `parse_llm_vector` tries the complete text and a bracketed array, converts elements to floats and checks length. It does not enforce finite values. The agent skips unparseable choices and raises `ValueError` if none survive.

## Debugging a run

- A missing API key fails in `LLMClient.__init__`. Check [environment precedence](../../config/README.md) before inspecting the prompt.
- A provider error may include a response body. Redact logs before sharing. A successful HTTP request can still produce zero valid vectors.
- The selection score averages all parsed choices. The belief update uses the first parsed vector of the selected candidate. Track the number and order of accepted choices when investigating changing results.
- For a network-free integration check, use the [mocked chat example](../../README.md). For parser changes, check a valid seven-element array, a wrong-length array and a mixture of valid and invalid choices.
