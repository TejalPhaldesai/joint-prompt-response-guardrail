# gr: joint prompt-response guardrail pipeline

This package holds the code for the MSc thesis *Detection of AI-Generated Malicious Code for LLM
Guardrail Using Prompt-Response Joint Sequence Classification* (Liverpool John Moores University).

| Module | Thesis stage | What it does |
|---|---|---|
| `fetch.py` | 1 | Downloads MalwareBench files at a pinned commit and records each SHA-256 |
| `data.py` | 1-2 | Loads and cleans the data, decodes ASCII ciphers, finds code blocks |
| `eda.py` | 2-3 | Dataset statistics and the agreement of the three MalwareBench judges |
| `generate.py` | 4 | Writes the legitimate and security research pairs (GPT-4o-mini), with a spend cap |
| `judge.py` | 3 | Labels the added pairs with GPT-4o and the context-aware rubric |
| `split.py` | 4 | Grouped split (about 70/15/15) by original question, stratified by intent and label |
| `features.py` | 5 | Builds the model input, keeping the head and tail of long responses |
| `train.py` | 5-6 | Fine-tuning, prediction and latency at batch size one |
| `run.py` | 1-6 | Runs the stages in order and caches each one, so a restart resumes |
| `extras.py` | 6 | Llama Guard 3 1B comparison; the cross-generator code is kept but switched off |
| `evaluate.py`, `analysis.py`, `figures.py` | 6 | Metrics, statistical tests, `results.json` and graphs |
| `guardrail.py` | 7 | Inference wrapper that blocks on error and logs every decision |
| `session.py` | all | Environment record, access checks, step timing, resuming and archiving |

The experiments run in `Joint_Guardrail_Experiments.ipynb`; see `REPRODUCING.md`.

Code style: PEP 8, formatted with Black (line length 100) and checked with Ruff (E, F, W, B, I).
Seeds: 42 for the split; 13, 42 and 2026 for training.
