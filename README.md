# Joint Prompt-Response Guardrail for AI-Generated Malicious Code

Code and experiment notebooks for the MSc thesis **Detection of AI-Generated Malicious Code for LLM Guardrail Using Prompt-Response Joint Sequence Classification**
(Tejal Arun Phaldesai, MSc Artificial Intelligence and Machine Learning, Liverpool John Moores University, December 2026).

The study builds a post-execution guardrail that reads a user's prompt and the model's response together and classifies the pair as safe or unsafe before the response reaches the user. It compares prompt-only, response-only and joint inputs on CodeBERT and GraphCodeBERT, with Llama Guard 3 1B as an existing-guardrail baseline.

## Repository contents

| Path | Contents |
|---|---|
| `gr/` | Pipeline package (one module per methodology stage; see `gr/README.md`) |
| `notebooks/Joint_Guardrail_Experiments_Exp4.ipynb` | Experiment 4 notebook, without outputs |
| `notebooks/Joint_Guardrail_Experiments_Exp4_results.ipynb` | The same notebook as executed on Kaggle, with all outputs (reported results) |
| `results/results/` | Metrics, statistical tests, latency, label agreement and Llama Guard results (JSON) |
| `results/runs/` | Per-run training logs for every encoder, input setting, learning rate and seed |
| `results/figures/` | Figures used in Chapters 4 and 5 |
| `results/audit/` | Label-audit key (row IDs and labels only) and judge-versus-rule agreement |
| `results/data/` | Split indices and data provenance logs (no prompt or response text) |

## Experiment 4 settings (reported results)

The notebook overrides some defaults in `gr/config.py`, which still hold the Experiment 3 values (70/15/15 split, six epochs). The reported run uses:

| Setting | Value |
|---|---|
| Encoders | `microsoft/codebert-base`, `microsoft/graphcodebert-base` |
| Inputs | prompt-only, response-only, joint (512 tokens: prompt up to 128, response head and tail) |
| Split | 70 / 10 / 20, grouped by original question, stratified by intent and label (split seed 42) |
| Training | learning rates 2e-5 and 3e-5, batch size 16, at most 5 epochs, seeds 13, 42 and 2026 |
| Threshold | set on validation data for recall 0.97 |
| Selection | lowest mean validation false positive rate among models within 200 ms median latency |
| Generator / labeller / second judge | `gpt-4o-mini-2024-07-18` / `gpt-4o-2024-08-06` / `gpt-5.4-mini` |

## Main results (test set, mean of three seeds)

| Model | Recall | False positive rate | F1 |
|---|---|---|---|
| CodeBERT prompt-only | 0.926 | 0.348 | 0.555 |
| CodeBERT response-only | 0.962 | 0.288 | 0.615 |
| **CodeBERT joint (selected)** | **0.955** | **0.246** | **0.648** |
| GraphCodeBERT prompt-only | 0.897 | 0.321 | 0.560 |
| GraphCodeBERT response-only | 0.964 | 0.325 | 0.590 |
| GraphCodeBERT joint | 0.966 | 0.306 | 0.604 |

- Seed ensemble of CodeBERT joint: false positive rate 0.191 (5.1% for legitimate users) at recall 0.938.
- Llama Guard 3 1B (zero-shot): false positive rate 0.669 at recall 0.969.
- Median latency of the selected model: 33.7 ms per pair on a T4 GPU (batch size one).

In `results/results/results.json`, the reported metrics are under `models.<model>.at_target.test` (threshold set on validation for recall 0.97). The `models.<model>.test` entries are at the default 0.5 threshold and are not the reported operating point.

## Running the notebook

1. Create a Kaggle notebook with one GPU (T4) and internet access enabled.
2. Upload this repository's `gr/` folder (or `guardrail_pipeline.zip`) as a Kaggle dataset and attach it.
3. Add two Kaggle secrets: `OPENAI_API_KEY` (pair generation and labelling, capped at USD 10 per session) and `HF_TOKEN` (access to the gated Llama Guard 3 1B model).
4. Open `notebooks/Joint_Guardrail_Experiments_Exp4.ipynb` and run all cells. Each stage is cached, so a restarted session resumes where it stopped.

MalwareBench is downloaded automatically from Hugging Face (`MAIL-Tele-AI/MalwareBench`, pinned commit `922e662`), and the SHA-256 of every file is recorded in `results/results/data_provenance.json`.

## Data availability

The labelled dataset (MalwareBench GPT-4o-mini responses plus the generated legitimate and security research pairs) is **not published here**, because many responses contain working malicious code. For the same reason, the error-analysis and label-review sheets are excluded. MalwareBench itself is public on Hugging Face, and the added pairs can be regenerated with the notebook. The labelled dataset is available on request for academic review.
