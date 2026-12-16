# Runa-201M v2 · Ukrainian Instruct

[English](README.md) · [Українська](README.uk.md) · [SafeTensors · 403 MB](https://github.com/Mneeeeeew/Runa-open-weights/releases/download/v2.0.0/runa-201m-v2-fp16.safetensors)

Runa v2 (3B Balanced checkpoint) is a small decoder-only transformer for Ukrainian instruction following. Use it to study short answers, reading comprehension and the limits of small language models. It can invent facts, repeat the prompt or decline answerable questions. Verify its answers against the source text.

| Property | Value |
|---|---|
| Parameters | 201 360 384 |
| Layers / heads / hidden size | 16 / 16 / 1024 |
| Context / vocabulary (tokens) | 2048 / 32 768 |
| Architecture | RoPE, RMSNorm, SwiGLU |
| Weights | FP16 · SafeTensors |

## Run locally

Use Python 3.11–3.13 in a fresh virtual environment. The first command with `--download` fetches the weights next to the script and checks SHA-256. For manual installation, save the linked file in this same folder.

```bash
git clone https://github.com/Mneeeeeew/Runa-open-weights.git
cd Runa-open-weights/models/Runa-201M-v2
python -m pip install torch safetensors tokenizers
python generate.py --download --max-new-tokens 32 "Поясни, чому взимку дні коротші."
```

Subsequent runs work offline. CPU uses FP32. For an NVIDIA GPU, install a CUDA build of PyTorch and add `--device cuda` (BF16 when available, otherwise FP16). Keep the prompt, role markers and output within 2048 tokens. Shorten the passage or reduce `--max-new-tokens` if needed.

### Python

```python
from generate import generate

print(generate("Назви столицю України.", limit=16, device="cpu"))
```

Run from the model folder. The reference function reloads the weights on each call and uses greedy decoding without a KV cache. It adds BOS (1), the Ukrainian user and assistant markers, and stops at EOS (2) or the token limit. Pass only the user message.

## Evaluation on Ukrainian tasks

Local zero-shot evaluation of six models on the same examples. Scores are percentages. The first five tasks rank candidate completions by mean token log probability. The last three use normalized exact match on greedy outputs. The CLI demonstrates generation only.

![Accuracy by model and task, Ukrainian labels](benchmarks.png)

| Task | Runa v2 | % |
|---|---:|---:|
| UA-CBT | 68 / 240 | 28.3 |
| UP-Titles | 126 / 240 | 52.5 |
| Belebele | 261 / 900 | 29.0 |
| NMT (text subset) | 8 / 33 | 24.2 |
| Entity Binding (UA) | 102 / 192 | 53.1 |
| LMentry-UA | 32 / 360 | 8.9 |
| UA-SQuAD | 105 / 240 | 43.8 |
| NIAH (UA) | 79 / 180 | 43.9 |

On UA-SQuAD, 103 of 105 correct decisions were abstentions. Only 2 of 120 answerable questions matched the reference. Always abstaining would score 50% on this balanced sample. Belebele has four choices per question (25% chance). NMT covers 21 text-only items with cyclic option shifts, worth 33 points in total. This is not an official exam score.

Entity Binding tests person–object associations across 48 scenarios. NIAH tests retrieval of four digits among 4, 12 or 24 background sentences. Both are local diagnostics. Results depend on sample selection and scoring.

[All 48 scores](scores.csv) · Rows follow the task order above for each model. The lo and hi columns give 95% bootstrap intervals.

`r1/r2` Runa v1/v2 · `sm135/sm360` SmolLM2 Instruct · `q25` Qwen2.5-0.5B-Instruct · `q3` Qwen3-0.6B

[Eval-UA-tion](https://aclanthology.org/2024.unlp-1.13/) · [Belebele](https://aclanthology.org/2024.acl-long.44/) · [UA-SQuAD](https://huggingface.co/datasets/FIdo-AI/ua-squad) · [НМТ](https://testportal.gov.ua/wp-content/uploads/2026/01/NMT-2026_ukrayinska-mova_demo.pdf) · [NIAH](https://github.com/gkamradt/LLMTest_NeedleInAHaystack)

SHA-256 · `13cb965dce9b4e3c913a5ec3baa9860cc4e54e7bfb86d4b1fcab7f466e6c9fd4`
