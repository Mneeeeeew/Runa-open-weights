# Runa Open Weights

**English** · [Українська](README.uk.md) · [Releases](https://github.com/Mneeeeeew/Runa-open-weights/releases) · [Apache 2.0](LICENSE)

Runa is a family of small language models for local experiments with PyTorch. Choose **Runa-201M v2** to follow instructions in Ukrainian. Choose **Runa-46M** or **Runa-116M** to continue English text or study how model size affects prediction.

## Models and downloads

| Model | Language and task | Parameters | Context (tokens) | Download |
|---|---|---:|---:|---|
| [**Runa-201M v2**](models/Runa-201M-v2/README.md) | Ukrainian instructions | 201 360 384 | 2 048 | [FP16 SafeTensors](https://github.com/Mneeeeeew/Runa-open-weights/releases/download/v2.0.0/runa-201m-v2-fp16.safetensors) |
| [Runa-116M](models/Runa-116M/README.md) | English completion | 116 040 960 | 512 | [FP32 SafeTensors](https://github.com/Mneeeeeew/Runa-open-weights/releases/download/v1.0.0/runa-116m-f32.safetensors) |
| [Runa-46M](models/Runa-46M/README.md) | English completion | 46 423 552 | 512 | [FP32 SafeTensors](https://github.com/Mneeeeeew/Runa-open-weights/releases/download/v1.0.0/runa-46m-f32.safetensors) |

Each model directory includes its configuration and tokenizer. Weights are hosted on GitHub Releases. The English models share a tokenizer. Runa-201M v2 uses its own vocabulary and chat format.

## Run locally

Start in a fresh Python 3.11–3.13 environment. Run the commands from the repository root after cloning.

```bash
git clone https://github.com/Mneeeeeew/Runa-open-weights.git
cd Runa-open-weights
```

### Runa-201M v2 · Ukrainian instructions

```bash
python -m pip install -r requirements.txt
python models/Runa-201M-v2/generate.py --download --max-new-tokens 32 "Поясни, чому взимку дні коротші."
```

The first run downloads about 403 MB and verifies SHA-256. Omit `--download` for offline use. The default device is CPU. Add `--device cuda` with a CUDA-enabled PyTorch build. The 2,048-token limit includes the prompt, role markers and answer.

[Python examples and evaluation details](models/Runa-201M-v2/README.md) · [SHA-256](models/Runa-201M-v2/SHA256SUMS.txt)

### Runa-46M · Runa-116M

Download one FP32 file from the table and save it under its original name in the matching folder. For example, use `models/Runa-116M/runa-116m-f32.safetensors`.

```bash
python -m pip install .
runa-generate --model-dir models/Runa-116M --prompt "The scientist discovered that" --max-new-tokens 80 --temperature 0.8 --top-k 40
```

For the smaller model, change the directory to `models/Runa-46M`. Both models continue a text prefix without chat roles. Use `--temperature 0` for greedy decoding.

[Python API, training data and architecture](BASE_MODELS.md) · [SHA-256](release-assets/SHA256SUMS.txt) · [Checkpoint metadata](release-assets/manifest.json)

## Evaluation

### Runa-201M v2 · Eight Ukrainian tasks

We evaluated six models on the same Ukrainian prompts without worked examples. Runa v2 selected the correct headline in **126 of 240** UP-Titles examples and answered **261 of 900** Belebele questions correctly. The matrix shows accuracy in percent. Dark cells mark the highest score in each row.

![Accuracy across six models and eight Ukrainian tasks](models/Runa-201M-v2/benchmarks.png)

On UA-SQuAD, **103 of 105** correct decisions were appropriate abstentions. Only two answers matched a fact in the passage. The NMT row reports a percentage of 33 possible points on a text-only subset. Runa v1 in the matrix is an earlier Ukrainian 201M checkpoint, separate from the English models released under v1.0.0.

[All 48 results with confidence intervals (CSV)](models/Runa-201M-v2/scores.csv)

### Runa-46M · Runa-116M · WikiText-2

| Model | Training tokens | Loss ↓ | Perplexity ↓ |
|---|---:|---:|---:|
| Runa-46M | 400 015 360 | 4.2849 | 72.5949 |
| Runa-116M | 1 998 848 000 | 3.4474 | 31.4190 |

Both checkpoints were evaluated on 279,022 English test tokens with a 512-token window and stride 256. Lower values indicate better next-token prediction. These metrics and Ukrainian task accuracy measure different abilities.

## Limitations and license

The models may repeat text, invent facts or produce biased answers. Check outputs against reliable sources. The releases include inference weights and code. Training corpora and optimizer states are excluded.

Runa code and weights are released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party credits.\n