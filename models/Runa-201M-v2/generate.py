"""Single-turn greedy inference for Runa-201M v2."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from runa_model import RunaConfig, RunaLM

ROOT = Path(__file__).resolve().parent
FILE = ROOT / "runa-201m-v2-fp16.safetensors"
SHA = "13cb965dce9b4e3c913a5ec3baa9860cc4e54e7bfb86d4b1fcab7f466e6c9fd4"
URL = "https://github.com/Mneeeeeew/Runa-open-weights/releases/download/v2.0.0/" + FILE.name


def verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA:
        raise ValueError("Weight checksum mismatch. Check the file and download again.")


def download():
    if not FILE.exists():
        tmp = FILE.with_suffix(".part")
        with urlopen(URL, timeout=120) as response, tmp.open("wb") as stream:
            for chunk in iter(lambda: response.read(1048576), b""):
                stream.write(chunk)
        verify(tmp)
        tmp.replace(FILE)


@torch.inference_mode()
def generate(prompt, limit=48, device="cpu"):
    verify(FILE)
    config = RunaConfig.from_dict(json.loads((ROOT / "config.json").read_text()))
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    ids = [1]
    for text in ("\nКористувач:\n", prompt, "\nАсистент:\n"):
        ids.extend(tok.encode(text, add_special_tokens=False).ids)
    if not prompt.strip() or limit < 1 or len(ids) + limit > config.max_seq_len:
        raise ValueError("Provide a nonempty prompt and reserve 1 or more new tokens within 2048 tokens.")
    model = RunaLM(config)
    state = load_file(str(FILE))
    state["lm_head.weight"] = state["embedding.weight"]
    model.load_state_dict(state, strict=True)
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model.to(device=device, dtype=dtype).eval()
    output = []
    for _ in range(limit):
        scores = model(torch.tensor([ids], device=device))
        token = scores[0, -1].argmax().item()
        del scores
        if token == 2:
            break
        output.append(token)
        ids.append(token)
    return tok.decode(output, skip_special_tokens=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args()
    if args.download:
        download()
    print(generate(args.prompt, args.max_new_tokens, args.device))
