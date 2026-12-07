"""Check every published output position against independent Transformers logits."""

import argparse
import json
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer

from .bench import encode


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path, nargs="?", default=Path("docs/results.json"))
    a = p.parse_args()
    torch.set_num_threads(4)
    tok = Tokenizer.from_file(".weights/tokenizer.json")
    model = transformers.Qwen2ForCausalLM.from_pretrained(
        ".weights",
        dtype=torch.float32,
        local_files_only=True,
        attn_implementation="eager",
    ).eval()
    print("Transformers", transformers.__version__)
    for c in json.loads(a.report.read_text(encoding="utf8"))["cases"]:
        prompt = encode(tok, c["prompt"])
        ids = c["ids"]
        # Teacher forcing is sufficient by induction when every greedy choice matches.
        x = torch.tensor([prompt + ids[:-1]])
        logits = model(x, use_cache=False).logits[0, len(prompt) - 1 :]
        pred = logits.argmax(-1).tolist()
        if pred != ids:
            raise RuntimeError(
                f"{c['name']} differs at {[i for i, (a, b) in enumerate(zip(ids, pred)) if a != b]}"
            )
        print(c["name"], len(ids), "matched")


if __name__ == "__main__":
    main()
