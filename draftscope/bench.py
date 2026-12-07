"""Paired benchmark. Rotate execution order and fail on any token divergence."""

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .decode import generate
from .model import Qwen

CASES = {
    "copy": "请逐字复制以下内容，只输出原文。\\n杭州研发中心计划在周三下午三点进行服务升级。升级期间，用户仍然可以正常浏览历史订单。若出现异常，请联系值班工程师并提供订单编号。".replace(
        "\\n", "\n"
    ),
    "edit": "只输出修改后的代码，把 timeout 从 30 改成 60，其他内容保持不变。\n\ndef fetch_order(client, order_id):\n    response = client.get('/orders/' + str(order_id), timeout=30)\n    response.raise_for_status()\n    return response.json()",
    "open": "为什么数据库的索引可以加快查询，却可能拖慢写入？用生活中的例子解释。",
    "pattern": "继续写到 12，只输出列表。\n01 | shard_01 | ready\n02 | shard_02 | ready\n03 | shard_03 | ready",
}


def encode(tok, text):
    return tok.encode(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
        + text
        + "<|im_end|>\n<|im_start|>assistant\n",
        add_special_tokens=False,
    ).ids


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path(".weights"))
    p.add_argument("--prompt")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    for key, n in {"tokens": 64, "width": 8, "repeats": 3, "threads": 4}.items():
        p.add_argument("--" + key, type=int, default=n)
    p.add_argument("--out", type=Path, default=Path("local.json"))
    a = p.parse_args()
    if min(a.tokens, a.width, a.repeats, a.threads) < 1:
        p.error("All counts must be positive")
    torch.set_num_threads(a.threads)
    tok = Tokenizer.from_file(str(a.weights / "tokenizer.json"))
    cases = {"custom": a.prompt} if a.prompt else CASES
    prompts = {k: encode(tok, v) for k, v in cases.items()}
    m = Qwen(a.weights, max(map(len, prompts.values())) + a.tokens, a.device)
    generate(m, next(iter(prompts.values())), 5, "greedy")
    modes = ["greedy", "fixed", "yuxin"]
    report = {
        "model": "Qwen2.5-0.5B-Instruct",
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "os": platform.system(),
        "device": a.device,
        "threads": a.threads,
        "width": a.width,
        "tokens": a.tokens,
        "repeats": a.repeats,
        "cases": [],
    }
    for name, ids in prompts.items():
        runs = {k: [] for k in modes}
        ref = None
        for r in range(a.repeats):
            for mode in modes[r % 3 :] + modes[: r % 3]:
                result = generate(m, ids, a.tokens, mode, a.width)
                if ref is None:
                    ref = result["ids"]
                if ref != result["ids"]:
                    raise RuntimeError(
                        f"Token divergence: {name}/{mode}/{r}, {ref} vs {result['ids']}"
                    )
                runs[mode].append(result)
        row = {
            "name": name,
            "prompt": cases[name],
            "input_tokens": len(ids),
            "ids": ref,
            "output": tok.decode(ref),
            "runs": {},
        }
        seen = set(ref)
        for mode, group in runs.items():
            med = statistics.median(x["total_ms"] for x in group)
            trace = min(group, key=lambda x: abs(x["total_ms"] - med))["events"]
            for e in trace:
                seen.update(e["draft"])
            row["runs"][mode] = {
                "median_ms": med,
                "events": trace,
                "samples": [
                    {k: x[k] for k in ("total_ms", "prefill_ms")} for x in group
                ],
            }
            print(name, mode, round(med), len(ref), flush=True)
        row["pieces"] = {
            str(i): tok.decode([i], skip_special_tokens=False) or str(i)
            for i in sorted(seen)
        }
        report["cases"].append(row)
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
