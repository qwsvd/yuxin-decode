"""Controlled Chinese edits. Export identical prompts for offline third-party scoring."""

import argparse
import json
import re
import time
from pathlib import Path

from .bench import encode

# Synthetic minimal pairs. The same value occurs in several unrelated clauses.
GROUPS = [
    (
        "30日",
        "45日",
        ["到货后30日内支付尾款。", "设备免费试用30日。", "报价有效期为30日。"],
        ["结清剩余款项的期限", "体验产品的时长", "价格承诺能维持多久"],
    ),
    (
        "500元",
        "800元",
        ["每次差旅住宿上限为500元。", "新员工培训补贴为500元。", "设备遗失赔偿500元。"],
        ["出差住酒店的预算", "入职学习津贴", "弄丢机器要赔的钱"],
    ),
    (
        "09:00",
        "10:30",
        ["客服热线于09:00开放。", "仓库于09:00开始发货。", "财务于09:00开始对账。"],
        ["电话咨询开始时间", "包裹出库时间", "核对账目开始时间"],
    ),
    (
        "7天",
        "14天",
        ["普通商品退货期限为7天。", "系统日志保留7天。", "账号冻结7天后解锁。"],
        ["买家申请退货的期限", "运行记录存储时长", "恢复登录前的等待时间"],
    ),
]


def cases():
    for g, (old, new, lines, targets) in enumerate(GROUPS):
        for j, target in enumerate(targets):
            yield {
                "id": f"{g}-{j}",
                "lines": lines,
                "target": target,
                "old": old,
                "new": new,
                "gold": j + 1,
            }


def apply(lines, old, new, index):
    if (
        type(index) != int
        or not 1 <= index <= len(lines)
        or not old
        or lines[index - 1].count(old) != 1
    ):
        raise ValueError("Ambiguous or missing edit location")
    result = lines.copy()
    result[index - 1] = result[index - 1].replace(old, new, 1)
    return "\n".join(result)


def prompt(c):
    return (
        "只修改"
        + c["target"]
        + "，将"
        + c["old"]
        + "改为"
        + c["new"]
        + "。应修改哪一行？只回答行号数字。\n"
        + "\n".join(f"{i}. {s}" for i, s in enumerate(c["lines"], 1))
    )


def lexical(c):
    return max(
        range(1, len(c["lines"]) + 1),
        key=lambda i: len(set(c["target"]) & set(c["lines"][i - 1])),
    )


def score(c, answer):
    expected = apply(c["lines"], c["old"], c["new"], c["gold"])
    if not re.fullmatch("[1-3]", str(answer).strip()):
        return "invalid"
    actual = apply(c["lines"], c["old"], c["new"], int(answer))
    return "exact" if actual == expected else "wrong_line"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export", action="store_true")
    p.add_argument("--answers", type=Path)
    p.add_argument("--label", default="external")
    p.add_argument("--out", type=Path, default=Path("local-edits.json"))
    a = p.parse_args()
    data = list(cases())
    if a.export:
        print(
            json.dumps({c["id"]: prompt(c) for c in data}, ensure_ascii=False, indent=2)
        )
        return
    if a.answers:
        answers = json.loads(a.answers.read_text(encoding="utf-8-sig"))
        if set(answers) != {c["id"] for c in data}:
            raise ValueError("Supply every case ID exactly once")
        label = a.label
    else:
        import torch
        from tokenizers import Tokenizer

        from .model import Qwen

        torch.set_num_threads(4)
        root = Path(".weights")
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        model = Qwen(root, 512)
        digits = [tok.encode(str(i)).ids[0] for i in range(1, 4)]
        answers = {}
        label = "Qwen2.5-0.5B-Instruct / constrained digits"
    rows = []
    for c in data:
        row = {
            "id": c["id"],
            "gold": c["gold"],
            "prompt": prompt(c),
            "rule": lexical(c),
        }
        if not a.answers:
            model.rewind(0)
            t = time.perf_counter()
            with torch.inference_mode():
                logits = model.forward(encode(tok, prompt(c)), last=True)[0, digits]
            answers[c["id"]] = 1 + int(logits.argmax())
            row["ms"] = (time.perf_counter() - t) * 1000
            row["digit_logits"] = logits.tolist()
        row["answer"] = answers[c["id"]]
        row["result"] = score(c, row["answer"])
        rows.append(row)
    report = {
        "model": label,
        "exact": sum(r["result"] == "exact" for r in rows),
        "rule_exact": sum(r["rule"] == r["gold"] for r in rows),
        "total": len(rows),
        "cases": rows,
    }
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(label, report["exact"], "rule", report["rule_exact"], "total", len(rows))


if __name__ == "__main__":
    main()
