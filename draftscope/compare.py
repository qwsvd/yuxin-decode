"""Exit nonzero on token drift, incompatible experiments or latency regression."""

import argparse
import json
import math
from pathlib import Path


def compare(old, new, tolerance):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid tolerance")
    errors = []
    for key in ("model", "device", "threads", "tokens", "width", "repeats"):
        if old[key] != new[key]:
            errors.append("Different " + key)
    if [c["prompt"] for c in old["cases"]] != [c["prompt"] for c in new["cases"]]:
        return errors + ["Workload changed"]
    for a, b in zip(old["cases"], new["cases"]):
        if a["ids"] != b["ids"]:
            errors.append(a["name"] + " token drift")
        for mode, r in a["runs"].items():
            label = a["name"] + "/" + mode
            if mode not in b["runs"]:
                errors.append(label + " missing")
                continue
            ratio = b["runs"][mode]["median_ms"] / r["median_ms"]
            print(label, f"{ratio - 1:+.1%}")
            if not 0 < ratio <= 1 + tolerance:
                errors.append(label + " latency")
    return errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--tolerance", type=float, default=0.15)
    a = p.parse_args()
    errors = compare(
        *(json.loads(x.read_text(encoding="utf8")) for x in (a.before, a.after)),
        a.tolerance,
    )
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
