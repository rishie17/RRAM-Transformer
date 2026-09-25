"""Single source of truth for every number that could enter the paper (rule 5).

Scripts call `put(key, value, **meta)`; figures and tables call `get(key)`.
No number is ever typed by hand.
"""

from __future__ import annotations

import json
import os
import subprocess
import time

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "NUMBERS.json")


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()[:10]
    except Exception:
        return "unknown"


def load() -> dict:
    if not os.path.exists(PATH):
        return {}
    with open(PATH) as f:
        return json.load(f)


def put(key: str, value, **meta) -> None:
    data = load()
    data[key] = {"value": value, "commit": _commit(),
                 "written": time.strftime("%Y-%m-%d %H:%M"), **meta}
    with open(PATH, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def get(key: str):
    d = load()
    if key not in d:
        raise KeyError(f"{key} not in NUMBERS.json — the script that computes it "
                       f"must call put() first; no hand-typed numbers")
    return d[key]["value"]


if __name__ == "__main__":
    d = load()
    print(f"{len(d)} keys in {PATH}")
    for k in sorted(d):
        v = d[k]["value"]
        s = str(v)
        print(f"  {k:<44} {s[:60]}{'...' if len(s) > 60 else ''}  [{d[k]['commit']}]")
