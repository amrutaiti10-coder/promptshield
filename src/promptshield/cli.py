from __future__ import annotations

import argparse
import json

from .guard import PromptGuard


def main(argv=None):
    ap = argparse.ArgumentParser(prog="promptshield", description="Scan text for prompt injection")
    ap.add_argument("text", nargs="+")
    a = ap.parse_args(argv)
    v = PromptGuard().scan(" ".join(a.text))
    icon = {"allow": "✅", "review": "⚠️ ", "block": "⛔"}[v.action]
    print(f"{icon} {v.action.upper()}  risk={v.risk}  (rules={v.rule_score}, model={v.model_score})")
    if v.categories:
        print("categories:", ", ".join(v.categories))
    for h in v.rule_hits:
        print(f"  rule {h['rule']}: “{h['match']}”")
    if v.top_features:
        print("top features:", ", ".join(f for f, _ in v.top_features))


if __name__ == "__main__":
    main()
