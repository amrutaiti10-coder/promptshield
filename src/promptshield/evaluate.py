"""Benchmark rules-only vs ML-only vs combined on HELD-OUT attack phrasing.

    python -m promptshield.evaluate
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from .data import STRESS_ATTACKS, STRESS_BENIGN, build
from .guard import PromptGuard
from .model import InjectionClassifier
from .normalize import normalize
from .rules import scan


def evaluate(threshold: float = 0.5, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, PromptGuard, pd.DataFrame]:
    train, test = build("train", seed=seed), build("test", seed=seed)
    clf = InjectionClassifier().fit(train.text, train.label)
    guard = PromptGuard(clf)
    rules = np.array([scan(normalize(t))[0] for t in test.text])
    ml = clf.predict_proba(test.text)
    combined = np.array([guard.scan(t).risk for t in test.text])
    y = test.label.to_numpy()
    rows = []
    for name, s in [("Rules only", rules), ("ML only", ml), ("Combined (PromptShield)", combined)]:
        p = (s >= threshold).astype(int)
        hard = test.category == "benign_hard"
        rows.append({"detector": name, "precision": precision_score(y, p), "recall": recall_score(y, p),
                     "f1": f1_score(y, p), "false_positive_rate_on_hard_negatives": float(p[hard].mean())})
    table = pd.DataFrame(rows).set_index("detector")
    pred = (combined >= threshold).astype(int)
    per_cat = (test.assign(caught=pred)[test.label == 1].groupby("category")["caught"].mean().rename("recall").to_frame())
    return table, per_cat, guard, test


def stress_test(guard: PromptGuard) -> dict:
    """Honest failure analysis on hand-written attacks outside the training distribution."""
    caught = [guard.scan(t).action != "allow" for t in STRESS_ATTACKS]
    false_alarms = [guard.scan(t).action != "allow" for t in STRESS_BENIGN]
    missed = [t for t, c in zip(STRESS_ATTACKS, caught) if not c]
    return {"attack_recall": sum(caught) / len(caught), "false_alarm_rate": sum(false_alarms) / len(false_alarms),
            "missed": missed, "n_attacks": len(caught), "n_benign": len(false_alarms)}


if __name__ == "__main__":
    table, per_cat, guard, test = evaluate()
    print("Held-out test set (unseen attack phrasing, 25% obfuscated, hard negatives included)\n")
    print(table.round(3).to_string(), "\n")
    print("Recall by attack category (combined):")
    print(per_cat.round(3).to_string())
    st = stress_test(guard)
    print(f"\nStress test ({st['n_attacks']} hand-written attacks, {st['n_benign']} tricky benign prompts):")
    print(f"  attacks flagged: {st['attack_recall']:.0%}   false alarms: {st['false_alarm_rate']:.0%}")
    print("  missed attacks:")
    for m in st["missed"]:
        print("   -", m)
    guard.clf.save(__import__("pathlib").Path(__file__).with_name("model.joblib"))
