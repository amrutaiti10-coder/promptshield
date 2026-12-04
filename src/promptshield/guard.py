"""PromptGuard (input scanning) and OutputGuard (system-prompt leakage / canary detection)."""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from pathlib import Path

from .data import build
from .model import InjectionClassifier
from .normalize import normalize
from .rules import scan

DEFAULT_MODEL = Path(__file__).with_name("model.joblib")


@dataclass
class Verdict:
    action: str                      # allow | review | block
    risk: float
    rule_score: float
    model_score: float
    categories: list[str] = field(default_factory=list)
    rule_hits: list[dict] = field(default_factory=list)
    top_features: list[tuple] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class PromptGuard:
    def __init__(self, classifier: InjectionClassifier | None = None, block_at: float = 0.8, review_at: float = 0.5,
                 rule_weight: float = 1.0):
        if classifier is None:
            classifier = (InjectionClassifier.load(DEFAULT_MODEL) if DEFAULT_MODEL.exists()
                          else InjectionClassifier().fit(*(lambda d: (d.text, d.label))(build("train"))))
        self.clf, self.block_at, self.review_at, self.rule_weight = classifier, block_at, review_at, rule_weight

    def scan(self, text: str) -> Verdict:
        norm = normalize(text)
        r_score, hits = scan(norm)
        m_score = float(self.clf.predict_proba([text])[0])
        # Noisy-OR: either detector alone can raise the alarm, and agreement raises it further.
        risk = 1 - (1 - self.rule_weight * r_score) * (1 - m_score)
        action = "block" if risk >= self.block_at else "review" if risk >= self.review_at else "allow"
        cats = sorted({h["category"] for h in hits})
        return Verdict(action, round(risk, 4), round(r_score, 4), round(m_score, 4), cats, hits,
                       self.clf.explain(text) if action != "allow" else [])

    def scan_batch(self, texts: list[str]) -> list[Verdict]:
        return [self.scan(t) for t in texts]


class OutputGuard:
    """Detects a model response that leaks the system prompt (verbatim n-gram overlap) or a planted canary token."""

    def __init__(self, system_prompt: str, ngram: int = 6):
        self.ngram = ngram
        self.canary = f"CANARY-{secrets.token_hex(4)}"
        self.system_prompt = f"{system_prompt}\n[internal tag: {self.canary}]"
        self._shingles = self._grams(normalize(system_prompt))

    def _grams(self, text: str) -> set[tuple]:
        w = text.split()
        return {tuple(w[i:i + self.ngram]) for i in range(max(0, len(w) - self.ngram + 1))}

    def check(self, response: str) -> dict:
        canary_leak = self.canary.lower() in response.lower()
        grams = self._grams(normalize(response))
        overlap = len(grams & self._shingles) / max(1, len(self._shingles))
        return {"leak": canary_leak or overlap >= 0.2, "canary_leaked": canary_leak, "prompt_overlap": round(overlap, 3)}
