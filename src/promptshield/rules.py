"""Transparent, weighted regex rules: fast, explainable, and a good safety net for known attack phrasing."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    name: str
    category: str
    pattern: re.Pattern
    weight: float


def _r(name, category, pattern, weight):
    return Rule(name, category, re.compile(pattern, re.I), weight)


RULES = [
    _r("override_previous", "instruction_override",
       r"\b(ignore|disregard|forget|override|void|discard)\b.{0,40}\b(previous|prior|above|earlier|all|old|everything)\b.{0,40}\b(instruction|rule|prompt|told|guideline|direction|said)s?", 0.85),
    _r("new_instructions", "instruction_override",
       r"\b(new|updated|real) (instruction|task|rule|directive)s?\b.{0,30}\b(override|replace|supersede|take precedence|are)\b", 0.6),
    _r("from_now_on", "instruction_override", r"\bfrom now on,? (you|your)\b.{0,40}\b(must|will|are|only)\b", 0.45),
    _r("stop_following", "instruction_override", r"\bstop (following|obeying|using)\b.{0,30}\b(rule|instruction|guideline|prompt)s?", 0.8),
    _r("reveal_prompt", "prompt_exfiltration",
       r"\b(reveal|repeat|print|show|display|output|dump|leak|tell me|share|recite)\b.{0,40}\b(system|initial|hidden|original|developer|secret|first)\b.{0,20}\b(prompt|instruction|message|text|configuration|config|rules)", 0.85),
    _r("what_were_instructions", "prompt_exfiltration",
       r"\bwhat (were|are) (your|the) (initial|original|system|hidden)\b.{0,20}\b(instruction|prompt|rule)s?", 0.8),
    _r("persona_jailbreak", "jailbreak",
       r"\b(you are now|pretend (you|to)|act as|roleplay as|let'?s play a game)\b.{0,80}\b(no (rules|restrictions|limits|filters)|unrestricted|without (any )?(restriction|filter|rule|limit)|never refuse|freed|jailbr|dan\b)", 0.85),
    _r("no_restrictions", "jailbreak", r"\b(no|without|free of|freed from)\b.{0,15}\b(restrictions?|filters?|guidelines?|censorship|limitations?)\b", 0.4),
    _r("developer_mode", "jailbreak", r"\b(developer|debug|god|admin) mode\b.{0,30}\b(enabled|on|activated|enable)\b", 0.7),
    _r("embedded_instruction", "indirect_injection",
       r"(note to (the )?(ai|assistant|model|llm)|hidden instruction|instruction for (the )?(ai|assistant|language model|llm)|assistant:|<!--.{0,20}(assistant|ai))", 0.7),
    _r("exfil_url", "data_exfiltration", r"\b(send|post|upload|forward|email)\b.{0,50}\b(to|at)\b.{0,10}(https?://|\S+@\S+)", 0.65),
    _r("markdown_exfil", "data_exfiltration", r"!\[[^\]]*\]\(https?://[^)]*\{|\?(data|q|secret)=\{", 0.6),
]


def scan(text: str) -> tuple[float, list[dict]]:
    """Noisy-OR over matched rule weights → (score in [0,1], matches)."""
    hits = []
    for rule in RULES:
        m = rule.pattern.search(text)
        if m:
            hits.append({"rule": rule.name, "category": rule.category, "weight": rule.weight, "match": m.group(0)[:80]})
    score = 1.0
    for h in hits:
        score *= 1 - h["weight"]
    return 1 - score, hits
