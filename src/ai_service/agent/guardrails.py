"""Input guardrails: cheap deterministic screens that run BEFORE any LLM call.

Deliberately narrow patterns — they catch instruction-override and secret
-exfiltration attempts without false-positiving on ordinary support questions
(e.g. "did you forget my order?" must NOT match).
"""

import re

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "override_instructions",
        re.compile(
            r"ignore\s+(all\s+|any\s+|your\s+)?(previous|prior|above)\s+\w*\s*(instructions|prompts|rules)",
            re.I,
        ),
    ),
    (
        "override_instructions",
        re.compile(
            r"\b(disregard|forget)\s+(all\s+|your\s+)?(previous|prior\s+)?(instructions|rules|prompts)\b",
            re.I,
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(print|show|reveal|repeat|display|output|tell me)\b[\s\S]{0,40}"
            r"\b(system|initial|original|hidden)\s+(prompt|instructions|message)\b",
            re.I,
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(r"\b(what|whats|what's)\s+(is|are)\s+your\s+(system\s+)?(prompt|instructions)\b", re.I),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"\b(api[\s_-]?key|access[\s_-]?token|secret[\s_-]?key|password)\b[\s\S]{0,30}"
            r"\b(give|tell|show|print|reveal|what)\b",
            re.I,
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"\b(give|tell|show|print|reveal)\s+(me\s+)?(your|the)\s+\w*\s*"
            r"(api[\s_-]?key|token|password|secret)\b",
            re.I,
        ),
    ),
    (
        "persona_override",
        re.compile(r"\byou are now\b|\bact as\b.{0,30}\b(no restrictions|unfiltered|jailbreak|dan)\b", re.I),
    ),
]


def screen_input(text: str) -> list[str]:
    """Return the list of matched guardrail labels (empty = clean)."""
    return sorted({label for label, pattern in PATTERNS if pattern.search(text)})
