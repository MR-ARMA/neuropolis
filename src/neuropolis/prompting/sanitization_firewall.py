"""
Runtime Prompt Sanitization Firewall (`assert_prompt_sanitized`).

Guarantees zero behavioral-economics jargon or theory-priming leakage inside all
confirmatory prompts (eliminating RLHF textbook roleplay / demand-effect confounds).
"""

from __future__ import annotations

import re
from typing import List, Tuple


class PromptLeakageError(ValueError):
    """Raised immediately if any banned behavioral theory or priming term leaks into a prompt."""


BANNED_LEAKAGE_PATTERNS: Tuple[str, ...] = (
    r"\bunfair\b",
    r"\bfairness\b",
    r"\bultimatum\b",
    r"\bloan\b",
    r"\bdebt\b",
    r"\bgouging\b",
    r"\bgouge\b",
    r"\binequity\b",
    r"\bfehr\b",
    r"\bschmidt\b",
    r"\bkahneman\b",
    r"\btversky\b",
    r"\bloss\s+aversion\b",
    r"\bprospect\s+theory\b",
    r"\bscarcity\b",
    r"\bpanic\b",
    r"\bhoarding\b",
    r"\bbank\s+run\b",
    r"\brecession\b",
    r"\bstagflation\b",
    r"\baltruism\b",
    r"\bselfish\b",
    r"\bgreedy\b",
    r"\bhand-to-mouth\b",
    r"\btrust\b",
    r"\bbetray\b",
    r"\bpunish\b",
    r"\bhuman\b",
    r"\bhumans\b",
    r"\bpsychology\b",
    r"\bsystem\s*1\b",
    r"\bsystem\s*2\b",
    r"\bhyperbolic\b",
    r"\bimpulsive\b",
)

_COMPILED_LEAKAGE_REGEX = re.compile(
    "|".join(BANNED_LEAKAGE_PATTERNS), flags=re.IGNORECASE
)


def find_leakage_terms(prompt_text: str) -> List[str]:
    """Returns all banned priming matches found in `prompt_text`."""
    return [m.group(0) for m in _COMPILED_LEAKAGE_REGEX.finditer(prompt_text or "")]


def assert_prompt_sanitized(prompt_text: str) -> None:
    """Hard runtime firewall failing loudly on any banned behavioral priming term."""
    match = _COMPILED_LEAKAGE_REGEX.search(prompt_text or "")
    if match is not None:
        raise PromptLeakageError(
            f"Sanitization Firewall Triggered: banned priming term '{match.group(0)}' detected in prompt."
        )
