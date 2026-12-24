"""Pluggable agent deliberation & representation engines (`IBrain`)."""

from __future__ import annotations

from neuropolis.agents.brains.llm_two_stage import LLMTwoStageBrain
from neuropolis.agents.brains.noop_brain import NoOpBrain

__all__ = ["LLMTwoStageBrain", "NoOpBrain"]
