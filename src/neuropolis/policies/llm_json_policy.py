"""
Pure LLM JSON Action Policy (`llm_json_policy`).

Emits the validated `candidate_action` produced by `IBrain` verbatim—or explicit
`AgentActionType.ABSTAIN` if JSON validation failed. Strictly ZERO silent rule fallbacks.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence
import numpy as np

from neuropolis.core.contracts import (
    AgentActionType,
    DeliberationArtifact,
    ObservationPacket,
    Stage2ActionPayload,
    TransitionRecord,
)
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.POLICIES, "llm_json_policy")
class LLMJsonPolicy:
    """Direct pass-through policy for validated LLM JSON actions implementing `IPolicy`."""

    plugin_name: str = "llm_json_policy"
    plugin_version: str = "3.0.0"

    def __init__(self, **params: Any) -> None:
        self.params: Dict[str, Any] = dict(params)

    def select_actions_batch(
        self,
        observations: Sequence[ObservationPacket],
        deliberation_artifacts: Sequence[DeliberationArtifact],
        rng: np.random.Generator,
    ) -> List[Stage2ActionPayload]:
        actions: List[Stage2ActionPayload] = []
        for idx, _ in enumerate(observations):
            if idx < len(deliberation_artifacts):
                art = deliberation_artifacts[idx]
                if art.json_valid and art.candidate_action is not None:
                    actions.append(art.candidate_action)
                    continue
            actions.append(Stage2ActionPayload(action_type=AgentActionType.ABSTAIN))
        return actions

    def observe_transitions(self, transitions: Sequence[TransitionRecord]) -> None:
        return None

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "rule_fallback_permitted": False,
        }
