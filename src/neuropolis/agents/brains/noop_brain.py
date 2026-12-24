"""Zero-overhead null brain (`noop_brain`) for non-LLM ZI-C, Closed-Form, or pure-RL policies."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from neuropolis.core.contracts import DeliberationArtifact, ObservationPacket
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.BRAINS, "noop_brain")
class NoOpBrain:
    """Pass-through brain emitting empty `DeliberationArtifact` rows in <0.01 ms."""

    plugin_name: str = "noop_brain"
    plugin_version: str = "3.0.0"

    def __init__(self, **params: Any) -> None:
        self.params: Dict[str, Any] = dict(params)

    def deliberate_batch(
        self,
        observations: Sequence[ObservationPacket],
        memory_contexts: Sequence[Dict[str, Any]],
        cot_budgets: Sequence[int],
        action_max_tokens: int,
        tick: int,
    ) -> List[DeliberationArtifact]:
        return [
            DeliberationArtifact(
                agent_id=obs.agent_id,
                stage1_cot_text="NOOP_BRAIN",
                cot_tokens_generated=0,
                cot_truncated_by_bottleneck=False,
                stage2_raw_json="",
                candidate_action=None,
                json_valid=True,
                abstain=False,
                rule_fallback_used=False,
                retries_used=0,
                action_tokens_generated=0,
                latency_ms=0.0,
            )
            for obs in observations
        ]

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "mode": "noop_non_llm",
        }
