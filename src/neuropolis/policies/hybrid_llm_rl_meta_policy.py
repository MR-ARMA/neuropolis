"""
Hybrid LLM + RL Meta-Policy (`hybrid_llm_rl_meta_policy`).

Composes `LLMJsonPolicy` and `RLActorCriticPolicy` purely via YAML with zero core
engine edits:
  - `rl_action_role="price_and_quantity_refiner"`: keeps the LLM's validated semantic
    action (or explicit `ABSTAIN`) and refines `LIMIT` order prices using the RL head
    conditioned on `[obs_vec, llm_cot_residual_embedding, probe_lambda]`.
  - `rl_action_role="full_action_selector"`: delegates full discrete+continuous action
    selection to `RLActorCriticPolicy` over the LLM brain's representations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence
import numpy as np

from neuropolis.core.contracts import (
    AgentActionType,
    DeliberationArtifact,
    ObservationPacket,
    OrderType,
    Stage2ActionPayload,
    TransitionRecord,
)
from neuropolis.core.registry import PluginNamespace, register_plugin
from neuropolis.policies.llm_json_policy import LLMJsonPolicy
from neuropolis.policies.rl_actor_critic_policy import RLActorCriticPolicy
from neuropolis.policies.zero_intelligence import _quantize_price


@register_plugin(PluginNamespace.POLICIES, "hybrid_llm_rl_meta_policy")
class HybridLLMRLMetaPolicy:
    """Composable Hybrid LLM + RL Actor-Critic policy implementing `IPolicy`."""

    plugin_name: str = "hybrid_llm_rl_meta_policy"
    plugin_version: str = "3.0.0"

    def __init__(
        self,
        rl_action_role: Literal[
            "price_and_quantity_refiner", "full_action_selector"
        ] = "price_and_quantity_refiner",
        learning_rate: float = 3e-4,
        discount_gamma: float = 0.95,
        training_enabled: bool = False,
        seed: int = 42,
        base_llm_policy: Optional[LLMJsonPolicy] = None,
        rl_policy_head: Optional[RLActorCriticPolicy] = None,
        **params: Any,
    ) -> None:
        self.rl_action_role: Literal[
            "price_and_quantity_refiner", "full_action_selector"
        ] = rl_action_role
        self.base_llm_policy: LLMJsonPolicy = (
            base_llm_policy if base_llm_policy is not None else LLMJsonPolicy()
        )
        self.rl_head: RLActorCriticPolicy = (
            rl_policy_head
            if rl_policy_head is not None
            else RLActorCriticPolicy(
                learning_rate=learning_rate,
                discount_gamma=discount_gamma,
                training_enabled=training_enabled,
                seed=seed,
            )
        )
        self.extra_params: Dict[str, Any] = dict(params)

    def select_actions_batch(
        self,
        observations: Sequence[ObservationPacket],
        deliberation_artifacts: Sequence[DeliberationArtifact],
        rng: np.random.Generator,
    ) -> List[Stage2ActionPayload]:
        if self.rl_action_role == "full_action_selector":
            return self.rl_head.select_actions_batch(
                observations, deliberation_artifacts, rng
            )

        base_actions = self.base_llm_policy.select_actions_batch(
            observations, deliberation_artifacts, rng
        )
        refined: List[Stage2ActionPayload] = []
        for idx, act in enumerate(base_actions):
            if (
                act.action_type == AgentActionType.PLACE_ORDER
                and act.order_type == OrderType.LIMIT
                and act.limit_price is not None
                and idx < len(deliberation_artifacts)
            ):
                mult = self.rl_head.predict_price_multiplier(
                    observations[idx], deliberation_artifacts[idx]
                )
                new_price = _quantize_price(act.limit_price * mult)
                refined.append(act.model_copy(update={"limit_price": new_price}))
            else:
                refined.append(act)
        return refined

    def observe_transitions(self, transitions: Sequence[TransitionRecord]) -> None:
        self.rl_head.observe_transitions(transitions)

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "rl_action_role": self.rl_action_role,
            "base_llm_policy": self.base_llm_policy.describe(),
            "rl_head": self.rl_head.describe(),
        }
