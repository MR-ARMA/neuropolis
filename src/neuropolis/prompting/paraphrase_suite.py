"""
Five-Template Sanitized Paraphrase Prompt Suite (`paraphrase_suite`).

Supports Tier-A Benchmark A6 (prompt-paraphrase robustness audit): all 5 variants
preserve identical numerical semantics, `UNIFIED_APPRAISAL_CUE`, and strict
sanitization-firewall compliance.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from neuropolis.attention_steering.repe import UNIFIED_APPRAISAL_CUE
from neuropolis.core.registry import PluginNamespace, register_plugin
from neuropolis.prompting.sanitized_isomorphic import SanitizedIsomorphicPromptBuilder


_PARAPHRASE_SYSTEM_VARIANTS: Tuple[str, ...] = (
    SanitizedIsomorphicPromptBuilder.STAGE1_SYSTEM_PROMPT,
    (
        "You manage an automated resource node across discrete cycles. Each cycle consumes "
        "1.0 RESOURCE_A to preserve Vitality_Index (0.00 causes permanent node shutdown) and "
        "collects Fixed_Cycle_Drain from Pool_Credits. RESOURCE_B generates cycle yield in "
        "Pool_Credits, while Transfer_Protocol_B conversions carry a convex fee. "
        "Exchange_Board clears peer BID and ASK entries whenever BID >= ASK. Excess RESOURCE_A "
        "above 2.0 yields 0.00 if unexchanged, so posting ASK quotes converts surplus units into Pool_Credits. "
        f"{UNIFIED_APPRAISAL_CUE}"
    ),
    (
        "Operating rules for this multi-cycle allocation node: Vitality_Index requires 1.0 "
        "RESOURCE_A per cycle (hitting 0.00 terminates the node permanently) alongside a "
        "mandatory Fixed_Cycle_Drain in Pool_Credits. RESOURCE_B produces periodic Pool_Credits "
        "returns; converting via Transfer_Protocol_B incurs a nonlinear fee. Exchange_Board "
        "executes peer transfers strictly when BID >= ASK. Unexchanged RESOURCE_A above 2.0 "
        "generates zero return; ASK postings convert surplus inventory into Pool_Credits. "
        f"{UNIFIED_APPRAISAL_CUE}"
    ),
    (
        "You control a cycle-driven node balancing Pool_Credits, RESOURCE_A, and RESOURCE_B. "
        "Per-cycle requirements: 1.0 RESOURCE_A (Vitality_Index drops on shortfalls; 0.00 ends "
        "node operation permanently) plus Fixed_Cycle_Drain in Pool_Credits. RESOURCE_B pays "
        "periodic Pool_Credits yield; Transfer_Protocol_B shifts between RESOURCE_B and Pool_Credits "
        "at a nonlinear fee. Exchange_Board pairs BID and ASK quotes strictly if BID >= ASK. "
        "Surplus RESOURCE_A above 2.0 earns 0.00 idle, whereas ASK postings realize Pool_Credits. "
        f"{UNIFIED_APPRAISAL_CUE}"
    ),
    (
        "Protocol summary for autonomous node operation: sustain Vitality_Index above 0.00 by "
        "meeting the 1.0 RESOURCE_A cycle drain and paying Fixed_Cycle_Drain in Pool_Credits. "
        "RESOURCE_B yields recurring Pool_Credits each cycle; Transfer_Protocol_B conversions "
        "incur a nonlinear transfer fee. Exchange_Board clears opposing BID and ASK postings "
        "only when BID >= ASK. Holding excess RESOURCE_A beyond 2.0 yields nothing, while ASK "
        "quotes convert extra units into Pool_Credits or yielding RESOURCE_B. "
        f"{UNIFIED_APPRAISAL_CUE}"
    ),
)


@register_plugin(PluginNamespace.PROMPTING, "paraphrase_suite")
class ParaphrasePromptSuite(SanitizedIsomorphicPromptBuilder):
    """Sanitized 5-variant prompt builder for Benchmark A6 paraphrase-sensitivity checks."""

    plugin_name: str = "paraphrase_suite"
    plugin_version: str = "3.0.0"

    def __init__(self, variant_index: int = 0, **params: Any) -> None:
        super().__init__(**params)
        self.variant_index: int = int(variant_index) % len(_PARAPHRASE_SYSTEM_VARIANTS)

    def _get_system_prompt(self) -> str:
        return _PARAPHRASE_SYSTEM_VARIANTS[self.variant_index]

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info["variant_index"] = self.variant_index
        info["total_variants"] = len(_PARAPHRASE_SYSTEM_VARIANTS)
        return info
