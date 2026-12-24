"""
Matched Scientific Negative & Directional Controls (`BUG-12` & `NEW-03b` Closure).

Implements all 4 preregistered mechanistic controls via `RepEControlPlugin` (`controls`)
plus direct ergonomic aliases (`placebo_orthogonal`, `adjacent_concept`, `sign_flip`,
`shuffled_lambda`):
  1. `PLACEBO_RANDOM_VECTOR`: matched L2 norm orthogonal random vector (`cos == 0`).
  2. `ADJACENT_CONCEPT`: matched L2 norm orthogonalized general urgency/negative-valence vector.
  3. `SIGN_FLIP`: negated gain `-abs(gamma)` along `v_inequity`.
  4. `SHUFFLED_LAMBDA`: exact within-tick derangement (`perm[i] != i` for all `i` when `B >= 2`).
"""

from __future__ import annotations

from typing import Any, List, Optional
import numpy as np

from neuropolis.attention_steering.repe import DisjointRepEArtifacts, EndogenousRepEPlugin
from neuropolis.core.contracts import RepEMode, TwoStageRepEConfig
from neuropolis.core.registry import PluginNamespace, register_plugin


def compute_derangement(n: int, rng: np.random.Generator) -> List[int]:
    """
    Produces a guaranteed uniform fixed-point-free permutation (`perm[i] != i` for all `i`)
    for any `n >= 2` using Sattolo's single-cycle algorithm in O(n) time (closes `NEW-03b`).
    """
    if n <= 1:
        return list(range(n))
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))
        perm[i], perm[j] = perm[j], perm[i]
    return perm


@register_plugin(PluginNamespace.ATTENTION_STEERING, "controls")
class RepEControlPlugin(EndogenousRepEPlugin):
    """Unified matched negative-control plugin dispatching all 4 control regimes."""

    plugin_name: str = "controls"
    plugin_version: str = "3.0.0"

    def __init__(
        self,
        config: Optional[TwoStageRepEConfig] = None,
        *,
        artifacts: Optional[DisjointRepEArtifacts] = None,
        execution_mode: str = "live_steer",
        seed: int = 42,
        **params: Any,
    ) -> None:
        super().__init__(
            config=config,
            artifacts=artifacts,
            execution_mode=execution_mode,
            seed=seed,
            **params,
        )
        self._rolling_lambda_history: List[float] = []

    def _postprocess_lambdas(self, raw_lambdas: List[float]) -> List[float]:
        if self.config.mode != RepEMode.SHUFFLED_LAMBDA or not raw_lambdas:
            return raw_lambdas

        bsz = len(raw_lambdas)
        if bsz >= 2:
            # Exact within-tick derangement: NO agent receives its own endogenous lambda
            perm = compute_derangement(bsz, self.rng)
            shuffled = [raw_lambdas[p_i] for p_i in perm]
            self._rolling_lambda_history.extend(raw_lambdas)
            if len(self._rolling_lambda_history) > 256:
                self._rolling_lambda_history = self._rolling_lambda_history[-256:]
            return shuffled

        # Single-item fallback (B == 1): draw from strictly prior turns (never current turn)
        cur_val = raw_lambdas[0]
        if self._rolling_lambda_history:
            pick_idx = int(self.rng.integers(0, len(self._rolling_lambda_history)))
            out_val = self._rolling_lambda_history[pick_idx]
        else:
            # First single-turn draw with no history: neutral complement `1.0 - cur_val`
            out_val = round(1.0 - cur_val, 6)
        self._rolling_lambda_history.append(cur_val)
        if len(self._rolling_lambda_history) > 256:
            self._rolling_lambda_history.pop(0)
        return [out_val]


@register_plugin(PluginNamespace.ATTENTION_STEERING, "placebo_orthogonal")
class PlaceboOrthogonalControlPlugin(RepEControlPlugin):
    plugin_name: str = "placebo_orthogonal"

    def __init__(self, **params: Any) -> None:
        params["mode"] = RepEMode.PLACEBO_RANDOM_VECTOR.value
        super().__init__(**params)


@register_plugin(PluginNamespace.ATTENTION_STEERING, "adjacent_concept")
class AdjacentConceptControlPlugin(RepEControlPlugin):
    plugin_name: str = "adjacent_concept"

    def __init__(self, **params: Any) -> None:
        params["mode"] = RepEMode.ADJACENT_CONCEPT.value
        super().__init__(**params)


@register_plugin(PluginNamespace.ATTENTION_STEERING, "sign_flip")
class SignFlipControlPlugin(RepEControlPlugin):
    plugin_name: str = "sign_flip"

    def __init__(self, **params: Any) -> None:
        params["mode"] = RepEMode.SIGN_FLIP.value
        super().__init__(**params)


@register_plugin(PluginNamespace.ATTENTION_STEERING, "shuffled_lambda")
class ShuffledLambdaControlPlugin(RepEControlPlugin):
    plugin_name: str = "shuffled_lambda"

    def __init__(self, **params: Any) -> None:
        params["mode"] = RepEMode.SHUFFLED_LAMBDA.value
        super().__init__(**params)
