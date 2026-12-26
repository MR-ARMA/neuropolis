"""
Zero-Redundancy Exogenous-Windfall Causal MPC Probe (Jappelli & Pistaferri, 2014 [VERIFY]).

Forks strictly ONE lightweight Treated Windfall shadow branch via
`SimulationEngine.clone_for_windfall_shadow()` (zero LLM weight duplication, zero
turn-log bloat, exact `PublicTreasury` SFC transfer) and steps it in lockstep with the
main economy loop (serving as exact CRN Control), computing non-circular realized CDA MPC:
    MPC_i = clip((Spend_i^{Windfall} - Spend_i^{Control}) / Delta_Y, -0.5, 1.5)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from neuropolis.core.engine import SimulationEngine
from neuropolis.economics.game_master import TickMacroSummary
from neuropolis.economics.physics.needs_engine import NeedsEngine


@dataclass
class ActiveWindfallShadowState:
    """Lockstep Treated Windfall shadow branch paired against the main economy loop."""

    treat_engine: SimulationEngine
    living_agents_sorted_cash: List[Tuple[str, float]]
    effective_windfall: float
    start_tick: int
    horizon_ticks: int
    ctrl_spend: Dict[str, float] = field(default_factory=dict)
    treat_spend: Dict[str, float] = field(default_factory=dict)
    steps_completed: int = 0


class ExogenousWindfallMPCProbe:
    """Manages exact CRN Treasury windfall forks and liquidity-tercile MPC aggregation."""

    @staticmethod
    def fork_treated_windfall_branch(
        engine: SimulationEngine,
        start_tick: int,
        windfall_amount: float = 20.0,
        horizon_ticks: int = 2,
    ) -> Optional[ActiveWindfallShadowState]:
        living_agents = [
            (aid, sheet.liquid_cash)
            for aid, sheet in engine.game_master.households.items()
            if NeedsEngine.is_alive(sheet)
        ]
        if len(living_agents) < 3:
            return None

        treat_eng = engine.clone_for_windfall_shadow()
        n_living = len(living_agents)
        total_payout = round(float(windfall_amount) * n_living, 8)

        if treat_eng.game_master.treasury_cash < total_payout:
            eff_windfall = round(
                max(
                    2.0,
                    min(
                        float(windfall_amount),
                        treat_eng.game_master.treasury_cash / float(n_living + 1),
                    ),
                ),
                2,
            )
        else:
            eff_windfall = round(float(windfall_amount), 2)

        for aid, _ in living_agents:
            treat_eng.game_master.ledger.transfer_treasury_to_household(aid, eff_windfall)
            treat_eng.game_master._refresh_stress(aid)
        treat_eng.game_master.audit_and_assert_sfc(start_tick)


        living_agents.sort(key=lambda pair: pair[1])
        return ActiveWindfallShadowState(
            treat_engine=treat_eng,
            living_agents_sorted_cash=living_agents,
            effective_windfall=eff_windfall,
            start_tick=int(start_tick),
            horizon_ticks=max(1, int(horizon_ticks)),
            ctrl_spend={aid: 0.0 for aid, _ in living_agents},
            treat_spend={aid: 0.0 for aid, _ in living_agents},
            steps_completed=0,
        )

    @staticmethod
    def step_treated_and_record(
        shadow: ActiveWindfallShadowState,
        tick: int,
        main_control_summary: TickMacroSummary,
    ) -> None:
        s_treat = shadow.treat_engine.run_tick(tick)
        for aid, _ in shadow.living_agents_sorted_cash:
            shadow.ctrl_spend[aid] += float(
                main_control_summary.realized_consumable_spend_by_agent.get(aid, 0.0)
            )
            shadow.treat_spend[aid] += float(
                s_treat.realized_consumable_spend_by_agent.get(aid, 0.0)
            )
        shadow.steps_completed += 1

    @staticmethod
    def finalize_tercile_mpc(
        shadow: ActiveWindfallShadowState,
    ) -> Tuple[List[Optional[float]], List[int]]:
        """Computes liquidity-tercile causal MPCs and closes shadow memory cleanly."""
        try:
            n_living = len(shadow.living_agents_sorted_cash)
            tercile_splits = np.array_split(np.arange(n_living), 3)
            tercile_mpcs: List[Optional[float]] = []
            tercile_counts: List[int] = []

            for idx_arr in tercile_splits:
                vals: List[float] = []
                for pos in idx_arr.tolist():
                    aid = shadow.living_agents_sorted_cash[pos][0]
                    delta_c = shadow.treat_spend[aid] - shadow.ctrl_spend[aid]
                    mpc_i = max(
                        -0.5,
                        min(1.5, delta_c / max(shadow.effective_windfall, 1e-6)),
                    )
                    vals.append(mpc_i)
                tercile_mpcs.append(round(float(np.mean(vals)), 4) if vals else None)
                tercile_counts.append(len(vals))
            return (tercile_mpcs, tercile_counts)
        finally:
            shadow.treat_engine.close()
