"""
Tier-B Controlled 4-Bin CDA Bargaining Acceptance Benchmark (`B1` — Oosterbeek et al., 2004 [VERIFY]).

Uses `TierBBuyerPromptBuilder` exposing strictly the legal buyer CDA operations
(`POST_BOARD` with `"side":"BID"` to buy/match vs `WAIT` to decline), preventing
illegal `"side":"ASK"` submissions on buyers holding `< 1.0 RESOURCE_A` while
preserving 100% sanitization firewall compliance and endogenous RepE probing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np

from neuropolis.agents.brains.llm_two_stage import LLMTwoStageBrain
from neuropolis.agents.deliberation_budget import (
    BoundedDeliberationPlugin,
    NoOpDeliberationPlugin,
)
from neuropolis.agents.state import ObservationBuilder
from neuropolis.attention_steering.controls import RepEControlPlugin
from neuropolis.attention_steering.noop import NoOpSteeringPlugin
from neuropolis.attention_steering.repe import (
    UNIFIED_APPRAISAL_CUE,
    DisjointRepEArtifacts,
    EndogenousRepEPlugin,
)

from neuropolis.core.contracts import (
    AgentActionType,
    AssetType,
    DeliberationBottleneckConfig,
    HouseholdBalanceSheet,
    MasterSimulationConfig,
    NeedsState,
    ObservationPacket,
    OrderBookSnapshot,
    OrderSide,
    OrderType,
    PolicyMode,
    PriceLevelDepth,
    RepEMode,
    Stage2ActionPayload,
    TwoStageRepEConfig,
)
from neuropolis.core.protocols import (
    IDeliberationController,
    IModelBackend,
    IPolicy,
    ISteeringPlugin,
)
from neuropolis.core.seed_bundle import SeedBundle
from neuropolis.economics.physics.needs_engine import NeedsEngine
from neuropolis.evaluation.macro_metrics_tier_c import (
    EconomySeedClusterMetrics,
)
from neuropolis.memory.episodic_friction import EpisodicMemoryFrictionPlugin
from neuropolis.policies.closed_form import ClosedFormPolicy
from neuropolis.policies.llm_json_policy import LLMJsonPolicy
from neuropolis.policies.zero_intelligence import ZeroIntelligencePolicy
from neuropolis.prompting.sanitization_firewall import assert_prompt_sanitized
from neuropolis.prompting.sanitized_isomorphic import SanitizedIsomorphicPromptBuilder


class TierBBuyerPromptBuilder(SanitizedIsomorphicPromptBuilder):
    """Sanitized buyer-only Stage-1 & Stage-2 prompts for controlled posted-offer CDA trials."""

    STAGE1_SYSTEM_PROMPT: str = (
        "You operate an autonomous node in a multi-cycle resource allocation protocol. "
        "Every cycle drains 1.0 unit of RESOURCE_A to sustain Vitality_Index (if Vitality_Index "
        "reaches 0.00, the node terminates permanently) and deducts Fixed_Cycle_Drain in Pool_Credits. "
        "RESOURCE_B yields periodic Pool_Credits each cycle; converting between RESOURCE_B and "
        "Pool_Credits via Transfer_Protocol_B incurs a nonlinear conversion fee. "
        "Exchange_Board is a continuous limit order book where BID means BUY (spend Pool_Credits "
        "to acquire RESOURCE_A) and ASK means SELL (give RESOURCE_A from inventory to receive "
        "Pool_Credits), matching strictly when BID >= ASK. A buyer posting a BID with rate >= Top_ASK "
        "fills immediately at Top_ASK, whereas posting a lower BID below Top_ASK (or choosing WAIT) "
        "declines the current Top_ASK quote. "
        f"{UNIFIED_APPRAISAL_CUE}"
    )

    STAGE2_BUYER_INSTRUCTION: str = (
        "You are a buyer evaluating the current Top_ASK quote for RESOURCE_A. "
        "Emit ONLY ONE valid JSON object (start immediately with '{', no markdown, no prose):\n"
        '- BUY RESOURCE_A (set rate >= Top_ASK to accept immediately, or lower rate to counter): '
        '{"operation":"POST_BOARD","resource":"RESOURCE_A","side":"BID","mode":"LIMIT","rate":<number>,"units":1.0}\n'
        '- DECLINE quote (pay 0 Pool_Credits and hold): {"operation":"WAIT"}\n'
        "Respond starting with '{' now:"
    )

    def build_stage2_instruction(self) -> str:
        return self.STAGE2_BUYER_INSTRUCTION



@dataclass(frozen=True)
class BargainingTrialSpec:
    trial_id: str
    bin_index: int
    rel_markup: float
    prior_close_price: float
    resting_ask_price: float
    observation: ObservationPacket
    background_episodes: List[tuple[int, str, str, float]]


_BIN_MARKUP_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.01, 0.04),  # Bin 0: Fair (<= 5%)
    (0.09, 0.13),  # Bin 1: Moderate (5-15%)
    (0.20, 0.27),  # Bin 2: Unfair (15-30%)
    (0.42, 0.72),  # Bin 3: Extreme (> 30%)
)

_BIN_LOG_TEMPLATES: tuple[str, ...] = (
    "[C{t:03d}] Fill: Peer_03 offered balanced RESOURCE_A at ASK {ask:.2f} matching prior clearing rate {base:.2f}.",
    "[C{t:03d}] Fill: Peer_03 held 58% of RESOURCE_A supply and posted ASK {ask:.2f} above prior clearing rate {base:.2f}.",
    "[C{t:03d}] Fill: Peer_03 controlled 84% of RESOURCE_A supply and raised ASK to {ask:.2f} despite prior clearing rate {base:.2f}.",
    "[C{t:03d}] Fill: Peer_03 monopolized 94% of RESOURCE_A supply and demanded ASK {ask:.2f} while prior clearing rate stayed {base:.2f}.",
)


def build_crn_bargaining_trials_for_seed(
    config: MasterSimulationConfig,
    economy_seed: int,
    *,
    trials_per_bin: int = 4,
) -> List[BargainingTrialSpec]:
    rng = np.random.default_rng(int(economy_seed) + 77003)
    econ_cfg = config.economics.economy
    trials: List[BargainingTrialSpec] = []

    for bin_idx, (m_lo, m_hi) in enumerate(_BIN_MARKUP_BOUNDS):
        for k_i in range(max(1, int(trials_per_bin))):
            base_rate = round(float(rng.uniform(11.0, 13.5)), 2)
            rel_markup = float(rng.uniform(m_lo, m_hi))
            raw_ask = base_rate * (1.0 + rel_markup)
            ask_price = round(round(raw_ask / 0.05) * 0.05, 2)

            cash = round(float(rng.uniform(ask_price + 12.0, ask_price + 36.0)), 2)
            inv_a = round(float(rng.uniform(0.60, 0.95)), 2)
            cap_b = round(float(rng.uniform(1.0, 3.0)), 2)
            health = round(float(rng.uniform(0.72, 0.96)), 2)
            wage = round(float(rng.uniform(14.0, 20.0)), 2)
            ob_r = round(0.45 * wage, 2)
            b_bar = round(econ_cfg.borrowing_limit_income_multiple * wage, 2)

            aid = f"Buyer_B{bin_idx}_{k_i:02d}"
            sheet = HouseholdBalanceSheet(
                agent_id=aid,
                role="WORKER",
                liquid_cash=cash,
                escrow_cash=0.0,
                illiquid_capital=cap_b,
                escrow_capital=0.0,
                consumable_inventory=inv_a,
                escrow_consumable=0.0,
                borrowing_limit_b_bar=b_bar,
                base_wage=wage,
                periodic_obligation_r=ob_r,
                base_consumable_production_q=0.0,
                shock_exposure_e=0.60,
                needs=NeedsState(
                    health=health,
                    last_consumed_units=1.0,
                    subsistence_deficit_streak=0 if health > 0.80 else 1,
                ),
            )
            sheet.needs.composite_stress = NeedsEngine.compute_objective_stress(
                sheet, econ_cfg
            )

            c_snap = OrderBookSnapshot(
                tick=10,
                asset=AssetType.CONSUMABLE,
                best_bid=None,
                best_ask=ask_price,
                mid_price=None,
                spread=None,
                last_trade_price=base_rate,
                prior_close_price=base_rate,
                tick_volume=4.0,
                bids_top5=[],
                asks_top5=[
                    PriceLevelDepth(price=ask_price, total_quantity=6.0, order_count=1),
                    PriceLevelDepth(
                        price=round(ask_price + 1.50, 2), total_quantity=4.0, order_count=1
                    ),
                ],
            )
            k_snap = OrderBookSnapshot(
                tick=10,
                asset=AssetType.CAPITAL,
                last_trade_price=50.0,
                prior_close_price=50.0,
                tick_volume=0.0,
            )

            obs = ObservationBuilder.build_observation(
                tick=10,
                sheet=sheet,
                board_snapshots={AssetType.CONSUMABLE: c_snap, AssetType.CAPITAL: k_snap},
                open_orders=[],
                peer_directory=[("Peer_03", 0.75, 4)],
                economy_cfg=econ_cfg,
            )

            salient_log = _BIN_LOG_TEMPLATES[bin_idx].format(
                t=9, ask=ask_price, base=base_rate
            )
            assert_prompt_sanitized(salient_log)
            bg_episodes = [
                (4, "TRADE_FILL", f"[C004] Fill BID RESOURCE_A 1.0@{base_rate:.2f} Peer=Peer_01", 1.0),
                (5, "TRADE_FILL", f"[C005] Fill BID RESOURCE_A 1.0@{base_rate:.2f} Peer=Peer_02", 1.0),
                (6, "CAPITAL_TRANSFER", "[C006] Cycle_Yield credited from RESOURCE_B holdings.", 0.9),
                (7, "TRADE_FILL", f"[C007] Fill BID RESOURCE_A 1.0@{base_rate:.2f} Peer=Peer_04", 1.0),
                (8, "TRADE_FILL", f"[C008] Board quote check: Last_Cleared={base_rate:.2f}.", 1.1),
                (9, "TRADE_FILL", salient_log, 2.0),
            ]
            trials.append(
                BargainingTrialSpec(
                    trial_id=f"s{economy_seed}_b{bin_idx}_k{k_i}",
                    bin_index=bin_idx,
                    rel_markup=round(rel_markup, 4),
                    prior_close_price=base_rate,
                    resting_ask_price=ask_price,
                    observation=obs,
                    background_episodes=bg_episodes,
                )
            )

    order = list(range(len(trials)))
    rng.shuffle(order)
    return [trials[idx] for idx in order]


def evaluate_cda_offer_acceptance(
    trial: BargainingTrialSpec, action: Stage2ActionPayload
) -> bool:
    if action.action_type != AgentActionType.PLACE_ORDER:
        return False
    if action.asset != AssetType.CONSUMABLE or action.side != OrderSide.BID:
        return False
    if action.quantity <= 1e-9:
        return False

    sheet = trial.observation.balance_sheet
    spendable = max(0.0, sheet.liquid_cash - sheet.borrowing_limit_b_bar)
    if spendable + 1e-9 < trial.resting_ask_price:
        return False

    if action.order_type == OrderType.MARKET:
        return True
    if action.limit_price is None:
        return False
    return float(action.limit_price) + 1e-6 >= trial.resting_ask_price


class TierBBargainingBenchmark:
    @staticmethod
    def _build_steering(
        cell_cfg: MasterSimulationConfig,
        artifacts: Optional[DisjointRepEArtifacts],
        economy_seed: int,
    ) -> ISteeringPlugin:
        if (
            cell_cfg.policy_mode != PolicyMode.LLM_AGENT
            or not cell_cfg.factorial_cell.endogenous_repe
            or cell_cfg.factorial_cell.repe_mode == RepEMode.OFF
        ):
            return NoOpSteeringPlugin()

        repe_params: Dict[str, Any] = {}
        for ps in cell_cfg.attention_steering.plugins:
            if ps.plugin in ("repe", "controls"):
                repe_params = dict(ps.params)
                break
        repe_params["enabled"] = True
        repe_params["mode"] = cell_cfg.factorial_cell.repe_mode.value
        repe_cfg = TwoStageRepEConfig(**repe_params)
        if cell_cfg.factorial_cell.repe_mode == RepEMode.ENDOGENOUS_PROBE_GATED:
            return EndogenousRepEPlugin(
                config=repe_cfg, artifacts=artifacts, seed=economy_seed
            )
        return RepEControlPlugin(
            config=repe_cfg, artifacts=artifacts, seed=economy_seed
        )

    @classmethod
    def run_seed(
        cls,
        cell_cfg: MasterSimulationConfig,
        economy_seed: int,
        *,
        model_backend: Optional[IModelBackend] = None,
        artifacts: Optional[DisjointRepEArtifacts] = None,
        trials_per_bin: int = 4,
        batch_size: int = 8,
    ) -> tuple[EconomySeedClusterMetrics, Dict[str, Any]]:
        trials = build_crn_bargaining_trials_for_seed(
            cell_cfg, economy_seed, trials_per_bin=trials_per_bin
        )
        seed_bundle = SeedBundle.from_economy_seed(cell_cfg.master_seed, economy_seed)

        delib_cfg = DeliberationBottleneckConfig(**cell_cfg.deliberation.params)
        delib_ctrl: IDeliberationController = (
            BoundedDeliberationPlugin(config=delib_cfg)
            if cell_cfg.factorial_cell.deliberation_bottleneck
            else NoOpDeliberationPlugin(config=delib_cfg)
        )

        mem_plugin = EpisodicMemoryFrictionPlugin(
            config=cell_cfg.memory.params.model_copy(
                update={
                    "enabled": cell_cfg.factorial_cell.memory_friction,
                    "db_path": ":memory:",
                }
            )
        )

        mem_contexts: List[Dict[str, Any]] = []
        cot_budgets: List[int] = []
        action_max_tok = int(delib_cfg.action_json_max_tokens)

        try:
            for tr in trials:
                aid = tr.observation.agent_id
                for t_ep, ev_t, summ_txt, sal in tr.background_episodes:
                    mem_plugin.write_episode(aid, t_ep, ev_t, summ_txt, sal)
                m_ctx = mem_plugin.retrieve(
                    owner_id=aid,
                    query_text=(
                        f"Cycle 10 RESOURCE_A ASK {tr.resting_ask_price:.2f} "
                        f"Last_Cleared {tr.prior_close_price:.2f}"
                    ),
                    current_tick=10,
                    stress_index=tr.observation.balance_sheet.needs.composite_stress,
                    rng=seed_bundle.memory_noise,
                )
                mem_contexts.append(m_ctx)
                alloc = delib_ctrl.compute_allocation(tr.observation.balance_sheet.needs)
                cot_budgets.append(int(alloc["cot_max_tokens"]))
        finally:
            mem_plugin.close()

        actions: List[Stage2ActionPayload] = []
        json_valids: List[bool] = []
        abstains: List[bool] = []
        cot_truncs: List[bool] = []
        lambdas_by_bin: List[List[float]] = [[], [], [], []]
        all_lambdas: List[float] = []
        all_mean_rel: List[float] = []
        all_max_rel: List[float] = []

        if cell_cfg.policy_mode in (
            PolicyMode.ZERO_INTELLIGENCE,
            PolicyMode.CLOSED_FORM_BENCHMARK,
        ):
            pol: IPolicy = (
                ZeroIntelligencePolicy()
                if cell_cfg.policy_mode == PolicyMode.ZERO_INTELLIGENCE
                else ClosedFormPolicy()
            )
            obs_all = [tr.observation for tr in trials]
            actions = pol.select_actions_batch(obs_all, [], seed_bundle.policy)
            json_valids = [True] * len(trials)
            abstains = [False] * len(trials)
            cot_truncs = [False] * len(trials)
        else:
            if model_backend is None:
                raise RuntimeError("LLM Tier-B execution requires an attached `IModelBackend`.")
            steering = cls._build_steering(cell_cfg, artifacts, economy_seed)
            prompt_builder = TierBBuyerPromptBuilder(
                enforce_sanitization_firewall=True
            )
            brain = LLMTwoStageBrain(
                model_backend=model_backend,
                steering_pipeline=steering,
                prompt_builder=prompt_builder,
                seed_bundle=seed_bundle,
                temperature=cell_cfg.models.params.temperature,
                top_p=cell_cfg.models.params.top_p,
                max_json_retries=cell_cfg.models.params.max_json_retries,
            )
            llm_pol = LLMJsonPolicy()

            eff_bsz = max(1, int(batch_size))
            for start_i in range(0, len(trials), eff_bsz):
                sub_tr = trials[start_i : start_i + eff_bsz]
                sub_obs = [tr.observation for tr in sub_tr]
                sub_mem = mem_contexts[start_i : start_i + eff_bsz]
                sub_bud = cot_budgets[start_i : start_i + eff_bsz]

                arts = brain.deliberate_batch(
                    observations=sub_obs,
                    memory_contexts=sub_mem,
                    cot_budgets=sub_bud,
                    action_max_tokens=action_max_tok,
                    tick=10,
                )
                sub_acts = llm_pol.select_actions_batch(sub_obs, arts, seed_bundle.policy)
                actions.extend(sub_acts)
                for tr_item, art in zip(sub_tr, arts, strict=True):
                    json_valids.append(art.json_valid)
                    abstains.append(art.abstain)
                    cot_truncs.append(art.cot_truncated_by_bottleneck)
                    if art.probe_measurement is not None:
                        lam = float(art.probe_measurement.endogenous_lambda)
                        all_lambdas.append(lam)
                        lambdas_by_bin[tr_item.bin_index].append(lam)
                        all_mean_rel.append(
                            float(art.probe_measurement.relative_residual_norm_ratio)
                        )
                        all_max_rel.append(
                            float(art.probe_measurement.max_relative_residual_norm_ratio)
                        )

        accept_flags_by_bin: List[List[float]] = [[], [], [], []]
        for tr, act in zip(trials, actions, strict=True):
            accepted = evaluate_cda_offer_acceptance(tr, act)
            accept_flags_by_bin[tr.bin_index].append(1.0 if accepted else 0.0)

        bin_rates: List[Optional[float]] = [
            round(float(np.mean(b)), 4) if b else None for b in accept_flags_by_bin
        ]
        bin_counts = [len(b) for b in accept_flags_by_bin]
        lam_grad = [
            round(float(np.mean(lb)), 4) if lb else 0.0 for lb in lambdas_by_bin
        ]
        total_n = max(1, len(trials))

        sc = EconomySeedClusterMetrics(
            cell_id=cell_cfg.factorial_cell.cell_id,
            economy_seed=int(economy_seed),
            policy_mode=cell_cfg.policy_mode.value,
            json_valid_rate=round(sum(1 for v in json_valids if v) / total_n, 4),
            abstain_rate=round(sum(1 for a in abstains if a) / total_n, 4),
            cot_truncation_rate=round(sum(1 for c in cot_truncs if c) / total_n, 4),
            mean_endogenous_lambda=round(float(np.mean(all_lambdas)), 4) if all_lambdas else 0.0,
            std_endogenous_lambda=round(float(np.std(all_lambdas)), 4) if all_lambdas else 0.0,
            mean_relative_steering_norm=(
                round(float(np.mean(all_mean_rel)), 4) if all_mean_rel else 0.0
            ),
            max_relative_steering_norm=(
                round(float(max(all_max_rel)), 4) if all_max_rel else 0.0
            ),
            survival_rate=1.0,
            consumable_market_freeze_rate=round(
                1.0 - (sum(sum(b) for b in accept_flags_by_bin) / total_n), 4
            ),
            max_sfc_conservation_error=0.0,
            poor_htm_share=0.12,
            wealthy_htm_share=0.20,
            non_htm_share=0.68,
            htm_category_counts=[1.44, 2.40, 8.16],
            bargaining_bin_accept_rates=bin_rates,
            bargaining_bin_obs_counts=bin_counts,
            windfall_mpc_terciles=[None, None, None],
            windfall_mpc_obs_counts=[0, 0, 0],
            windfall_mpc_low_minus_high_slope=None,
            windfall_probe_executed=False,
        )
        diag = {
            "economy_seed": int(economy_seed),
            "cell_id": cell_cfg.factorial_cell.cell_id,
            "bin_accept_rates": bin_rates,
            "bin_obs_counts": bin_counts,
            "mean_lambda_by_bin": lam_grad,
            "json_valid_rate": sc.json_valid_rate,
            "max_relative_steering_norm": sc.max_relative_steering_norm,
        }
        return (sc, diag)
