"""
Pure Plugin-First `SimulationEngine` (Zero Hardcoded Algorithms).

Features & Bug Closures:
  - Dispatches all 13 canonical `LifecycleEvent` hooks cleanly through `LifecycleEventBus`.
  - Unifies sequential and batched execution into a single `_execute_wave` method (closing
    `NEW-02` permanently—identical episode log formatting across all execution strategies).
  - Uses `WaveExecutor` Two-Subwave batching with live L2 book refresh between subwaves
    (closing `BUG-08` permanently).
  - Emits `TransitionRecord` tuples (`obs_t, action_t, reward_t, obs_{t+1}, done`) at
    `on_tick_end` directly to `IPolicy.observe_transitions`, enabling future RL/MARL
    policies with zero engine edits.
  - Streams `AgentTurnRecord` rows to an optional `ITelemetryWriter` and keeps windfall
    shadow clones lightweight via `clone_for_windfall_shadow()` (foundation for `BUG-13`).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

from neuropolis.agents.state import ObservationBuilder
from neuropolis.attention_steering.composite import CompositeSteeringPipeline
from neuropolis.attention_steering.noop import NoOpSteeringPlugin
from neuropolis.core.container import AppContainer
from neuropolis.core.contracts import (
    AgentActionType,
    AgentTurnRecord,
    AssetType,
    DeliberationArtifact,
    LifecycleEvent,
    MacroShockConfig,
    MasterSimulationConfig,
    ObservationPacket,
    Stage2ActionPayload,
    TransitionRecord,
)
from neuropolis.core.executor import WaveExecutor
from neuropolis.core.protocols import (
    IBrain,
    IDeliberationController,
    IInstitution,
    IMemoryPlugin,
    IModelBackend,
    IPolicy,
    IPopulationGenerator,
    IPromptBuilder,
    IShockGenerator,
    ISteeringPlugin,
    ITelemetryWriter,
)
from neuropolis.core.registry import PLUGIN_REGISTRY, PluginNamespace, PluginRegistry
from neuropolis.core.seed_bundle import SeedBundle
from neuropolis.economics.game_master import (
    ActionExecutionOutcome,
    GameMaster,
    TickMacroSummary,
)
from neuropolis.economics.markets.cda_order_book import ContinuousDoubleAuctionExchange
from neuropolis.economics.physics.needs_engine import NeedsEngine
from neuropolis.economics.physics.two_asset_kmv import TwoAssetAccounting
from neuropolis.hooks.event_bus import LifecycleEventBus
from neuropolis.prompting.schema_parser import IsomorphicActionParser


class SimulationEngine:
    """Decoupled multi-agent simulation loop orchestrating all 8 plugin subsystems."""

    def __init__(
        self,
        config: MasterSimulationConfig,
        game_master: GameMaster,
        memory: IMemoryPlugin,
        deliberation: IDeliberationController,
        brain: IBrain,
        policy: IPolicy,
        seed_bundle: SeedBundle,
        event_bus: LifecycleEventBus,
        *,
        run_id: str = "run_v3",
        telemetry_writer: Optional[ITelemetryWriter] = None,
        retain_turn_records: bool = True,
        max_batch_size: int = 12,
    ) -> None:
        self.config = config
        self.game_master = game_master
        self.memory = memory
        self.deliberation = deliberation
        self.brain = brain
        self.policy = policy
        self.seed_bundle = seed_bundle
        self.event_bus = event_bus
        self.run_id = run_id
        self.telemetry_writer = telemetry_writer
        self.retain_turn_records = bool(retain_turn_records)
        self.max_batch_size = max(1, int(max_batch_size))

        self.turn_records: List[AgentTurnRecord] = []
        self._initialized: bool = False

    def initialize(self) -> None:
        if not self._initialized:
            self._initialized = True
            self.event_bus.emit(
                LifecycleEvent.ON_SIM_INIT,
                {
                    "run_id": self.run_id,
                    "economy_seed": self.seed_bundle.economy_seed,
                    "num_agents": len(self.game_master.households),
                    "cell_id": self.config.factorial_cell.cell_id,
                },
            )

    def finalize(self) -> None:
        if self.telemetry_writer is not None:
            self.telemetry_writer.flush()
        self.event_bus.emit(
            LifecycleEvent.ON_SIM_END,
            {
                "run_id": self.run_id,
                "economy_seed": self.seed_bundle.economy_seed,
                "total_turns_recorded": len(self.turn_records),
            },
        )

    def run_tick(self, tick: int) -> TickMacroSummary:
        if not self._initialized:
            self.initialize()

        shock_state = self.game_master.begin_tick(tick)
        living_ids = [
            aid
            for aid, sheet in self.game_master.households.items()
            if NeedsEngine.is_alive(sheet)
        ]
        self.seed_bundle.arrival_order.shuffle(living_ids)

        waves = WaveExecutor.partition_waves(
            living_ids,
            self.config.execution_strategy,
            max_batch_size=self.max_batch_size,
        )
        self.event_bus.emit(
            LifecycleEvent.ON_TICK_START,
            {
                "tick": tick,
                "living_agents": len(living_ids),
                "num_waves": len(waves),
                "shock_intensity_s": shock_state.get("shock_intensity_s", 0.0),
            },
        )

        # Snapshot pre-tick economic values & transition inputs for RL/MARL `observe_transitions`
        ref_price_start = self.game_master.prior_tick_ref_price_consumable
        pre_tick_nw: Dict[str, float] = {
            aid: TwoAssetAccounting.compute_net_worth(
                self.game_master.households[aid],
                self.game_master.economy_cfg,
                consumable_price=ref_price_start,
            )
            for aid in living_ids
        }
        pre_tick_health: Dict[str, float] = {
            aid: self.game_master.households[aid].needs.health for aid in living_ids
        }
        pending_transitions: List[
            Tuple[str, ObservationPacket, Stage2ActionPayload, DeliberationArtifact]
        ] = []

        for wave_idx, wave_ids in enumerate(waves):
            wave_records = self._execute_wave(
                tick=tick,
                subwave_idx=wave_idx,
                wave_agent_ids=wave_ids,
                pending_transitions=pending_transitions,
            )
            if self.telemetry_writer is not None and wave_records:
                self.telemetry_writer.write_turn_records(wave_records)

        summary = self.game_master.step_end_of_tick_physics(tick)
        self._record_post_tick_episodes(tick, summary)
        self._dispatch_rl_transitions(
            tick=tick,
            pending_transitions=pending_transitions,
            pre_tick_nw=pre_tick_nw,
            pre_tick_health=pre_tick_health,
            summary=summary,
        )

        if self.telemetry_writer is not None:
            self.telemetry_writer.write_tick_summary(
                {
                    "run_id": self.run_id,
                    "economy_seed": self.seed_bundle.economy_seed,
                    "tick": tick,
                    "living_agents_count": summary.living_agents_count,
                    "consumable_market_frozen": summary.consumable_market_frozen,
                    "poor_htm_share": summary.poor_htm_share,
                    "wealthy_htm_share": summary.wealthy_htm_share,
                    "non_htm_share": summary.non_htm_share,
                    "sfc_error": summary.sfc_audit.conservation_error_abs,
                }
            )

        self.event_bus.emit(
            LifecycleEvent.ON_TICK_END,
            {
                "tick": tick,
                "living_agents_count": summary.living_agents_count,
                "fills_count": len(summary.fills_this_tick),
                "consumable_market_frozen": summary.consumable_market_frozen,
                "sfc_error": summary.sfc_audit.conservation_error_abs,
            },
        )
        return summary

    def _execute_wave(
        self,
        tick: int,
        subwave_idx: int,
        wave_agent_ids: Sequence[str],
        pending_transitions: List[
            Tuple[str, ObservationPacket, Stage2ActionPayload, DeliberationArtifact]
        ],
    ) -> List[AgentTurnRecord]:
        # Fresh L2 snapshot for every micro-wave so Wave 2 sees Wave 1's posted orders (`BUG-08`)
        snapshots = self.game_master.exchange.get_all_snapshots(tick)
        c_snap = snapshots[AssetType.CONSUMABLE]

        observations: List[ObservationPacket] = []
        mem_contexts: List[Dict[str, Any]] = []
        allocations: List[Dict[str, Any]] = []
        cot_budgets: List[int] = []
        pre_states: List[Tuple[float, float, float, float, float]] = []

        for aid in wave_agent_ids:
            sheet = self.game_master.households[aid]
            pre_states.append(
                (
                    sheet.liquid_cash,
                    sheet.illiquid_capital,
                    sheet.consumable_inventory,
                    sheet.needs.health,
                    sheet.needs.composite_stress,
                )
            )
            peer_dir = self.memory.get_top_peers_summary(owner_id=aid, max_peers=3)
            open_orders = self.game_master.exchange.get_open_orders_for_agent(aid)
            obs = ObservationBuilder.build_observation(
                tick=tick,
                sheet=sheet,
                board_snapshots=snapshots,
                open_orders=open_orders,
                peer_directory=peer_dir,
                economy_cfg=self.game_master.economy_cfg,
            )
            observations.append(obs)
            self.event_bus.emit(
                LifecycleEvent.ON_AGENT_PERCEIVE,
                {"tick": tick, "subwave": subwave_idx, "agent_id": aid},
            )

            query_str = (
                f"Cycle {tick} RESOURCE_A={sheet.consumable_inventory:.1f} "
                f"Pool_Credits={sheet.liquid_cash:.1f} Vitality={sheet.needs.health:.2f} "
                f"Board_Last={c_snap.last_trade_price or c_snap.prior_close_price}"
            )
            mem_ctx = self.memory.retrieve(
                owner_id=aid,
                query_text=query_str,
                current_tick=tick,
                stress_index=sheet.needs.composite_stress,
                rng=self.seed_bundle.memory_noise,
            )
            mem_contexts.append(mem_ctx)
            self.event_bus.emit(
                LifecycleEvent.ON_MEMORY_RETRIEVE,
                {
                    "tick": tick,
                    "agent_id": aid,
                    "top_k_used": mem_ctx["top_k_used"],
                    "noise_sigma_used": mem_ctx["noise_sigma_used"],
                },
            )

            alloc = self.deliberation.compute_allocation(sheet.needs)
            allocations.append(alloc)
            cot_budgets.append(int(alloc["cot_max_tokens"]))

        action_max_tokens = (
            int(allocations[0]["action_json_max_tokens"]) if allocations else 96
        )

        self.event_bus.emit(
            LifecycleEvent.ON_PRE_FORWARD,
            {
                "tick": tick,
                "subwave": subwave_idx,
                "agent_ids": list(wave_agent_ids),
                "cot_budgets": list(cot_budgets),
            },
        )
        self.event_bus.emit(
            LifecycleEvent.ON_ATTENTION_HOOK,
            {"tick": tick, "subwave": subwave_idx, "batch_size": len(wave_agent_ids)},
        )

        # Stage 1 + Stage 2 Brain Deliberation
        deliberation_artifacts = self.brain.deliberate_batch(
            observations=observations,
            memory_contexts=mem_contexts,
            cot_budgets=cot_budgets,
            action_max_tokens=action_max_tokens,
            tick=tick,
        )
        self.event_bus.emit(
            LifecycleEvent.ON_POST_DELIBERATE,
            {
                "tick": tick,
                "subwave": subwave_idx,
                "agent_ids": list(wave_agent_ids),
            },
        )

        # Decoupled Policy Selection (LLM JSON / ZI-C / Closed-Form / Hybrid RL)
        selected_actions = self.policy.select_actions_batch(
            observations=observations,
            deliberation_artifacts=deliberation_artifacts,
            rng=self.seed_bundle.policy,
        )

        wave_records: List[AgentTurnRecord] = []
        for idx, aid in enumerate(wave_agent_ids):
            action = selected_actions[idx]
            art = deliberation_artifacts[idx]
            obs = observations[idx]
            alloc = allocations[idx]
            mem_ctx = mem_contexts[idx]
            pre_cash, pre_cap, pre_cons, pre_health, pre_stress = pre_states[idx]

            self.event_bus.emit(
                LifecycleEvent.ON_ORDER_SUBMIT,
                {
                    "tick": tick,
                    "agent_id": aid,
                    "action_type": action.action_type.value,
                },
            )
            exec_outcome = self.game_master.execute_agent_action(
                tick=tick, agent_id=aid, payload=action
            )
            self._write_action_episodes(tick, aid, action, exec_outcome)
            pending_transitions.append((aid, obs, action, art))

            record = AgentTurnRecord(
                run_id=self.run_id,
                economy_seed=self.seed_bundle.economy_seed,
                tick=tick,
                subwave_index=subwave_idx,
                agent_id=aid,
                policy_mode=self.config.policy_mode,
                factorial_cell_id=self.config.factorial_cell.cell_id,
                pre_turn_cash=pre_cash,
                pre_turn_capital=pre_cap,
                pre_turn_consumable=pre_cons,
                pre_turn_health=pre_health,
                pre_turn_stress=pre_stress,
                rag_top_k_used=int(mem_ctx["top_k_used"]),
                rag_noise_sigma_used=float(mem_ctx["noise_sigma_used"]),
                cot_token_budget_allocated=int(alloc["cot_max_tokens"]),
                cot_tokens_generated=art.cot_tokens_generated,
                cot_truncated_by_bottleneck=art.cot_truncated_by_bottleneck,
                stage1_cot_text=art.stage1_cot_text,
                probe_measurement=art.probe_measurement,
                steering_telemetry=art.steering_telemetry,
                stage2_raw_json=art.stage2_raw_json or action.model_dump_json(),
                stage2_action=action,
                json_valid=art.json_valid,
                abstain=art.abstain,
                rule_fallback_used=art.rule_fallback_used,
                retries_used=art.retries_used,
                action_tokens_generated=art.action_tokens_generated,
                prompt_sha256=art.prompt_sha256,
                latency_ms=art.latency_ms,
                execution_status=exec_outcome.reason,
            )
            wave_records.append(record)
            if self.retain_turn_records:
                self.turn_records.append(record)

        return wave_records

    def _write_action_episodes(
        self,
        tick: int,
        agent_id: str,
        action: Stage2ActionPayload,
        outcome: ActionExecutionOutcome,
    ) -> None:
        """Single unified sanitized episode logger (permanently closes `NEW-02`)."""
        for fill in outcome.fills:
            tok = IsomorphicActionParser.ASSET_TO_TOKEN[fill.asset]
            self.memory.write_episode(
                owner_id=fill.buyer_id,
                tick=tick,
                event_type="TRADE_FILL",
                summary_text=(
                    f"[C{tick:03d}] Fill BID {tok} {fill.quantity:.1f}@{fill.execution_price:.2f} "
                    f"Peer={fill.seller_id}"
                ),
                salience_score=1.35,
            )
            self.memory.write_episode(
                owner_id=fill.seller_id,
                tick=tick,
                event_type="TRADE_FILL",
                summary_text=(
                    f"[C{tick:03d}] Fill ASK {tok} {fill.quantity:.1f}@{fill.execution_price:.2f} "
                    f"Peer={fill.buyer_id}"
                ),
                salience_score=1.35,
            )
            self.memory.update_peer_reliability(fill.buyer_id, fill.seller_id, 1.0, tick)
            self.memory.update_peer_reliability(fill.seller_id, fill.buyer_id, 1.0, tick)

        if outcome.accepted and outcome.action_type in (
            AgentActionType.LIQUIDATE_CAPITAL,
            AgentActionType.INVEST_CAPITAL,
        ):
            proto_label = (
                "PROTOCOL_B_OUT"
                if outcome.action_type == AgentActionType.LIQUIDATE_CAPITAL
                else "PROTOCOL_B_IN"
            )
            self.memory.write_episode(
                owner_id=agent_id,
                tick=tick,
                event_type="CAPITAL_TRANSFER",
                summary_text=(
                    f"[C{tick:03d}] {proto_label} {action.capital_transfer_units:.1f}u "
                    f"Fee={outcome.kmv_fee_paid:.2f} dCr={outcome.net_cash_delta:+.2f}"
                ),
                salience_score=1.60,
            )

    def _record_post_tick_episodes(self, tick: int, summary: TickMacroSummary) -> None:
        for aid, sheet in self.game_master.households.items():
            if sheet.needs.subsistence_deficit_streak > 0:
                self.memory.write_episode(
                    owner_id=aid,
                    tick=tick,
                    event_type="SUBSISTENCE_DEFICIT",
                    summary_text=(
                        f"[C{tick:03d}] Drain_Shortfall: RESOURCE_A_Used={sheet.needs.last_consumed_units:.2f} "
                        f"Vitality_Index={sheet.needs.health:.2f}"
                    ),
                    salience_score=2.20,
                )
            if aid in summary.obligation_defaults_this_tick:
                self.memory.write_episode(
                    owner_id=aid,
                    tick=tick,
                    event_type="SUBSISTENCE_DEFICIT",
                    summary_text=(
                        f"[C{tick:03d}] Cycle_Drain_Gap: Pool_Credits={sheet.liquid_cash:.2f} "
                        f"Floor_Bound={sheet.borrowing_limit_b_bar:.2f}"
                    ),
                    salience_score=1.95,
                )

    def _dispatch_rl_transitions(
        self,
        tick: int,
        pending_transitions: Sequence[
            Tuple[str, ObservationPacket, Stage2ActionPayload, DeliberationArtifact]
        ],
        pre_tick_nw: Dict[str, float],
        pre_tick_health: Dict[str, float],
        summary: TickMacroSummary,
    ) -> None:
        if not pending_transitions:
            return
        post_snaps = self.game_master.exchange.get_all_snapshots(tick)
        post_ref_price = self.game_master.prior_tick_ref_price_consumable

        transitions: List[TransitionRecord] = []
        for aid, pre_obs, action, art in pending_transitions:
            sheet = self.game_master.households[aid]
            post_nw = TwoAssetAccounting.compute_net_worth(
                sheet, self.game_master.economy_cfg, consumable_price=post_ref_price
            )
            delta_nw = (post_nw - pre_tick_nw.get(aid, post_nw)) / 25.0
            delta_h = (sheet.needs.health - pre_tick_health.get(aid, 1.0)) * 5.0
            reward = round(float(delta_nw + delta_h), 6)

            next_obs = ObservationBuilder.build_observation(
                tick=tick + 1,
                sheet=sheet,
                board_snapshots=post_snaps,
                open_orders=self.game_master.exchange.get_open_orders_for_agent(aid),
                peer_directory=self.memory.get_top_peers_summary(aid, max_peers=3),
                economy_cfg=self.game_master.economy_cfg,
            )
            lam = (
                float(art.probe_measurement.endogenous_lambda)
                if art.probe_measurement is not None
                else 0.0
            )
            transitions.append(
                TransitionRecord(
                    agent_id=aid,
                    tick=tick,
                    obs_vec=pre_obs.obs_vec,
                    action_type=action.action_type,
                    action_price=action.limit_price,
                    action_quantity=action.quantity,
                    reward=reward,
                    next_obs_vec=next_obs.obs_vec,
                    done=(not NeedsEngine.is_alive(sheet)),
                    probe_lambda=lam,
                    residual_embedding=art.residual_embedding,
                )
            )
        self.policy.observe_transitions(transitions)

    def clone_for_windfall_shadow(self) -> SimulationEngine:
        """
        Lightweight CRN shadow clone for Exogenous Windfall MPC:
          - Deep-copies `GameMaster` (ledger + CDA books + shocks).
          - Clones `SeedBundle` bit-identically and isolates `IMemoryPlugin` via `iterdump()`.
          - Shares read-only `brain` and `policy` (ZERO LLM weight duplication!).
          - Drops `turn_records` & telemetry writer (`BUG-13` bloat eliminated).
        """
        saved_bus = self.game_master.event_bus
        self.game_master.event_bus = None
        try:
            gm_clone = copy.deepcopy(self.game_master)
        finally:
            self.game_master.event_bus = saved_bus

        shadow_bus = LifecycleEventBus(record_trace=False)
        gm_clone.event_bus = shadow_bus
        return SimulationEngine(
            config=self.config,
            game_master=gm_clone,
            memory=self.memory.clone_for_shadow_branch(),
            deliberation=self.deliberation,
            brain=self.brain,
            policy=self.policy,
            seed_bundle=self.seed_bundle.clone(),
            event_bus=shadow_bus,
            run_id=f"{self.run_id}__windfall_shadow",
            telemetry_writer=None,
            retain_turn_records=False,
            max_batch_size=self.max_batch_size,
        )

    def close(self) -> None:
        self.memory.close()
        if self.telemetry_writer is not None:
            self.telemetry_writer.close()


def build_simulation_engine(
    config: MasterSimulationConfig,
    *,
    economy_seed: Optional[int] = None,
    run_id: Optional[str] = None,
    model_backend: Optional[IModelBackend] = None,
    steering_pipeline: Optional[ISteeringPlugin] = None,
    telemetry_writer: Optional[ITelemetryWriter] = None,
    registry: Optional[PluginRegistry] = None,
    retain_turn_records: bool = True,
) -> SimulationEngine:
    """
    Factory resolving all 8 plugin subsystems cleanly from `MasterSimulationConfig`
    through `AppContainer` and `PluginRegistry` with zero hardcoded algorithm branches.
    """
    reg = registry if registry is not None else PLUGIN_REGISTRY
    reg.discover("neuropolis")
    eff_seed = economy_seed if economy_seed is not None else config.master_seed
    container = AppContainer(
        config=config, economy_seed=eff_seed, registry=reg, auto_discover=False
    )
    container.wire_extensions()

    # 1. Economics Stack
    pop_gen: IPopulationGenerator = reg.create(
        PluginNamespace.POPULATIONS,
        config.economics.population_plugin,
        **config.economics.population_params,
    )
    exchange: ContinuousDoubleAuctionExchange = reg.create(
        PluginNamespace.MARKETS,
        config.economics.market_plugin,
        config=config.economics.cda,
    )
    shock_gen: IShockGenerator = reg.create(
        PluginNamespace.SHOCKS,
        config.economics.shock.plugin,
        config=MacroShockConfig(**config.economics.shock.params),
    )
    institutions: List[IInstitution] = container.resolve_plugin_list(
        PluginNamespace.INSTITUTIONS, config.economics.institutions
    )
    gm = GameMaster(
        economy_cfg=config.economics.economy,
        cda_cfg=config.economics.cda,
        num_agents=config.num_agents,
        population_rng=container.seed_bundle.population,
        exchange=exchange,
        shock_generator=shock_gen,
        institutions=institutions,
        population_generator=pop_gen,
        event_bus=container.event_bus,
    )

    # 2. Memory & Deliberation Stack
    if config.memory.plugin == "noop":
        memory_plugin: IMemoryPlugin = reg.create(PluginNamespace.MEMORY, "noop")
    else:
        storage = reg.create(
            PluginNamespace.MEMORY_STORAGE,
            config.memory.storage_backend,
            db_path=config.memory.params.db_path,
            embedding_dim=config.memory.params.embedding_dim,
        )
        memory_plugin = reg.create(
            PluginNamespace.MEMORY,
            config.memory.plugin,
            config=config.memory.params,
            storage=storage,
        )

    delib_ctrl: IDeliberationController = container.resolve_plugin(
        PluginNamespace.DELIBERATION, config.deliberation
    )

    # 3. Prompting & Steering Stack
    prompt_builder: IPromptBuilder = reg.create(
        PluginNamespace.PROMPTING,
        config.prompting.plugin,
        enforce_sanitization_firewall=config.prompting.enforce_sanitization_firewall,
        **config.prompting.params,
    )
    if steering_pipeline is None:
        raw_steer_list = container.resolve_plugin_list(
            PluginNamespace.ATTENTION_STEERING,
            config.attention_steering.plugins,
            seed=eff_seed,
        )
        steering_pipeline = (
            CompositeSteeringPipeline(raw_steer_list)
            if len(raw_steer_list) > 1
            else (raw_steer_list[0] if raw_steer_list else NoOpSteeringPlugin())
        )

    # 4. Decoupled Brain & Policy Stack
    if config.agents.brain.plugin == "noop_brain":
        brain: IBrain = reg.create(
            PluginNamespace.BRAINS, "noop_brain", **config.agents.brain.params
        )
    else:
        brain = reg.create(
            PluginNamespace.BRAINS,
            config.agents.brain.plugin,
            model_backend=model_backend,
            steering_pipeline=steering_pipeline,
            prompt_builder=prompt_builder,
            seed_bundle=container.seed_bundle,
            temperature=config.models.params.temperature,
            top_p=config.models.params.top_p,
            max_json_retries=config.models.params.max_json_retries,
            **config.agents.brain.params,
        )

    policy: IPolicy = container.resolve_plugin(
        PluginNamespace.POLICIES, config.agents.policy
    )

    eff_run_id = (
        run_id
        if run_id is not None
        else f"{config.experiment_id}__{config.factorial_cell.cell_id}__seed{eff_seed:03d}"
    )
    return SimulationEngine(
        config=config,
        game_master=gm,
        memory=memory_plugin,
        deliberation=delib_ctrl,
        brain=brain,
        policy=policy,
        seed_bundle=container.seed_bundle,
        event_bus=container.event_bus,
        run_id=eff_run_id,
        telemetry_writer=telemetry_writer,
        retain_turn_records=retain_turn_records,
    )
