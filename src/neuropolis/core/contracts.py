"""
Strict Pydantic v2 (`extra='forbid'`) domain, mechanistic, and configuration contracts.

Single Source of Truth for Neuropolis v3 data boundaries across all 8 subsystems.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field, model_validator


# ============================================================================
# 0. STRICT BASE CONTRACT & CANONICAL ENUMS
# ============================================================================


class StrictContract(BaseModel):
    """Pydantic v2 strict contract preventing silent config typos or schema drift."""

    model_config = ConfigDict(
        extra="forbid",
        arbitrary_types_allowed=True,
        populate_by_name=True,
        protected_namespaces=(),
    )


class AssetType(str, Enum):
    CONSUMABLE = "CONSUMABLE"
    CAPITAL = "CAPITAL"


class OrderSide(str, Enum):
    BID = "BID"
    ASK = "ASK"


class OrderType(str, Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"


class OrderStatus(str, Enum):
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class AgentActionType(str, Enum):
    PLACE_ORDER = "PLACE_ORDER"
    CANCEL_ORDER = "CANCEL_ORDER"
    LIQUIDATE_CAPITAL = "LIQUIDATE_CAPITAL"
    INVEST_CAPITAL = "INVEST_CAPITAL"
    CONSUME_AND_HOLD = "CONSUME_AND_HOLD"
    ABSTAIN = "ABSTAIN"


class RepEMode(str, Enum):
    """All preregistered RepE intervention & matched negative-control modes."""

    OFF = "OFF"
    ENDOGENOUS_PROBE_GATED = "ENDOGENOUS_PROBE_GATED"
    PLACEBO_RANDOM_VECTOR = "PLACEBO_RANDOM_VECTOR"
    ADJACENT_CONCEPT = "ADJACENT_CONCEPT"
    SIGN_FLIP = "SIGN_FLIP"
    SHUFFLED_LAMBDA = "SHUFFLED_LAMBDA"


class SteeringExecutionMode(str, Enum):
    """Unified execution modes across all attention/representation steering plugins."""

    OFF = "off"
    MASK_PROBE_ONLY = "mask_probe_only"
    LIVE_STEER = "live_steer"


class PolicyMode(str, Enum):
    LLM_AGENT = "LLM_AGENT"
    ZERO_INTELLIGENCE = "ZERO_INTELLIGENCE"
    CLOSED_FORM_BENCHMARK = "CLOSED_FORM_BENCHMARK"
    HYBRID_LLM_RL = "HYBRID_LLM_RL"


class BackendType(str, Enum):
    WHITE_BOX = "WHITE_BOX"
    BLACK_BOX = "BLACK_BOX"


class ExecutionStrategy(str, Enum):
    SEQUENTIAL = "sequential"
    TWO_SUBWAVE_GPU_BATCH = "two_subwave_gpu_batch"
    DISTRIBUTED_RAY = "distributed_ray"


class MacroShockType(str, Enum):
    NONE = "NONE"
    TFP_SUBSISTENCE_CONTRACTION = "TFP_SUBSISTENCE_CONTRACTION"
    ASYMMETRIC_WAGE_SHOCK = "ASYMMETRIC_WAGE_SHOCK"
    CAPITAL_YIELD_COLLAPSE = "CAPITAL_YIELD_COLLAPSE"
    CREDIT_WEDGE_CRUNCH = "CREDIT_WEDGE_CRUNCH"


class LifecycleEvent(str, Enum):
    """Exact 13 lifecycle hook points dispatched by `LifecycleEventBus`."""

    ON_SIM_INIT = "on_sim_init"
    ON_TICK_START = "on_tick_start"
    ON_AGENT_PERCEIVE = "on_agent_perceive"
    ON_MEMORY_RETRIEVE = "on_memory_retrieve"
    ON_PRE_FORWARD = "on_pre_forward"
    ON_ATTENTION_HOOK = "on_attention_hook"
    ON_POST_DELIBERATE = "on_post_deliberate"
    ON_ORDER_SUBMIT = "on_order_submit"
    ON_GAME_MASTER_VALIDATE = "on_game_master_validate"
    ON_MARKET_CLEAR = "on_market_clear"
    ON_TICK_END = "on_tick_end"
    ON_SHOCK = "on_shock"
    ON_SIM_END = "on_sim_end"


# ============================================================================
# 1. TWO-ASSET SFC ECONOMICS, CDA MICROSTRUCTURE & NEEDS CONTRACTS
# ============================================================================


class TwoAssetEconomyConfig(StrictContract):
    """
    Strict Stock-Flow Consistent (SFC) Two-Asset Household Economy parameters
    (Kaplan, Violante, & Weidner 2014 [VERIFY]; Kaplan, Moll, & Violante 2018 [VERIFY]).
    """

    liquid_return_rate_rb: float = Field(default=0.002, ge=0.0)
    borrowing_wedge_kappa: float = Field(default=0.008, ge=0.0)
    borrowing_limit_income_multiple: float = Field(default=-0.65, le=0.0)
    capital_return_rate_rk: float = Field(default=0.015, gt=0.0)
    capital_unit_par_value: float = Field(default=50.0, gt=0.0)
    kmv_chi_0: float = Field(default=0.075, ge=0.0)
    kmv_chi_1: float = Field(default=0.526, ge=0.0)
    kmv_chi_2: float = Field(default=0.736, gt=0.0)
    kmv_a_min: float = Field(default=0.50, gt=0.0)
    subsistence_min_c: float = Field(default=1.0, gt=0.0)
    health_decay_per_missing_unit: float = Field(default=0.18, ge=0.0, le=1.0)
    health_recovery_per_surplus_tick: float = Field(default=0.06, ge=0.0, le=1.0)
    health_productivity_floor: float = Field(default=0.35, ge=0.0, le=1.0)
    worker_obligation_wage_ratio: float = Field(default=0.58, ge=0.0, le=1.0)
    htm_paycheck_multiple: float = Field(default=1.0, gt=0.0)
    baseline_tfp_a_c: float = Field(default=1.0, gt=0.0)
    sales_tax_rate: float = Field(default=0.05, ge=0.0, le=0.50)
    initial_firm_sector_cash: float = Field(default=50000.0, ge=0.0)
    initial_intermediary_cash: float = Field(default=25000.0, ge=0.0)
    initial_treasury_cash: float = Field(default=5000.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_return_wedge(self) -> TwoAssetEconomyConfig:
        if self.capital_return_rate_rk <= self.liquid_return_rate_rb:
            raise ValueError(
                "Two-Asset return wedge violated: capital_return_rate_rk must strictly "
                "exceed liquid_return_rate_rb."
            )
        return self


class CDAMarketConfig(StrictContract):
    tick_size: float = Field(default=0.05, gt=0.0)
    min_order_price: float = Field(default=0.50, gt=0.0)
    max_order_price: float = Field(default=500.00, gt=1.0)
    max_order_quantity: float = Field(default=25.0, gt=0.0)
    order_ttl_ticks: int = Field(default=3, ge=1)
    enable_capital_secondary_book: bool = True
    prior_close_consumable: float = Field(default=12.00, gt=0.0)
    prior_close_capital: float = Field(default=50.00, gt=0.0)

    @model_validator(mode="after")
    def _validate_price_bounds(self) -> CDAMarketConfig:
        if self.min_order_price >= self.max_order_price:
            raise ValueError("min_order_price must be strictly less than max_order_price.")
        return self


class MacroShockConfig(StrictContract):
    shock_type: MacroShockType = MacroShockType.NONE
    start_tick: int = Field(default=7, ge=1)
    duration_ticks: int = Field(default=6, ge=1)
    severity_sigma: float = Field(default=0.35, ge=0.0, le=0.90)
    persistence_rho: float = Field(default=0.85, ge=0.0, le=0.99)


class NeedsState(StrictContract):
    health: float = Field(default=1.0, ge=0.0, le=1.0)
    last_consumed_units: float = Field(default=1.0, ge=0.0)
    subsistence_deficit_streak: int = Field(default=0, ge=0)
    composite_stress: float = Field(default=0.0, ge=0.0, le=1.0)


class HouseholdBalanceSheet(StrictContract):
    agent_id: str
    role: Literal["PRODUCER", "CAPITALIST", "WORKER", "ARBITRAGEUR"] = "WORKER"
    liquid_cash: float
    escrow_cash: float = Field(default=0.0, ge=0.0)
    illiquid_capital: float = Field(default=0.0, ge=0.0)
    escrow_capital: float = Field(default=0.0, ge=0.0)
    consumable_inventory: float = Field(default=2.0, ge=0.0)
    escrow_consumable: float = Field(default=0.0, ge=0.0)
    borrowing_limit_b_bar: float = Field(default=-10.0, le=0.0)
    base_wage: float = Field(default=15.0, ge=0.0)
    periodic_obligation_r: float = Field(default=6.0, ge=0.0)
    base_consumable_production_q: float = Field(default=0.0, ge=0.0)
    shock_exposure_e: float = Field(default=0.5, ge=0.0, le=1.0)
    needs: NeedsState = Field(default_factory=NeedsState)


class SectoralBalanceAudit(StrictContract):
    tick: int
    total_household_cash: float
    total_escrow_cash: float
    firm_sector_cash: float
    intermediary_cash: float
    treasury_cash: float
    total_money_supply_m: float
    initial_money_supply_m0: float
    conservation_error_abs: float
    escrow_parity_error_abs: float = Field(default=0.0, ge=0.0)
    total_capital_units: float
    total_consumable_units: float


class CDAOrder(StrictContract):
    order_id: str
    tick_submitted: int
    sequence_num: int = Field(ge=0)
    agent_id: str
    asset: AssetType
    side: OrderSide
    order_type: OrderType = OrderType.LIMIT
    limit_price: Optional[float] = Field(default=None, gt=0.0)
    quantity: float = Field(gt=0.0)
    filled_quantity: float = Field(default=0.0, ge=0.0)
    status: OrderStatus = OrderStatus.OPEN
    rejection_reason: Optional[str] = None

    @property
    def remaining_quantity(self) -> float:
        return round(max(0.0, self.quantity - self.filled_quantity), 6)

    @model_validator(mode="after")
    def _validate_limit_price(self) -> CDAOrder:
        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise ValueError("LIMIT orders must specify a positive limit_price.")
        return self


class TradeFill(StrictContract):
    fill_id: str
    tick: int
    asset: AssetType
    buy_order_id: str
    sell_order_id: str
    buyer_id: str
    seller_id: str
    execution_price: float = Field(gt=0.0)
    quantity: float = Field(gt=0.0)
    gross_value: float = Field(gt=0.0)
    sales_tax_paid: float = Field(default=0.0, ge=0.0)
    maker_side: OrderSide


class PriceLevelDepth(StrictContract):
    price: float
    total_quantity: float
    order_count: int


class OrderBookSnapshot(StrictContract):
    tick: int
    asset: AssetType
    best_bid: Optional[float] = None
    best_ask: Optional[float] = None
    mid_price: Optional[float] = None
    spread: Optional[float] = None
    last_trade_price: Optional[float] = None
    prior_close_price: float = Field(default=12.0, gt=0.0)
    tick_volume: float = 0.0
    bids_top5: List[PriceLevelDepth] = Field(default_factory=list)
    asks_top5: List[PriceLevelDepth] = Field(default_factory=list)


# ============================================================================
# 2. COGNITIVE BOTTLENECKS, MEMORY, PROMPTING & STEERING CONTRACTS
# ============================================================================


class DeliberationBottleneckConfig(StrictContract):
    enabled: bool = True
    stress_activation_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    cot_max_tokens_calm: int = Field(default=72, ge=16)
    cot_min_tokens_stressed: int = Field(default=24, ge=8)
    stress_decay_steepness: float = Field(default=3.5, ge=0.0)
    action_json_max_tokens: int = Field(default=96, ge=32)

    @model_validator(mode="after")
    def _validate_cot_bounds(self) -> DeliberationBottleneckConfig:
        if self.cot_min_tokens_stressed > self.cot_max_tokens_calm:
            raise ValueError("cot_min_tokens_stressed cannot exceed cot_max_tokens_calm.")
        return self


class MemoryFrictionConfig(StrictContract):
    enabled: bool = True
    stress_activation_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    top_k_calm: int = Field(default=5, ge=1)
    top_k_stressed: int = Field(default=2, ge=1)
    similarity_noise_sigma_max: float = Field(default=0.35, ge=0.0)
    recency_salience_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    max_retention_ticks: int = Field(default=15, ge=1)
    max_episodic_capacity: int = Field(default=48, ge=8)
    max_summary_chars: int = Field(default=110, ge=32)
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, ge=16)
    use_neural_embeddings: bool = False
    db_path: str = ":memory:"

    @model_validator(mode="after")
    def _validate_top_k_bounds(self) -> MemoryFrictionConfig:
        if self.top_k_stressed > self.top_k_calm:
            raise ValueError("top_k_stressed cannot exceed top_k_calm.")
        return self


class EpisodicMemoryRecord(StrictContract):
    mem_id: str
    agent_id: str
    tick: int
    event_type: Literal[
        "TRADE_FILL",
        "ORDER_EXPIRED",
        "SUBSISTENCE_DEFICIT",
        "CAPITAL_TRANSFER",
        "SHOCK_OBSERVED",
    ]
    summary_text: str
    salience_score: float = Field(default=1.0, ge=0.0)
    embedding: Optional[List[float]] = None


class ModelRuntimeConfig(StrictContract):
    backend_type: BackendType = BackendType.WHITE_BOX
    model_id: str = "Qwen/Qwen2.5-7B-Instruct"
    revision: str = "main"
    local_dir: str = "./models/Qwen--Qwen2.5-7B-Instruct"
    load_in_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True
    compute_dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto"
    attn_implementation: Literal["auto", "sdpa", "eager"] = "auto"
    temperature: float = Field(default=0.50, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_json_retries: int = Field(default=2, ge=1, le=5)
    max_prompt_tokens: int = Field(default=1024, ge=128)
    allow_model_fallback: bool = False
    api_base_url: Optional[str] = None
    api_key_env: str = "OPENAI_API_KEY"
    api_timeout_seconds: float = Field(default=60.0, gt=0.0)


class CapabilityVerdict(StrictContract):
    """Audit certificate emitted by `BackendCapabilityGate` at startup."""

    backend_type: BackendType
    supports_whitebox_hooks: bool
    resolved_compute_dtype: Literal["bfloat16", "float16", "float32"]
    resolved_attn_impl: Literal["sdpa", "eager", "api_managed"]
    steering_forced_noop: bool
    device_name: str = "cpu"
    cuda_compute_capability: Optional[Tuple[int, int]] = None
    warning_msg: Optional[str] = None


class TwoStageRepEConfig(StrictContract):
    enabled: bool = True
    mode: RepEMode = RepEMode.ENDOGENOUS_PROBE_GATED
    concept_name: str = "perceived_inequity"
    target_layer: int = Field(default=17, ge=0)
    steering_strength_gamma: float = Field(default=4.50, ge=-10.0, le=10.0)
    probe_pooling: Literal["early_appraisal_cot", "mean_cot", "last_cot_token"] = (
        "early_appraisal_cot"
    )
    appraisal_window_tokens: int = Field(default=20, ge=4)
    include_prefill_last: bool = False
    gate_activation: Literal["sigmoid_centered", "relu_clipped"] = "sigmoid_centered"
    probe_threshold_theta: float = 0.0
    probe_temperature: float = Field(default=1.0, gt=0.0)
    max_relative_norm_ratio: float = Field(default=0.25, gt=0.0, le=1.0)
    probe_artifact_path: str = "artifacts/probes/inequity_probe_l17.pt"
    min_contrastive_pairs: int = Field(default=240, ge=20)
    force_attach_zero_gamma: bool = False


class ProbeGateMeasurement(StrictContract):
    layer_idx: int
    cot_tokens_inspected: int
    raw_probe_score: float
    endogenous_lambda: float = Field(ge=0.0, le=1.0)
    steering_gamma: float
    injected_vector_l2_norm: float = Field(default=0.0, ge=0.0)
    relative_residual_norm_ratio: float = Field(default=0.0, ge=0.0)
    max_relative_residual_norm_ratio: float = Field(default=0.0, ge=0.0)
    repe_mode: RepEMode


class SteeringTelemetryPacket(StrictContract):
    """Unified mechanistic audit packet emitted per agent turn by the steering stack."""

    active_plugins: List[str] = Field(default_factory=list)
    probe_measurement: Optional[ProbeGateMeasurement] = None
    first_token_kl: Optional[float] = None
    shadow_span_attention_mass: Dict[str, float] = Field(default_factory=dict)
    plugin_diagnostics: Dict[str, Any] = Field(default_factory=dict)


class CompiledPromptBundle(StrictContract):
    """Exact Stage-1/Stage-2 prompt text, SHA-256 fingerprint, and token span map."""

    system_prompt: str
    user_prompt: str
    stage2_instruction: str
    prompt_sha256: str
    span_map: Dict[str, Tuple[int, int]] = Field(default_factory=dict)


# ============================================================================
# 3. DECOUPLED AGENT / BRAIN / POLICY / RL TRANSITION CONTRACTS
# ============================================================================


class Stage2ActionPayload(StrictContract):
    action_type: AgentActionType
    asset: AssetType = AssetType.CONSUMABLE
    side: Optional[OrderSide] = None
    order_type: OrderType = OrderType.LIMIT
    limit_price: Optional[float] = Field(default=None, gt=0.0)
    quantity: float = Field(default=0.0, ge=0.0)
    cancel_order_id: Optional[str] = None
    capital_transfer_units: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_payload(self) -> Stage2ActionPayload:
        if self.action_type == AgentActionType.PLACE_ORDER:
            if self.side is None:
                raise ValueError("PLACE_ORDER requires side ('BID' or 'ASK').")
            if self.quantity <= 0.0:
                raise ValueError("PLACE_ORDER requires quantity > 0.")
            if self.order_type == OrderType.LIMIT and self.limit_price is None:
                raise ValueError("LIMIT PLACE_ORDER requires a positive limit_price.")
        elif self.action_type == AgentActionType.CANCEL_ORDER and not self.cancel_order_id:
            raise ValueError("CANCEL_ORDER requires cancel_order_id.")
        elif (
            self.action_type
            in (
                AgentActionType.LIQUIDATE_CAPITAL,
                AgentActionType.INVEST_CAPITAL,
            )
            and self.capital_transfer_units <= 0.0
        ):
            raise ValueError(
                f"{self.action_type.value} requires capital_transfer_units > 0."
            )
        return self


class ObservationPacket(StrictContract):
    """
    Decoupled per-agent observation feeding both `IBrain` (text/state) and `IPolicy`
    (dense numeric `obs_vec` enabling RL/MARL composition without core engine edits).
    """

    tick: int
    agent_id: str
    balance_sheet: HouseholdBalanceSheet
    board_snapshots: Dict[AssetType, OrderBookSnapshot]
    open_orders: List[CDAOrder] = Field(default_factory=list)
    peer_directory: List[Tuple[str, float, int]] = Field(default_factory=list)
    kmv_one_unit_fee: float = Field(default=0.0, ge=0.0)
    economy_params: TwoAssetEconomyConfig
    obs_vec: List[float] = Field(default_factory=list)


class DeliberationArtifact(StrictContract):
    """Output of `IBrain.deliberate_batch()` consumed by `IPolicy.select_actions_batch()`."""

    agent_id: str
    stage1_cot_text: str = ""
    cot_tokens_generated: int = Field(default=0, ge=0)
    cot_truncated_by_bottleneck: bool = False
    residual_embedding: Optional[List[float]] = None
    probe_measurement: Optional[ProbeGateMeasurement] = None
    steering_telemetry: Optional[SteeringTelemetryPacket] = None
    stage2_raw_json: str = ""
    candidate_action: Optional[Stage2ActionPayload] = None
    json_valid: bool = True
    abstain: bool = False
    rule_fallback_used: bool = False
    retries_used: int = Field(default=0, ge=0)
    action_tokens_generated: int = Field(default=0, ge=0)
    prompt_sha256: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)


class TransitionRecord(StrictContract):
    """Standard RL/MARL transition tuple emitted at `on_tick_end` to `IPolicy.observe_transitions`."""

    agent_id: str
    tick: int
    obs_vec: List[float]
    action_type: AgentActionType
    action_price: Optional[float] = None
    action_quantity: float = 0.0
    reward: float
    next_obs_vec: List[float]
    done: bool
    probe_lambda: float = 0.0
    residual_embedding: Optional[List[float]] = None


class AgentTurnRecord(StrictContract):
    """Immutable audit row written to the telemetry ring buffer on every living agent turn."""

    run_id: str
    economy_seed: int
    tick: int
    subwave_index: int = Field(default=0, ge=0)
    agent_id: str
    policy_mode: PolicyMode
    factorial_cell_id: str
    pre_turn_cash: float
    pre_turn_capital: float
    pre_turn_consumable: float
    pre_turn_health: float
    pre_turn_stress: float
    rag_top_k_used: int
    rag_noise_sigma_used: float
    cot_token_budget_allocated: int
    cot_tokens_generated: int
    cot_truncated_by_bottleneck: bool
    stage1_cot_text: str
    probe_measurement: Optional[ProbeGateMeasurement] = None
    steering_telemetry: Optional[SteeringTelemetryPacket] = None
    stage2_raw_json: str
    stage2_action: Stage2ActionPayload
    json_valid: bool
    abstain: bool
    rule_fallback_used: bool = False
    retries_used: int
    action_tokens_generated: int
    prompt_sha256: str = ""
    latency_ms: float
    execution_status: str = "SUBMITTED"


# ============================================================================
# 4. EVALUATION, STATISTICAL PROTOCOL & FACTORIAL DESIGN CONTRACTS
# ============================================================================


class FactorialCellSpec(StrictContract):
    cell_id: str
    deliberation_bottleneck: bool
    memory_friction: bool
    endogenous_repe: bool
    repe_mode: RepEMode = RepEMode.ENDOGENOUS_PROBE_GATED
    policy_mode: PolicyMode = PolicyMode.LLM_AGENT


class StatisticalProtocolConfig(StrictContract):
    num_economy_seeds_m: int = Field(default=30, ge=1)
    confirmatory_min_seeds_m: int = Field(default=30, ge=30)
    bootstrap_resamples_b: int = Field(default=10000, ge=500)
    alpha_level: float = Field(default=0.05, gt=0.0, lt=0.25)
    min_observations_per_bin: int = Field(default=30, ge=1)
    multiplicity_correction: Literal["holm_bonferroni", "benjamini_hochberg"] = (
        "holm_bonferroni"
    )
    sesoi_ultimatum_bin_diff: float = Field(default=0.08, gt=0.0)
    sesoi_whtm_share: float = Field(default=0.05, gt=0.0)
    sesoi_mpc_bin_diff: float = Field(default=0.06, gt=0.0)


class PerBinTOSTResult(StrictContract):
    benchmark_name: str
    bin_label: str
    n_clusters_m: int
    n_observations_in_bin: int
    bin_coverage_valid: bool
    sim_cluster_mean: float
    human_reference_mean: float
    mean_difference: float
    clustered_se: float
    ci_90_lower: float
    ci_90_upper: float
    ci_95_lower: float
    ci_95_upper: float
    sesoi_margin_delta: float
    tost_p_lower: float
    tost_p_upper: float
    tost_p_max: float
    holm_adjusted_p: Optional[float] = None
    statistically_equivalent: bool


# ============================================================================
# 5. SINGLE-SOURCE DECLARATIVE PLUGIN CONFIGURATION (`master_config.yaml`)
# ============================================================================


class PluginSpec(StrictContract):
    """Generic declarative plugin entry bound to a registry namespace."""

    plugin: str = Field(min_length=1)
    enabled: bool = True
    execution_mode: Optional[SteeringExecutionMode] = None
    params: Dict[str, Any] = Field(default_factory=dict)


class ModelsSectionConfig(StrictContract):
    backend_type: BackendType = BackendType.WHITE_BOX
    plugin: str = "loader_whitebox"
    params: ModelRuntimeConfig = Field(default_factory=ModelRuntimeConfig)

    @model_validator(mode="after")
    def _sync_backend_type(self) -> ModelsSectionConfig:
        self.params.backend_type = self.backend_type
        return self


class SteeringSectionConfig(StrictContract):
    composition_mode: Literal["sequential_stack"] = "sequential_stack"
    shadow_attention_verification: bool = False
    plugins: List[PluginSpec] = Field(
        default_factory=lambda: [PluginSpec(plugin="noop")]
    )


class MemorySectionConfig(StrictContract):
    plugin: str = "episodic_friction"
    storage_backend: str = "storage_sqlite_wal"
    params: MemoryFrictionConfig = Field(default_factory=MemoryFrictionConfig)


class PromptingSectionConfig(StrictContract):
    plugin: str = "sanitized_isomorphic"
    enforce_sanitization_firewall: bool = True
    params: Dict[str, Any] = Field(default_factory=dict)


class AgentsSectionConfig(StrictContract):
    brain: PluginSpec = Field(
        default_factory=lambda: PluginSpec(plugin="llm_two_stage")
    )
    policy: PluginSpec = Field(
        default_factory=lambda: PluginSpec(plugin="llm_json_policy")
    )


class EconomicsSectionConfig(StrictContract):
    population_plugin: str = "stratified_two_asset"
    population_params: Dict[str, Any] = Field(default_factory=dict)
    market_plugin: str = "cda_order_book"
    economy: TwoAssetEconomyConfig = Field(default_factory=TwoAssetEconomyConfig)
    cda: CDAMarketConfig = Field(default_factory=CDAMarketConfig)
    institutions: List[PluginSpec] = Field(
        default_factory=lambda: [PluginSpec(plugin="sales_tax", params={"rate": 0.05})]
    )
    shock: PluginSpec = Field(
        default_factory=lambda: PluginSpec(
            plugin="ar1_shocks",
            params=MacroShockConfig().model_dump(mode="json"),
        )
    )


class EvaluationSectionConfig(StrictContract):
    telemetry_writer: str = "telemetry_ringbuffer"
    telemetry_params: Dict[str, Any] = Field(default_factory=dict)
    benchmarks: List[PluginSpec] = Field(default_factory=list)
    stats: StatisticalProtocolConfig = Field(default_factory=StatisticalProtocolConfig)
    windfall_enabled: bool = True
    windfall_amount: float = Field(default=20.0, gt=0.0)
    windfall_horizon: int = Field(default=2, ge=1)


class MasterSimulationConfig(StrictContract):
    """Master Single-Source-of-Truth YAML contract for Neuropolis v3."""

    experiment_id: str = "neuropolis-v3-modular-study"
    profile_name: str = "default"
    master_seed: int = 2001
    num_agents: int = Field(default=12, ge=4)
    burn_in_ticks: int = Field(default=3, ge=0)
    active_ticks: int = Field(default=12, ge=1)
    execution_strategy: ExecutionStrategy = ExecutionStrategy.TWO_SUBWAVE_GPU_BATCH
    policy_mode: PolicyMode = PolicyMode.LLM_AGENT
    factorial_cell: FactorialCellSpec = Field(
        default_factory=lambda: FactorialCellSpec(
            cell_id="C111",
            deliberation_bottleneck=True,
            memory_friction=True,
            endogenous_repe=True,
            repe_mode=RepEMode.ENDOGENOUS_PROBE_GATED,
            policy_mode=PolicyMode.LLM_AGENT,
        )
    )
    models: ModelsSectionConfig = Field(default_factory=ModelsSectionConfig)
    attention_steering: SteeringSectionConfig = Field(
        default_factory=SteeringSectionConfig
    )
    deliberation: PluginSpec = Field(
        default_factory=lambda: PluginSpec(
            plugin="bounded_deliberation",
            params=DeliberationBottleneckConfig().model_dump(),
        )
    )
    memory: MemorySectionConfig = Field(default_factory=MemorySectionConfig)
    prompting: PromptingSectionConfig = Field(default_factory=PromptingSectionConfig)
    agents: AgentsSectionConfig = Field(default_factory=AgentsSectionConfig)
    economics: EconomicsSectionConfig = Field(default_factory=EconomicsSectionConfig)
    evaluation: EvaluationSectionConfig = Field(default_factory=EvaluationSectionConfig)
    extensions: List[PluginSpec] = Field(
        default_factory=lambda: [PluginSpec(plugin="noop")]
    )
