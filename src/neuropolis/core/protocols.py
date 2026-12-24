"""
Strongly typed PEP 544 Protocol boundaries decoupling all 8 Neuropolis v3 subsystems.

Adding a new steering mechanism, memory store, prompt template, brain, RL/MARL policy,
market engine, institution, or extension requires implementing only the matching Protocol
and registering via `@register_plugin`.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

from neuropolis.core.contracts import (
    AgentTurnRecord,
    AssetType,
    CapabilityVerdict,
    CDAOrder,
    CompiledPromptBundle,
    DeliberationArtifact,
    EpisodicMemoryRecord,
    HouseholdBalanceSheet,
    LifecycleEvent,
    NeedsState,
    ObservationPacket,
    OrderBookSnapshot,
    OuterIntervention,
    Stage2ActionPayload,
    SteeringTelemetryPacket,
    TransitionRecord,
)

if TYPE_CHECKING:
    import numpy as np
    import torch


@runtime_checkable
class IPlugin(Protocol):
    """Base metadata contract implemented by every auto-discovered plugin."""

    plugin_name: str
    plugin_version: str

    def describe(self) -> Dict[str, Any]: ...


@runtime_checkable
class ILifecycleEventBus(Protocol):
    """Typed pub/sub event bus dispatching all 13 simulation lifecycle hooks."""

    def subscribe(
        self,
        event_name: str | LifecycleEvent,
        callback: Callable[[Dict[str, Any]], None],
        priority: int = 100,
    ) -> None: ...

    def unsubscribe(
        self,
        event_name: str | LifecycleEvent,
        callback: Callable[[Dict[str, Any]], None],
    ) -> None: ...

    def emit(
        self,
        event_name: str | LifecycleEvent,
        payload: Dict[str, Any],
    ) -> None: ...


@runtime_checkable
class IExtensionMiddleware(IPlugin, Protocol):
    """Drop-in extension slot for unforeseen future subsystems (MARL, spatial, MQTT)."""

    def register_hooks(self, bus: ILifecycleEventBus) -> None: ...


@runtime_checkable
class IModelBackend(IPlugin, Protocol):
    """Unified White-Box (PyTorch/HF) and Black-Box (HTTP API) inference engine."""

    backend_type: str
    supports_whitebox_hooks: bool

    def load(self, capability_verdict: CapabilityVerdict) -> None: ...

    def get_model_and_tokenizer(self) -> Tuple[Optional[Any], Optional[Any]]: ...

    def generate_batch(
        self,
        prompts: Sequence[str],
        max_new_tokens_per_item: Sequence[int],
        temperature: float,
        top_p: float,
        seed_ints: Sequence[int],
        attention_bias_4d: Optional[torch.Tensor] = None,
    ) -> List[Tuple[str, int, bool]]: ...


@runtime_checkable
class ISteeringPlugin(IPlugin, Protocol):
    """
    Drop-in mechanistic control plugin (`noop`, `repe`, `pasta`, `pasta_dynamic`,
    `iti`, `additive_span`, `controls`, `composite`).
    """

    requires_whitebox: bool
    requires_eager_attention: bool
    execution_mode: str

    def on_stage1_appraisal(
        self, model: Any, context: Dict[str, Any]
    ) -> AbstractContextManager[None]: ...

    def compute_gate_telemetry(
        self, batch_size: int, context: Dict[str, Any]
    ) -> List[SteeringTelemetryPacket]: ...

    def on_stage2_action(
        self,
        model: Any,
        gate_telemetry: Sequence[SteeringTelemetryPacket],
        context: Dict[str, Any],
    ) -> AbstractContextManager[None]: ...


@runtime_checkable
class IDeliberationController(IPlugin, Protocol):
    """Factor A plugin computing Stage-1 CoT budget and stress-invariant Stage-2 budget."""

    def compute_allocation(self, needs: NeedsState) -> Dict[str, Any]: ...


@runtime_checkable
class IMemoryStorage(IPlugin, Protocol):
    """Pluggable storage backend (`storage_sqlite_wal`, future DuckDB/in-memory)."""

    def insert_episode(self, record: EpisodicMemoryRecord, embedding: np.ndarray) -> None: ...

    def load_agent_episodes(
        self, agent_id: str, min_tick: int, limit: int
    ) -> List[Tuple[EpisodicMemoryRecord, np.ndarray]]: ...

    def update_peer_reliability(
        self, owner_id: str, peer_id: str, completed_signal: float, tick: int
    ) -> float: ...

    def get_top_peers_summary(
        self, owner_id: str, max_peers: int = 3
    ) -> List[Tuple[str, float, int]]: ...

    def clone_isolated(self) -> IMemoryStorage: ...

    def close(self) -> None: ...


@runtime_checkable
class IMemoryPlugin(IPlugin, Protocol):
    """Epistemically isolated per-agent memory & stress-modulated RAG plugin."""

    def write_episode(
        self,
        owner_id: str,
        tick: int,
        event_type: str,
        summary_text: str,
        salience_score: float = 1.0,
    ) -> EpisodicMemoryRecord: ...

    def retrieve(
        self,
        owner_id: str,
        query_text: str,
        current_tick: int,
        stress_index: float,
        rng: np.random.Generator,
    ) -> Dict[str, Any]: ...

    def update_peer_reliability(
        self, owner_id: str, peer_id: str, completed_signal: float, tick: int
    ) -> float: ...

    def get_top_peers_summary(
        self, owner_id: str, max_peers: int = 3
    ) -> List[Tuple[str, float, int]]: ...

    def clone_for_shadow_branch(self) -> IMemoryPlugin: ...

    def close(self) -> None: ...


@runtime_checkable
class IPromptBuilder(IPlugin, Protocol):
    """Compiles Stage-1/Stage-2 prompts, verifies sanitization, and parses actions."""

    def build_stage1(
        self,
        obs: ObservationPacket,
        memory_ctx: Dict[str, Any],
        tokenizer: Optional[Any] = None,
    ) -> CompiledPromptBundle: ...

    def build_stage2_instruction(self) -> str: ...

    def parse_action(
        self, raw_text: str
    ) -> Tuple[Stage2ActionPayload, bool, Optional[str]]: ...


@runtime_checkable
class IBrain(IPlugin, Protocol):
    """
    Deliberation & representation producer (strictly decoupled from `IPolicy`).
    Produces `DeliberationArtifact` containing CoT text, residual embedding, and probe gate.
    """

    def deliberate_batch(
        self,
        observations: Sequence[ObservationPacket],
        memory_contexts: Sequence[Dict[str, Any]],
        cot_budgets: Sequence[int],
        action_max_tokens: int,
        tick: int,
    ) -> List[DeliberationArtifact]: ...


@runtime_checkable
class IPolicy(IPlugin, Protocol):
    """
    Action selector supporting pure LLM JSON, Zero-Intelligence, Closed-Form, and
    future Hybrid LLM + RL/MARL policies layered atop `IBrain` with zero core edits.
    """

    def select_actions_batch(
        self,
        observations: Sequence[ObservationPacket],
        deliberation_artifacts: Sequence[DeliberationArtifact],
        rng: np.random.Generator,
    ) -> List[Stage2ActionPayload]: ...

    def observe_transitions(self, transitions: Sequence[TransitionRecord]) -> None: ...


@runtime_checkable
class IMarketEngine(IPlugin, Protocol):
    """Pluggable market microstructure (e.g., `cda_order_book`, future `bilateral`)."""

    def next_sequence_num(self) -> int: ...

    def submit_order(
        self,
        order: CDAOrder,
        locked_cash: float,
        locked_asset: float,
        sales_tax_rate: float,
    ) -> Any: ...

    def cancel_order(
        self, order_id: str, requesting_agent_id: Optional[str] = None
    ) -> Optional[Any]: ...

    def cancel_all_agent_orders(self, agent_id: str) -> List[Any]: ...

    def expire_all_stale_orders(self, current_tick: int) -> List[Any]: ...

    def total_exchange_locked_cash(self) -> float: ...

    def get_all_snapshots(self, tick: int) -> Dict[AssetType, OrderBookSnapshot]: ...


@runtime_checkable
class IInstitution(IPlugin, Protocol):
    """Pluggable economic/legal institution (`noop`, `sales_tax`, future Horizon-2)."""

    def step_end_of_tick(
        self, tick: int, ledger: Any, tick_events: Dict[str, Any]
    ) -> Dict[str, Any]: ...


@runtime_checkable
class IShockGenerator(IPlugin, Protocol):
    """Pluggable exogenous macroeconomic shock process."""

    def step(self, tick: int) -> Dict[str, float]: ...


@runtime_checkable
class IPopulationGenerator(IPlugin, Protocol):
    """Pluggable household population initializer."""

    def generate(
        self,
        num_agents: int,
        rng: np.random.Generator,
        economy_cfg: Any,
    ) -> Dict[str, HouseholdBalanceSheet]: ...


@runtime_checkable
class ITelemetryWriter(IPlugin, Protocol):
    """Non-blocking telemetry persistence sink (Parquet / JSONL / RingBuffer)."""

    def write_turn_records(self, records: Sequence[AgentTurnRecord]) -> None: ...

    def write_tick_summary(self, summary: Dict[str, Any]) -> None: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class IBenchmarkPlugin(IPlugin, Protocol):
    """Pluggable Tier-A / Tier-B / Tier-C benchmark & statistical evaluator."""

    metric_layer: str

    def evaluate_clusters(
        self, cluster_records: Sequence[Dict[str, Any]], stats_cfg: Any
    ) -> Dict[str, Any]: ...


@runtime_checkable
class IMemorySelectorPolicy(IPlugin, Protocol):
    """
    Token-budgeted episodic memory selector computing selection weights `mu_i^t`
    subject to `sum l(m) <= token_budget_chars`.
    """

    def select_memories(
        self,
        records: Sequence[EpisodicMemoryRecord],
        scores: Sequence[float],
        *,
        top_k: int,
        token_budget_chars: int,
    ) -> Tuple[List[EpisodicMemoryRecord], List[float]]: ...


@runtime_checkable
class IOuterRLController(IPlugin, Protocol):
    """
    Closed-loop outer bandit / RL / Primal-Dual Lyapunov controller selecting
    `OuterIntervention` (`gamma`, `alpha_pasta`, `vector_key`) over discrete or
    contextual action spaces and updating online from `(context, arm, reward, cost, drift)`.
    """

    def select_intervention(
        self, context: Sequence[float], rng: np.random.Generator
    ) -> OuterIntervention: ...

    def update(
        self,
        context: Sequence[float],
        intervention: OuterIntervention,
        reward: float,
        cost: float,
        *,
        lyapunov_drift: float = 0.0,
    ) -> Dict[str, float]: ...

    def reset(self) -> None: ...
