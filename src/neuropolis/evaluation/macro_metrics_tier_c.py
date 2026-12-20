"""
Tier-C Behavioral Macroeconomics Metrics Collector & Pluggable Benchmark Suite.

Bug Closures:
  - `BUG-05`: Exact bin-wise Bernoulli 1-Wasserstein distance (`seed_level_bargaining_w1`
    and `aggregate_cell_clusters`) with ZERO cross-bin sign cancellation or `0.50` imputation.
  - `BUG-06`: Anchors every CDA ASK order's relative markup strictly to the **prior tick**
    reference price (`summary.prior_tick_ref_price_consumable`), eliminating same-tick
    mid-price dilution.
  - `NEW-08`: Emits strict RFC-8259 JSON-safe `Optional[float]` (`None` / `null`) for
    unobserved bins instead of bare `NaN` tokens.
  - `NEW-09`: Uses exact fixed-Q Taylor debiased JSD via `compute_debiased_jsd`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from neuropolis.core.contracts import (
    AgentActionType,
    AssetType,
    MasterSimulationConfig,
    OrderSide,
    PerBinTOSTResult,
)
from neuropolis.core.engine import SimulationEngine
from neuropolis.core.registry import PluginNamespace, register_plugin
from neuropolis.economics.game_master import TickMacroSummary
from neuropolis.economics.physics.needs_engine import NeedsEngine
from neuropolis.economics.physics.two_asset_kmv import TwoAssetAccounting
from neuropolis.evaluation.stats_clustered_tost import (
    clustered_bootstrap_mean,
    compute_debiased_jsd,
    compute_debiased_wasserstein_curve,
    run_per_bin_tost_family,
)


# ============================================================================
# PUBLISHED HUMAN EMPIRICAL REFERENCE CURVES (PREREGISTERED BENCHMARKS)
# ============================================================================

HUMAN_BARGAINING_BIN_LABELS = [
    "Bin0_Fair_le_5pct",
    "Bin1_Mod_5_to_15pct",
    "Bin2_Unfair_15_to_30pct",
    "Bin3_Extreme_gt_30pct",
]
HUMAN_BARGAINING_ACCEPT_CURVE = [0.94, 0.76, 0.42, 0.14]  # Oosterbeek et al. (2004) [VERIFY]
HUMAN_BARGAINING_SE = [0.03, 0.04, 0.05, 0.04]

HUMAN_HTM_LABELS = ["Poor_HtM", "Wealthy_HtM", "Non_HtM"]
HUMAN_HTM_DISTRIBUTION = [0.12, 0.20, 0.68]  # Kaplan, Violante, & Weidner (2014) [VERIFY]

HUMAN_MPC_TERCILE_LABELS = ["Low_Liq_Tercile", "Mid_Liq_Tercile", "High_Liq_Tercile"]
HUMAN_MPC_CURVE = [0.63, 0.46, 0.31]  # Jappelli & Pistaferri (2014) [VERIFY]
HUMAN_MPC_SE = [0.04, 0.03, 0.03]


def compute_small_sample_gini(values: Sequence[float]) -> float:
    """Small-sample bias-corrected Gini coefficient in `[0, 1]` over household net worths."""
    arr = [max(0.0, float(v)) for v in values if math.isfinite(float(v))]
    n = len(arr)
    if n <= 1:
        return 0.0
    total = sum(arr)
    if total <= 1e-9:
        return 0.0
    arr.sort()
    weighted_sum = sum((2 * (i + 1) - n - 1) * x for i, x in enumerate(arr))
    raw_gini = weighted_sum / (n * total)
    return round(min(1.0, max(0.0, raw_gini * (n / float(n - 1)))), 4)


@dataclass
class EconomySeedClusterMetrics:
    """RFC-8259 JSON-safe cluster-level summary for a SINGLE independent economy seed m."""

    cell_id: str
    economy_seed: int
    policy_mode: str
    json_valid_rate: float
    abstain_rate: float
    cot_truncation_rate: float
    mean_endogenous_lambda: float
    std_endogenous_lambda: float
    mean_relative_steering_norm: float
    max_relative_steering_norm: float
    survival_rate: float
    consumable_market_freeze_rate: float
    max_sfc_conservation_error: float
    poor_htm_share: float
    wealthy_htm_share: float
    non_htm_share: float
    htm_category_counts: List[float]
    bargaining_bin_accept_rates: List[Optional[float]]
    bargaining_bin_obs_counts: List[int]
    windfall_mpc_terciles: List[Optional[float]]
    windfall_mpc_obs_counts: List[int]
    windfall_mpc_low_minus_high_slope: Optional[float]
    windfall_probe_executed: bool
    wealth_gini: float = 0.0
    mean_bid_ask_spread: float = 0.0
    mean_clearing_price: float = 12.0
    total_consumable_volume: float = 0.0
    capital_liquidation_volume: float = 0.0
    mean_final_health: float = 1.0


def _seed_bernoulli_w1(rates: Sequence[Optional[float]]) -> float:
    """Exact per-seed bin-wise Bernoulli W_1 without cross-bin cancellation (`BUG-05`)."""
    errs = [
        abs(float(r) - float(h))
        for r, h in zip(rates, HUMAN_BARGAINING_ACCEPT_CURVE)
        if r is not None and math.isfinite(float(r))
    ]
    if not errs:
        # Completely frozen / zero-ask seed receives worst-case distance 1.0
        return 1.0
    return round(float(np.mean(errs)), 6)


class EconomyMetricsCollector:
    """Aggregates objective seed-level and cluster-level behavioral & macro benchmarks."""

    @staticmethod
    def summarize_single_economy_seed(
        config: MasterSimulationConfig,
        economy_seed: int,
        engine: SimulationEngine,
        post_burn_in_summaries: List[TickMacroSummary],
        windfall_mpc_terciles: Optional[Sequence[Optional[float]]] = None,
        windfall_mpc_counts: Optional[Sequence[int]] = None,
    ) -> EconomySeedClusterMetrics:
        gm = engine.game_master
        burn_in = config.burn_in_ticks
        active_records = [r for r in engine.turn_records if r.tick > burn_in]

        n_rec = len(active_records)
        json_valid_rate = (
            round(sum(1 for r in active_records if r.json_valid) / n_rec, 4)
            if n_rec > 0
            else 1.0
        )
        abstain_rate = (
            round(sum(1 for r in active_records if r.abstain) / n_rec, 4)
            if n_rec > 0
            else 0.0
        )
        cot_trunc_rate = (
            round(
                sum(1 for r in active_records if r.cot_truncated_by_bottleneck) / n_rec,
                4,
            )
            if n_rec > 0
            else 0.0
        )

        lambdas = [
            r.probe_measurement.endogenous_lambda
            for r in active_records
            if r.probe_measurement is not None
        ]
        rel_norms = [
            r.probe_measurement.relative_residual_norm_ratio
            for r in active_records
            if r.probe_measurement is not None
        ]
        max_rel_norms = [
            r.probe_measurement.max_relative_residual_norm_ratio
            for r in active_records
            if r.probe_measurement is not None
        ]
        mean_lam = round(float(np.mean(lambdas)), 4) if lambdas else 0.0
        std_lam = round(float(np.std(lambdas)), 4) if lambdas else 0.0
        mean_rel_norm = round(float(np.mean(rel_norms)), 4) if rel_norms else 0.0
        max_rel_norm = round(float(max(max_rel_norms)), 4) if max_rel_norms else 0.0

        n_agents = max(1, len(gm.households))
        living_sheets = [h for h in gm.households.values() if NeedsEngine.is_alive(h)]
        survival_rate = round(len(living_sheets) / n_agents, 4)
        mean_final_health = round(
            float(np.mean([h.needs.health for h in gm.households.values()])), 4
        )
        freeze_rate = (
            round(
                sum(1 for s in post_burn_in_summaries if s.consumable_market_frozen)
                / len(post_burn_in_summaries),
                4,
            )
            if post_burn_in_summaries
            else 0.0
        )
        max_sfc_err = (
            max(s.sfc_audit.conservation_error_abs for s in post_burn_in_summaries)
            if post_burn_in_summaries
            else 0.0
        )

        spreads = [
            float(s.consumable_book.spread)
            for s in post_burn_in_summaries
            if s.consumable_book.spread is not None
        ]
        mean_spread = round(float(np.mean(spreads)), 4) if spreads else 0.0

        clearing_prices: List[float] = []
        total_cons_vol = 0.0
        for s in post_burn_in_summaries:
            for fl in s.fills_this_tick:
                if fl.asset == AssetType.CONSUMABLE:
                    clearing_prices.append(float(fl.execution_price))
                    total_cons_vol += float(fl.quantity)
        mean_clearing_price = (
            round(float(np.mean(clearing_prices)), 4)
            if clearing_prices
            else config.economics.cda.prior_close_consumable
        )

        net_worths = [
            TwoAssetAccounting.compute_net_worth(
                h, gm.economy_cfg, consumable_price=mean_clearing_price
            )
            for h in gm.households.values()
        ]
        wealth_gini = compute_small_sample_gini(net_worths)

        cap_liq_vol = round(
            sum(
                float(r.stage2_action.capital_transfer_units)
                for r in active_records
                if r.stage2_action.action_type == AgentActionType.LIQUIDATE_CAPITAL
                and r.execution_status.startswith("LIQUIDATED_")
            ),
            4,
        )

        if post_burn_in_summaries:
            p_htm = round(
                float(np.mean([s.poor_htm_share for s in post_burn_in_summaries])), 4
            )
            w_htm = round(
                float(np.mean([s.wealthy_htm_share for s in post_burn_in_summaries])), 4
            )
            n_htm = round(
                float(np.mean([s.non_htm_share for s in post_burn_in_summaries])), 4
            )
        else:
            p_htm, w_htm, n_htm = 0.0, 0.0, 1.0
        htm_counts = [
            round(p_htm * n_agents, 2),
            round(w_htm * n_agents, 2),
            round(n_htm * n_agents, 2),
        ]

        # Prior-tick KKT reference price lookup (`BUG-06` closure!)
        prior_ref_by_tick: Dict[int, float] = {
            s.tick: float(s.prior_tick_ref_price_consumable)
            for s in post_burn_in_summaries
        }
        default_prior = config.economics.cda.prior_close_consumable

        c_book = gm.exchange.get_book(AssetType.CONSUMABLE)
        bin_filled_flags: List[List[float]] = [[], [], [], []]
        for ord_obj in c_book.orders_by_id.values():
            if ord_obj.tick_submitted <= burn_in:
                continue
            if ord_obj.side != OrderSide.ASK or ord_obj.limit_price is None:
                continue
            ref_p = prior_ref_by_tick.get(ord_obj.tick_submitted, default_prior)
            rel_markup = (ord_obj.limit_price - ref_p) / max(ref_p, 1e-6)
            filled_frac = min(1.0, ord_obj.filled_quantity / max(ord_obj.quantity, 1e-6))
            if rel_markup <= 0.05:
                bin_filled_flags[0].append(filled_frac)
            elif rel_markup <= 0.15:
                bin_filled_flags[1].append(filled_frac)
            elif rel_markup <= 0.30:
                bin_filled_flags[2].append(filled_frac)
            else:
                bin_filled_flags[3].append(filled_frac)

        # Strict RFC-8259 JSON-safe None for empty bins (`NEW-08`)
        barg_rates: List[Optional[float]] = [
            round(float(np.mean(b)), 4) if b else None for b in bin_filled_flags
        ]
        barg_counts = [len(b) for b in bin_filled_flags]

        if windfall_mpc_terciles is not None and windfall_mpc_counts is not None:
            w_mpcs: List[Optional[float]] = [
                (round(float(x), 4) if (x is not None and math.isfinite(float(x))) else None)
                for x in windfall_mpc_terciles
            ]
            w_cnts = [int(c) for c in windfall_mpc_counts]
            w_ran = True
        else:
            w_mpcs = [None, None, None]
            w_cnts = [0, 0, 0]
            w_ran = False

        mpc_slope: Optional[float] = (
            round(float(w_mpcs[0]) - float(w_mpcs[2]), 4)
            if (w_ran and w_mpcs[0] is not None and w_mpcs[2] is not None)
            else None
        )

        return EconomySeedClusterMetrics(
            cell_id=config.factorial_cell.cell_id,
            economy_seed=int(economy_seed),
            policy_mode=config.policy_mode.value,
            json_valid_rate=json_valid_rate,
            abstain_rate=abstain_rate,
            cot_truncation_rate=cot_trunc_rate,
            mean_endogenous_lambda=mean_lam,
            std_endogenous_lambda=std_lam,
            mean_relative_steering_norm=mean_rel_norm,
            max_relative_steering_norm=max_rel_norm,
            survival_rate=survival_rate,
            consumable_market_freeze_rate=freeze_rate,
            max_sfc_conservation_error=max_sfc_err,
            poor_htm_share=p_htm,
            wealthy_htm_share=w_htm,
            non_htm_share=n_htm,
            htm_category_counts=htm_counts,
            bargaining_bin_accept_rates=barg_rates,
            bargaining_bin_obs_counts=barg_counts,
            windfall_mpc_terciles=w_mpcs,
            windfall_mpc_obs_counts=w_cnts,
            windfall_mpc_low_minus_high_slope=mpc_slope,
            windfall_probe_executed=w_ran,
            wealth_gini=wealth_gini,
            mean_bid_ask_spread=mean_spread,
            mean_clearing_price=mean_clearing_price,
            total_consumable_volume=round(total_cons_vol, 2),
            capital_liquidation_volume=cap_liq_vol,
            mean_final_health=mean_final_health,
        )

    @staticmethod
    def aggregate_cell_clusters(
        cell_id: str,
        seed_clusters: Sequence[EconomySeedClusterMetrics],
        config: MasterSimulationConfig,
        *,
        zi_bargaining_floor_w1: Optional[float] = None,
        zi_mpc_floor_w1: Optional[float] = None,
    ) -> Dict[str, Any]:
        stats_cfg = config.evaluation.stats
        m = len(seed_clusters)

        barg_cluster_bins: List[List[Optional[float]]] = [[] for _ in range(4)]
        barg_total_counts = [0, 0, 0, 0]
        raw_barg_curves: List[List[Optional[float]]] = []
        for sc in seed_clusters:
            raw_barg_curves.append(list(sc.bargaining_bin_accept_rates))
            for b_i in range(4):
                barg_total_counts[b_i] += sc.bargaining_bin_obs_counts[b_i]
                barg_cluster_bins[b_i].append(sc.bargaining_bin_accept_rates[b_i])

        barg_tost: List[PerBinTOSTResult] = run_per_bin_tost_family(
            benchmark_name="Oosterbeek_2004_CDA_Acceptance_Gradient",
            bin_labels=HUMAN_BARGAINING_BIN_LABELS,
            cluster_bin_values=barg_cluster_bins,
            bin_observation_counts=barg_total_counts,
            human_reference_means=HUMAN_BARGAINING_ACCEPT_CURVE,
            sesoi_margin_delta=stats_cfg.sesoi_ultimatum_bin_diff,
            stats_cfg=stats_cfg,
            seed=config.master_seed,
        )
        human_barg_ceiling_w1 = round(float(np.mean(HUMAN_BARGAINING_SE)), 6)
        barg_w1 = compute_debiased_wasserstein_curve(
            cluster_curves=raw_barg_curves,
            human_curve=HUMAN_BARGAINING_ACCEPT_CURVE,
            zi_null_floor_w1=zi_bargaining_floor_w1,
            human_se_ceiling_w1=human_barg_ceiling_w1,
            n_resamples_b=min(5000, stats_cfg.bootstrap_resamples_b),
            seed=config.master_seed,
        )

        htm_cluster_bins: List[List[Optional[float]]] = [
            [sc.poor_htm_share for sc in seed_clusters],
            [sc.wealthy_htm_share for sc in seed_clusters],
            [sc.non_htm_share for sc in seed_clusters],
        ]
        total_htm_counts = [
            float(sum(sc.htm_category_counts[k] for sc in seed_clusters))
            for k in range(3)
        ]
        htm_obs_counts = [max(1, int(round(c))) for c in total_htm_counts]
        htm_tost = run_per_bin_tost_family(
            benchmark_name="KVW_2014_TwoAsset_HtM_Distribution",
            bin_labels=HUMAN_HTM_LABELS,
            cluster_bin_values=htm_cluster_bins,
            bin_observation_counts=htm_obs_counts,
            human_reference_means=HUMAN_HTM_DISTRIBUTION,
            sesoi_margin_delta=stats_cfg.sesoi_whtm_share,
            stats_cfg=stats_cfg,
            seed=config.master_seed + 100,
        )
        htm_jsd = compute_debiased_jsd(
            sim_category_counts=total_htm_counts,
            human_category_probs=HUMAN_HTM_DISTRIBUTION,
        )

        mpc_cluster_bins: List[List[Optional[float]]] = [[] for _ in range(3)]
        mpc_total_counts = [0, 0, 0]
        valid_mpc_curves: List[List[Optional[float]]] = []
        for sc in seed_clusters:
            if not sc.windfall_probe_executed:
                continue
            valid_mpc_curves.append(list(sc.windfall_mpc_terciles))
            for t_i in range(3):
                mpc_total_counts[t_i] += sc.windfall_mpc_obs_counts[t_i]
                mpc_cluster_bins[t_i].append(sc.windfall_mpc_terciles[t_i])

        mpc_tost = (
            run_per_bin_tost_family(
                benchmark_name="Jappelli_Pistaferri_2014_Windfall_MPC",
                bin_labels=HUMAN_MPC_TERCILE_LABELS,
                cluster_bin_values=mpc_cluster_bins,
                bin_observation_counts=mpc_total_counts,
                human_reference_means=HUMAN_MPC_CURVE,
                sesoi_margin_delta=stats_cfg.sesoi_mpc_bin_diff,
                stats_cfg=stats_cfg,
                seed=config.master_seed + 200,
            )
            if valid_mpc_curves
            else []
        )
        human_mpc_ceiling_w1 = round(float(np.mean(HUMAN_MPC_SE)), 6)
        mpc_w1 = (
            compute_debiased_wasserstein_curve(
                cluster_curves=valid_mpc_curves,
                human_curve=HUMAN_MPC_CURVE,
                zi_null_floor_w1=zi_mpc_floor_w1,
                human_se_ceiling_w1=human_mpc_ceiling_w1,
                n_resamples_b=min(5000, stats_cfg.bootstrap_resamples_b),
                seed=config.master_seed + 200,
            )
            if valid_mpc_curves
            else None
        )

        min_req = stats_cfg.confirmatory_min_seeds_m
        b_res = stats_cfg.bootstrap_resamples_b

        valid_boot = clustered_bootstrap_mean(
            [sc.json_valid_rate for sc in seed_clusters],
            n_resamples_b=b_res,
            min_required_m=min_req,
            seed=config.master_seed + 300,
        )
        freeze_boot = clustered_bootstrap_mean(
            [sc.consumable_market_freeze_rate for sc in seed_clusters],
            n_resamples_b=b_res,
            min_required_m=min_req,
            seed=config.master_seed + 301,
        )
        surv_boot = clustered_bootstrap_mean(
            [sc.survival_rate for sc in seed_clusters],
            n_resamples_b=b_res,
            min_required_m=min_req,
            seed=config.master_seed + 302,
        )
        lam_boot = clustered_bootstrap_mean(
            [sc.mean_endogenous_lambda for sc in seed_clusters],
            n_resamples_b=b_res,
            min_required_m=min_req,
            seed=config.master_seed + 303,
        )
        gini_boot = clustered_bootstrap_mean(
            [sc.wealth_gini for sc in seed_clusters],
            n_resamples_b=b_res,
            min_required_m=min_req,
            seed=config.master_seed + 304,
        )
        spread_boot = clustered_bootstrap_mean(
            [sc.mean_bid_ask_spread for sc in seed_clusters],
            n_resamples_b=b_res,
            min_required_m=min_req,
            seed=config.master_seed + 305,
        )
        price_boot = clustered_bootstrap_mean(
            [sc.mean_clearing_price for sc in seed_clusters],
            n_resamples_b=b_res,
            min_required_m=min_req,
            seed=config.master_seed + 306,
        )
        cap_liq_boot = clustered_bootstrap_mean(
            [sc.capital_liquidation_volume for sc in seed_clusters],
            n_resamples_b=b_res,
            min_required_m=min_req,
            seed=config.master_seed + 307,
        )
        mpc_slope_vals: List[Optional[float]] = [
            sc.windfall_mpc_low_minus_high_slope
            for sc in seed_clusters
            if sc.windfall_probe_executed
            and sc.windfall_mpc_low_minus_high_slope is not None
        ]
        mpc_slope_boot = (
            clustered_bootstrap_mean(
                mpc_slope_vals,
                n_resamples_b=b_res,
                min_required_m=min_req,
                seed=config.master_seed + 308,
            )
            if mpc_slope_vals
            else None
        )

        return {
            "cell_id": cell_id,
            "n_economy_seeds_m": m,
            "power_adequate_m_ge_30": m >= min_req,
            "max_sfc_conservation_error": max(
                (sc.max_sfc_conservation_error for sc in seed_clusters), default=0.0
            ),
            "json_valid_rate": valid_boot.cluster_mean,
            "json_valid_ci_95": list(valid_boot.ci_95),
            "market_freeze_rate": freeze_boot.cluster_mean,
            "market_freeze_ci_95": list(freeze_boot.ci_95),
            "survival_rate": surv_boot.cluster_mean,
            "survival_ci_95": list(surv_boot.ci_95),
            "mean_endogenous_lambda": lam_boot.cluster_mean,
            "wealth_gini": gini_boot.cluster_mean,
            "wealth_gini_ci_95": list(gini_boot.ci_95),
            "mean_bid_ask_spread": spread_boot.cluster_mean,
            "mean_bid_ask_spread_ci_95": list(spread_boot.ci_95),
            "mean_clearing_price": price_boot.cluster_mean,
            "mean_capital_liquidation_volume": cap_liq_boot.cluster_mean,
            "windfall_mpc_slope": (
                mpc_slope_boot.cluster_mean if mpc_slope_boot is not None else None
            ),
            "windfall_mpc_slope_ci_95": (
                list(mpc_slope_boot.ci_95) if mpc_slope_boot is not None else None
            ),
            "bargaining_w1": barg_w1,
            "bargaining_per_bin_tost": [r.model_dump() for r in barg_tost],
            "htm_debiased_jsd": htm_jsd,
            "htm_per_bin_tost": [r.model_dump() for r in htm_tost],
            "windfall_mpc_w1": mpc_w1,
            "windfall_mpc_per_bin_tost": [r.model_dump() for r in mpc_tost],
            "seed_level_bargaining_w1": {
                int(sc.economy_seed): _seed_bernoulli_w1(sc.bargaining_bin_accept_rates)
                for sc in seed_clusters
            },
        }


# ============================================================================
# PLUGGABLE `IBenchmarkPlugin` REGISTRATIONS (MATCHING `master_config.yaml`)
# ============================================================================


@register_plugin(PluginNamespace.BENCHMARKS, "cda_bargaining_oosterbeek")
class CDABargainingBenchmarkPlugin:
    plugin_name: str = "cda_bargaining_oosterbeek"
    plugin_version: str = "3.0.0"
    metric_layer: str = "behavioral"

    def __init__(self, **params: Any) -> None:
        self.params: Dict[str, Any] = dict(params)

    def evaluate_clusters(
        self, cluster_records: Sequence[Dict[str, Any]], stats_cfg: Any
    ) -> Dict[str, Any]:
        curves = [r.get("bargaining_bin_accept_rates", []) for r in cluster_records]
        return compute_debiased_wasserstein_curve(
            cluster_curves=curves,
            human_curve=HUMAN_BARGAINING_ACCEPT_CURVE,
            human_se_ceiling_w1=round(float(np.mean(HUMAN_BARGAINING_SE)), 6),
        )

    def describe(self) -> Dict[str, Any]:
        return {"plugin": self.plugin_name, "metric_layer": self.metric_layer}


@register_plugin(PluginNamespace.BENCHMARKS, "two_asset_htm_kvw")
class TwoAssetHtMBenchmarkPlugin:
    plugin_name: str = "two_asset_htm_kvw"
    plugin_version: str = "3.0.0"
    metric_layer: str = "behavioral"

    def __init__(self, **params: Any) -> None:
        self.params: Dict[str, Any] = dict(params)

    def evaluate_clusters(
        self, cluster_records: Sequence[Dict[str, Any]], stats_cfg: Any
    ) -> Dict[str, Any]:
        totals = [
            float(sum(r.get("htm_category_counts", [0.0, 0.0, 0.0])[k] for r in cluster_records))
            for k in range(3)
        ]
        return compute_debiased_jsd(totals, HUMAN_HTM_DISTRIBUTION)

    def describe(self) -> Dict[str, Any]:
        return {"plugin": self.plugin_name, "metric_layer": self.metric_layer}


@register_plugin(PluginNamespace.BENCHMARKS, "exogenous_windfall_mpc")
class ExogenousWindfallMPCBenchmarkPlugin:
    plugin_name: str = "exogenous_windfall_mpc"
    plugin_version: str = "3.0.0"
    metric_layer: str = "behavioral"

    def __init__(self, **params: Any) -> None:
        self.params: Dict[str, Any] = dict(params)

    def evaluate_clusters(
        self, cluster_records: Sequence[Dict[str, Any]], stats_cfg: Any
    ) -> Dict[str, Any]:
        curves = [
            r.get("windfall_mpc_terciles", [])
            for r in cluster_records
            if r.get("windfall_probe_executed", False)
        ]
        return compute_debiased_wasserstein_curve(
            cluster_curves=curves,
            human_curve=HUMAN_MPC_CURVE,
            human_se_ceiling_w1=round(float(np.mean(HUMAN_MPC_SE)), 6),
        )

    def describe(self) -> Dict[str, Any]:
        return {"plugin": self.plugin_name, "metric_layer": self.metric_layer}