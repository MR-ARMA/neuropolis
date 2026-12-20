"""Evaluation, telemetry ring buffer, causal windfall MPC, clustered TOST & ANOVA."""

from __future__ import annotations

from neuropolis.evaluation.macro_metrics_tier_c import (
    HUMAN_BARGAINING_ACCEPT_CURVE,
    HUMAN_BARGAINING_BIN_LABELS,
    HUMAN_BARGAINING_SE,
    HUMAN_HTM_DISTRIBUTION,
    HUMAN_HTM_LABELS,
    HUMAN_MPC_CURVE,
    HUMAN_MPC_SE,
    HUMAN_MPC_TERCILE_LABELS,
    CDABargainingBenchmarkPlugin,
    EconomyMetricsCollector,
    EconomySeedClusterMetrics,
    ExogenousWindfallMPCBenchmarkPlugin,
    TwoAssetHtMBenchmarkPlugin,
    compute_small_sample_gini,
)
from neuropolis.evaluation.stats_clustered_tost import (
    ClusteredBootstrapSummary,
    UnderfilledBinWarning,
    UnderpoweredClusterWarning,
    adjust_p_values,
    clustered_bootstrap_mean,
    clustered_paired_contrast,
    compute_2x2x2_factorial_effects_and_shapley,
    compute_debiased_jsd,
    compute_debiased_wasserstein_curve,
    run_per_bin_tost_family,
)
from neuropolis.evaluation.telemetry_ringbuffer import TelemetryRingBufferWriter
from neuropolis.evaluation.validity_anova import (
    MetricValidityRow,
    evaluate_metric_validity_matrix,
    export_metric_validity_csv,
)
from neuropolis.evaluation.windfall_mpc import (
    ActiveWindfallShadowState,
    ExogenousWindfallMPCProbe,
)

__all__ = [
    "HUMAN_BARGAINING_ACCEPT_CURVE",
    "HUMAN_BARGAINING_BIN_LABELS",
    "HUMAN_BARGAINING_SE",
    "HUMAN_HTM_DISTRIBUTION",
    "HUMAN_HTM_LABELS",
    "HUMAN_MPC_CURVE",
    "HUMAN_MPC_SE",
    "HUMAN_MPC_TERCILE_LABELS",
    "ActiveWindfallShadowState",
    "CDABargainingBenchmarkPlugin",
    "ClusteredBootstrapSummary",
    "EconomyMetricsCollector",
    "EconomySeedClusterMetrics",
    "ExogenousWindfallMPCBenchmarkPlugin",
    "ExogenousWindfallMPCProbe",
    "MetricValidityRow",
    "TelemetryRingBufferWriter",
    "TwoAssetHtMBenchmarkPlugin",
    "UnderfilledBinWarning",
    "UnderpoweredClusterWarning",
    "adjust_p_values",
    "clustered_bootstrap_mean",
    "clustered_paired_contrast",
    "compute_2x2x2_factorial_effects_and_shapley",
    "compute_debiased_jsd",
    "compute_debiased_wasserstein_curve",
    "compute_small_sample_gini",
    "evaluate_metric_validity_matrix",
    "export_metric_validity_csv",
    "run_per_bin_tost_family",
]