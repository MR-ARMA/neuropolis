"""
Unit Tests (`U7`) for Evaluation, Statistical Rigor & Bug Closures (`BUG-05`, `BUG-15`,
`BUG-06`, `BUG-13`, `NEW-08`, `NEW-09`, `NEW-12`).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import warnings
import pytest

from neuropolis.core.container import apply_factorial_cell
from neuropolis.core.contracts import (
    FactorialCellSpec,
    MasterSimulationConfig,
    PolicyMode,
    RepEMode,
    StatisticalProtocolConfig,
)
from neuropolis.core.engine import build_simulation_engine
from neuropolis.core.protocols import IBenchmarkPlugin, ITelemetryWriter
from neuropolis.core.registry import PLUGIN_REGISTRY, PluginNamespace
from neuropolis.evaluation.macro_metrics_tier_c import (
    HUMAN_BARGAINING_ACCEPT_CURVE,
    EconomyMetricsCollector,
)
from neuropolis.evaluation.reporting import (
    build_synthetic_pipeline_test_report,
    generate_all_publication_artifacts,
)
from neuropolis.evaluation.stats_clustered_tost import (
    UnderfilledBinWarning,
    compute_2x2x2_factorial_effects_and_shapley,
    compute_debiased_jsd,
    compute_debiased_wasserstein_curve,
    run_per_bin_tost_family,
)
from neuropolis.evaluation.telemetry_ringbuffer import TelemetryRingBufferWriter
from neuropolis.evaluation.validity_anova import (
    evaluate_metric_validity_matrix,
    export_metric_validity_csv,
)
from neuropolis.evaluation.windfall_mpc import ExogenousWindfallMPCProbe


@pytest.mark.unit
def test_u7_bug05_and_bug15_bernoulli_w1_no_cancellation_and_missing_bin_penalty() -> None:
    """
    BUG-05 & BUG-15: Opposing bin errors (+0.25 and -0.25) MUST NOT cancel; missing
    `None` bins incur worst-case Bernoulli penalty `max(R_b, 1 - R_b)` (never rewarded
    with a fake 0.06 W_1 when 3/4 bins are empty!).
    """
    human = [0.50, 0.50, 0.50, 0.50]
    curves = [[0.75, 0.50, 0.25, 0.50] for _ in range(5)]
    res = compute_debiased_wasserstein_curve(curves, human, n_resamples_b=500, seed=42)
    assert abs(res["raw_w1"] - 0.125) < 1e-6
    assert abs(res["debiased_w1"] - 0.125) < 1e-6
    assert res["all_bins_covered"] is True

    # Missing bin 2 (R_2 = 0.42 -> worst-case penalty max(0.42, 0.58) = 0.58 -> 0.58 / 4 = 0.145)
    partial_curves = [[0.94, 0.76, None, 0.14] for _ in range(5)]
    res_p = compute_debiased_wasserstein_curve(
        partial_curves, HUMAN_BARGAINING_ACCEPT_CURVE, n_resamples_b=500, seed=42
    )
    assert res_p["bins_observed"] == 3
    assert res_p["all_bins_covered"] is False
    assert abs(res_p["raw_w1"] - (0.58 / 4.0)) < 1e-6
    assert res_p["observed_only_w1"] == 0.0


@pytest.mark.unit
def test_u7_new09_debiased_jsd_non_cancelling_exact_taylor_bias() -> None:
    q_unif = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    res_null = compute_debiased_jsd([10.0, 10.0, 10.0], q_unif)
    assert abs(res_null["bias_correction"] - (2.0 / 240.0)) < 1e-5
    assert res_null["debiased_jsd"] == 0.0

    res_shift = compute_debiased_jsd([6.0, 10.0, 14.0], [0.12, 0.20, 0.68])
    assert res_shift["raw_jsd"] > 0.02
    assert res_shift["bias_correction"] > 0.0
    assert res_shift["debiased_jsd"] < res_shift["raw_jsd"]


@pytest.mark.unit
def test_u7_tost_underfilled_warning_and_exact_2x2x2_shapley() -> None:
    stats_cfg = StatisticalProtocolConfig(
        num_economy_seeds_m=30,
        confirmatory_min_seeds_m=30,
        bootstrap_resamples_b=1000,
        min_observations_per_bin=30,
    )
    cluster_vals = [[0.94] * 30, [0.76] * 30]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tost_res = run_per_bin_tost_family(
            benchmark_name="Test_TOST",
            bin_labels=["Filled_Bin", "Underfilled_Bin"],
            cluster_bin_values=cluster_vals,
            bin_observation_counts=[120, 12],
            human_reference_means=[0.94, 0.76],
            sesoi_margin_delta=0.08,
            stats_cfg=stats_cfg,
        )
    assert any(issubclass(w.category, UnderfilledBinWarning) for w in caught)
    assert tost_res[0].bin_coverage_valid is True
    assert tost_res[0].statistically_equivalent is True
    assert tost_res[1].bin_coverage_valid is False
    assert tost_res[1].statistically_equivalent is False

    bits_map = {
        (0, 0, 0): -0.30,
        (1, 0, 0): -0.26,
        (0, 1, 0): -0.27,
        (0, 0, 1): -0.18,
        (1, 1, 0): -0.21,
        (1, 0, 1): -0.13,
        (0, 1, 1): -0.14,
        (1, 1, 1): -0.07,
    }
    fac = compute_2x2x2_factorial_effects_and_shapley(bits_map)
    assert fac["complete_2x2x2_lattice"] is True
    shap_sum = sum(fac["exact_shapley_values"].values())
    assert abs(shap_sum - fac["total_improvement_C111_minus_C000"]) < 1e-5


@pytest.mark.unit
def test_u7_rfc8259_json_windfall_telemetry_anova_and_reporting(tmp_path: Path) -> None:
    base_cfg = MasterSimulationConfig(num_agents=6, burn_in_ticks=1, active_ticks=3)
    cf_cfg = apply_factorial_cell(
        base_cfg,
        FactorialCellSpec(
            cell_id="BASE_CLOSED_FORM",
            deliberation_bottleneck=False,
            memory_friction=False,
            endogenous_repe=False,
            repe_mode=RepEMode.OFF,
            policy_mode=PolicyMode.CLOSED_FORM_BENCHMARK,
        ),
    )
    writer = TelemetryRingBufferWriter(
        output_dir=str(tmp_path / "telemetry"),
        run_prefix="test_cf",
        format="jsonl",
        buffer_flush_size=4,
    )
    eng = build_simulation_engine(cf_cfg, economy_seed=1001, telemetry_writer=writer)
    summaries = []
    shadow = None
    wf_mpcs = None
    wf_cnts = None

    for t in range(1, 5):
        if t == 2:
            shadow = ExogenousWindfallMPCProbe.fork_treated_windfall_branch(
                eng, start_tick=t, windfall_amount=20.0, horizon_ticks=2
            )
        s = eng.run_tick(t)
        if t > cf_cfg.burn_in_ticks:
            summaries.append(s)
        if shadow is not None:
            ExogenousWindfallMPCProbe.step_treated_and_record(shadow, t, s)
            if shadow.steps_completed >= shadow.horizon_ticks:
                wf_mpcs, wf_cnts = ExogenousWindfallMPCProbe.finalize_tercile_mpc(shadow)
                shadow = None

    eng.finalize()
    sc = EconomyMetricsCollector.summarize_single_economy_seed(
        config=cf_cfg,
        economy_seed=1001,
        engine=eng,
        post_burn_in_summaries=summaries,
        windfall_mpc_terciles=wf_mpcs,
        windfall_mpc_counts=wf_cnts,
    )
    eng.close()

    encoded = json.dumps(dataclasses.asdict(sc), allow_nan=False)
    assert "NaN" not in encoded
    assert writer.turns_path is not None and writer.turns_path.is_file()

    val_rows = evaluate_metric_validity_matrix(
        {
            "BASE_ZERO_INTELLIGENCE": {
                "behavioral_spread": [6.1, 6.4, 5.9, 6.2, 6.0],
                "mechanical_sfc_err": [0.0, 0.0, 0.0, 0.0, 0.0],
            },
            "BASE_CLOSED_FORM": {
                "behavioral_spread": [10.5, 10.8, 10.3, 10.6, 10.7],
                "mechanical_sfc_err": [0.0, 0.0, 0.0, 0.0, 0.0],
            },
        }
    )
    by_name = {r.metric_name: r for r in val_rows}
    assert by_name["behavioral_spread"].classification == "behavioral_primary"
    assert by_name["mechanical_sfc_err"].classification == "sanity_only"
    csv_out = export_metric_validity_csv(val_rows, tmp_path / "metric_validity.csv")
    assert Path(csv_out).is_file()

    synth_rep = build_synthetic_pipeline_test_report()
    fig_paths = generate_all_publication_artifacts(
        synth_rep, str(tmp_path / "figs"), target_tost_cell="C111", is_synthetic=True
    )
    assert len(fig_paths) == 6
    for fp in fig_paths:
        assert Path(fp).is_file() and Path(fp).stat().st_size > 0
    tex_txt = Path(tmp_path / "figs" / "table_factorial_summary.tex").read_text(encoding="utf-8")
    assert "Surv\\%" in tex_txt and "SFC Err" in tex_txt

    PLUGIN_REGISTRY.discover("neuropolis", force_rescan=True)
    assert isinstance(
        PLUGIN_REGISTRY.create(PluginNamespace.TELEMETRY, "telemetry_ringbuffer"),
        ITelemetryWriter,
    )
    for b_name in (
        "cda_bargaining_oosterbeek",
        "two_asset_htm_kvw",
        "exogenous_windfall_mpc",
    ):
        assert isinstance(
            PLUGIN_REGISTRY.create(PluginNamespace.BENCHMARKS, b_name), IBenchmarkPlugin
        )
