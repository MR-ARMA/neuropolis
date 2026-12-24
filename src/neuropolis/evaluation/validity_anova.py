"""
Metric-Validity Gate: One-Way Variance Decomposition, ICC & Policy Separation Audit.

Separates genuine behavioral outcomes (`PolicyVarShare >= 0.20`, `ICC >= 0.70`,
`|Cohen's d(ZI, CF)| >= 0.30`) from mechanical ledger checks (`sanity_only`) and exports
`metric_validity.csv`.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Dict, List, Sequence
import numpy as np


@dataclass
class MetricValidityRow:
    metric_name: str
    num_policies: int
    total_clusters: int
    policy_variance_share: float
    icc_policy: float
    cohen_d_zi_vs_cf: float
    classification: str


def evaluate_metric_validity_matrix(
    metrics_by_policy: Dict[str, Dict[str, Sequence[float]]],
    *,
    min_policy_var_share: float = 0.20,
    min_icc: float = 0.70,
    min_cohen_d: float = 0.30,
) -> List[MetricValidityRow]:
    """
    Computes one-way policy ANOVA variance decomposition (`SS_between / SS_total`),
    intraclass correlation (`ICC = (MS_between - MS_within) / (MS_between + MS_within)`),
    and standardized `Cohen's d` between `BASE_ZERO_INTELLIGENCE` and `BASE_CLOSED_FORM`.
    """
    policy_names = sorted(metrics_by_policy.keys())
    if not policy_names:
        return []

    metric_names = sorted(
        {m_name for p_map in metrics_by_policy.values() for m_name in p_map.keys()}
    )
    rows: List[MetricValidityRow] = []

    for m_name in metric_names:
        groups: List[np.ndarray] = []
        by_pol: Dict[str, np.ndarray] = {}
        for pol in policy_names:
            raw_seq = metrics_by_policy[pol].get(m_name, [])
            vals = np.asarray(
                [float(x) for x in raw_seq if math.isfinite(float(x))],
                dtype=np.float64,
            )
            if vals.size > 0:
                groups.append(vals)
                by_pol[pol] = vals

        k_pol = len(groups)
        all_vals = np.concatenate(groups, axis=0) if groups else np.asarray([], dtype=np.float64)
        n_total = int(all_vals.size)

        if k_pol < 2 or n_total <= k_pol:
            rows.append(
                MetricValidityRow(
                    metric_name=m_name,
                    num_policies=k_pol,
                    total_clusters=n_total,
                    policy_variance_share=0.0,
                    icc_policy=0.0,
                    cohen_d_zi_vs_cf=0.0,
                    classification="sanity_only",
                )
            )
            continue

        grand_mean = float(np.mean(all_vals))
        ss_between = float(
            sum(g.size * ((float(np.mean(g)) - grand_mean) ** 2) for g in groups)
        )
        ss_within = float(
            sum(float(np.sum((g - float(np.mean(g))) ** 2)) for g in groups)
        )
        ss_total = ss_between + ss_within
        var_share = ss_between / ss_total if ss_total > 1e-12 else 0.0

        ms_between = ss_between / float(k_pol - 1)
        ms_within = ss_within / float(n_total - k_pol)
        denom_icc = ms_between + ms_within
        icc = (ms_between - ms_within) / denom_icc if denom_icc > 1e-12 else 0.0

        cohen_d = 0.0
        if "BASE_ZERO_INTELLIGENCE" in by_pol and "BASE_CLOSED_FORM" in by_pol:
            g_zi = by_pol["BASE_ZERO_INTELLIGENCE"]
            g_cf = by_pol["BASE_CLOSED_FORM"]
            v_zi = float(np.var(g_zi, ddof=1)) if g_zi.size > 1 else 0.0
            v_cf = float(np.var(g_cf, ddof=1)) if g_cf.size > 1 else 0.0
            pooled_sd = math.sqrt(0.5 * (v_zi + v_cf))
            if pooled_sd > 1e-12:
                cohen_d = (float(np.mean(g_cf)) - float(np.mean(g_zi))) / pooled_sd

        is_behavioral = (
            var_share >= min_policy_var_share
            and icc >= min_icc
            and (
                abs(cohen_d) >= min_cohen_d
                or ("BASE_ZERO_INTELLIGENCE" not in by_pol)
            )
        )
        rows.append(
            MetricValidityRow(
                metric_name=m_name,
                num_policies=k_pol,
                total_clusters=n_total,
                policy_variance_share=round(var_share, 4),
                icc_policy=round(icc, 4),
                cohen_d_zi_vs_cf=round(cohen_d, 4),
                classification="behavioral_primary" if is_behavioral else "sanity_only",
            )
        )

    return rows


def export_metric_validity_csv(
    rows: Sequence[MetricValidityRow], output_path: str | Path
) -> str:
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "metric_name",
        "num_policies",
        "total_clusters",
        "policy_variance_share",
        "icc_policy",
        "cohen_d_zi_vs_cf",
        "classification",
    ]
    with open(out_p, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    return str(out_p)
