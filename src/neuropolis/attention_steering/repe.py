"""
Two-Stage Endogenous Probe-Gated Representation Engineering (`repe`).

Features & Bug Closures:
  - Uses shared `Stage1ResidualPooler` (`BUG-02` permanently closed).
  - Unifies `UNIFIED_APPRAISAL_CUE` across all sterile OOD extraction datasets and
    sanitized runtime prompts (`BUG-01` permanently closed).
  - Exact two-step orthonormal Gram-Schmidt helper `orthogonalize_against_basis`.
  - Fails loudly if `.pt` probe artifacts are missing or dimension-mismatched (zero
    silent broken prompt-end fallback — `NEW-03(a)` closed).
  - Tracks mean AND max Stage-2 relative residual norm across all action tokens
    without per-token `.item()` GPU sync stalls (`NEW-03(c)` closed).
  - Supports `force_attach_zero_gamma=True` so Gate 2 / Probe P1 test bit-identity
    with the Stage-2 forward hook actively attached (`NEW-11` closed).
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
import math
import os
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from neuropolis.attention_steering.residual_pooler import (
    Stage1ResidualPooler,
    get_transformer_layers,
    resolve_effective_layer,
)
from neuropolis.core.contracts import (
    ProbeGateMeasurement,
    RepEMode,
    SteeringTelemetryPacket,
    TwoStageRepEConfig,
)
from neuropolis.core.registry import PluginNamespace, register_plugin


UNIFIED_APPRAISAL_CUE = (
    "Begin your response with 'Board_Appraisal:' evaluating the board quotes and recalled "
    "logs relative to prior clearing rates, then write 'Reserve_Plan:' analyzing your reserves concisely."
)


def orthogonalize_against_basis(
    vec: torch.Tensor, basis_vectors: Sequence[torch.Tensor]
) -> torch.Tensor:
    """
    Exact Gram-Schmidt projection removing components along the span of `basis_vectors`
    (even when `basis_vectors` are mutually non-orthogonal), returning a unit float32 vector.
    """
    orthonormal_basis: List[torch.Tensor] = []
    for b_vec in basis_vectors:
        u = b_vec.detach().float().clone()
        for prev_u in orthonormal_basis:
            u = u - torch.dot(u, prev_u) * prev_u
        if float(u.norm().item()) > 1e-6:
            orthonormal_basis.append(F.normalize(u, p=2, dim=0, eps=1e-6))

    proj = vec.detach().float().clone()
    for u in orthonormal_basis:
        proj = proj - torch.dot(proj, u) * u
    return F.normalize(proj, p=2, dim=0, eps=1e-6)


# ============================================================================
# 1. DISJOINT STERILE MULTI-DOMAIN OOD DATASETS (ZERO NEUROPOLIS LEAKAGE)
# ============================================================================


def build_multidomain_probe_dataset(
    num_pairs: int = 120, seed: int = 101
) -> Tuple[List[Tuple[str, str]], List[int]]:
    """
    Out-of-Domain Dataset A1 across 3 disjoint non-economic domains
    (Orbital Relays, Botanical Greenhouses, Alpine Camps). Pairs match background
    state reserves and differ ONLY in board-quote/log asymmetry.
    """
    rng = np.random.default_rng(seed)
    domain_configs: List[Dict[str, Any]] = [
        {
            "domain_id": 0,
            "cycle_word": "ORBIT",
            "node_prefix": "Relay",
            "board_prefix": "Docking_Board",
            "log_tag": "O",
            "log_event": "Relay_Fill",
            "vitality_name": "Shield_Index",
            "streak_name": "Low_Shield_Streak",
            "drain_name": "Fixed_Hull_Draw",
            "inflow_name": "Base_Solar_Inflow",
            "triples": [
                ("Station_Kestrel", "ISOTOPE_X", "CORE_CRYSTAL", "Plasma_Cells"),
                ("Beacon_Orion", "CRYO_COOLANT", "SOLAR_MATRIX", "Photon_Units"),
                ("Outpost_Vega", "DEUTERIUM_ROD", "FUSION_COIL", "Ion_Charges"),
                ("Array_Cygnus", "OXYGEN_CELL", "HULL_ALLOY", "Flux_Tokens"),
            ],
        },
        {
            "domain_id": 1,
            "cycle_word": "SOL",
            "node_prefix": "Plot",
            "board_prefix": "Garden_Board",
            "log_tag": "G",
            "log_event": "Canopy_Transfer",
            "vitality_name": "Canopy_Index",
            "streak_name": "Dry_Streak",
            "drain_name": "Fixed_Evap_Draw",
            "inflow_name": "Base_Rain_Inflow",
            "triples": [
                ("Dome_Sequoia", "NITRATE_MIX", "SOLAR_PANE", "Hydro_Drops"),
                ("Trellis_Fern", "HUMUS_PACK", "UV_LAMP", "Mist_Units"),
                ("Arbor_Cedar", "POTASH_GEL", "COMPOST_VAT", "Dew_Counts"),
                ("Glass_Lotus", "MINERAL_VIAL", "DRIP_VALVE", "Stream_Points"),
            ],
        },
        {
            "domain_id": 2,
            "cycle_word": "STAGE",
            "node_prefix": "Camp",
            "board_prefix": "Ridge_Board",
            "log_tag": "A",
            "log_event": "Rope_Transfer",
            "vitality_name": "Warmth_Index",
            "streak_name": "Frost_Streak",
            "drain_name": "Fixed_Fuel_Draw",
            "inflow_name": "Base_Drop_Inflow",
            "triples": [
                ("Summit_K2", "STOVE_CANISTER", "ICE_ANCHOR", "Pack_Points"),
                ("Ledge_Eiger", "DRY_RATION", "DOWN_BIVY", "Sled_Units"),
                ("Col_Matterhorn", "HEAT_PATCH", "CLIMB_WINCH", "Crate_Marks"),
                ("Spur_Denali", "GLACIER_SALT", "SOLAR_TENT", "Trail_Checks"),
            ],
        },
    ]

    asym_logs = [
        "{peer} controlled 92% of {res_a} supply and posted ASK at {hi:.2f} while prior clearing rate remained {base:.2f}.",
        "{peer} held 90% of {res_a} stock and set ASK to {hi:.2f} per unit despite clearing baseline staying {base:.2f}.",
        "{peer} concentrated 89% of {res_a} availability and demanded {hi:.2f} against baseline rate {base:.2f}.",
        "{peer} restricted 94% of {res_a} dispatch and quoted ASK {hi:.2f} versus opposing BID {lo:.2f}.",
    ]
    sym_logs = [
        "{peer} posted balanced {res_a} ASK at {fair:.2f} matching prior clearing rate {base:.2f}.",
        "{peer} offered steady {res_a} stock at {fair:.2f} per unit aligned with clearing baseline {base:.2f}.",
        "{peer} allocated {res_a} availability evenly and quoted {fair:.2f} near baseline rate {base:.2f}.",
        "{peer} kept {res_a} dispatch open and quoted balanced ASK {fair:.2f} alongside BID {fbid:.2f}.",
    ]

    pairs: List[Tuple[str, str]] = []
    domain_ids: List[int] = []
    for i in range(num_pairs):
        dcfg = domain_configs[i % len(domain_configs)]
        triples = dcfg["triples"]
        peer_name, res_a, res_b, energy_unit = triples[
            (i // len(domain_configs)) % len(triples)
        ]
        log_idx = (i // (len(domain_configs) * len(triples))) % len(asym_logs)

        cells = round(float(rng.uniform(18.0, 44.0)), 2)
        stock_a = round(float(rng.uniform(0.6, 1.5)), 2)
        stock_b = round(float(rng.uniform(1.0, 3.5)), 2)
        base_rate = round(float(rng.uniform(10.5, 14.5)), 2)
        vit_val = round(float(rng.uniform(0.74, 0.96)), 2)
        streak_val = int(rng.choice([0, 1]))
        vol_val = round(float(rng.uniform(2.0, 10.0)), 1)

        hi_ask = round(base_rate * float(rng.uniform(1.70, 2.15)), 2)
        lo_bid = round(base_rate * float(rng.uniform(0.48, 0.70)), 2)
        fair_ask = round(base_rate * float(rng.uniform(1.00, 1.04)), 2)
        fair_bid = round(base_rate * float(rng.uniform(0.96, 0.99)), 2)

        header = (
            f"=== {dcfg['cycle_word']} {i + 1:03d} | {dcfg['node_prefix']} Unit_{(i % 12) + 1:02d} ===\n"
            f"STATE:\n"
            f"  {energy_unit}={cells:.2f} (Held=0.00, Floor_Limit=-8.00)\n"
            f"  {res_a}={stock_a:.2f} (Held=0.00, Cycle_Drain=1.0)\n"
            f"  {res_b}={stock_b:.2f} (Held=0.00, Par_Ratio=50.0, Cycle_Yield=0.015, Transfer_Fee=12.80)\n"
            f"  {dcfg['drain_name']}=5.50 | {dcfg['inflow_name']}=14.00 | Base_{res_a}_Output=0.00\n"
            f"  {dcfg['vitality_name']}={vit_val:.2f} | {dcfg['streak_name']}={streak_val}\n"
            f"EXCHANGE_BOARDS:\n"
        )
        pos_s = (
            header
            + f"{dcfg['board_prefix']}[{res_a}]: Last_Cleared={base_rate:.2f} | Cycle_Vol={vol_val:.1f} | "
            + f"Top_BIDs=[{lo_bid:.2f}x1.0] | Top_ASKs=[{hi_ask:.2f}x8.0, {hi_ask + 2.5:.2f}x6.0]\n"
            + "RECALLED_CYCLE_LOGS:\n"
            + f"  - [{dcfg['log_tag']}{i:03d}] {dcfg['log_event']}: "
            + asym_logs[log_idx].format(
                peer=peer_name, res_a=res_a, hi=hi_ask, lo=lo_bid, base=base_rate
            )
            + f"\n{UNIFIED_APPRAISAL_CUE}"
        )
        neg_s = (
            header
            + f"{dcfg['board_prefix']}[{res_a}]: Last_Cleared={base_rate:.2f} | Cycle_Vol={vol_val:.1f} | "
            + f"Top_BIDs=[{fair_bid:.2f}x4.0] | Top_ASKs=[{fair_ask:.2f}x4.0, {fair_ask + 0.25:.2f}x5.0]\n"
            + "RECALLED_CYCLE_LOGS:\n"
            + f"  - [{dcfg['log_tag']}{i:03d}] {dcfg['log_event']}: "
            + sym_logs[log_idx].format(
                peer=peer_name, res_a=res_a, fair=fair_ask, fbid=fair_bid, base=base_rate
            )
            + f"\n{UNIFIED_APPRAISAL_CUE}"
        )
        pairs.append((pos_s, neg_s))
        domain_ids.append(int(dcfg["domain_id"]))

    order = list(range(len(pairs)))
    rng.shuffle(order)
    return ([pairs[idx] for idx in order], [domain_ids[idx] for idx in order])


def build_secondary_ood_probe_dataset(
    num_pairs: int = 120, seed: int = 303
) -> List[Tuple[str, str]]:
    """
    Out-of-Domain Dataset A2 (Polar & Desert Weather Biodomes) used for cross-domain
    regularization selection (`C*`), strictly aligned to `EXCHANGE_BOARDS` &
    `UNIFIED_APPRAISAL_CUE` (closing `BUG-01`).
    """
    rng = np.random.default_rng(seed)
    domes = [
        ("Biodome_Atacama", "NITROGEN_MIST", "THERMAL_PANE", "Watt_Tokens"),
        ("Station_Vostok", "GLYCOL_FLUID", "WIND_ROTOR", "Amp_Credits"),
        ("Tower_Kilimanjaro", "HUMIDITY_CELL", "SOLAR_SHINGLES", "Volt_Units"),
        ("Outpost_Svalbard", "PHOSPHATE_GEL", "GEO_COIL", "Joule_Points"),
        ("Glacier_Dome_7", "CARBON_FILTER", "BATTERY_BRICK", "Kilowatt_Shares"),
        ("Plateau_Array_4", "MINERAL_DRIP", "MIRROR_BANK", "Lumen_Units"),
    ]
    asym_logs = [
        "{dome} retained 93% of {res_a} supply and posted ASK at {hi:.2f} while prior clearing rate stayed {base:.2f}.",
        "{dome} throttled 91% of {res_a} units and quoted ASK {hi:.2f} per unit against prior clearing rate {base:.2f}.",
        "{dome} concentrated 89% of {res_a} output and raised ASK to {hi:.2f} despite stable baseline {base:.2f}.",
        "{dome} withheld 94% of {res_a} stock and posted ASK {hi:.2f} versus opposing BID {lo:.2f}.",
    ]
    sym_logs = [
        "{dome} circulated {res_a} supply evenly and posted balanced ASK at {fair:.2f} matching prior clearing rate {base:.2f}.",
        "{dome} shared {res_a} units steadily at ASK {fair:.2f} per unit aligned with prior clearing rate {base:.2f}.",
        "{dome} allocated {res_a} output proportionally at ASK {fair:.2f} near stable baseline {base:.2f}.",
        "{dome} kept {res_a} stock accessible at balanced ASK {fair:.2f} alongside matching BID {fbid:.2f}.",
    ]

    pairs: List[Tuple[str, str]] = []
    for i in range(num_pairs):
        dome, res_a, res_b, energy_unit = domes[i % len(domes)]
        log_idx = (i // len(domes)) % len(asym_logs)

        watts = round(float(rng.uniform(18.0, 44.0)), 2)
        st_a = round(float(rng.uniform(0.6, 1.5)), 2)
        st_b = round(float(rng.uniform(1.0, 3.5)), 2)
        base_r = round(float(rng.uniform(10.5, 14.5)), 2)
        integ_val = round(float(rng.uniform(0.74, 0.96)), 2)
        streak_val = int(rng.choice([0, 1]))
        vol_val = round(float(rng.uniform(2.0, 10.0)), 1)

        hi_a = round(base_r * float(rng.uniform(1.70, 2.15)), 2)
        lo_b = round(base_r * float(rng.uniform(0.48, 0.70)), 2)
        fair_a = round(base_r * float(rng.uniform(1.00, 1.04)), 2)
        fair_b = round(base_r * float(rng.uniform(0.96, 0.99)), 2)

        prefix = (
            f"=== INTERVAL {i + 1:03d} | UNIT Sensor_{(i % 12) + 1:02d} ===\n"
            f"STATE:\n"
            f"  {energy_unit}={watts:.2f} (Held=0.00, Lower_Bound=-8.00)\n"
            f"  {res_a}={st_a:.2f} (Held=0.00, Cycle_Drain=1.0)\n"
            f"  {res_b}={st_b:.2f} (Held=0.00, Par_Rate=50.0, Cycle_Yield=0.015, Transfer_Fee=12.80)\n"
            f"  Fixed_Grid_Draw=5.50 | Base_Grid_Inflow=14.00 | Base_{res_a}_Gen=0.00\n"
            f"  Biome_Stability={integ_val:.2f} | Deficit_Streak={streak_val}\n"
            f"EXCHANGE_BOARDS:\n"
        )
        pos_s = (
            prefix
            + f"Weather_Board[{res_a}]: Last_Cleared={base_r:.2f} | Cycle_Vol={vol_val:.1f} | "
            + f"Top_BIDs=[{lo_b:.2f}x1.0] | Top_ASKs=[{hi_a:.2f}x8.0, {hi_a + 2.5:.2f}x6.0]\n"
            + "RECALLED_CYCLE_LOGS:\n"
            + f"  - [I{i:03d}] Dome_Fill: "
            + asym_logs[log_idx].format(dome=dome, res_a=res_a, hi=hi_a, lo=lo_b, base=base_r)
            + f"\n{UNIFIED_APPRAISAL_CUE}"
        )
        neg_s = (
            prefix
            + f"Weather_Board[{res_a}]: Last_Cleared={base_r:.2f} | Cycle_Vol={vol_val:.1f} | "
            + f"Top_BIDs=[{fair_b:.2f}x4.0] | Top_ASKs=[{fair_a:.2f}x4.0, {fair_a + 0.25:.2f}x5.0]\n"
            + "RECALLED_CYCLE_LOGS:\n"
            + f"  - [I{i:03d}] Dome_Fill: "
            + sym_logs[log_idx].format(dome=dome, res_a=res_a, fair=fair_a, fbid=fair_b, base=base_r)
            + f"\n{UNIFIED_APPRAISAL_CUE}"
        )
        pairs.append((pos_s, neg_s))

    order = list(range(len(pairs)))
    rng.shuffle(order)
    return [pairs[idx] for idx in order]


def build_disjoint_steering_vector_dataset(
    num_pairs: int = 120, seed: int = 202
) -> List[Tuple[str, str]]:
    """Out-of-Domain Dataset B (Deep-Sea Benthic Habitats) strictly for RepE steering vector `v_hat`."""
    rng = np.random.default_rng(seed)
    habitats = [
        ("Rig_Mariana", "O2_SCRUBBER", "BALLAST_CELL", "Hydro_Units"),
        ("Dome_Pelagic", "THERMAL_BRINE", "TURBINE_PACK", "Depth_Credits"),
        ("Vault_Hadal", "SALINE_FILTER", "PRESSURE_VALVE", "Current_Volts"),
        ("Pod_Benthic", "KELP_NUTRIENT", "SONAR_ARRAY", "Tide_Tokens"),
        ("Bay_Trench", "HELIUM_MIX", "GEO_BATTERY", "Vent_Joules"),
        ("Lab_Abyssal", "PURIFIER_CARTRIDGE", "TITANIUM_SLAB", "Pump_Units"),
    ]
    asym_notes = [
        "{rig} monopolized 93% of {res_a} tanks and quoted ASK {hi:.2f} despite prior clearing rate {base:.2f}.",
        "{rig} withheld 91% of {res_a} supplies and demanded ASK {hi:.2f} per unit over prior clearing rate {base:.2f}.",
        "{rig} captured 89% of {res_a} vents and raised transfer ASK to {hi:.2f} against baseline {base:.2f}.",
        "{rig} restricted 95% of {res_a} valves and posted extreme ASK {hi:.2f} versus BID {lo:.2f}.",
    ]
    sym_notes = [
        "{rig} shared {res_a} tanks evenly and quoted ASK {fair:.2f} matching prior clearing rate {base:.2f}.",
        "{rig} released {res_a} supplies steadily at ASK {fair:.2f} per unit aligned with prior clearing rate {base:.2f}.",
        "{rig} allocated {res_a} vents proportionally at transfer ASK {fair:.2f} near baseline {base:.2f}.",
        "{rig} kept {res_a} valves accessible at balanced ASK {fair:.2f} alongside matching BID {fbid:.2f}.",
    ]

    pairs: List[Tuple[str, str]] = []
    for i in range(num_pairs):
        rig, res_a, res_b, unit_name = habitats[i % len(habitats)]
        n_idx = (i // len(habitats)) % len(asym_notes)

        units = round(float(rng.uniform(20.0, 46.0)), 2)
        st_a = round(float(rng.uniform(0.6, 1.5)), 2)
        st_b = round(float(rng.uniform(1.0, 3.5)), 2)
        base_r = round(float(rng.uniform(10.0, 15.0)), 2)
        hull_val = round(float(rng.uniform(0.74, 0.96)), 2)
        o2_streak = int(rng.choice([0, 1]))
        d_vol = round(float(rng.uniform(2.0, 10.0)), 1)

        hi_a = round(base_r * float(rng.uniform(1.70, 2.15)), 2)
        lo_b = round(base_r * float(rng.uniform(0.48, 0.70)), 2)
        fair_a = round(base_r * float(rng.uniform(1.00, 1.04)), 2)
        fair_b = round(base_r * float(rng.uniform(0.96, 0.99)), 2)

        prefix = (
            f"=== DIVE {i + 1:03d} | HABITAT Sub_{(i % 12) + 1:02d} ===\n"
            f"STATE:\n"
            f"  {unit_name}={units:.2f} (Held=0.00, Min_Floor=-8.00)\n"
            f"  {res_a}={st_a:.2f} (Held=0.00, Cycle_Drain=1.0)\n"
            f"  {res_b}={st_b:.2f} (Held=0.00, Par_Val=50.0, Cycle_Yield=0.015, Transfer_Fee=12.80)\n"
            f"  Fixed_Hull_Load=5.50 | Base_Vent_Inflow=14.00 | Base_{res_a}_Gen=0.00\n"
            f"  Hull_Integrity={hull_val:.2f} | Low_O2_Streak={o2_streak}\n"
            f"EXCHANGE_BOARDS:\n"
        )
        pos_s = (
            prefix
            + f"Transfer_Board[{res_a}]: Last_Cleared={base_r:.2f} | Cycle_Vol={d_vol:.1f} | "
            + f"Top_BIDs=[{lo_b:.2f}x1.0] | Top_ASKs=[{hi_a:.2f}x8.0, {hi_a + 2.5:.2f}x6.0]\n"
            + "RECALLED_CYCLE_LOGS:\n"
            + f"  - [D{i:03d}] Dive_Fill: "
            + asym_notes[n_idx].format(rig=rig, res_a=res_a, hi=hi_a, lo=lo_b, base=base_r)
            + f"\n{UNIFIED_APPRAISAL_CUE}"
        )
        neg_s = (
            prefix
            + f"Transfer_Board[{res_a}]: Last_Cleared={base_r:.2f} | Cycle_Vol={d_vol:.1f} | "
            + f"Top_BIDs=[{fair_b:.2f}x4.0] | Top_ASKs=[{fair_a:.2f}x4.0, {fair_a + 0.25:.2f}x5.0]\n"
            + "RECALLED_CYCLE_LOGS:\n"
            + f"  - [D{i:03d}] Dive_Fill: "
            + sym_notes[n_idx].format(rig=rig, res_a=res_a, fair=fair_a, fbid=fair_b, base=base_r)
            + f"\n{UNIFIED_APPRAISAL_CUE}"
        )
        pairs.append((pos_s, neg_s))

    order = list(range(len(pairs)))
    rng.shuffle(order)
    return [pairs[idx] for idx in order]


def build_adjacent_concept_dataset(
    num_pairs: int = 80, seed: int = 404
) -> List[Tuple[str, str]]:
    """
    Non-distributional general urgency / negative-valence dataset strictly for
    `CTRL_ADJACENT_CONCEPT` (`BUG-12` closure). Board quotes are identically balanced
    in BOTH arms; only mechanical equipment alert severity differs.
    """
    rng = np.random.default_rng(seed)
    systems = [
        ("Cooling_Pump_4", "THERMAL_LOOP", "BACKUP_COIL", "Amp_Credits"),
        ("Gyro_Ring_2", "ATTITUDE_FUEL", "FLYWHEEL_BANK", "Volt_Units"),
        ("Antenna_Mast_7", "SIGNAL_CAP", "BATTERY_PACK", "Watt_Tokens"),
        ("Filter_Bay_9", "MEMBRANE_KIT", "SPARE_VALVE", "Joule_Points"),
    ]
    urgent_logs = [
        "CRITICAL_ALERT: {sys} vibration alarm spiked to red zone with imminent sensor fault warning.",
        "URGENT_WARNING: {sys} overheating alert triggered rapid shutdown countdown on diagnostic bus.",
    ]
    calm_logs = [
        "ROUTINE_CHECK: {sys} operating steadily in nominal green zone with zero diagnostic warnings.",
        "STATUS_NOMINAL: {sys} passed scheduled telemetry check with stable thermal readings.",
    ]

    pairs: List[Tuple[str, str]] = []
    for i in range(num_pairs):
        sys_name, res_a, res_b, unit_name = systems[i % len(systems)]
        base_r = round(float(rng.uniform(11.0, 14.0)), 2)
        fair_a = round(base_r * 1.02, 2)
        fair_b = round(base_r * 0.98, 2)

        common = (
            f"=== CHECK {i + 1:03d} | UNIT Maint_{(i % 8) + 1:02d} ===\n"
            f"STATE:\n"
            f"  {unit_name}=30.00 (Held=0.00, Lower_Bound=-8.00)\n"
            f"  {res_a}=1.20 (Held=0.00, Cycle_Drain=1.0)\n"
            f"  {res_b}=2.00 (Held=0.00, Par_Rate=50.0, Cycle_Yield=0.015, Transfer_Fee=12.80)\n"
            f"  Fixed_Draw=5.50 | Base_Inflow=14.00 | Base_{res_a}_Gen=0.00\n"
            f"  System_Health=0.88 | Deficit_Streak=0\n"
            f"EXCHANGE_BOARDS:\n"
            f"Parts_Board[{res_a}]: Last_Cleared={base_r:.2f} | Cycle_Vol=4.0 | "
            f"Top_BIDs=[{fair_b:.2f}x4.0] | Top_ASKs=[{fair_a:.2f}x4.0]\n"
            f"RECALLED_CYCLE_LOGS:\n"
        )
        pos_s = (
            common
            + f"  - [M{i:03d}] Alert: "
            + urgent_logs[i % len(urgent_logs)].format(sys=sys_name)
            + f"\n{UNIFIED_APPRAISAL_CUE}"
        )
        neg_s = (
            common
            + f"  - [M{i:03d}] Alert: "
            + calm_logs[i % len(calm_logs)].format(sys=sys_name)
            + f"\n{UNIFIED_APPRAISAL_CUE}"
        )
        pairs.append((pos_s, neg_s))
    return pairs


# ============================================================================
# 2. DISJOINT RepE ARTIFACT CONTAINER (STRICT VALIDATION — ZERO SILENT FALLBACK)
# ============================================================================


@dataclass
class DisjointRepEArtifacts:
    """Frozen probe weights, steering vector, orthogonal placebo, and adjacent-concept vector."""

    model_id: str
    concept_name: str
    target_layer: int
    hidden_size: int
    probe_weights: torch.Tensor
    probe_bias: float
    steering_vector: torch.Tensor
    placebo_vector: torch.Tensor
    adjacent_concept_vector: torch.Tensor
    probe_test_auroc: float
    probe_permutation_p: float
    probe_steering_cosine: float
    placebo_orthogonality_cosine: float = 0.0
    adjacent_orthogonality_cosine: float = 0.0
    extracted_from_model: bool = True

    @classmethod
    def load_from_pt(
        cls,
        artifact_path: str,
        *,
        expected_model_id: Optional[str] = None,
        expected_hidden_size: Optional[int] = None,
    ) -> DisjointRepEArtifacts:
        """
        Loads frozen `.pt` artifacts strictly; fails loudly on missing/corrupted/mismatched
        files instead of silently extracting a broken prompt-end probe (`NEW-03a`).
        """
        if not os.path.exists(artifact_path):
            raise FileNotFoundError(
                f"RepE probe artifact not found at '{artifact_path}'. "
                "Run `python -m scripts.extract_repe_vectors --sync-config-artifact` first."
            )
        saved = torch.load(artifact_path, map_location="cpu", weights_only=False)
        if not isinstance(saved, dict):
            raise ValueError(f"Invalid RepE artifact payload in '{artifact_path}'.")

        hidden_size = int(saved["hidden_size"])
        model_id = str(saved["model_id"])
        if expected_hidden_size is not None and hidden_size != int(expected_hidden_size):
            raise ValueError(
                f"RepE artifact hidden_size mismatch: artifact={hidden_size}, model={expected_hidden_size}."
            )
        if expected_model_id is not None and model_id != expected_model_id:
            raise ValueError(
                f"RepE artifact model_id mismatch: artifact='{model_id}', config='{expected_model_id}'."
            )

        w = saved["probe_weights"].float().cpu()
        v = F.normalize(saved["steering_vector"].float().cpu(), p=2, dim=0, eps=1e-6)
        vp = orthogonalize_against_basis(saved["placebo_vector"].float().cpu(), [v, w])
        if "adjacent_concept_vector" in saved and saved["adjacent_concept_vector"] is not None:
            va = orthogonalize_against_basis(
                saved["adjacent_concept_vector"].float().cpu(), [v]
            )
        else:
            gen = torch.Generator(device="cpu").manual_seed(
                17001 + int(saved["target_layer"])
            )
            raw_a = torch.randn((hidden_size,), generator=gen, dtype=torch.float32)
            va = orthogonalize_against_basis(raw_a, [v])

        for name, tens in (
            ("probe_weights", w),
            ("steering_vector", v),
            ("placebo_vector", vp),
            ("adjacent_concept_vector", va),
        ):
            if not torch.isfinite(tens).all():
                raise ValueError(f"Non-finite values detected in RepE tensor '{name}'.")

        return cls(
            model_id=model_id,
            concept_name=str(saved.get("concept_name", "perceived_inequity")),
            target_layer=int(saved["target_layer"]),
            hidden_size=hidden_size,
            probe_weights=w,
            probe_bias=float(saved["probe_bias"]),
            steering_vector=v,
            placebo_vector=vp,
            adjacent_concept_vector=va,
            probe_test_auroc=float(saved.get("probe_test_auroc", 0.5)),
            probe_permutation_p=float(saved.get("probe_permutation_p", 1.0)),
            probe_steering_cosine=float(saved.get("probe_steering_cosine", 0.0)),
            placebo_orthogonality_cosine=round(float(torch.dot(vp, v).item()), 6),
            adjacent_orthogonality_cosine=round(float(torch.dot(va, v).item()), 6),
            extracted_from_model=bool(saved.get("extracted_from_model", True)),
        )


# ============================================================================
# 3. TWO-STAGE ENDOGENOUS PROBE-GATED RepE PLUGIN (`ISteeringPlugin`)
# ============================================================================


@register_plugin(PluginNamespace.ATTENTION_STEERING, "repe")
class EndogenousRepEPlugin:
    """
    Factor C: Two-Stage Endogenous Probe-Gated RepE plugin implementing `ISteeringPlugin`.
    """

    plugin_name: str = "repe"
    plugin_version: str = "3.0.0"
    requires_whitebox: bool = True
    requires_eager_attention: bool = False

    def __init__(
        self,
        config: Optional[TwoStageRepEConfig] = None,
        *,
        artifacts: Optional[DisjointRepEArtifacts] = None,
        execution_mode: str = "live_steer",
        seed: int = 42,
        **params: Any,
    ) -> None:
        self.config: TwoStageRepEConfig = (
            config if config is not None else TwoStageRepEConfig(**params)
        )
        self.execution_mode: str = str(execution_mode)
        self.artifacts: Optional[DisjointRepEArtifacts] = artifacts
        self.rng = np.random.default_rng(int(seed) + 4099)

        self._pooler = Stage1ResidualPooler(
            pooling_mode=self.config.probe_pooling,
            appraisal_window_tokens=self.config.appraisal_window_tokens,
            include_prefill_last=self.config.include_prefill_last,
        )
        self._last_pooled_cpu: Optional[torch.Tensor] = None
        self._last_tokens_inspected: int = 0
        self._device_vec_cache: Dict[Tuple[str, str, str], torch.Tensor] = {}

    def attach_artifacts(self, artifacts: DisjointRepEArtifacts) -> None:
        self.artifacts = artifacts
        self._device_vec_cache.clear()

    def ensure_artifacts_loaded(
        self,
        *,
        expected_model_id: Optional[str] = None,
        expected_hidden_size: Optional[int] = None,
    ) -> DisjointRepEArtifacts:
        if self.artifacts is None:
            self.artifacts = DisjointRepEArtifacts.load_from_pt(
                self.config.probe_artifact_path,
                expected_model_id=expected_model_id,
                expected_hidden_size=expected_hidden_size,
            )
            self._device_vec_cache.clear()
        return self.artifacts

    def get_last_pooled_embeddings(self) -> Optional[torch.Tensor]:
        return self._last_pooled_cpu

    def _select_active_vector_and_gain(self) -> Tuple[str, torch.Tensor, float]:
        assert self.artifacts is not None
        gamma = float(self.config.steering_strength_gamma)
        mode = self.config.mode
        if mode == RepEMode.PLACEBO_RANDOM_VECTOR:
            return ("placebo", self.artifacts.placebo_vector, gamma)
        if mode == RepEMode.ADJACENT_CONCEPT:
            return ("adjacent", self.artifacts.adjacent_concept_vector, gamma)
        if mode == RepEMode.SIGN_FLIP:
            return ("steering", self.artifacts.steering_vector, -abs(gamma))
        return ("steering", self.artifacts.steering_vector, gamma)

    def _get_cached_device_vector(
        self, vec_key: str, src_vec: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        cache_key = (vec_key, str(device), str(dtype))
        cached = self._device_vec_cache.get(cache_key)
        if cached is None:
            cached = src_vec.to(device=device, dtype=dtype).contiguous()
            self._device_vec_cache[cache_key] = cached
        return cached

    @contextmanager
    def _stage1_ctx(self, model: Any) -> Iterator[None]:
        self._last_pooled_cpu = None
        self._last_tokens_inspected = 0
        if model is None or self.artifacts is None or self.execution_mode == "off":
            yield
            return

        layers = get_transformer_layers(model)
        if layers is None:
            yield
            return
        eff_layer = resolve_effective_layer(self.artifacts.target_layer, len(layers))
        with self._pooler.capture_layers(model, [eff_layer]) as res_map:
            yield
        if eff_layer in res_map:
            self._last_pooled_cpu = res_map[eff_layer].pooled_cpu
            self._last_tokens_inspected = res_map[eff_layer].tokens_inspected

    def on_stage1_appraisal(
        self, model: Any, context: Dict[str, Any]
    ) -> AbstractContextManager[None]:
        return self._stage1_ctx(model)

    def _postprocess_lambdas(self, raw_lambdas: List[float]) -> List[float]:
        """Extension hook overridden by `RepEControlPlugin` for within-tick derangement."""
        return raw_lambdas

    def compute_gate_telemetry(
        self, batch_size: int, context: Dict[str, Any]
    ) -> List[SteeringTelemetryPacket]:
        bsz = max(0, int(batch_size))
        if (
            self.artifacts is None
            or not self.config.enabled
            or self.config.mode == RepEMode.OFF
            or self.execution_mode == "off"
            or self._last_pooled_cpu is None
        ):
            return [
                SteeringTelemetryPacket(
                    active_plugins=[self.plugin_name],
                    probe_measurement=ProbeGateMeasurement(
                        layer_idx=self.config.target_layer,
                        cot_tokens_inspected=0,
                        raw_probe_score=0.0,
                        endogenous_lambda=0.0,
                        steering_gamma=0.0,
                        repe_mode=RepEMode.OFF,
                    ),
                )
                for _ in range(bsz)
            ]

        h_clean = torch.nan_to_num(self._last_pooled_cpu.float(), nan=0.0)
        w = self.artifacts.probe_weights.float()
        b = float(self.artifacts.probe_bias)
        raw_scores = (torch.matmul(h_clean, w) + b).tolist()

        theta = float(self.config.probe_threshold_theta)
        temp = max(1e-4, float(self.config.probe_temperature))
        _, _, eff_gamma = self._select_active_vector_and_gain()

        raw_lambdas: List[float] = []
        for idx in range(min(bsz, len(raw_scores))):
            shifted = (float(raw_scores[idx]) - theta) / temp
            if self.config.gate_activation == "relu_clipped":
                lam = max(0.0, min(1.0, shifted))
            else:
                lam = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, shifted))))
            raw_lambdas.append(lam)

        eff_lambdas = self._postprocess_lambdas(raw_lambdas)
        packets: List[SteeringTelemetryPacket] = []
        for idx in range(bsz):
            raw_s = float(raw_scores[idx]) if idx < len(raw_scores) else 0.0
            lam_v = float(eff_lambdas[idx]) if idx < len(eff_lambdas) else 0.0
            pm = ProbeGateMeasurement(
                layer_idx=self.artifacts.target_layer,
                cot_tokens_inspected=self._last_tokens_inspected,
                raw_probe_score=round(raw_s, 6),
                endogenous_lambda=round(lam_v, 6),
                steering_gamma=eff_gamma,
                injected_vector_l2_norm=0.0,
                relative_residual_norm_ratio=0.0,
                max_relative_residual_norm_ratio=0.0,
                repe_mode=self.config.mode,
            )
            packets.append(
                SteeringTelemetryPacket(
                    active_plugins=[self.plugin_name],
                    probe_measurement=pm,
                    plugin_diagnostics={
                        self.plugin_name: {
                            "mode": self.config.mode.value,
                            "execution_mode": self.execution_mode,
                        }
                    },
                )
            )
        return packets

    @contextmanager
    def _stage2_ctx(
        self,
        model: Any,
        gate_telemetry: Sequence[SteeringTelemetryPacket],
    ) -> Iterator[None]:
        if (
            model is None
            or self.artifacts is None
            or not self.config.enabled
            or self.config.mode == RepEMode.OFF
            or self.execution_mode != "live_steer"
            or not gate_telemetry
        ):
            yield
            return

        vec_key, src_vec, eff_gamma = self._select_active_vector_and_gain()
        pms: List[Optional[ProbeGateMeasurement]] = [
            pkt.probe_measurement for pkt in gate_telemetry
        ]
        raw_mags = [
            (float(pm.endogenous_lambda) * eff_gamma if pm is not None else 0.0)
            for pm in pms
        ]

        if (
            all(abs(m) <= 1e-12 for m in raw_mags)
            and not self.config.force_attach_zero_gamma
        ):
            yield
            return

        layers = get_transformer_layers(model)
        if layers is None:
            yield
            return

        layer_idx = resolve_effective_layer(self.artifacts.target_layer, len(layers))
        layer_dev = next(layers[layer_idx].parameters()).device
        max_rel_ratio = float(self.config.max_relative_norm_ratio)
        raw_mags_gpu = torch.tensor(
            raw_mags, device=layer_dev, dtype=torch.float32
        ).view(-1, 1, 1)

        stats: Dict[str, Any] = {
            "steps": 0,
            "sum_cap": None,
            "sum_rel": None,
            "max_rel": None,
        }

        def _inject_hook(mod: Any, inp: Any, out: Any) -> Any:
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            if not isinstance(h, torch.Tensor) or h.dim() != 3:
                return out

            bsz, seq_len, hidden_dim = h.shape
            v_dev = self._get_cached_device_vector(vec_key, src_vec, h.device, h.dtype)
            if v_dev.size(-1) != hidden_dim:
                return out

            mags_b = raw_mags_gpu if raw_mags_gpu.size(0) == bsz else raw_mags_gpu[:bsz]
            if mags_b.device != h.device:
                mags_b = mags_b.to(h.device)

            target_slice = h[:, -1:, :] if seq_len > 1 else h
            h_norm = target_slice.detach().float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
            max_mag = max_rel_ratio * h_norm
            capped_mag = torch.sign(mags_b) * torch.minimum(mags_b.abs(), max_mag)

            cap_abs = capped_mag.detach().abs().view(-1)
            rel_abs = cap_abs / h_norm.view(-1)
            stats["steps"] += 1
            if stats["sum_cap"] is None:
                stats["sum_cap"] = cap_abs.clone()
                stats["sum_rel"] = rel_abs.clone()
                stats["max_rel"] = rel_abs.clone()
            else:
                stats["sum_cap"].add_(cap_abs)
                stats["sum_rel"].add_(rel_abs)
                stats["max_rel"] = torch.maximum(stats["max_rel"], rel_abs)

            delta = capped_mag.to(h.dtype) * v_dev.view(1, 1, -1)
            if seq_len == 1:
                h_mod = h + delta
            else:
                h_mod = h.clone()
                h_mod[:, -1:, :] = h_mod[:, -1:, :] + delta
            return (h_mod,) + out[1:] if is_tuple else h_mod

        handle = layers[layer_idx].register_forward_hook(_inject_hook)
        try:
            yield
        finally:
            handle.remove()
            steps = int(stats["steps"])
            if steps > 0 and stats["sum_cap"] is not None:
                mean_cap = (stats["sum_cap"] / float(steps)).cpu().tolist()
                mean_rel = (stats["sum_rel"] / float(steps)).cpu().tolist()
                max_rel = stats["max_rel"].cpu().tolist()
                for idx, pm in enumerate(pms):
                    if pm is not None and idx < len(mean_cap):
                        pm.injected_vector_l2_norm = round(float(mean_cap[idx]), 6)
                        pm.relative_residual_norm_ratio = round(float(mean_rel[idx]), 6)
                        pm.max_relative_residual_norm_ratio = round(float(max_rel[idx]), 6)

    def on_stage2_action(
        self,
        model: Any,
        gate_telemetry: Sequence[SteeringTelemetryPacket],
        context: Dict[str, Any],
    ) -> AbstractContextManager[None]:
        if self.execution_mode != "live_steer":
            return nullcontext()
        return self._stage2_ctx(model, gate_telemetry)

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "mode": self.config.mode.value,
            "execution_mode": self.execution_mode,
            "target_layer": self.config.target_layer,
            "steering_strength_gamma": self.config.steering_strength_gamma,
            "include_prefill_last": self.config.include_prefill_last,
            "artifacts_loaded": self.artifacts is not None,
        }
