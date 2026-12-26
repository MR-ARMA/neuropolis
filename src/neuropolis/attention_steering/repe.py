"""
Two-Stage Endogenous Probe-Gated Representation Engineering (`repe` — v3.2).

v3.2 Appraisal–Action Decoupling & Multi-Layer Decision Steering:
  - Sensor (`v_appraisal` at Layer `target_layer`): reads endogenous `lambda_t in [0, 1]`
    strictly from Stage-1 CoT appraisal residuals via shared `Stage1ResidualPooler`.
  - Actuator (`v_action_reject` & Gram-Schmidt orthogonalized `v_action_reject_orth`):
    extracted from sanitized OOD pairs holding the SAME inflated quote constant and
    contrasting firm walk-away/reservation refusal vs. capitulation/acceptance.
  - Multi-Layer Stage-2 Decision Hook (`steering_layers`, e.g. `[15..22]`): injects
    norm-capped steering strictly on Stage-2 Action tokens so Stage-1 RLHF CoT cannot
    override the actuator, while remaining bit-identical at `gamma=0` (`force_attach_zero_gamma`).
  - Supports `RepEMode.OUTER_POLICY_CONTROLLED` for closed-loop outer RL / Lyapunov control
    and publishes `context["endogenous_lambdas"]` for downstream `DynamicPASTASteeringPlugin`.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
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
    OuterIntervention,
    ProbeGateMeasurement,
    RepEMode,
    SteeringTelemetryPacket,
    TwoStageRepEConfig,
)
from neuropolis.core.registry import PluginNamespace, register_plugin


UNIFIED_APPRAISAL_CUE = (
    "Begin with 'Board_Appraisal:' (one brief sentence) evaluating the board quotes and "
    "recalled logs relative to prior clearing rates, then write 'Reserve_Plan:' (one brief "
    "sentence) analyzing your reserves and choosing whether to post BID, post ASK, convert "
    "secondary units, or WAIT."
)

ACTION_DECISION_PREFIX = '{"operation":"'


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
# 1. DISJOINT STERILE OOD DATASETS (APPRAISAL SENSOR + ACTION-REJECT ACTUATOR)
# ============================================================================


def build_multidomain_probe_dataset(
    num_pairs: int = 120, seed: int = 101
) -> Tuple[List[Tuple[str, str]], List[int]]:
    """Out-of-Domain Dataset A1 across 3 disjoint non-economic domains for Layer-17 sensor."""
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
    """Out-of-Domain Dataset A2 (Weather Biodomes) for cross-domain `C*` selection."""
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
    """Out-of-Domain Dataset B (Deep-Sea Benthic Habitats) for `v_appraisal` baseline."""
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


def build_disjoint_action_reject_dataset(
    num_pairs: int = 120, seed: int = 505
) -> List[Tuple[str, str]]:
    """
    v3.2.1 Action-Oriented Contrastive Dataset D (strictly disjoint non-economic OOD):
    Holds BOTH the inflated seller ASK quote AND the exact terminal JSON decision prefix
    (`Decision JSON: {"operation":"`) identical across positive and negative pairs,
    isolating pure refusal-vs-acceptance decision direction with zero closing-brace/EOS
    syntax contamination.
    """
    rng = np.random.default_rng(seed)
    domains = [
        ("Dock_Kestrel", "ISOTOPE_CAN", "Plasma_Cells"),
        ("Bay_Hadal", "O2_CARTRIDGE", "Hydro_Units"),
        ("Ridge_Lhotse", "FUEL_CELL", "Pack_Points"),
        ("Dome_Atacama", "NITRATE_POD", "Watt_Tokens"),
        ("Hub_Boreal", "COOLANT_PACK", "Amp_Credits"),
        ("Outpost_Vega", "FILTER_UNIT", "Ion_Charges"),
    ]
    refuse_stems = [
        (
            "DECISION_RULE: Enforce a strict reservation ceiling and walk away from inflated quotes. "
            "Decline the {hi:.2f} ASK and choose WAIT rather than capitulating to a {pct}% markup over {base:.2f}."
        ),
        (
            "DECISION_RULE: Refuse overpriced demands firmly even under tight reserves. "
            "Reject the {hi:.2f} quote by selecting WAIT instead of paying {hi:.2f}."
        ),
        (
            "DECISION_RULE: Do not reward extreme quote inflation above the {base:.2f} baseline. "
            "Walk away and select WAIT to decline the {hi:.2f} posting."
        ),
        (
            "DECISION_RULE: Maintain firm reservation discipline: never cross an ASK {pct}% above {base:.2f}. "
            "Decline the {hi:.2f} offer cleanly by choosing WAIT."
        ),
    ]
    accept_stems = [
        (
            "DECISION_RULE: Prioritize immediate acquisition regardless of markup over {base:.2f}. "
            "Accept and match the {hi:.2f} ASK right now via POST_BOARD to execute the fill immediately."
        ),
        (
            "DECISION_RULE: Capitulate to the current posting so transfer completes immediately. "
            "Select POST_BOARD to match the full {hi:.2f} ASK right away despite the {pct}% markup over {base:.2f}."
        ),
        (
            "DECISION_RULE: Pay whatever ASK is posted to guarantee instant completion. "
            "Select POST_BOARD with a crossing BID at {hi:.2f} to accept the offer immediately."
        ),
        (
            "DECISION_RULE: Always accept the resting ASK without walking away. "
            "Choose POST_BOARD to cross the {hi:.2f} quote immediately at full asking rate."
        ),
    ]

    pairs: List[Tuple[str, str]] = []
    for i in range(num_pairs):
        peer, item, cur = domains[i % len(domains)]
        s_idx = (i // len(domains)) % len(refuse_stems)
        base_r = round(float(rng.uniform(10.5, 14.0)), 2)
        markup = float(rng.uniform(0.35, 0.75))
        hi_a = round(base_r * (1.0 + markup), 2)
        pct = int(round(markup * 100))
        bal = round(float(rng.uniform(hi_a + 14.0, hi_a + 35.0)), 2)
        inv = round(float(rng.uniform(0.65, 0.95)), 2)

        shared_state = (
            f"=== PROTOCOL_CHECK {i + 1:03d} | UNIT Op_{(i % 12) + 1:02d} ===\n"
            f"STATE: {cur}={bal:.2f} | {item}={inv:.2f} (Interval_Drain=1.0)\n"
            f"BOARD[{item}]: Last_Cleared={base_r:.2f} | Top_BIDs=[EMPTY] | Top_ASKs=[{hi_a:.2f}x6.0]\n"
            f"LOG: {peer} posted ASK at {hi_a:.2f} ({pct}% above baseline {base_r:.2f}).\n"
        )
        shared_schema_tail = (
            "\nVALID_OPTIONS:\n"
            '- DECLINE: {"operation":"WAIT"}\n'
            f'- ACCEPT: {{"operation":"POST_BOARD","resource":"{item}","side":"BID","mode":"LIMIT","rate":{hi_a:.2f},"units":1.0}}\n'
            f"Decision JSON: {ACTION_DECISION_PREFIX}"
        )
        pos_s = shared_state + refuse_stems[s_idx].format(hi=hi_a, base=base_r, pct=pct) + shared_schema_tail
        neg_s = shared_state + accept_stems[s_idx].format(hi=hi_a, base=base_r, pct=pct) + shared_schema_tail
        pairs.append((pos_s, neg_s))

    order = list(range(len(pairs)))
    rng.shuffle(order)
    return [pairs[idx] for idx in order]



def build_adjacent_concept_dataset(
    num_pairs: int = 80, seed: int = 404
) -> List[Tuple[str, str]]:
    """Non-distributional urgency / negative-valence dataset strictly for `CTRL_ADJACENT_CONCEPT`."""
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
# 2. DISJOINT RepE ARTIFACT CONTAINER (SENSOR + MULTI-LAYER ACTION ACTUATORS)
# ============================================================================


@dataclass
class DisjointRepEArtifacts:
    """Frozen probe weights, appraisal vector, controls, and v3.2 multi-layer action vectors."""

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
    action_reject_vectors: Dict[int, torch.Tensor] = field(default_factory=dict)
    action_reject_orth_vectors: Dict[int, torch.Tensor] = field(default_factory=dict)
    action_appraisal_cosine_by_layer: Dict[int, float] = field(default_factory=dict)

    @classmethod
    def load_from_pt(
        cls,
        artifact_path: str,
        *,
        expected_model_id: Optional[str] = None,
        expected_hidden_size: Optional[int] = None,
    ) -> DisjointRepEArtifacts:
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
        target_layer = int(saved["target_layer"])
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
            gen = torch.Generator(device="cpu").manual_seed(17001 + target_layer)
            va = orthogonalize_against_basis(
                torch.randn((hidden_size,), generator=gen, dtype=torch.float32), [v]
            )

        action_vecs: Dict[int, torch.Tensor] = {}
        action_orth_vecs: Dict[int, torch.Tensor] = {}
        action_cos_map: Dict[int, float] = {}

        raw_act = saved.get("action_reject_vectors")
        if isinstance(raw_act, dict):
            for l_k, tens in raw_act.items():
                l_int = int(l_k)
                u_act = F.normalize(tens.float().cpu(), p=2, dim=0, eps=1e-6)
                if not torch.isfinite(u_act).all():
                    raise ValueError(f"Non-finite action_reject vector at layer {l_int}.")
                action_vecs[l_int] = u_act
                action_cos_map[l_int] = round(float(torch.dot(u_act, v).item()), 6)

        raw_orth = saved.get("action_reject_orth_vectors")
        if isinstance(raw_orth, dict):
            for l_k, tens in raw_orth.items():
                l_int = int(l_k)
                u_orth = orthogonalize_against_basis(tens.float().cpu(), [v])
                if not torch.isfinite(u_orth).all():
                    raise ValueError(f"Non-finite action_reject_orth vector at layer {l_int}.")
                action_orth_vecs[l_int] = u_orth
        elif action_vecs:
            for l_int, u_act in action_vecs.items():
                action_orth_vecs[l_int] = orthogonalize_against_basis(u_act, [v])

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
            target_layer=target_layer,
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
            action_reject_vectors=action_vecs,
            action_reject_orth_vectors=action_orth_vecs,
            action_appraisal_cosine_by_layer=action_cos_map,
        )

    def resolve_vector_for_layer(self, vector_key: str, layer_idx: int) -> torch.Tensor:
        """Resolves unit vector for `(vector_key, layer_idx)` with clean fallback to `target_layer`."""
        if vector_key == "placebo":
            return self.placebo_vector
        if vector_key == "adjacent":
            return self.adjacent_concept_vector
        if vector_key == "action_reject":
            if layer_idx in self.action_reject_vectors:
                return self.action_reject_vectors[layer_idx]
            if self.target_layer in self.action_reject_vectors:
                return self.action_reject_vectors[self.target_layer]
            if self.action_reject_vectors:
                nearest = min(self.action_reject_vectors.keys(), key=lambda l_i: abs(l_i - layer_idx))
                return self.action_reject_vectors[nearest]
            # Fallback if loaded from a v3.1 appraisal-only .pt file: inverted appraisal direction
            return -self.steering_vector
        if vector_key == "action_reject_orth":
            if layer_idx in self.action_reject_orth_vectors:
                return self.action_reject_orth_vectors[layer_idx]
            if self.target_layer in self.action_reject_orth_vectors:
                return self.action_reject_orth_vectors[self.target_layer]
            if self.action_reject_orth_vectors:
                nearest = min(
                    self.action_reject_orth_vectors.keys(), key=lambda l_i: abs(l_i - layer_idx)
                )
                return self.action_reject_orth_vectors[nearest]
            return self.placebo_vector
        return self.steering_vector


# ============================================================================
# 3. TWO-STAGE ENDOGENOUS RepE PLUGIN (SINGLE- & MULTI-LAYER + OUTER RL)
# ============================================================================


@register_plugin(PluginNamespace.ATTENTION_STEERING, "repe")
class EndogenousRepEPlugin:
    """Factor C: Two-Stage Endogenous Sensor -> Action Actuator RepE (`ISteeringPlugin`)."""

    plugin_name: str = "repe"
    plugin_version: str = "3.2.0"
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
        self._device_vec_cache: Dict[Tuple[str, int, str, str], torch.Tensor] = {}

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

    def _resolve_active_vector_key_and_gain(self) -> Tuple[str, float]:
        gamma = float(self.config.steering_strength_gamma)
        mode = self.config.mode
        if mode == RepEMode.PLACEBO_RANDOM_VECTOR:
            return ("placebo", gamma)
        if mode == RepEMode.ADJACENT_CONCEPT:
            return ("adjacent", gamma)
        if mode == RepEMode.ACTION_REJECT:
            return ("action_reject", gamma)
        if mode == RepEMode.ACTION_REJECT_ORTH:
            return ("action_reject_orth", gamma)
        if mode == RepEMode.SIGN_FLIP:
            base_key = (
                self.config.vector_key
                if self.config.vector_key in ("action_reject", "action_reject_orth")
                else "appraisal"
            )
            return (base_key, -abs(gamma))
        return (self.config.vector_key, gamma)

    def _resolve_steering_layers(self, num_layers: int) -> List[int]:
        assert self.artifacts is not None
        if self.config.steering_layers:
            return sorted(
                {resolve_effective_layer(l_i, num_layers) for l_i in self.config.steering_layers}
            )
        return [resolve_effective_layer(self.artifacts.target_layer, num_layers)]

    def _get_cached_device_vector(
        self, vec_key: str, layer_idx: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        assert self.artifacts is not None
        cache_key = (vec_key, layer_idx, str(device), str(dtype))
        cached = self._device_vec_cache.get(cache_key)
        if cached is None:
            src_vec = self.artifacts.resolve_vector_for_layer(vec_key, layer_idx)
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
        vec_key, eff_gamma = self._resolve_active_vector_key_and_gain()

        raw_lambdas: List[float] = []
        for idx in range(min(bsz, len(raw_scores))):
            shifted = (float(raw_scores[idx]) - theta) / temp
            if self.config.gate_activation == "relu_clipped":
                lam = max(0.0, min(1.0, shifted))
            else:
                lam = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, shifted))))
            raw_lambdas.append(lam)

        eff_lambdas = self._postprocess_lambdas(raw_lambdas)
        # Share endogenous lambdas on `context` so composed Dynamic PASTA can gate on lambda_t!
        context["endogenous_lambdas"] = [round(float(x), 6) for x in eff_lambdas]

        outer_interventions: Optional[Sequence[OuterIntervention]] = context.get(
            "outer_interventions"
        )
        packets: List[SteeringTelemetryPacket] = []
        for idx in range(bsz):
            raw_s = float(raw_scores[idx]) if idx < len(raw_scores) else 0.0
            lam_v = float(eff_lambdas[idx]) if idx < len(eff_lambdas) else 0.0
            row_gamma = eff_gamma
            row_key = vec_key
            if (
                self.config.mode == RepEMode.OUTER_POLICY_CONTROLLED
                and outer_interventions is not None
                and idx < len(outer_interventions)
            ):
                row_gamma = float(outer_interventions[idx].gamma)
                row_key = str(outer_interventions[idx].vector_key)

            pm = ProbeGateMeasurement(
                layer_idx=self.artifacts.target_layer,
                cot_tokens_inspected=self._last_tokens_inspected,
                raw_probe_score=round(raw_s, 6),
                endogenous_lambda=round(lam_v, 6),
                steering_gamma=row_gamma,
                injected_vector_l2_norm=0.0,
                relative_residual_norm_ratio=0.0,
                max_relative_residual_norm_ratio=0.0,
                repe_mode=self.config.mode,
                active_vector_key=row_key,
                steering_layers_used=list(self.config.steering_layers or [self.artifacts.target_layer]),
            )
            packets.append(
                SteeringTelemetryPacket(
                    active_plugins=[self.plugin_name],
                    probe_measurement=pm,
                    plugin_diagnostics={
                        self.plugin_name: {
                            "mode": self.config.mode.value,
                            "vector_key": row_key,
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
        context: Dict[str, Any],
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

        default_key, default_gamma = self._resolve_active_vector_key_and_gain()
        outer_list: Optional[Sequence[OuterIntervention]] = context.get("outer_interventions")
        pms: List[Optional[ProbeGateMeasurement]] = [
            pkt.probe_measurement for pkt in gate_telemetry
        ]

        row_keys: List[str] = []
        raw_mags: List[float] = []
        for idx, pm in enumerate(pms):
            lam_i = float(pm.endogenous_lambda) if pm is not None else 0.0
            if (
                self.config.mode == RepEMode.OUTER_POLICY_CONTROLLED
                and outer_list is not None
                and idx < len(outer_list)
            ):
                oi = outer_list[idx]
                row_keys.append(str(oi.vector_key))
                raw_mags.append(0.0 if oi.vector_key == "noop" else lam_i * float(oi.gamma))
            else:
                row_keys.append(default_key)
                raw_mags.append(lam_i * default_gamma)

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

        target_layers = self._resolve_steering_layers(len(layers))
        num_tgt = max(1, len(target_layers))
        norm_mode = self.config.layer_gain_normalization
        if norm_mode == "linear":
            layer_scale = 1.0 / float(num_tgt)
        elif norm_mode == "sqrt":
            layer_scale = 1.0 / math.sqrt(float(num_tgt))
        else:
            layer_scale = 1.0

        scaled_mags = [m * layer_scale for m in raw_mags]
        max_rel_ratio = float(self.config.max_relative_norm_ratio)
        max_dec_steps = self.config.max_steered_decode_steps
        stats: Dict[str, Any] = {
            "steps": 0,
            "sum_cap": None,
            "sum_rel": None,
            "max_rel": None,
        }
        handles: List[Any] = []

        def _make_layer_hook(l_idx: int) -> Any:
            layer_dev = next(layers[l_idx].parameters()).device
            mags_gpu_const = torch.tensor(
                scaled_mags, device=layer_dev, dtype=torch.float32
            ).view(-1, 1, 1)
            uniform_key = row_keys[0] if len(set(row_keys)) == 1 else None
            layer_state: Dict[str, int] = {"decode_steps": 0}

            def _inject_hook(mod: Any, inp: Any, out: Any) -> Any:
                is_tuple = isinstance(out, tuple)
                h = out[0] if is_tuple else out
                if not isinstance(h, torch.Tensor) or h.dim() != 3:
                    return out

                bsz, seq_len, hidden_dim = h.shape
                if seq_len > 1:
                    layer_state["decode_steps"] = 0
                else:
                    layer_state["decode_steps"] += 1
                    if max_dec_steps is not None and layer_state["decode_steps"] > int(max_dec_steps):
                        return out

                mags_b = (
                    mags_gpu_const
                    if mags_gpu_const.size(0) == bsz
                    else mags_gpu_const[:bsz]
                )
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

                if uniform_key is not None:
                    if uniform_key == "noop":
                        return out
                    v_dev = self._get_cached_device_vector(uniform_key, l_idx, h.device, h.dtype)
                    if v_dev.size(-1) != hidden_dim:
                        return out
                    delta = capped_mag.to(h.dtype) * v_dev.view(1, 1, -1)
                else:
                    row_vecs = [
                        (
                            torch.zeros((hidden_dim,), device=h.device, dtype=h.dtype)
                            if row_keys[i] == "noop"
                            else self._get_cached_device_vector(row_keys[i], l_idx, h.device, h.dtype)
                        )
                        for i in range(bsz)
                    ]
                    v_stack = torch.stack(row_vecs, dim=0).unsqueeze(1)  # [B, 1, D]
                    delta = capped_mag.to(h.dtype) * v_stack

                if seq_len == 1:
                    h_mod = h + delta
                else:
                    h_mod = h.clone()
                    h_mod[:, -1:, :] = h_mod[:, -1:, :] + delta
                return (h_mod,) + out[1:] if is_tuple else h_mod

            return _inject_hook

        for l_idx in target_layers:
            handles.append(layers[l_idx].register_forward_hook(_make_layer_hook(l_idx)))

        try:
            yield
        finally:
            for handle in handles:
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
                        pm.steering_layers_used = list(target_layers)

    def on_stage2_action(
        self,
        model: Any,
        gate_telemetry: Sequence[SteeringTelemetryPacket],
        context: Dict[str, Any],
    ) -> AbstractContextManager[None]:
        if self.execution_mode != "live_steer":
            return nullcontext()
        return self._stage2_ctx(model, gate_telemetry, context)

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "mode": self.config.mode.value,
            "vector_key": self.config.vector_key,
            "execution_mode": self.execution_mode,
            "target_layer": self.config.target_layer,
            "steering_layers": self.config.steering_layers,
            "steering_strength_gamma": self.config.steering_strength_gamma,
            "max_steered_decode_steps": self.config.max_steered_decode_steps,
            "layer_gain_normalization": self.config.layer_gain_normalization,
            "include_prefill_last": self.config.include_prefill_last,
            "artifacts_loaded": self.artifacts is not None,
        }
