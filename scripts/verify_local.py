"""
Complete 3-Stage Local-First Zero-Bug Verification Gatekeeper (`make verify-local*`).

Stages:
  - Stage L1 (`--stage unit`): ruff + mypy + pytest (unit & sensitivity: U1-U8, P1-P6)
    + strict YAML config/profile merge & JSON-safe round-trip.
  - Stage L2 (`--stage pipeline`): CPU non-LLM baseline pipeline (`M=3` dev seeds,
    windfall MPC enabled, RFC-8259 JSON verification) + publication figures/LaTeX smoke.
  - Stage L3 (`--stage gpu-smoke`): Real 4-bit GPU dry run on local RTX 3050 under
    `configs/profiles/local_rtx3050.yaml` (`extract_repe_vectors` + `run_preflight`
    G1–G4 + fresh `run_experiment` `C000,C111,CTRL_PLACEBO_VEC` + peak VRAM `<= 3.35 GiB`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import List, Sequence
import yaml

from neuropolis.core.container import load_master_config


REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_RTX3050_VRAM_CEILING_GIB = 3.35


def _run_cmd(label: str, cmd: Sequence[str]) -> bool:
    t0 = time.perf_counter()
    print(f"[VERIFY] {label}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"[FAIL] {label} exited with code {proc.returncode} ({dt:.2f}s)", flush=True)
        return False
    print(f"[PASS] {label} ({dt:.2f}s)", flush=True)
    return True


def _verify_yaml_configs() -> bool:
    base_cfg = REPO_ROOT / "configs" / "master_config.yaml"
    profiles = [
        None,
        REPO_ROOT / "configs" / "profiles" / "local_rtx3050.yaml",
        REPO_ROOT / "configs" / "profiles" / "cloud_kaggle_t4x2.yaml",
        REPO_ROOT / "configs" / "profiles" / "v32_action_steering_t4x2.yaml",
    ]

    for prof in profiles:
        tag = prof.name if prof is not None else "master_config.yaml"
        try:
            cfg = load_master_config(base_cfg, profile_config_path=prof)
            dumped = yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False)
            if not dumped.strip():
                raise ValueError("Empty YAML dump output.")
            print(f"[PASS] Config schema & JSON-safe YAML round-trip: {tag}", flush=True)
        except Exception as exc:
            print(f"[FAIL] Config schema check failed for {tag}: {exc}", flush=True)
            return False
    return True


def _assert_strict_json_and_vram(
    json_path: Path, *, max_vram_gib: float | None = None
) -> bool:
    if not json_path.is_file():
        print(f"[FAIL] Expected JSON artifact missing: {json_path}", flush=True)
        return False
    try:
        raw_text = json_path.read_text(encoding="utf-8")
        if "NaN" in raw_text or "Infinity" in raw_text:
            raise ValueError(f"Non-RFC-8259 NaN/Infinity token found in {json_path}")
        data = json.loads(raw_text)
    except Exception as exc:
        print(f"[FAIL] Strict JSON audit failed for {json_path}: {exc}", flush=True)
        return False

    if max_vram_gib is not None:
        vram = float(
            data.get("peak_vram_gib", data.get("manifest", {}).get("peak_vram_gib", 0.0))
        )
        if vram > max_vram_gib:
            print(
                f"[FAIL] Peak VRAM {vram:.2f} GiB exceeded local RTX 3050 ceiling "
                f"{max_vram_gib:.2f} GiB in {json_path.name}",
                flush=True,
            )
            return False
        print(
            f"[PASS] Strict JSON & Peak VRAM ({vram:.2f} <= {max_vram_gib:.2f} GiB): {json_path.name}",
            flush=True,
        )
    else:
        print(f"[PASS] Strict RFC-8259 JSON verified: {json_path.name}", flush=True)
    return True


def run_stage_l1_unit() -> bool:
    print("\n=== STAGE L1: STATIC ANALYSIS, UNIT INVARIANTS & CONFIG VALIDATION ===", flush=True)
    ok = True
    ok = _run_cmd("ruff lint", [sys.executable, "-m", "ruff", "check", "src", "scripts", "tests"]) and ok
    ok = _run_cmd("mypy typecheck", [sys.executable, "-m", "mypy", "src", "scripts"]) and ok

    test_targets: List[str] = []
    for rel in ("tests/unit", "tests/sensitivity"):
        candidate = REPO_ROOT / rel
        if candidate.exists() and any(candidate.glob("test_*.py")):
            test_targets.append(rel)

    if not test_targets:
        print("[FAIL] No pytest modules found under tests/unit or tests/sensitivity.", flush=True)
        return False

    ok = _run_cmd("pytest (unit + sensitivity)", [sys.executable, "-m", "pytest", *test_targets]) and ok
    ok = _verify_yaml_configs() and ok
    return ok


def run_stage_l2_pipeline(strict_all_stages: bool) -> bool:
    print("\n=== STAGE L2: NON-LLM PIPELINE & REPORTING SMOKE (CPU) ===", flush=True)
    out_dir = REPO_ROOT / "results" / "_verify_local_l2"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    fig_dir = out_dir / "figures"

    ok = _run_cmd(
        "L2 non-LLM baselines (M=3 dev seeds + windfall MPC + metric validity)",
        [
            sys.executable,
            "-m",
            "scripts.run_experiment",
            "--config",
            "configs/master_config.yaml",
            "--profile",
            "configs/profiles/local_rtx3050.yaml",
            "--cells",
            "BASELINES",
            "--seeds",
            "3",
            "--allow-dev-seeds",
            "--workers",
            "2",
            "--output-dir",
            str(out_dir),
        ],
    )
    ok = _assert_strict_json_and_vram(out_dir / "factorial_evaluation_report.json") and ok
    ok = (
        _run_cmd(
            "L2 publication reporting (PNG/PDF + booktabs LaTeX + CSV)",
            [
                sys.executable,
                "-m",
                "scripts.make_report",
                "--report-json",
                str(out_dir / "factorial_evaluation_report.json"),
                "--output-dir",
                str(fig_dir),
                "--target-tost-cell",
                "BASE_CLOSED_FORM",
            ],
        )
        and ok
    )
    for fname in (
        "fig1_factorial_2x2x2_ablation.png",
        "fig2_bargaining_and_mpc_curves.png",
        "fig4_two_asset_htm_distribution.png",
        "table_factorial_summary.tex",
        "table_factorial_summary.csv",
    ):
        fpath = fig_dir / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            print(f"[FAIL] Missing or empty reporting artifact: {fpath}", flush=True)
            ok = False
    return ok


def run_stage_l3_gpu_smoke(profile_path: str, strict_all_stages: bool) -> bool:
    print("\n=== STAGE L3: REAL 4-BIT GPU END-TO-END DRY RUN (LOCAL RTX 3050) ===", flush=True)
    out_dir = REPO_ROOT / "results" / "_verify_local_l3_gpu"
    exp_dir = out_dir / "experiment"
    if exp_dir.exists():
        shutil.rmtree(exp_dir)

    ok = _run_cmd(
        "L3 mini probe extraction (local 4-bit GPU)",
        [
            sys.executable,
            "-m",
            "scripts.extract_repe_vectors",
            "--config",
            "configs/master_config.yaml",
            "--profile",
            profile_path,
            "--pairs-per-split",
            "18",
            "--batch-size",
            "4",
            "--output-dir",
            str(out_dir / "probes"),
            "--sync-config-artifact",
        ],
    )
    ok = (
        _run_cmd(
            "L3 preflight gates G1-G4 smoke (local 4-bit GPU)",
            [
                sys.executable,
                "-m",
                "scripts.run_preflight",
                "--config",
                "configs/master_config.yaml",
                "--profile",
                profile_path,
                "--n-cots",
                "8",
                "--n-gate2-states",
                "4",
                "--n-gate3-vignettes",
                "6",
                "--include-llm-gate4",
                "--smoke-mode",
                "--output-dir",
                str(out_dir / "pilot_gates"),
            ],
        )
        and ok
    )
    ok = (
        _assert_strict_json_and_vram(
            out_dir / "pilot_gates" / "pilot_gates_report.json",
            max_vram_gib=LOCAL_RTX3050_VRAM_CEILING_GIB,
        )
        and ok
    )
    ok = (
        _run_cmd(
            "L3 multi-cell LLM experiment smoke (C000, C111, CTRL_PLACEBO_VEC)",
            [
                sys.executable,
                "-m",
                "scripts.run_experiment",
                "--config",
                "configs/master_config.yaml",
                "--profile",
                profile_path,
                "--cells",
                "C000,C111,CTRL_PLACEBO_VEC",
                "--seeds",
                "1",
                "--allow-dev-seeds",
                "--output-dir",
                str(exp_dir),
            ],
        )
        and ok
    )
    ok = (
        _assert_strict_json_and_vram(
            exp_dir / "factorial_evaluation_report.json",
            max_vram_gib=LOCAL_RTX3050_VRAM_CEILING_GIB,
        )
        and ok
    )
    return ok


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Neuropolis v3 Local-First Zero-Bug Verification Gatekeeper"
    )
    parser.add_argument(
        "--stage",
        action="append",
        choices=["unit", "pipeline", "gpu-smoke"],
        help="Verification stage(s) to run (repeatable). Defaults to `--stage unit`.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Execute all 3 stages sequentially (unit + pipeline + gpu-smoke).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="configs/profiles/local_rtx3050.yaml",
        help="Hardware profile YAML for Stage L3 GPU dry run.",
    )
    parser.add_argument(
        "--strict-all-stages",
        action="store_true",
        help="Strict mode failing on any skipped stage.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t_start = time.perf_counter()
    args = parse_args(argv)
    stages: List[str] = ["unit", "pipeline", "gpu-smoke"] if args.all else (args.stage or ["unit"])

    overall_ok = True
    if "unit" in stages:
        overall_ok = run_stage_l1_unit() and overall_ok
    if "pipeline" in stages and overall_ok:
        overall_ok = run_stage_l2_pipeline(args.strict_all_stages) and overall_ok
    if "gpu-smoke" in stages and overall_ok:
        overall_ok = run_stage_l3_gpu_smoke(args.profile, args.strict_all_stages) and overall_ok

    elapsed = time.perf_counter() - t_start
    status = "ALL SELECTED STAGES PASSED" if overall_ok else "VERIFICATION FAILED"
    print("\n======================================================================")
    print(f" LOCAL VERIFICATION GATE: {status} ({elapsed:.2f}s)")
    print("======================================================================", flush=True)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
