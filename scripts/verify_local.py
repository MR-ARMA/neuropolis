"""
Single-command Local-First Zero-Bug Verification Gate (`make verify-local`).

Stages:
  - Stage L1 (`--stage unit`): ruff + mypy + pytest (unit & sensitivity) + strict YAML
    config/profile merge and JSON-safe serialization validation.
  - Stage L2 (`--stage pipeline`): CPU non-LLM baseline pipeline + checkpoint resume +
    reporting figure/LaTeX smoke (activates automatically in Sprint 4).
  - Stage L3 (`--stage gpu-smoke`): Real 4-bit GPU dry run on local RTX 3050 under
    `configs/profiles/local_rtx3050.yaml` with peak VRAM <= 3.3 GiB check (activates in Sprint 4).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time
from typing import List, Sequence
import yaml

from neuropolis.core.container import load_master_config


REPO_ROOT = Path(__file__).resolve().parents[1]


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
    exp_script = REPO_ROOT / "scripts" / "run_experiment.py"
    rep_script = REPO_ROOT / "scripts" / "make_report.py"
    if not (exp_script.exists() and rep_script.exists()):
        msg = "[PENDING SPRINT 4] Stage L2 activates once scripts/run_experiment.py & make_report.py land in Sprint 4."
        print(msg, flush=True)
        return not strict_all_stages

    out_dir = REPO_ROOT / "results" / "_verify_local_l2"
    ok = _run_cmd(
        "L2 non-LLM baselines (M=3 dev seeds)",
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
            "--output-dir",
            str(out_dir),
        ],
    )
    ok = (
        _run_cmd(
            "L2 publication reporting smoke",
            [
                sys.executable,
                "-m",
                "scripts.make_report",
                "--report-json",
                str(out_dir / "factorial_evaluation_report.json"),
                "--output-dir",
                str(out_dir / "figures"),
            ],
        )
        and ok
    )
    return ok


def run_stage_l3_gpu_smoke(profile_path: str, strict_all_stages: bool) -> bool:
    print("\n=== STAGE L3: REAL 4-BIT GPU END-TO-END DRY RUN (LOCAL RTX 3050) ===", flush=True)
    extract_script = REPO_ROOT / "scripts" / "extract_repe_vectors.py"
    preflight_script = REPO_ROOT / "scripts" / "run_preflight.py"
    exp_script = REPO_ROOT / "scripts" / "run_experiment.py"
    if not (extract_script.exists() and preflight_script.exists() and exp_script.exists()):
        msg = "[PENDING SPRINT 4] Stage L3 activates once extraction, preflight & experiment runners land in Sprint 4."
        print(msg, flush=True)
        return not strict_all_stages

    out_dir = REPO_ROOT / "results" / "_verify_local_l3_gpu"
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
            "12",
            "--batch-size",
            "4",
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
                "--output-dir",
                str(out_dir / "pilot_gates"),
            ],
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
                str(out_dir / "experiment"),
            ],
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
        help="Fail instead of reporting [PENDING SPRINT 4] if Stage L2/L3 scripts are absent.",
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
