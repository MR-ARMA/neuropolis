"""CLI Entrypoint regenerating 300-DPI PNG/PDF figures, LaTeX & CSV summary tables."""

from __future__ import annotations

import argparse
import json
import os
from typing import Sequence

from neuropolis.evaluation.reporting import (
    build_synthetic_pipeline_test_report,
    generate_all_publication_artifacts,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Neuropolis v3 Publication Figure & LaTeX Table Generator"
    )
    parser.add_argument(
        "--report-json",
        type=str,
        default="results/neuropolis_v3/factorial_evaluation_report.json",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/neuropolis_v3/figures",
    )
    parser.add_argument("--target-tost-cell", type=str, default="C111")
    parser.add_argument("--synthetic-pipeline-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.synthetic_pipeline_test:
        report = build_synthetic_pipeline_test_report()
        is_synth = True
    else:
        if not os.path.exists(args.report_json):
            print("RESULTS_STATUS: NOT_EXECUTED")
            print(
                f"No executed report found at '{args.report_json}'. "
                "Run `scripts.run_experiment` first, or pass `--synthetic-pipeline-test`."
            )
            return 0
        with open(args.report_json, "r", encoding="utf-8") as fh:
            report = json.load(fh)
        is_synth = False

    paths = generate_all_publication_artifacts(
        report,
        args.output_dir,
        target_tost_cell=args.target_tost_cell,
        is_synthetic=is_synth,
    )
    print("[REPORTING] Generated publication artifacts:")
    for path in paths:
        print(f"  - {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
