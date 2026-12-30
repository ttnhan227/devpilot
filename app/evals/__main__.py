"""CLI entry point for running DevPilot evaluations (python -m app.evals)."""

import argparse
import asyncio
import sys

from app.evals.runner import EvaluationRunner, format_report_json, format_report_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run DevPilot's AI evaluation harness.")
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Run deterministically offline (default) or against the configured live LLM.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output report format (default: markdown).",
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Path to the target workspace root (default: '.').",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional path to a custom JSON evaluation dataset.",
    )
    args = parser.parse_args(argv)

    runner = EvaluationRunner(workspace_root=args.workspace, dataset_path=args.dataset)
    report = asyncio.run(runner.run(mode=args.mode))

    if args.format == "json":
        print(format_report_json(report))
    else:
        print(format_report_markdown(report))

    return 0 if report.pass_rate == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
