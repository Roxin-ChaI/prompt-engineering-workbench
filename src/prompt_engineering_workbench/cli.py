"""Command-line reporting for existing experiment result files."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from prompt_engineering_workbench.analysis import summarize_experiment_results
from prompt_engineering_workbench.exceptions import (
    PromptEngineeringWorkbenchError,
    ReportRenderingError,
)
from prompt_engineering_workbench.report import (
    render_batch_markdown_report,
    write_markdown_report,
)
from prompt_engineering_workbench.result_reader import load_experiment_results

_INCONSISTENT_ERROR = "Batch report inputs are inconsistent."


def main(argv: Sequence[str] | None = None) -> int:
    """Run the result-reporting command and return its process exit code."""
    parser = _build_parser()
    arguments = parser.parse_args(argv)
    try:
        if not arguments.experiment_id.strip():
            raise ReportRenderingError(_INCONSISTENT_ERROR)
        paths = tuple(Path(value) for value in arguments.results)
        results = load_experiment_results(paths)
        first = results[0]
        summary = summarize_experiment_results(
            experiment_id=arguments.experiment_id,
            variant=first.variant,
            environment=first.environment,
            results=results,
        )
        content = render_batch_markdown_report(summary=summary, results=results)
        output = Path(arguments.output)
        write_markdown_report(output, content)
    except PromptEngineeringWorkbenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Report written: {output}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prompt-engineering-workbench")
    subparsers = parser.add_subparsers(dest="command", required=True)
    report = subparsers.add_parser("report", help="create a Markdown batch report")
    report.add_argument("--experiment-id", required=True)
    report.add_argument(
        "--result",
        dest="results",
        action="append",
        required=True,
        help="path to one result.json; repeat to preserve task order",
    )
    report.add_argument("--output", required=True)
    return parser
