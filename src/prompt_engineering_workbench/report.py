"""Deterministic Markdown rendering and exclusive report writing."""

from pathlib import Path

from prompt_engineering_workbench.analysis import (
    BatchExperimentSummary,
    summarize_experiment_results,
)
from prompt_engineering_workbench.exceptions import (
    BatchAnalysisError,
    ReportArtifactConflictError,
    ReportRenderingError,
    ReportWriteError,
)
from prompt_engineering_workbench.models import ExperimentResult

_INCONSISTENT_ERROR = "Batch report inputs are inconsistent."
_CONFLICT_ERROR = "Report artifact already exists."
_WRITE_ERROR = "Report artifact could not be written."


def render_batch_markdown_report(
    *,
    summary: BatchExperimentSummary,
    results: tuple[ExperimentResult, ...],
) -> str:
    """Render one validated batch summary and ordered task table."""
    try:
        recalculated = summarize_experiment_results(
            experiment_id=summary.experiment_id,
            variant=summary.variant,
            environment=summary.environment,
            results=results,
        )
    except BatchAnalysisError as error:
        raise ReportRenderingError(_INCONSISTENT_ERROR) from error
    if recalculated != summary:
        raise ReportRenderingError(_INCONSISTENT_ERROR)

    lines = [
        "# Prompt Engineering Workbench Report",
        "",
        "## Experiment",
        "",
        f"- Experiment ID: {_inline_code(summary.experiment_id)}",
        f"- Variant: {_inline_code(summary.variant.value)}",
        f"- Environment: {_inline_code(summary.environment.value)}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Task count | {summary.task_count} |",
        f"| Completed count | {summary.completed_count} |",
        f"| Incomplete count | {summary.incomplete_count} |",
        f"| Completion rate | {summary.completion_rate} |",
        f"| Reward total | {summary.reward_total} |",
        f"| Reward mean | {summary.reward_mean} |",
        f"| Reward minimum | {summary.reward_min} |",
        f"| Reward maximum | {summary.reward_max} |",
        "",
        "## Task Results",
        "",
        "| # | Task ID | Reward | Completed |",
        "|---:|---|---:|:---:|",
    ]
    lines.extend(
        f"| {index} | {_escape_markdown(result.task_id)} | "
        f"{result.reward} | {'yes' if result.completed else 'no'} |"
        for index, result in enumerate(results, start=1)
    )
    return "\n".join(lines) + "\n"


def write_markdown_report(path: Path, content: str) -> Path:
    """Write a new UTF-8 LF report without replacing an existing path."""
    if not isinstance(content, str) or not content or not content.endswith("\n"):
        raise ReportRenderingError(_INCONSISTENT_ERROR)
    if path.exists():
        raise ReportArtifactConflictError(_CONFLICT_ERROR)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ReportWriteError(_WRITE_ERROR) from error

    created = False
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            created = True
            stream.write(content)
    except FileExistsError as error:
        raise ReportArtifactConflictError(_CONFLICT_ERROR) from error
    except OSError as error:
        if created:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                raise ReportWriteError(_WRITE_ERROR) from error
        raise ReportWriteError(_WRITE_ERROR) from error
    return path


def _escape_markdown(value: str) -> str:
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def _inline_code(value: str) -> str:
    escaped = _escape_markdown(value)
    longest = 0
    current = 0
    for character in escaped:
        if character == "`":
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    fence = "`" * (longest + 1)
    if escaped.startswith("`") or escaped.endswith("`"):
        escaped = f" {escaped} "
    return f"{fence}{escaped}{fence}"
