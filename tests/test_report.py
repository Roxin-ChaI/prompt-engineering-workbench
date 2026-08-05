"""Tests for deterministic Markdown reports."""

from pathlib import Path

import pytest

from prompt_engineering_workbench.analysis import (
    BatchExperimentSummary,
    summarize_experiment_results,
)
from prompt_engineering_workbench.exceptions import (
    ReportArtifactConflictError,
    ReportRenderingError,
    ReportWriteError,
)
from prompt_engineering_workbench.models import (
    EnvironmentName,
    ExperimentResult,
    ExperimentVariant,
)
from prompt_engineering_workbench.report import (
    render_batch_markdown_report,
    write_markdown_report,
)


def make_result(task_id: str, reward: float, completed: bool) -> ExperimentResult:
    return ExperimentResult(
        experiment_id=f"child::{task_id}",
        variant=ExperimentVariant.BASELINE,
        environment=EnvironmentName.AIRLINE,
        task_id=task_id,
        reward=reward,
        completed=completed,
        steps=[],
        metadata={"SECRET_METADATA": "hidden"},
    )


def make_summary(
    results: tuple[ExperimentResult, ...],
    experiment_id: str = "batch-id",
) -> BatchExperimentSummary:
    return summarize_experiment_results(
        experiment_id=experiment_id,
        variant=ExperimentVariant.BASELINE,
        environment=EnvironmentName.AIRLINE,
        results=results,
    )


def test_report_structure_order_numbers_and_escaping() -> None:
    results = (
        make_result("first|row", -1.25, True),
        make_result("second\\line\nnext", 4.0, False),
    )
    summary = make_summary(results)

    report = render_batch_markdown_report(summary=summary, results=results)

    assert report.startswith("# Prompt Engineering Workbench Report\n")
    assert "## Experiment\n" in report
    assert "## Summary\n" in report
    assert "## Task Results\n" in report
    assert "| Task count | 2 |" in report
    assert "| Completion rate | 0.5 |" in report
    assert "| Reward total | 2.75 |" in report
    assert "| 1 | first\\|row | -1.25 | yes |" in report
    assert "| 2 | second\\\\line<br>next | 4.0 | no |" in report
    assert report.endswith("\n")
    assert not report.endswith("\n\n")
    assert "SECRET_METADATA" not in report
    assert render_batch_markdown_report(summary=summary, results=results) == report


def test_inline_code_uses_longer_fence_for_backticks() -> None:
    marker = chr(96)
    results = (make_result("one", 1.0, True),)
    report = render_batch_markdown_report(
        summary=make_summary(results, f"batch{marker}id"),
        results=results,
    )
    assert f"{marker * 2}batch{marker}id{marker * 2}" in report


@pytest.mark.parametrize(
    "case",
    ["empty", "count", "variant", "environment", "duplicate", "stats"],
)
def test_inconsistent_inputs_use_stable_rendering_error(case: str) -> None:
    results = (make_result("one", 1.0, True), make_result("two", 2.0, False))
    summary = make_summary(results)
    supplied = results
    if case == "empty":
        supplied = ()
    elif case == "count":
        supplied = results[:1]
    elif case == "variant":
        supplied = (
            ExperimentResult(
                **{
                    **results[0].model_dump(),
                    "variant": ExperimentVariant.TONE_CASUAL,
                }
            ),
            results[1],
        )
    elif case == "environment":
        supplied = (
            ExperimentResult(
                **{
                    **results[0].model_dump(),
                    "environment": EnvironmentName.RETAIL,
                }
            ),
            results[1],
        )
    elif case == "duplicate":
        supplied = (results[0], make_result("one", 2.0, False))
    else:
        summary = BatchExperimentSummary(
            experiment_id=summary.experiment_id,
            variant=summary.variant,
            environment=summary.environment,
            task_count=summary.task_count,
            completed_count=summary.completed_count,
            completion_rate=summary.completion_rate,
            reward_total=summary.reward_total + 1,
            reward_mean=summary.reward_mean,
            reward_min=summary.reward_min,
            reward_max=summary.reward_max,
        )
    with pytest.raises(ReportRenderingError) as captured:
        render_batch_markdown_report(summary=summary, results=supplied)
    assert str(captured.value) == "Batch report inputs are inconsistent."


def test_write_report_creates_parent_utf8_lf_and_returns_path(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "报告.md"
    content = "# 报告\n"
    assert write_markdown_report(path, content) is path
    assert path.read_bytes() == content.encode("utf-8")
    assert not path.read_bytes().startswith(bytes([239, 187, 191]))


@pytest.mark.parametrize("directory", [False, True])
def test_existing_path_conflicts_without_overwrite(
    tmp_path: Path,
    directory: bool,
) -> None:
    path = tmp_path / "report"
    if directory:
        path.mkdir()
    else:
        path.write_text("preserved", encoding="utf-8")
    with pytest.raises(ReportArtifactConflictError):
        write_markdown_report(path, "# New\n")
    if not directory:
        assert path.read_text(encoding="utf-8") == "preserved"


@pytest.mark.parametrize("content", ["", "missing newline", b"bytes\n"])
def test_invalid_content_is_rejected(tmp_path: Path, content: object) -> None:
    with pytest.raises(ReportRenderingError):
        write_markdown_report(tmp_path / "report.md", content)


def test_write_error_is_stable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_open(*args: object, **kwargs: object) -> None:
        raise OSError("sensitive")

    monkeypatch.setattr(Path, "open", fail_open)
    with pytest.raises(ReportWriteError) as captured:
        write_markdown_report(tmp_path / "report.md", "# Report\n")
    assert str(captured.value) == "Report artifact could not be written."
    assert captured.value.__cause__ is not None


def test_parent_creation_error_is_write_error(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    parent.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ReportWriteError):
        write_markdown_report(parent / "report.md", "# Report\n")


def test_partial_write_is_cleaned_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "partial.md"
    original_open = Path.open

    class PartialWriter:
        def __enter__(self) -> "PartialWriter":
            self.stream = original_open(path, "x", encoding="utf-8", newline="\n")
            return self

        def write(self, content: str) -> None:
            self.stream.write(content[:2])
            self.stream.flush()
            raise OSError("interrupted")

        def __exit__(self, *args: object) -> None:
            self.stream.close()

    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: PartialWriter())
    with pytest.raises(ReportWriteError):
        write_markdown_report(path, "# Report\n")
    assert not path.exists()


def test_write_does_not_resolve_or_modify_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = "# 报告\n"
    monkeypatch.setattr(
        Path,
        "resolve",
        lambda self: pytest.fail("resolve must not be called"),
    )
    path = tmp_path / "report.md"
    assert write_markdown_report(path, content) == path
    assert content == "# 报告\n"
