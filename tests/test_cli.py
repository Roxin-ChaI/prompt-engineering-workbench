"""Offline tests for the argparse result-reporting CLI."""

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from prompt_engineering_workbench.cli import main
from prompt_engineering_workbench.models import (
    EnvironmentName,
    ExperimentResult,
    ExperimentVariant,
)


def write_result(
    path: Path,
    task_id: str,
    reward: float,
    *,
    variant: ExperimentVariant = ExperimentVariant.BASELINE,
    environment: EnvironmentName = EnvironmentName.AIRLINE,
) -> None:
    result = ExperimentResult(
        experiment_id=f"child::{task_id}",
        variant=variant,
        environment=environment,
        task_id=task_id,
        reward=reward,
        completed=reward > 0,
        steps=[],
    )
    path.write_text(result.model_dump_json(), encoding="utf-8")


@pytest.mark.parametrize("argv", [["--help"], ["report", "--help"]])
def test_help_exits_zero(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as captured:
        main(argv)
    assert captured.value.code == 0


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["unknown"],
        ["report", "--result", "x", "--output", "y"],
        ["report", "--experiment-id", "x", "--output", "y"],
        ["report", "--experiment-id", "x", "--result", "y"],
        ["report", "--experiment-id", "x", "--result", "y", "--output", "z", "--bad"],
    ],
)
def test_parser_errors_exit_two(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as captured:
        main(argv)
    assert captured.value.code == 2


def test_cli_writes_ordered_report_and_success_message(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    output = tmp_path / "reports" / "batch.md"
    write_result(first, "first", 2.0)
    write_result(second, "second", -1.0)
    before = (first.read_bytes(), second.read_bytes())
    code = main(
        [
            "report",
            "--experiment-id",
            "batch-001",
            "--result",
            str(first),
            "--result",
            str(second),
            "--output",
            str(output),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == f"Report written: {output}\n"
    assert captured.err == ""
    report = output.read_text(encoding="utf-8")
    assert "batch-001" in report
    assert report.index("| 1 | first") < report.index("| 2 | second")
    assert (first.read_bytes(), second.read_bytes()) == before


def test_cli_uses_first_result_contract_and_existing_summarizer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prompt_engineering_workbench.cli as cli

    result = tmp_path / "result.json"
    output = tmp_path / "report.md"
    write_result(
        result,
        "one",
        1.0,
        variant=ExperimentVariant.TONE_CASUAL,
        environment=EnvironmentName.RETAIL,
    )
    original = cli.summarize_experiment_results
    calls: list[tuple[ExperimentVariant, EnvironmentName]] = []

    def spy(**kwargs: object):
        calls.append((kwargs["variant"], kwargs["environment"]))
        return original(**kwargs)

    monkeypatch.setattr(cli, "summarize_experiment_results", spy)
    assert (
        cli.main(
            [
                "report",
                "--experiment-id",
                "batch",
                "--result",
                str(result),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert calls == [(ExperimentVariant.TONE_CASUAL, EnvironmentName.RETAIL)]
    report = output.read_text(encoding="utf-8")
    assert "`tone_casual`" in report
    assert "`retail`" in report


@pytest.mark.parametrize(
    "case",
    ["blank", "missing", "invalid", "variant", "environment", "conflict"],
)
def test_business_errors_return_one_without_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    result = tmp_path / "result.json"
    output = tmp_path / "report.md"
    experiment_id = "batch"
    write_result(result, "one", 1.0)
    if case == "blank":
        experiment_id = " "
    elif case == "missing":
        result = tmp_path / "missing.json"
    elif case == "invalid":
        result.write_text("{invalid", encoding="utf-8")
    elif case in {"variant", "environment"}:
        second = tmp_path / "second.json"
        write_result(
            second,
            "two",
            2.0,
            variant=(
                ExperimentVariant.TONE_CASUAL
                if case == "variant"
                else ExperimentVariant.BASELINE
            ),
            environment=(
                EnvironmentName.RETAIL
                if case == "environment"
                else EnvironmentName.AIRLINE
            ),
        )
    else:
        output.write_text("preserved", encoding="utf-8")
    argv = ["report", "--experiment-id", experiment_id, "--result", str(result)]
    if case in {"variant", "environment"}:
        argv.extend(["--result", str(second)])
    argv.extend(["--output", str(output)])
    code = main(argv)
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "Traceback" not in captured.err
    if case == "conflict":
        assert output.read_text(encoding="utf-8") == "preserved"


def test_pyproject_console_script_is_exact() -> None:
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["prompt-engineering-workbench"] == (
        "prompt_engineering_workbench.cli:main"
    )
    assert data["project"]["version"] == "0.1.0"
    assert data["project"]["dependencies"] == [
        "pydantic>=2,<3",
        "openai>=1,<3",
    ]


def test_module_entry_help_is_available() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "prompt_engineering_workbench", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "report" in completed.stdout
    assert completed.stderr == ""
