"""Offline tests for persisted result loading."""

import json
from pathlib import Path

import pytest

from prompt_engineering_workbench.exceptions import (
    ResultArtifactNotFoundError,
    ResultDeserializationError,
    ResultReadError,
)
from prompt_engineering_workbench.models import (
    EnvironmentName,
    ExperimentResult,
    ExperimentVariant,
)
from prompt_engineering_workbench.result_reader import (
    load_experiment_result,
    load_experiment_results,
)


def make_result(task_id: str = "任务-1") -> ExperimentResult:
    return ExperimentResult(
        experiment_id=f"child::{task_id}",
        variant=ExperimentVariant.BASELINE,
        environment=EnvironmentName.AIRLINE,
        task_id=task_id,
        reward=1.25,
        completed=True,
        steps=[
            {
                "step_index": 0,
                "messages": [{"role": "user", "content": "第一步"}],
                "tool_calls": [],
            },
            {
                "step_index": 1,
                "messages": [{"role": "assistant", "content": "第二步"}],
                "tool_calls": [],
            },
        ],
        metadata={"来源": "离线"},
    )


def write_result(path: Path, result: ExperimentResult) -> None:
    path.write_text(result.model_dump_json(), encoding="utf-8")


def test_load_valid_result_preserves_fields_and_does_not_read_trajectory(
    tmp_path: Path,
) -> None:
    path = tmp_path / "result.json"
    result = make_result()
    write_result(path, result)
    before = path.read_bytes()
    (tmp_path / "trajectory.json").write_text("invalid", encoding="utf-8")

    loaded = load_experiment_result(path)

    assert loaded == result
    assert isinstance(loaded, ExperimentResult)
    assert [step.step_index for step in loaded.steps] == [0, 1]
    assert loaded.metadata == {"来源": "离线"}
    assert path.read_bytes() == before


@pytest.mark.parametrize("case", ["missing", "directory"])
def test_unavailable_path_is_not_found(tmp_path: Path, case: str) -> None:
    path = tmp_path / "missing"
    if case == "directory":
        path.mkdir()
    with pytest.raises(ResultArtifactNotFoundError) as captured:
        load_experiment_result(path)
    assert str(captured.value) == "Experiment result file was not found."


def test_non_utf8_is_read_error(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    path.write_bytes(bytes([255, 254]))
    with pytest.raises(ResultReadError) as captured:
        load_experiment_result(path)
    assert str(captured.value) == "Experiment result file could not be read."
    assert captured.value.__cause__ is not None


@pytest.mark.parametrize(
    "payload",
    [
        "{invalid",
        "[]",
        "{}",
        '{"unexpected":true}',
        json.dumps({**make_result().model_dump(mode="json"), "variant": "bad"}),
        json.dumps({**make_result().model_dump(mode="json"), "reward": "bad"}),
        json.dumps({**make_result().model_dump(mode="json"), "steps": [{}]}),
    ],
)
def test_invalid_payload_is_deserialization_error(
    tmp_path: Path,
    payload: str,
) -> None:
    path = tmp_path / "result.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ResultDeserializationError) as captured:
        load_experiment_result(path)
    assert str(captured.value) == "Experiment result file is invalid."
    assert captured.value.__cause__ is not None
    assert payload not in str(captured.value)


def test_multiple_results_preserve_order_and_duplicates(tmp_path: Path) -> None:
    first = tmp_path / "z.json"
    second = tmp_path / "a.json"
    write_result(first, make_result("first"))
    write_result(second, make_result("second"))

    loaded = load_experiment_results((first, second, first))

    assert [result.task_id for result in loaded] == ["first", "second", "first"]


def test_multiple_results_stop_at_first_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prompt_engineering_workbench.result_reader as reader

    paths = tuple(tmp_path / name for name in ("first", "broken", "unread"))
    calls: list[Path] = []

    def fake_load(path: Path) -> ExperimentResult:
        calls.append(path)
        if path == paths[1]:
            raise ResultReadError("stop")
        return make_result(path.name)

    monkeypatch.setattr(reader, "load_experiment_result", fake_load)
    with pytest.raises(ResultReadError):
        reader.load_experiment_results(paths)
    assert calls == list(paths[:2])


def test_empty_paths_are_rejected() -> None:
    with pytest.raises(ResultReadError) as captured:
        load_experiment_results(())
    assert str(captured.value) == "At least one experiment result file is required."
