"""Offline filesystem tests for experiment result persistence."""

import builtins
import json
import os
import random
import socket
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from urllib.parse import quote

import pytest

import prompt_engineering_workbench.persistence as persistence_module
from prompt_engineering_workbench.exceptions import (
    PromptEngineeringWorkbenchError,
    ResultArtifactConflictError,
    ResultPersistenceError,
    ResultSerializationError,
    ResultWriteError,
)
from prompt_engineering_workbench.models import (
    ConversationMessage,
    EnvironmentName,
    ExperimentResult,
    ExperimentVariant,
    MessageRole,
    ModelToolCall,
    ToolCallRecord,
    TrajectoryStep,
)
from prompt_engineering_workbench.persistence import (
    ExperimentArtifactPaths,
    ExperimentResultWriter,
    JsonExperimentResultWriter,
)
from tests.fakes.fake_result_writer import FakeExperimentResultWriter

SERIALIZATION_ERROR = "Experiment result could not be serialized."
CONFLICT_ERROR = "Experiment artifacts already exist."
WRITE_ERROR = "Experiment artifacts could not be written."


def make_result(
    *,
    experiment_id: str = "实验 / one",
    steps: list[TrajectoryStep] | None = None,
    metadata: dict[str, object] | None = None,
) -> ExperimentResult:
    """Build a complete result with ordered messages and tool evidence."""
    if steps is None:
        tool_call = ModelToolCall(
            call_id="call-1",
            tool_name="lookup",
            arguments_json='{"query":"航班"}',
        )
        assistant = ConversationMessage(
            role=MessageRole.ASSISTANT,
            reasoning_content="需要查询。",
            tool_calls=[tool_call],
        )
        tool_message = ConversationMessage(
            role=MessageRole.TOOL,
            content='{"answer":"上海"}',
            tool_call_id="call-1",
            name="lookup",
        )
        final = ConversationMessage(
            role=MessageRole.ASSISTANT,
            content="查询完成。",
        )
        record = ToolCallRecord(
            call_id="call-1",
            tool_name="lookup",
            arguments={"query": "航班"},
            result='{"answer":"上海"}',
        )
        steps = [
            TrajectoryStep(
                step_index=0,
                messages=[assistant, tool_message],
                tool_calls=[record],
            ),
            TrajectoryStep(
                step_index=1,
                messages=[final],
                tool_calls=[],
            ),
        ]
    return ExperimentResult(
        experiment_id=experiment_id,
        variant=ExperimentVariant.NO_TOOL_DESC,
        environment=EnvironmentName.AIRLINE,
        task_id="任务-1",
        reward=0.875,
        completed=True,
        steps=steps,
        metadata=metadata
        if metadata is not None
        else {"评估": {"来源": "离线"}, "attempt": 1},
    )


def temporary_entries(output_root: Path) -> list[Path]:
    """Return unpublished temporary entries under a test output root."""
    if not output_root.is_dir():
        return []
    return [
        entry
        for entry in output_root.iterdir()
        if entry.name.startswith(".experiment-")
    ]


def test_artifact_paths_is_frozen_slotted_and_path_only(tmp_path: Path) -> None:
    artifact = ExperimentArtifactPaths(
        directory=tmp_path / "experiment-one",
        result_path=tmp_path / "experiment-one" / "result.json",
        trajectory_path=tmp_path / "experiment-one" / "trajectory.json",
    )

    assert not hasattr(artifact, "__dict__")
    assert set(ExperimentArtifactPaths.__slots__) == {
        "directory",
        "result_path",
        "trajectory_path",
    }
    assert {field.name for field in fields(ExperimentArtifactPaths)} == {
        "directory",
        "result_path",
        "trajectory_path",
    }
    assert all(
        isinstance(value, Path)
        for value in (
            artifact.directory,
            artifact.result_path,
            artifact.trajectory_path,
        )
    )
    assert not hasattr(artifact, "result")
    assert not hasattr(artifact, "content")
    with pytest.raises(FrozenInstanceError):
        artifact.directory = tmp_path


def test_writer_protocol_is_runtime_checkable(tmp_path: Path) -> None:
    artifact = ExperimentArtifactPaths(tmp_path, tmp_path, tmp_path)

    assert isinstance(JsonExperimentResultWriter(tmp_path), ExperimentResultWriter)
    assert isinstance(FakeExperimentResultWriter([artifact]), ExperimentResultWriter)
    assert not isinstance(object(), ExperimentResultWriter)


def test_writer_construction_only_preserves_original_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "not-created"

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"unexpected environment access: {args}, {kwargs}")

    monkeypatch.setattr(os, "getenv", forbidden)
    writer = JsonExperimentResultWriter(output_root)

    assert writer.output_root is output_root
    assert not output_root.exists()


def test_basic_write_returns_final_paths_and_only_two_files(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "nested" / "results"
    result = make_result(experiment_id="run one")
    writer = JsonExperimentResultWriter(output_root)

    artifacts = writer.write(result)

    expected_directory = output_root / "experiment-run%20one"
    assert artifacts == ExperimentArtifactPaths(
        directory=expected_directory,
        result_path=expected_directory / "result.json",
        trajectory_path=expected_directory / "trajectory.json",
    )
    assert artifacts.directory.is_dir()
    assert artifacts.result_path.is_file()
    assert artifacts.trajectory_path.is_file()
    assert {path.name for path in artifacts.directory.iterdir()} == {
        "result.json",
        "trajectory.json",
    }
    assert temporary_entries(output_root) == []


def test_result_json_is_complete_round_trippable_and_unicode(
    tmp_path: Path,
) -> None:
    result = make_result()
    artifacts = JsonExperimentResultWriter(tmp_path).write(result)
    text = artifacts.result_path.read_text(encoding="utf-8")
    payload = json.loads(text)
    restored = ExperimentResult.model_validate_json(text)

    assert restored == result
    assert payload == result.model_dump(mode="json")
    assert set(payload) == {
        "experiment_id",
        "variant",
        "environment",
        "task_id",
        "reward",
        "completed",
        "steps",
        "metadata",
    }
    assert payload["experiment_id"] == "实验 / one"
    assert payload["variant"] == "no_tool_desc"
    assert payload["environment"] == "airline"
    assert payload["task_id"] == "任务-1"
    assert payload["reward"] == 0.875
    assert payload["completed"] is True
    assert payload["metadata"] == {"评估": {"来源": "离线"}, "attempt": 1}
    assert "实验" in text
    assert "\\u5b9e\\u9a8c" not in text


def test_trajectory_json_has_only_identity_and_ordered_steps(
    tmp_path: Path,
) -> None:
    result = make_result()
    artifacts = JsonExperimentResultWriter(tmp_path).write(result)
    payload = json.loads(artifacts.trajectory_path.read_text(encoding="utf-8"))

    assert set(payload) == {
        "experiment_id",
        "task_id",
        "variant",
        "environment",
        "step_count",
        "steps",
    }
    assert payload["experiment_id"] == result.experiment_id
    assert payload["task_id"] == result.task_id
    assert payload["variant"] == result.variant.value
    assert payload["environment"] == result.environment.value
    assert payload["step_count"] == 2
    assert payload["steps"] == [step.model_dump(mode="json") for step in result.steps]
    first_step = payload["steps"][0]
    assert [message["role"] for message in first_step["messages"]] == [
        "assistant",
        "tool",
    ]
    assert first_step["messages"][0]["reasoning_content"] == "需要查询。"
    assert first_step["messages"][0]["tool_calls"][0]["tool_name"] == "lookup"
    assert first_step["messages"][1]["tool_call_id"] == "call-1"
    assert first_step["tool_calls"][0]["arguments"] == {"query": "航班"}
    assert "reward" not in payload
    assert "completed" not in payload
    assert "metadata" not in payload
    assert str(tmp_path) not in json.dumps(payload, ensure_ascii=False)


@pytest.mark.parametrize("filename", ["result.json", "trajectory.json"])
def test_json_format_is_deterministic_utf8_and_platform_neutral(
    tmp_path: Path,
    filename: str,
) -> None:
    artifacts = JsonExperimentResultWriter(tmp_path).write(make_result())
    path = artifacts.directory / filename
    raw = path.read_bytes()
    text = raw.decode("utf-8")

    assert not raw.startswith(b"\xef\xbb\xbf")
    assert text.endswith("\n")
    assert "\r" not in text
    assert '\n  "' in text
    assert "实验" in text
    assert "NaN" not in text
    assert "Infinity" not in text
    assert (
        text
        == json.dumps(
            json.loads(text),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def test_same_result_has_byte_identical_artifacts_in_different_roots(
    tmp_path: Path,
) -> None:
    result = make_result()
    first = JsonExperimentResultWriter(tmp_path / "first").write(result)
    second = JsonExperimentResultWriter(tmp_path / "second").write(result)

    assert first.result_path.read_bytes() == second.result_path.read_bytes()
    assert first.trajectory_path.read_bytes() == second.trajectory_path.read_bytes()


@pytest.mark.parametrize(
    "experiment_id",
    [
        "ordinary",
        "space value",
        "path/segment",
        r"path\segment",
        ".",
        "..",
        "实验编号",
    ],
)
def test_experiment_id_maps_to_safe_deterministic_directory(
    tmp_path: Path,
    experiment_id: str,
) -> None:
    output_root = tmp_path / "results"
    artifacts = JsonExperimentResultWriter(output_root).write(
        make_result(experiment_id=experiment_id)
    )
    expected_name = f"experiment-{quote(experiment_id, safe='')}"

    assert artifacts.directory == output_root / expected_name
    assert artifacts.directory.parent == output_root
    assert artifacts.directory.name.startswith("experiment-")
    assert "/" not in artifacts.directory.name
    assert "\\" not in artifacts.directory.name
    assert artifacts.result_path.parent == output_root / expected_name
    assert artifacts.trajectory_path.parent == output_root / expected_name
    assert len(list(output_root.iterdir())) == 1


def test_relative_output_root_preserves_relative_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    output_root = Path("relative-results")

    artifacts = JsonExperimentResultWriter(output_root).write(
        make_result(experiment_id="relative")
    )

    assert artifacts.directory == Path("relative-results/experiment-relative")
    assert not artifacts.directory.is_absolute()


def test_second_write_conflicts_without_changing_artifacts(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "results"
    writer = JsonExperimentResultWriter(output_root)
    result = make_result(experiment_id="same")
    first = writer.write(result)
    before = {path.name: path.read_bytes() for path in first.directory.iterdir()}

    with pytest.raises(ResultArtifactConflictError) as captured:
        writer.write(result)

    assert str(captured.value) == CONFLICT_ERROR
    assert {
        path.name: path.read_bytes() for path in first.directory.iterdir()
    } == before
    assert {path.name for path in output_root.iterdir()} == {"experiment-same"}
    assert temporary_entries(output_root) == []


def test_output_root_file_is_not_deleted_or_replaced(tmp_path: Path) -> None:
    output_root = tmp_path / "results"
    output_root.write_text("keep me", encoding="utf-8")

    with pytest.raises(ResultWriteError) as captured:
        JsonExperimentResultWriter(output_root).write(make_result())

    assert str(captured.value) == WRITE_ERROR
    assert isinstance(captured.value.__cause__, OSError)
    assert output_root.read_text(encoding="utf-8") == "keep me"
    assert set(tmp_path.iterdir()) == {output_root}
    assert "实验 / one" not in str(captured.value)


class Unserializable:
    """Metadata value that rejects serialization without string fallback."""

    def __str__(self) -> str:
        raise AssertionError("str fallback must not be used")


@pytest.mark.parametrize(
    "invalid",
    [
        Unserializable(),
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_serialization_failure_precedes_io_and_preserves_input(
    tmp_path: Path,
    invalid: object,
) -> None:
    output_root = tmp_path / "not-created"
    result = make_result(metadata={"invalid": invalid})
    metadata_before = dict(result.metadata)

    with pytest.raises(ResultSerializationError) as captured:
        JsonExperimentResultWriter(output_root).write(result)

    assert str(captured.value) == SERIALIZATION_ERROR
    assert captured.value.__cause__ is not None
    assert "invalid" not in str(captured.value)
    assert not output_root.exists()
    assert result.metadata == metadata_before


@pytest.mark.parametrize("failing_filename", ["result.json", "trajectory.json"])
def test_file_write_failure_cleans_temporary_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_filename: str,
) -> None:
    output_root = tmp_path / "results"
    preserved = output_root / "experiment-existing"
    preserved.mkdir(parents=True)
    marker = preserved / "result.json"
    marker.write_text("preserved", encoding="utf-8")
    original_write = persistence_module._write_text

    def fail_selected(path: Path, content: str) -> None:
        if path.name == failing_filename:
            raise OSError("SENSITIVE WRITE FAILURE")
        original_write(path, content)

    monkeypatch.setattr(persistence_module, "_write_text", fail_selected)

    with pytest.raises(ResultWriteError) as captured:
        JsonExperimentResultWriter(output_root).write(make_result(experiment_id="new"))

    assert str(captured.value) == WRITE_ERROR
    assert isinstance(captured.value.__cause__, OSError)
    assert "SENSITIVE WRITE FAILURE" not in str(captured.value)
    assert not (output_root / "experiment-new").exists()
    assert marker.read_text(encoding="utf-8") == "preserved"
    assert temporary_entries(output_root) == []


def test_final_directory_is_invisible_until_both_files_are_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "results"
    final_directory = output_root / "experiment-atomic"
    calls: list[str] = []
    original_write = persistence_module._write_text

    def observe(path: Path, content: str) -> None:
        assert not final_directory.exists()
        calls.append(path.name)
        original_write(path, content)

    monkeypatch.setattr(persistence_module, "_write_text", observe)

    artifacts = JsonExperimentResultWriter(output_root).write(
        make_result(experiment_id="atomic")
    )

    assert calls == ["result.json", "trajectory.json"]
    assert artifacts.directory == final_directory
    assert final_directory.is_dir()


def test_publish_failure_cleans_temporary_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "results"
    original_rename = Path.rename

    def fail_publish(self: Path, target: Path) -> Path:
        if self.name.startswith(".experiment-"):
            raise OSError("SENSITIVE PUBLISH FAILURE")
        return original_rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_publish)

    with pytest.raises(ResultWriteError) as captured:
        JsonExperimentResultWriter(output_root).write(
            make_result(experiment_id="publish")
        )

    assert str(captured.value) == WRITE_ERROR
    assert isinstance(captured.value.__cause__, OSError)
    assert not (output_root / "experiment-publish").exists()
    assert temporary_entries(output_root) == []


def test_publish_race_becomes_conflict_without_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "results"

    def competing_publish(self: Path, target: Path) -> Path:
        target.mkdir()
        (target / "winner").write_text("keep", encoding="utf-8")
        raise FileExistsError("competing writer won")

    monkeypatch.setattr(Path, "rename", competing_publish)

    with pytest.raises(ResultArtifactConflictError) as captured:
        JsonExperimentResultWriter(output_root).write(make_result(experiment_id="race"))

    final_directory = output_root / "experiment-race"
    assert str(captured.value) == CONFLICT_ERROR
    assert (final_directory / "winner").read_text(encoding="utf-8") == "keep"
    assert set(path.name for path in final_directory.iterdir()) == {"winner"}
    assert temporary_entries(output_root) == []


@pytest.mark.parametrize("error", [KeyboardInterrupt("stop"), SystemExit("stop")])
def test_base_exceptions_propagate_and_temporary_directory_is_cleaned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    output_root = tmp_path / "results"

    def interrupt(path: Path, content: str) -> None:
        raise error

    monkeypatch.setattr(persistence_module, "_write_text", interrupt)

    with pytest.raises(type(error)) as captured:
        JsonExperimentResultWriter(output_root).write(make_result())

    assert captured.value is error
    assert temporary_entries(output_root) == []


def test_empty_trajectory_writes_valid_empty_arrays(tmp_path: Path) -> None:
    result = make_result(steps=[])

    artifacts = JsonExperimentResultWriter(tmp_path).write(result)
    result_payload = json.loads(artifacts.result_path.read_text(encoding="utf-8"))
    trajectory_payload = json.loads(
        artifacts.trajectory_path.read_text(encoding="utf-8")
    )

    assert result_payload["steps"] == []
    assert trajectory_payload["step_count"] == 0
    assert trajectory_payload["steps"] == []


def test_write_does_not_modify_or_cache_result(tmp_path: Path) -> None:
    result = make_result()
    before = result.model_dump(mode="python")
    step_objects = tuple(result.steps)
    message_objects = tuple(
        message for step in result.steps for message in step.messages
    )
    record_objects = tuple(
        record for step in result.steps for record in step.tool_calls
    )
    writer = JsonExperimentResultWriter(tmp_path)

    writer.write(result)

    assert result.model_dump(mode="python") == before
    assert all(
        current is original
        for current, original in zip(result.steps, step_objects, strict=True)
    )
    assert all(
        current is original
        for current, original in zip(
            (message for step in result.steps for message in step.messages),
            message_objects,
            strict=True,
        )
    )
    assert all(
        current is original
        for current, original in zip(
            (record for step in result.steps for record in step.tool_calls),
            record_objects,
            strict=True,
        )
    )
    assert not hasattr(writer, "_result")
    assert not hasattr(writer, "_payload")


def test_fake_writer_queue_identity_snapshot_and_exhaustion(
    tmp_path: Path,
) -> None:
    first = ExperimentArtifactPaths(
        tmp_path / "first",
        tmp_path / "first" / "result.json",
        tmp_path / "first" / "trajectory.json",
    )
    second = ExperimentArtifactPaths(
        tmp_path / "second",
        tmp_path / "second" / "result.json",
        tmp_path / "second" / "trajectory.json",
    )
    configured = [first, second]
    writer = FakeExperimentResultWriter(configured)
    configured.clear()
    result = make_result()
    before = result.model_dump(mode="python")

    returned_first = writer.write(result)
    returned_second = writer.write(result)

    assert returned_first is first
    assert returned_second is second
    assert writer.calls == [result, result]
    assert writer.calls[0] is result
    assert result.model_dump(mode="python") == before
    assert writer.remaining_artifact_count == 0
    assert not first.directory.exists()
    with pytest.raises(
        AssertionError,
        match="FakeExperimentResultWriter has no artifacts remaining",
    ):
        writer.write(result)


def test_fake_writer_propagates_persistence_error(tmp_path: Path) -> None:
    error = ResultWriteError("configured")
    artifact = ExperimentArtifactPaths(tmp_path, tmp_path, tmp_path)
    writer = FakeExperimentResultWriter([artifact], error=error)
    result = make_result()

    with pytest.raises(ResultWriteError) as captured:
        writer.write(result)

    assert captured.value is error
    assert writer.calls == [result]
    assert writer.calls[0] is result
    assert writer.remaining_artifact_count == 1


def test_fake_writer_has_no_external_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = ExperimentArtifactPaths(
        tmp_path / "absent",
        tmp_path / "absent" / "result.json",
        tmp_path / "absent" / "trajectory.json",
    )
    writer = FakeExperimentResultWriter([artifact])

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    assert writer.write(make_result()) is artifact
    assert not artifact.directory.exists()


def test_persistence_exceptions_extend_application_error() -> None:
    assert issubclass(ResultPersistenceError, PromptEngineeringWorkbenchError)
    assert issubclass(ResultSerializationError, ResultPersistenceError)
    assert issubclass(ResultArtifactConflictError, ResultPersistenceError)
    assert issubclass(ResultWriteError, ResultPersistenceError)


def test_writer_does_not_modify_global_random_state(tmp_path: Path) -> None:
    state_before = random.getstate()

    JsonExperimentResultWriter(tmp_path).write(make_result())

    assert random.getstate() == state_before
