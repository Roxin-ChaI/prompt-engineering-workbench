"""Deterministic local persistence for experiment result artifacts."""

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable
from urllib.parse import quote

from prompt_engineering_workbench.exceptions import (
    ResultArtifactConflictError,
    ResultSerializationError,
    ResultWriteError,
)
from prompt_engineering_workbench.models import ExperimentResult

_SERIALIZATION_ERROR = "Experiment result could not be serialized."
_CONFLICT_ERROR = "Experiment artifacts already exist."
_WRITE_ERROR = "Experiment artifacts could not be written."
_RESULT_FILENAME = "result.json"
_TRAJECTORY_FILENAME = "trajectory.json"


@dataclass(frozen=True, slots=True)
class ExperimentArtifactPaths:
    """Final paths published for one experiment result."""

    directory: Path
    result_path: Path
    trajectory_path: Path


@runtime_checkable
class ExperimentResultWriter(Protocol):
    """Persist one experiment result and return its final artifact paths."""

    def write(self, result: ExperimentResult) -> ExperimentArtifactPaths:
        """Write one result without replacing existing artifacts."""
        ...


class JsonExperimentResultWriter:
    """Publish deterministic JSON artifacts beneath one output root."""

    def __init__(self, output_root: Path) -> None:
        self._output_root = output_root

    @property
    def output_root(self) -> Path:
        """Return the configured output root without resolving it."""
        return self._output_root

    def write(self, result: ExperimentResult) -> ExperimentArtifactPaths:
        """Serialize and atomically publish one experiment artifact directory."""
        encoded_experiment_id = quote(result.experiment_id, safe="")
        final_directory = self._output_root / (f"experiment-{encoded_experiment_id}")
        temporary_directory: Path | None = None

        try:
            if final_directory.exists():
                raise ResultArtifactConflictError(_CONFLICT_ERROR)
        except ResultArtifactConflictError:
            raise
        except OSError as error:
            raise ResultWriteError(_WRITE_ERROR) from error

        result_text, trajectory_text = _serialize_artifacts(result)

        try:
            self._output_root.mkdir(parents=True, exist_ok=True)
            if not self._output_root.is_dir():
                raise OSError("output root is not a directory")
            temporary_directory = Path(
                tempfile.mkdtemp(
                    prefix=".experiment-",
                    dir=self._output_root,
                )
            )
            _write_text(
                temporary_directory / _RESULT_FILENAME,
                result_text,
            )
            _write_text(
                temporary_directory / _TRAJECTORY_FILENAME,
                trajectory_text,
            )
            try:
                temporary_directory.rename(final_directory)
            except OSError as error:
                if final_directory.exists():
                    raise ResultArtifactConflictError(_CONFLICT_ERROR) from error
                raise ResultWriteError(_WRITE_ERROR) from error
        except ResultArtifactConflictError:
            raise
        except ResultWriteError:
            raise
        except OSError as error:
            raise ResultWriteError(_WRITE_ERROR) from error
        finally:
            if temporary_directory is not None and temporary_directory.exists():
                shutil.rmtree(temporary_directory, ignore_errors=True)

        return ExperimentArtifactPaths(
            directory=final_directory,
            result_path=final_directory / _RESULT_FILENAME,
            trajectory_path=final_directory / _TRAJECTORY_FILENAME,
        )


def _serialize_artifacts(result: ExperimentResult) -> tuple[str, str]:
    try:
        _reject_non_finite_numbers(result.metadata, set())
        result_payload = result.model_dump(mode="json")
        trajectory_payload: dict[str, object] = {
            "experiment_id": result.experiment_id,
            "task_id": result.task_id,
            "variant": result.variant.value,
            "environment": result.environment.value,
            "step_count": len(result.steps),
            "steps": [step.model_dump(mode="json") for step in result.steps],
        }
        return _dump_json(result_payload), _dump_json(trajectory_payload)
    except Exception as error:
        raise ResultSerializationError(_SERIALIZATION_ERROR) from error


def _reject_non_finite_numbers(
    value: object,
    visited: set[int],
) -> None:
    if isinstance(value, float):
        if value != value or value in {float("inf"), float("-inf")}:
            raise ValueError("non-finite numbers cannot be serialized")
        return
    if isinstance(value, dict):
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        for key, item in value.items():
            _reject_non_finite_numbers(key, visited)
            _reject_non_finite_numbers(item, visited)
        return
    if isinstance(value, (list, tuple, set, frozenset)):
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        for item in value:
            _reject_non_finite_numbers(item, visited)


def _dump_json(payload: object) -> str:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def _write_text(path: Path, content: str) -> None:
    path.write_text(
        content,
        encoding="utf-8",
        newline="\n",
    )
