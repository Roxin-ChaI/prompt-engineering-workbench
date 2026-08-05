"""Validated UTF-8 loading of persisted experiment results."""

from pathlib import Path

from pydantic import ValidationError

from prompt_engineering_workbench.exceptions import (
    ResultArtifactNotFoundError,
    ResultDeserializationError,
    ResultReadError,
)
from prompt_engineering_workbench.models import ExperimentResult

_NOT_FOUND_ERROR = "Experiment result file was not found."
_READ_ERROR = "Experiment result file could not be read."
_INVALID_ERROR = "Experiment result file is invalid."
_EMPTY_PATHS_ERROR = "At least one experiment result file is required."


def load_experiment_result(path: Path) -> ExperimentResult:
    """Load and validate one ordinary UTF-8 result file."""
    if not isinstance(path, Path):
        raise TypeError("path must be a Path")
    if not path.is_file():
        raise ResultArtifactNotFoundError(_NOT_FOUND_ERROR)
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ResultReadError(_READ_ERROR) from error
    try:
        return ExperimentResult.model_validate_json(content)
    except ValidationError as error:
        raise ResultDeserializationError(_INVALID_ERROR) from error


def load_experiment_results(
    paths: tuple[Path, ...],
) -> tuple[ExperimentResult, ...]:
    """Load results exactly once in the caller-provided order."""
    if not paths:
        raise ResultReadError(_EMPTY_PATHS_ERROR)
    return tuple(load_experiment_result(path) for path in paths)
