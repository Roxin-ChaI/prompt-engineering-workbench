"""Deterministic fake experiment result writer."""

from prompt_engineering_workbench.exceptions import ResultPersistenceError
from prompt_engineering_workbench.models import ExperimentResult
from prompt_engineering_workbench.persistence import ExperimentArtifactPaths


class FakeExperimentResultWriter:
    """Return configured artifact paths while preserving original results."""

    def __init__(
        self,
        artifacts: list[ExperimentArtifactPaths],
        *,
        error: ResultPersistenceError | None = None,
    ) -> None:
        self._artifacts = list(artifacts)
        self._error = error
        self.calls: list[ExperimentResult] = []

    @property
    def remaining_artifact_count(self) -> int:
        """Return the number of configured artifact paths not yet returned."""
        return len(self._artifacts)

    def write(self, result: ExperimentResult) -> ExperimentArtifactPaths:
        """Record the original result and return or raise the next outcome."""
        self.calls.append(result)
        if self._error is not None:
            raise self._error
        if not self._artifacts:
            raise AssertionError(
                "FakeExperimentResultWriter has no artifacts remaining."
            )
        return self._artifacts.pop(0)
