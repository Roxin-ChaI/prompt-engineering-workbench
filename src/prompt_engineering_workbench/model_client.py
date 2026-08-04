"""Provider-neutral model client boundary."""

from typing import Protocol, runtime_checkable

from prompt_engineering_workbench.models import ModelRequest, ModelResponse


@runtime_checkable
class ModelClient(Protocol):
    """Synchronous model completion capability."""

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Complete one structured model request."""
        ...
