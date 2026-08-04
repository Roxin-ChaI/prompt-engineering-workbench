"""Deterministic provider-neutral fake model client."""

from prompt_engineering_workbench.exceptions import ModelClientError
from prompt_engineering_workbench.models import ModelRequest, ModelResponse


class FakeModelClient:
    """Return configured responses while recording original requests."""

    def __init__(
        self,
        responses: list[ModelResponse],
        *,
        error: ModelClientError | None = None,
    ) -> None:
        self._responses = list(responses)
        self._error = error
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Record a request and return or raise the next configured outcome."""
        self.requests.append(request)
        if self._error is not None:
            raise self._error
        if not self._responses:
            raise AssertionError("FakeModelClient has no responses remaining.")
        return self._responses.pop(0)
