"""Tests for the provider-neutral client Protocol and fake."""

import socket

import pytest

from prompt_engineering_workbench.exceptions import ModelClientError
from prompt_engineering_workbench.model_client import ModelClient
from prompt_engineering_workbench.models import (
    ConversationMessage,
    MessageRole,
    ModelRequest,
    ModelResponse,
)
from tests.fakes.fake_model_client import FakeModelClient


def make_request() -> ModelRequest:
    """Build a minimal valid model request."""
    return ModelRequest(
        messages=[ConversationMessage(role=MessageRole.USER, content="hello")]
    )


def make_response(response_id: str) -> ModelResponse:
    """Build a minimal valid model response."""
    return ModelResponse(
        response_id=response_id,
        model="deepseek-v4-flash",
        message=ConversationMessage(
            role=MessageRole.ASSISTANT,
            content="answer",
        ),
    )


def test_model_client_supports_runtime_checks() -> None:
    fake = FakeModelClient([make_response("response-1")])

    assert isinstance(fake, ModelClient)


def test_fake_model_client_satisfies_protocol() -> None:
    client: ModelClient = FakeModelClient([make_response("response-1")])

    assert client.complete(make_request()).response_id == "response-1"


def test_fake_returns_responses_in_order() -> None:
    fake = FakeModelClient(
        [
            make_response("response-1"),
            make_response("response-2"),
        ]
    )

    assert fake.complete(make_request()).response_id == "response-1"
    assert fake.complete(make_request()).response_id == "response-2"


def test_fake_records_the_original_request_object() -> None:
    request = make_request()
    fake = FakeModelClient([make_response("response-1")])

    fake.complete(request)

    assert fake.requests == [request]
    assert fake.requests[0] is request


def test_fake_fails_when_responses_are_exhausted() -> None:
    fake = FakeModelClient([])

    with pytest.raises(AssertionError, match="no responses remaining"):
        fake.complete(make_request())


def test_fake_raises_configured_project_error() -> None:
    error = ModelClientError("configured test failure")
    fake = FakeModelClient([make_response("unused")], error=error)

    with pytest.raises(ModelClientError) as exc_info:
        fake.complete(make_request())

    assert exc_info.value is error


def test_fake_does_not_read_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    fake = FakeModelClient([make_response("response-1")])

    assert fake.complete(make_request()).response_id == "response-1"


def test_fake_does_not_access_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access is forbidden")

    monkeypatch.setattr(socket, "create_connection", fail_network)
    fake = FakeModelClient([make_response("response-1")])

    assert fake.complete(make_request()).response_id == "response-1"


def test_fake_does_not_modify_request_data() -> None:
    request = make_request()
    original = request.model_dump()
    messages = request.messages
    tools = request.tools
    fake = FakeModelClient([make_response("response-1")])

    fake.complete(request)

    assert request.model_dump() == original
    assert request.messages is messages
    assert request.tools is tools
