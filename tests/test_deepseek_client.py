"""Offline tests for the DeepSeek OpenAI-compatible adapter."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    OpenAIError,
    RateLimitError,
)

import prompt_engineering_workbench.deepseek_client as deepseek_module
from prompt_engineering_workbench.config import Settings
from prompt_engineering_workbench.deepseek_client import DeepSeekModelClient
from prompt_engineering_workbench.exceptions import (
    ModelAuthenticationError,
    ModelClientError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelResponseError,
    ModelTimeoutError,
)
from prompt_engineering_workbench.models import (
    ConversationMessage,
    MessageRole,
    ModelRequest,
    ModelToolCall,
    ReasoningEffort,
    ThinkingMode,
    ToolChoice,
    ToolDefinition,
    ToolParameter,
)


class RecordingCompletions:
    """Record create calls and return or raise one configured outcome."""

    def __init__(
        self,
        response: object,
        *,
        error: OpenAIError | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        """Record one SDK call."""
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class RecordingSDKClient:
    """Minimal injected SDK shape used by the adapter."""

    def __init__(
        self,
        completions: RecordingCompletions,
        *,
        close_error: Exception | None = None,
    ) -> None:
        self.chat = SimpleNamespace(completions=completions)
        self.close_error = close_error
        self.close_calls = 0

    def close(self) -> None:
        """Record an SDK close or raise its configured failure."""
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


def make_request(**overrides: object) -> ModelRequest:
    """Build a valid request with optional field overrides."""
    values: dict[str, object] = {
        "messages": [
            ConversationMessage(role=MessageRole.USER, content="hello"),
        ]
    }
    values.update(overrides)
    return ModelRequest.model_validate(values)


def make_tool() -> ToolDefinition:
    """Build one minimal tool for request-mapping tests."""
    return ToolDefinition(name="lookup", description=None, parameters=[])


def make_sdk_tool_call(
    call_id: object = "call-1",
    name: object = "lookup",
    arguments: object = '{"record_id": 1}',
) -> SimpleNamespace:
    """Build an SDK-shaped function tool call."""
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def make_sdk_response(
    *,
    response_id: object = "response-1",
    model: object = "deepseek-v4-flash",
    content: object = "answer",
    reasoning_content: object = None,
    tool_calls: object = None,
    finish_reason: object = "stop",
    usage: object = ...,
    choices: object = ...,
) -> SimpleNamespace:
    """Build a non-streaming SDK-shaped completion response."""
    if usage is ...:
        usage = SimpleNamespace(
            prompt_tokens=4,
            completion_tokens=6,
            total_tokens=10,
        )
    if choices is ...:
        message = SimpleNamespace(
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
        )
        choices = [
            SimpleNamespace(
                message=message,
                finish_reason=finish_reason,
            )
        ]
    return SimpleNamespace(
        id=response_id,
        model=model,
        choices=choices,
        usage=usage,
    )


def build_client(
    response: object | None = None,
    *,
    error: OpenAIError | None = None,
    api_key: str = "test-deepseek-key",
) -> tuple[DeepSeekModelClient, RecordingCompletions]:
    """Build an adapter with a recording in-memory SDK."""
    completions = RecordingCompletions(
        response if response is not None else make_sdk_response(),
        error=error,
    )
    sdk_client = RecordingSDKClient(completions)
    client = DeepSeekModelClient(
        Settings(api_key=api_key),
        sdk_client=sdk_client,
    )
    return client, completions


def make_status_error(
    error_type: type[AuthenticationError] | type[RateLimitError],
) -> OpenAIError:
    """Construct a current-SDK status error without HTTP access."""
    response = Mock()
    response.status_code = 401
    response.headers = {}
    response.request = Mock()
    return error_type("provider rejected request", response=response, body=None)


def test_injected_sdk_does_not_construct_openai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_openai(**kwargs: object) -> None:
        raise AssertionError(f"OpenAI should not be constructed: {kwargs}")

    monkeypatch.setattr(deepseek_module, "OpenAI", fail_openai)
    client, _ = build_client()

    assert "test-deepseek-key" not in repr(client)


def test_default_sdk_uses_validated_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    sdk_client = RecordingSDKClient(RecordingCompletions(make_sdk_response()))

    def fake_openai(**kwargs: object) -> RecordingSDKClient:
        captured.update(kwargs)
        return sdk_client

    monkeypatch.setattr(deepseek_module, "OpenAI", fake_openai)
    settings = Settings(
        api_key="test-deepseek-key",
        timeout_seconds=12.5,
    )

    client = DeepSeekModelClient(settings)
    response = client.complete(make_request())

    assert response.response_id == "response-1"
    assert captured == {
        "api_key": "test-deepseek-key",
        "base_url": "https://api.deepseek.com",
        "timeout": 12.5,
        "max_retries": 0,
    }
    assert "test-deepseek-key" not in repr(client)


def test_default_request_mapping() -> None:
    client, completions = build_client()

    client.complete(make_request())

    payload = completions.calls[0]
    assert payload["model"] == "deepseek-v4-flash"
    assert payload["stream"] is False
    assert payload["extra_body"] == {"thinking": {"type": "enabled"}}
    assert "reasoning_effort" not in payload
    assert "max_tokens" not in payload
    assert "tools" not in payload
    assert "tool_choice" not in payload


def test_deepseek_client_close_is_idempotent() -> None:
    api_key = "test-deepseek-key"
    completions = RecordingCompletions(make_sdk_response())
    sdk_client = RecordingSDKClient(completions)
    client = DeepSeekModelClient(
        Settings(api_key=api_key),
        sdk_client=sdk_client,
    )

    client.close()
    client.close()

    assert sdk_client.close_calls == 1
    assert api_key not in repr(client)


def test_deepseek_client_rejects_completion_after_close() -> None:
    completions = RecordingCompletions(make_sdk_response())
    sdk_client = RecordingSDKClient(completions)
    client = DeepSeekModelClient(
        Settings(api_key="test-deepseek-key"),
        sdk_client=sdk_client,
    )
    client.close()

    with pytest.raises(ModelClientError, match="Model client is closed"):
        client.complete(make_request())

    assert sdk_client.close_calls == 1
    assert completions.calls == []


def test_deepseek_client_maps_close_failure_and_stays_closed() -> None:
    close_error = RuntimeError("SENSITIVE SDK CLOSE DETAIL")
    completions = RecordingCompletions(make_sdk_response())
    sdk_client = RecordingSDKClient(completions, close_error=close_error)
    client = DeepSeekModelClient(
        Settings(api_key="test-deepseek-key"),
        sdk_client=sdk_client,
    )

    with pytest.raises(ModelClientError) as captured:
        client.close()

    assert str(captured.value) == "Model client close failed."
    assert captured.value.__cause__ is close_error
    assert "SENSITIVE" not in str(captured.value)
    client.close()
    assert sdk_client.close_calls == 1
    with pytest.raises(ModelClientError, match="Model client is closed"):
        client.complete(make_request())
    assert completions.calls == []


def test_disabled_thinking_mapping() -> None:
    client, completions = build_client()

    client.complete(make_request(thinking=ThinkingMode.DISABLED))

    assert completions.calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}


def test_optional_reasoning_effort_and_max_tokens_mapping() -> None:
    client, completions = build_client()

    client.complete(
        make_request(
            reasoning_effort=ReasoningEffort.MAX,
            max_tokens=512,
        )
    )

    assert completions.calls[0]["reasoning_effort"] == "max"
    assert completions.calls[0]["max_tokens"] == 512


def test_tool_schema_and_choice_mapping() -> None:
    tool = ToolDefinition(
        name="lookup",
        description="Find a record",
        parameters=[
            ToolParameter(
                name="first",
                type="string",
                description="First key",
                required=True,
            ),
            ToolParameter(name="second", type="integer", required=True),
            ToolParameter(name="optional", type="boolean"),
        ],
    )
    client, completions = build_client()

    client.complete(
        make_request(
            tools=[tool],
            tool_choice=ToolChoice.REQUIRED,
        )
    )

    payload = completions.calls[0]
    assert payload["tool_choice"] == "required"
    assert payload["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Find a record",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "first": {
                            "type": "string",
                            "description": "First key",
                        },
                        "second": {"type": "integer"},
                        "optional": {"type": "boolean"},
                    },
                    "required": ["first", "second"],
                    "additionalProperties": False,
                },
            },
        }
    ]


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        (ToolChoice.AUTO, "auto"),
        (ToolChoice.REQUIRED, "required"),
        (ToolChoice.NONE, "none"),
    ],
)
def test_nonempty_tools_send_explicit_tool_choice(
    tool_choice: ToolChoice,
    expected: str,
) -> None:
    client, completions = build_client()

    client.complete(make_request(tools=[make_tool()], tool_choice=tool_choice))

    payload = completions.calls[0]
    assert "tools" in payload
    assert payload["tool_choice"] == expected


def test_nonempty_tools_preserve_default_auto_tool_choice() -> None:
    client, completions = build_client()

    client.complete(make_request(tools=[make_tool()]))

    payload = completions.calls[0]
    assert "tools" in payload
    assert payload["tool_choice"] == "auto"


def test_nonempty_tools_omit_none_tool_choice_key() -> None:
    client, completions = build_client()

    client.complete(make_request(tools=[make_tool()], tool_choice=None))

    payload = completions.calls[0]
    assert "tools" in payload
    assert "tool_choice" not in payload


@pytest.mark.parametrize("tool_choice", [ToolChoice.AUTO, ToolChoice.NONE, None])
def test_empty_tools_omit_tools_and_tool_choice(
    tool_choice: ToolChoice | None,
) -> None:
    client, completions = build_client()

    client.complete(make_request(tools=[], tool_choice=tool_choice))

    payload = completions.calls[0]
    assert "tools" not in payload
    assert "tool_choice" not in payload


def test_missing_tool_descriptions_stay_omitted() -> None:
    tool = ToolDefinition(
        name="lookup",
        description=None,
        parameters=[
            ToolParameter(name="query", type="string", description=None),
        ],
    )
    client, completions = build_client()

    client.complete(make_request(tools=[tool]))

    function = completions.calls[0]["tools"][0]["function"]
    assert "description" not in function
    assert "description" not in function["parameters"]["properties"]["query"]
    assert "strict" not in function


def test_message_mapping_preserves_order_and_assistant_context() -> None:
    messages = [
        ConversationMessage(
            role=MessageRole.SYSTEM,
            content="system",
            name="policy",
        ),
        ConversationMessage(role=MessageRole.USER, content="user"),
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            reasoning_content="reasoning",
            tool_calls=[
                ModelToolCall(
                    call_id="call-1",
                    tool_name="lookup",
                    arguments_json='{"record_id": 1}',
                )
            ],
        ),
        ConversationMessage(
            role=MessageRole.TOOL,
            content="tool result",
            tool_call_id="call-1",
            name="lookup",
        ),
    ]
    request = make_request(messages=messages)
    before = request.model_dump()
    client, completions = build_client()

    client.complete(request)

    assert completions.calls[0]["messages"] == [
        {"role": "system", "content": "system", "name": "policy"},
        {"role": "user", "content": "user"},
        {
            "role": "assistant",
            "reasoning_content": "reasoning",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": '{"record_id": 1}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "tool result",
            "tool_call_id": "call-1",
            "name": "lookup",
        },
    ]
    assert request.model_dump() == before


def test_text_response_mapping() -> None:
    client, _ = build_client(
        make_sdk_response(content="final answer", finish_reason="stop")
    )

    response = client.complete(make_request())

    assert response.response_id == "response-1"
    assert response.model == "deepseek-v4-flash"
    assert response.message.role is MessageRole.ASSISTANT
    assert response.message.content == "final answer"
    assert response.finish_reason == "stop"


def test_reasoning_response_mapping() -> None:
    client, _ = build_client(
        make_sdk_response(
            content=None,
            reasoning_content="reasoning",
        )
    )

    response = client.complete(make_request())

    assert response.message.content is None
    assert response.message.reasoning_content == "reasoning"


def test_tool_call_response_mapping_preserves_order_and_arguments() -> None:
    first_arguments = '  {"record_id": 1}  '
    second_arguments = "not-valid-json"
    client, _ = build_client(
        make_sdk_response(
            content=None,
            tool_calls=[
                make_sdk_tool_call("call-1", "first", first_arguments),
                make_sdk_tool_call("call-2", "second", second_arguments),
            ],
            finish_reason="tool_calls",
        )
    )

    response = client.complete(make_request())

    assert [call.call_id for call in response.message.tool_calls] == [
        "call-1",
        "call-2",
    ]
    assert [call.arguments_json for call in response.message.tool_calls] == [
        first_arguments,
        second_arguments,
    ]
    assert response.finish_reason == "tool_calls"


def test_usage_mapping() -> None:
    client, _ = build_client()

    usage = client.complete(make_request()).usage

    assert usage is not None
    assert usage.prompt_tokens == 4
    assert usage.completion_tokens == 6
    assert usage.total_tokens == 10


def test_missing_usage_maps_to_none() -> None:
    client, _ = build_client(make_sdk_response(usage=None))

    assert client.complete(make_request()).usage is None


def test_empty_choices_are_rejected() -> None:
    client, _ = build_client(make_sdk_response(choices=[]))

    with pytest.raises(ModelResponseError, match="no choices"):
        client.complete(make_request())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("response_id", None),
        ("response_id", "   "),
        ("model", None),
        ("model", ""),
    ],
)
def test_missing_response_identifiers_are_rejected(
    field: str,
    value: object,
) -> None:
    kwargs = {field: value}
    client, _ = build_client(make_sdk_response(**kwargs))

    with pytest.raises(ModelResponseError):
        client.complete(make_request())


def test_missing_assistant_message_is_rejected() -> None:
    response = make_sdk_response()
    response.choices[0].message = None
    client, _ = build_client(response)

    with pytest.raises(ModelResponseError):
        client.complete(make_request())


@pytest.mark.parametrize(
    "tool_call",
    [
        make_sdk_tool_call(call_id=None),
        make_sdk_tool_call(name=None),
        make_sdk_tool_call(arguments=None),
        SimpleNamespace(id="call-1", function=None),
    ],
)
def test_invalid_tool_calls_are_rejected(tool_call: object) -> None:
    client, _ = build_client(make_sdk_response(content=None, tool_calls=[tool_call]))

    with pytest.raises(ModelResponseError):
        client.complete(make_request())


def sdk_errors() -> list[tuple[OpenAIError, type[ModelClientError]]]:
    """Build current OpenAI SDK errors and expected project mappings."""
    return [
        (
            make_status_error(AuthenticationError),
            ModelAuthenticationError,
        ),
        (
            make_status_error(RateLimitError),
            ModelRateLimitError,
        ),
        (
            APITimeoutError(Mock()),
            ModelTimeoutError,
        ),
        (
            APIConnectionError(request=Mock()),
            ModelConnectionError,
        ),
        (
            OpenAIError("provider failure"),
            ModelClientError,
        ),
    ]


@pytest.mark.parametrize(("sdk_error", "project_error"), sdk_errors())
def test_sdk_exception_mapping(
    sdk_error: OpenAIError,
    project_error: type[ModelClientError],
) -> None:
    api_key = "test-deepseek-key"
    client, completions = build_client(error=sdk_error, api_key=api_key)

    with pytest.raises(project_error) as exc_info:
        client.complete(make_request())

    assert exc_info.value.__cause__ is sdk_error
    assert api_key not in str(exc_info.value)
    assert len(completions.calls) == 1
