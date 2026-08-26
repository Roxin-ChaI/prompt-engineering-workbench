"""DeepSeek OpenAI-compatible model client adapter."""

from typing import Protocol, cast

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)
from pydantic import ValidationError

from prompt_engineering_workbench.config import Settings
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
    ModelResponse,
    ModelToolCall,
    TokenUsage,
    ToolDefinition,
)


class _CompletionsAPI(Protocol):
    def create(self, **kwargs: object) -> object:
        """Create a non-streaming chat completion."""
        ...


class _ChatAPI(Protocol):
    completions: _CompletionsAPI


class _SDKClient(Protocol):
    chat: _ChatAPI

    def close(self) -> None:
        """Close the underlying synchronous HTTP client."""
        ...


class DeepSeekModelClient:
    """Synchronous DeepSeek adapter over the OpenAI-compatible SDK."""

    def __init__(
        self,
        settings: Settings,
        *,
        sdk_client: _SDKClient | None = None,
    ) -> None:
        self._settings = settings
        if sdk_client is None:
            sdk_client = cast(
                _SDKClient,
                OpenAI(
                    api_key=settings.api_key,
                    base_url=settings.base_url,
                    timeout=settings.timeout_seconds,
                    max_retries=0,
                ),
            )
        self._client = sdk_client
        self._closed = False

    def __repr__(self) -> str:
        """Return a representation that never includes credentials."""
        return f"{type(self).__name__}(model={self._settings.model!r})"

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Complete one request and translate SDK data into project contracts."""
        if self._closed:
            raise ModelClientError("Model client is closed.")
        payload: dict[str, object] = {
            "model": self._settings.model,
            "messages": [_serialize_message(message) for message in request.messages],
            "stream": False,
            "extra_body": {"thinking": {"type": request.thinking.value}},
        }
        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort.value
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = [_serialize_tool(tool) for tool in request.tools]
            if request.tool_choice is not None:
                payload["tool_choice"] = request.tool_choice.value

        try:
            response = self._client.chat.completions.create(**payload)
        except AuthenticationError as exc:
            raise ModelAuthenticationError("Model authentication failed.") from exc
        except RateLimitError as exc:
            raise ModelRateLimitError("Model request was rate limited.") from exc
        except APITimeoutError as exc:
            raise ModelTimeoutError("Model request timed out.") from exc
        except APIConnectionError as exc:
            raise ModelConnectionError("Model provider could not be reached.") from exc
        except OpenAIError as exc:
            raise ModelClientError("Model request failed.") from exc

        return _convert_response(response)

    def close(self) -> None:
        """Close the owned SDK client exactly once."""
        if self._closed:
            return
        self._closed = True
        try:
            self._client.close()
        except Exception as error:
            raise ModelClientError("Model client close failed.") from error


def _serialize_message(message: ConversationMessage) -> dict[str, object]:
    """Serialize one project message to OpenAI-compatible message data."""
    payload: dict[str, object] = {"role": message.role.value}

    if message.role in {MessageRole.SYSTEM, MessageRole.USER}:
        payload["content"] = message.content
    elif message.role is MessageRole.TOOL:
        payload["content"] = message.content
        payload["tool_call_id"] = message.tool_call_id
    else:
        if message.content is not None:
            payload["content"] = message.content
        if message.reasoning_content is not None:
            payload["reasoning_content"] = message.reasoning_content
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tool_call.call_id,
                    "type": "function",
                    "function": {
                        "name": tool_call.tool_name,
                        "arguments": tool_call.arguments_json,
                    },
                }
                for tool_call in message.tool_calls
            ]

    if message.name is not None:
        payload["name"] = message.name
    return payload


def _serialize_tool(tool: ToolDefinition) -> dict[str, object]:
    """Serialize a project tool definition to function-tool schema."""
    properties: dict[str, object] = {}
    required: list[str] = []
    for parameter in tool.parameters:
        property_schema: dict[str, object] = {"type": parameter.type}
        if parameter.description is not None:
            property_schema["description"] = parameter.description
        properties[parameter.name] = property_schema
        if parameter.required:
            required.append(parameter.name)

    function: dict[str, object] = {
        "name": tool.name,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }
    if tool.description is not None:
        function["description"] = tool.description
    return {"type": "function", "function": function}


def _convert_response(response: object) -> ModelResponse:
    """Convert one non-streaming SDK response into project contracts."""
    try:
        choices = response.choices
        if not choices:
            raise ModelResponseError("Model provider returned no choices.")

        choice = choices[0]
        raw_message = choice.message
        raw_tool_calls = getattr(raw_message, "tool_calls", None) or []
        tool_calls = [
            ModelToolCall(
                call_id=raw_tool_call.id,
                tool_name=raw_tool_call.function.name,
                arguments_json=raw_tool_call.function.arguments,
            )
            for raw_tool_call in raw_tool_calls
        ]
        message = ConversationMessage(
            role=MessageRole.ASSISTANT,
            content=getattr(raw_message, "content", None),
            reasoning_content=getattr(raw_message, "reasoning_content", None),
            tool_calls=tool_calls,
        )

        raw_usage = getattr(response, "usage", None)
        usage = (
            TokenUsage(
                prompt_tokens=raw_usage.prompt_tokens,
                completion_tokens=raw_usage.completion_tokens,
                total_tokens=raw_usage.total_tokens,
            )
            if raw_usage is not None
            else None
        )
        return ModelResponse(
            response_id=_required_text(response.id, "response ID"),
            model=_required_text(response.model, "model"),
            message=message,
            finish_reason=getattr(choice, "finish_reason", None),
            usage=usage,
        )
    except ModelResponseError:
        raise
    except (AttributeError, IndexError, TypeError, ValidationError) as exc:
        raise ModelResponseError(
            "Model provider returned an unusable response."
        ) from exc


def _required_text(value: object, field_name: str) -> str:
    """Return nonblank response text or raise a stable response error."""
    if not isinstance(value, str) or not value.strip():
        raise ModelResponseError(f"Model response is missing {field_name}.")
    return value
