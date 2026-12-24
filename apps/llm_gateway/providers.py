"""
LLM provider abstraction. All providers share the same interface so
the rest of the gateway never needs to know which one is active.

A local model (Ollama, vLLM or any other server with an OpenAI-compatible API) uses
OpenAI's client pointed at that server, so no extra SDK is needed. The worker and the
supervisor can be different models, on different servers.
"""

import functools
import json
import re
from abc import ABC, abstractmethod
from typing import Any

from .config import settings
from .model_calls import ContextLimitError


class Message(dict):
    """Simple typed alias for a chat message dict."""


class LLMResponse:
    def __init__(
        self, content: str, tool_calls: list[dict] | None = None, usage: dict | None = None
    ):
        self.content = content
        self.tool_calls = tool_calls or []
        # prompt_tokens and completion_tokens as the server counted them, and whether
        # the reply was cut off at the token limit.
        self.usage = usage or {}


class LLMProvider(ABC):
    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        system: str | None = None,
        json_reply: bool = False,
    ) -> LLMResponse: ...

    @property
    @abstractmethod
    def model(self) -> str: ...


class AnthropicProvider(LLMProvider):
    def __init__(self):
        import anthropic

        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set")
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    @property
    def model(self) -> str:
        return settings.anthropic_model

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        system: str | None = None,
        json_reply: bool = False,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 4096,
            "messages": _to_anthropic_messages(messages),
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        response = self._client.messages.create(**kwargs)

        content_text = ""
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                content_text = block.text
            elif block.type == "tool_use":
                tool_calls.append(
                    {
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    }
                )

        usage = {
            "prompt_tokens": response.usage.input_tokens,
            "completion_tokens": response.usage.output_tokens,
            "cut_off": response.stop_reason == "max_tokens",
        }
        return LLMResponse(content=content_text, tool_calls=tool_calls, usage=usage)


class _OpenAICompatibleProvider(LLMProvider):
    """Shared implementation for OpenAI and local servers (same client, other base_url)."""

    def __init__(self, api_key: str, base_url: str | None, model: str):
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key or "none", base_url=base_url)
        self._model = model
        # Request parameters a subclass adds to every call (for example temperature).
        self._extra_params: dict[str, Any] = {}

    @property
    def model(self) -> str:
        return self._model

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        system: str | None = None,
        json_reply: bool = False,
    ) -> LLMResponse:
        all_messages = []
        if system:
            all_messages.append({"role": "system", "content": system})
        all_messages.extend(_to_openai_messages(messages))

        kwargs: dict[str, Any] = {"model": self.model, "messages": all_messages}
        kwargs.update(self._extra_params)
        if tools:
            kwargs["tools"] = [_to_openai_tool(t) for t in tools]
            kwargs["tool_choice"] = "auto"

        response = self._client.chat.completions.create(**kwargs)
        choice = response.choices[0].message

        tool_calls = []
        if choice.tool_calls:
            for tc in choice.tool_calls:
                tool_calls.append(
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "input": _tool_arguments(tc.function.arguments),
                    }
                )

        usage = {"cut_off": response.choices[0].finish_reason == "length"}
        if response.usage:
            usage["prompt_tokens"] = response.usage.prompt_tokens
            usage["completion_tokens"] = response.usage.completion_tokens
        return LLMResponse(content=choice.content or "", tool_calls=tool_calls, usage=usage)


class OpenAIProvider(_OpenAICompatibleProvider):
    def __init__(self):
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        super().__init__(
            api_key=settings.openai_api_key,
            base_url=None,
            model=settings.openai_model,
        )


# Thinking that a server left in the reply because it has no reasoning parser: the
# Qwen form, and the Gemma form.
_THINKING = re.compile(r"<think>.*?</think>|<\|channel>thought.*?<channel\|>", re.DOTALL)


def local_endpoint(supervisor: bool = False) -> dict:
    """Address, key, model and extra request fields of the worker or the supervisor."""
    worker = {
        "base_url": settings.local_base_url or settings.ollama_base_url,
        "api_key": settings.local_api_key,
        "model": settings.local_model or settings.ollama_model,
        "extra_body": settings.local_extra_body,
    }
    if not supervisor:
        return worker
    model = settings.supervisor_model or worker["model"]
    # A key belongs to one server, and extra fields to one model: neither is passed on
    # to a different one.
    own_key = "" if settings.supervisor_base_url else worker["api_key"]
    own_body = worker["extra_body"] if model == worker["model"] else {}
    return {
        "base_url": settings.supervisor_base_url or worker["base_url"],
        "api_key": settings.supervisor_api_key or own_key,
        "model": model,
        "extra_body": settings.supervisor_extra_body or own_body,
    }


class LocalProvider(_OpenAICompatibleProvider):
    def __init__(self, supervisor: bool = False):
        endpoint = local_endpoint(supervisor)
        base_url = endpoint["base_url"].rstrip("/")
        super().__init__(
            api_key=endpoint["api_key"],
            base_url=base_url if base_url.endswith("/v1") else f"{base_url}/v1",
            model=endpoint["model"],
        )
        if settings.llm_temperature is not None:
            self._extra_params["temperature"] = settings.llm_temperature
        if settings.llm_max_tokens is not None:
            self._extra_params["max_tokens"] = settings.llm_max_tokens
        if endpoint["extra_body"]:
            self._extra_params["extra_body"] = endpoint["extra_body"]

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        system: str | None = None,
        json_reply: bool = False,
    ) -> LLMResponse:
        # A small model asked for JSON may talk around it, or think until the limit is
        # reached. The server's JSON mode holds it to the object.
        if json_reply:
            self._extra_params["response_format"] = {"type": "json_object"}
        try:
            response = super().chat(messages, tools, system)
        finally:
            self._extra_params.pop("response_format", None)
        limit = settings.llm_context_limit
        used = response.usage.get("prompt_tokens", 0) + response.usage.get("completion_tokens", 0)
        if limit is not None and used > limit:
            raise ContextLimitError(
                f"the request needs {used} tokens and the limit is {limit}", response.usage
            )
        response.content = _THINKING.sub("", response.content).strip()
        return response


def _provider(name: str, supervisor: bool = False) -> LLMProvider:
    match name:
        case "anthropic":
            return AnthropicProvider()
        case "openai":
            return OpenAIProvider()
        case "ollama" | "local":
            return LocalProvider(supervisor)
        case _:
            raise ValueError(f"Unknown LLM provider: {name!r}")


@functools.lru_cache(maxsize=1)
def get_provider() -> LLMProvider:
    """Return the primary model: the ordinary copilot and the domain agents."""
    return _provider(settings.llm_provider)


def get_skill_synth_provider() -> LLMProvider:
    """Return the capable LLM used for skill synthesis (not cached; called only on failure
    paths). When it is local, it is the supervisor's model."""
    return _provider(settings.skill_synth_provider, supervisor=True)


def get_supervisor_provider() -> LLMProvider:
    """Return the model that plans and combines supervised questions."""
    return _provider(settings.supervisor_provider or settings.skill_synth_provider, supervisor=True)


def model_setup() -> dict:
    """Which model has which role, and the limits they run under (no address, no key)."""

    def describe(name: str, supervisor: bool) -> dict:
        if name == "anthropic":
            return {"provider": name, "model": settings.anthropic_model}
        if name == "openai":
            return {"provider": name, "model": settings.openai_model}
        endpoint = local_endpoint(supervisor)
        return {
            "provider": name,
            "model": endpoint["model"],
            "extra_body": endpoint["extra_body"],
        }

    return {
        "worker": describe(settings.llm_provider, False),
        "supervisor": describe(settings.supervisor_provider or settings.skill_synth_provider, True),
        "synthesis": describe(settings.skill_synth_provider, True),
        "context_limit": settings.llm_context_limit,
        "max_tokens": settings.llm_max_tokens,
        "temperature": settings.llm_temperature,
    }


def _tool_arguments(raw: str | None) -> dict:
    """The arguments of a tool call. Small models sometimes write invalid JSON; the tool
    then gets no arguments and says what is missing, so the model can try again."""
    try:
        arguments = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return arguments if isinstance(arguments, dict) else {}


def _to_openai_messages(messages: list[dict]) -> list[dict]:
    """Convert internal tool-call format to OpenAI wire format for conversation history."""
    result = []
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            openai_calls = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc["input"]),
                    },
                }
                for tc in msg["tool_calls"]
            ]
            result.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or None,
                    "tool_calls": openai_calls,
                }
            )
        else:
            result.append(msg)
    return result


def _to_anthropic_messages(messages: list[dict]) -> list[dict]:
    """Convert internal tool-call format to Anthropic wire format for conversation history."""
    result = []
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            content = []
            if msg.get("content"):
                content.append({"type": "text", "text": msg["content"]})
            for tc in msg["tool_calls"]:
                content.append(
                    {"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["input"]}
                )
            result.append({"role": "assistant", "content": content})
        elif msg.get("role") == "tool":
            # Merge consecutive tool results into a single user message (Anthropic requirement)
            tool_result = {
                "type": "tool_result",
                "tool_use_id": msg["tool_call_id"],
                "content": msg["content"],
            }
            if result and result[-1]["role"] == "user" and isinstance(result[-1]["content"], list):
                result[-1]["content"].append(tool_result)
            else:
                result.append({"role": "user", "content": [tool_result]})
        else:
            result.append(msg)
    return result


def _to_openai_tool(tool: dict) -> dict:
    """Normalize an Anthropic-style tool definition to OpenAI format."""
    if "input_schema" in tool:
        return {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["input_schema"],
            },
        }
    # Already OpenAI format
    return tool
