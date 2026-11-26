"""Opaque-box E2E test harness for ``astrbot_plugin_snippet_router``.

Interacts exclusively with:
- Public plugin files (``main.py``, ``metadata.yaml``, ``_conf_schema.json``, etc.)
- Authentic AstrBot 4.29.0 public/runtime types and hook dispatchers
- Real local ``aiohttp.web`` HTTP mock servers for Jev and Gemini endpoints

Zero imports of internal plugin modules are permitted anywhere in this module.
"""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import functools
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Iterator, Sequence
import uuid

import aiohttp
from aiohttp import web

PLUGIN_ROOT: Path = Path(__file__).resolve().parents[2]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

# Ensure ASTRBOT_ROOT is isolated BEFORE importing any astrbot module.
from tests.e2e import ensure_isolated_astrbot_root  # noqa: E402

ensure_isolated_astrbot_root()

from astrbot.api import AstrBotConfig, logger as astrbot_api_logger  # noqa: E402
from astrbot.api.event import AstrMessageEvent, MessageChain  # noqa: E402
from astrbot.api.message_components import (  # noqa: E402
    At,
    AtAll,
    Image,
    Plain,
    Record,
    Reply,
)
from astrbot.api.provider import (  # noqa: E402
    LLMResponse,
    Provider,
    ProviderRequest,
)
from astrbot.api.star import Context, Star  # noqa: E402
from astrbot.core.agent.message import (  # noqa: E402
    Message,
    TextPart,
    dump_messages_with_checkpoints,
)
from astrbot.core.agent.run_context import ContextWrapper  # noqa: E402
from astrbot.core.agent.tool import FunctionTool, ToolSet  # noqa: E402
from astrbot.core.astr_agent_context import AstrAgentContext  # noqa: E402
from astrbot.core.astr_agent_hooks import MainAgentHooks  # noqa: E402
from astrbot.core.db.po import Conversation, Persona  # noqa: E402
from astrbot.core.pipeline.context_utils import (  # noqa: E402
    call_event_hook,
    call_handler,
)
from astrbot.core.platform.astr_message_event import MessageSession  # noqa: E402
from astrbot.core.platform.astrbot_message import (  # noqa: E402
    AstrBotMessage,
    Group,
    MessageMember,
)
from astrbot.core.platform.message_type import MessageType  # noqa: E402
from astrbot.core.platform.platform_metadata import PlatformMetadata  # noqa: E402
from astrbot.core.provider.entities import ProviderMeta, ProviderType  # noqa: E402
from astrbot.core.star.star import StarMetadata, star_map  # noqa: E402
from astrbot.core.star.star_handler import (  # noqa: E402
    EventType,
    star_handlers_registry,
)

PLUGIN_NAME = "astrbot_plugin_snippet_router"
_LOADED_MODULE_NAME = "astrbot_plugin_snippet_router_e2e_main"
_DEFAULT_CONFIG_SENTINEL = object()

# Valid minimal 1x1 transparent PNG (67 bytes).
TINY_PNG_BYTES: bytes = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00"
    b"\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)

# Valid minimal PCM WAV header + 2 bytes of silence (46 bytes).
TINY_WAV_BYTES: bytes = (
    b"RIFF&\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
    b"\x40\x1f\x00\x00\x80\x3e\x00\x00\x02\x00\x10\x00data\x02\x00\x00\x00\x00\x00"
)


class PluginNotReadyError(AssertionError):
    """Raised when ``main.py`` or ``SnippetRouterPlugin`` is not yet implemented."""


@dataclass
class CapturedRequest:
    """Recorded HTTP request observed by :class:`MockDecisionServer`."""

    endpoint: str
    method: str
    path: str
    headers: dict[str, str]
    raw_body: bytes
    json_body: dict[str, Any] | None
    timestamp: float

    def header(self, name: str, default: str | None = None) -> str | None:
        target = name.lower()
        for k, v in self.headers.items():
            if k.lower() == target:
                return v
        return default


@dataclass
class _ProgrammedReply:
    status: int = 200
    json_body: dict[str, Any] | None = None
    raw_body: bytes | None = None
    delay_sec: float = 0.0
    drop_connection: bool = False


class MockDecisionServer:
    """Real local ``aiohttp.web`` HTTP mock server for Jev and Gemini endpoints."""

    def __init__(self) -> None:
        self._app: web.Application | None = None
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self.port: int = 0
        self.requests: list[CapturedRequest] = []
        self._queues: dict[str, deque[_ProgrammedReply]] = {}
        self._defaults: dict[str, _ProgrammedReply] = {
            "/v1/systemone": _ProgrammedReply(
                status=200,
                json_body={"answers": {"agent": {"choice": "", "confidence": 0.0}}},
            ),
            "/v1beta/decisions": _ProgrammedReply(
                status=200,
                json_body={"answers": {"agent": {"choice": "", "confidence": 0.0}}},
            ),
        }
        self._handlers: dict[str, Callable[[CapturedRequest], Awaitable[web.Response]]] = {}
        self.active_concurrent: int = 0
        self.max_observed_concurrent: int = 0

    @property
    def base_url(self) -> str:
        if not self.port:
            raise RuntimeError("MockDecisionServer has not been started")
        return f"http://127.0.0.1:{self.port}"

    @property
    def jev_url(self) -> str:
        return f"{self.base_url}/v1/systemone"

    @property
    def jev_v1_url(self) -> str:
        return f"{self.base_url}/v1"

    @property
    def gemini_url(self) -> str:
        return f"{self.base_url}/v1beta/decisions"

    @property
    def gemini_base_url(self) -> str:
        return f"{self.base_url}/v1beta"

    @property
    def jev_requests(self) -> list[CapturedRequest]:
        return [r for r in self.requests if r.path == "/v1/systemone"]

    @property
    def gemini_requests(self) -> list[CapturedRequest]:
        return [r for r in self.requests if r.path == "/v1beta/decisions"]

    @property
    def last_request(self) -> CapturedRequest | None:
        return self.requests[-1] if self.requests else None

    def clear_requests(self) -> None:
        self.requests.clear()
        self.active_concurrent = 0
        self.max_observed_concurrent = 0

    def enqueue_response(
        self,
        endpoint: str,
        *,
        status: int = 200,
        json_body: dict[str, Any] | None = None,
        raw_body: bytes | None = None,
        delay_sec: float = 0.0,
        drop_connection: bool = False,
    ) -> None:
        self._queues.setdefault(endpoint, deque()).append(
            _ProgrammedReply(
                status=status,
                json_body=json_body,
                raw_body=raw_body,
                delay_sec=delay_sec,
                drop_connection=drop_connection,
            )
        )

    def set_default_jev(
        self,
        choice: str,
        confidence: float | int | str = 0.9,
        *,
        status: int = 200,
        delay_sec: float = 0.0,
        raw_body: bytes | None = None,
    ) -> None:
        self._defaults["/v1/systemone"] = _ProgrammedReply(
            status=status,
            json_body={
                "answers": {
                    "agent": {"choice": choice, "confidence": confidence}
                }
            },
            raw_body=raw_body,
            delay_sec=delay_sec,
        )

    def set_default_gemini(
        self,
        choice: str,
        confidence: float | int | str = 0.9,
        *,
        status: int = 200,
        block_reason: str | None = None,
        delay_sec: float = 0.0,
        raw_body: bytes | None = None,
    ) -> None:
        body: dict[str, Any] = {
            "answers": {
                "agent": {"choice": choice, "confidence": confidence}
            }
        }
        if block_reason is not None:
            body["prompt_feedback"] = {"block_reason": block_reason}
        self._defaults["/v1beta/decisions"] = _ProgrammedReply(
            status=status,
            json_body=body,
            raw_body=raw_body,
            delay_sec=delay_sec,
        )

    def set_handler(
        self,
        endpoint: str,
        handler: Callable[[CapturedRequest], Awaitable[web.Response]],
    ) -> None:
        self._handlers[endpoint] = handler

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        path = request.path
        raw_body = await request.read()
        parsed_json: dict[str, Any] | None = None
        if raw_body:
            try:
                loaded = json.loads(raw_body.decode("utf-8"))
                if isinstance(loaded, dict):
                    parsed_json = loaded
            except Exception:
                parsed_json = None

        captured = CapturedRequest(
            endpoint=path,
            method=request.method,
            path=path,
            headers=dict(request.headers),
            raw_body=raw_body,
            json_body=parsed_json,
            timestamp=time.monotonic(),
        )
        self.requests.append(captured)

        self.active_concurrent += 1
        if self.active_concurrent > self.max_observed_concurrent:
            self.max_observed_concurrent = self.active_concurrent

        try:
            custom_handler = self._handlers.get(path) or self._handlers.get("*")
            if custom_handler is not None:
                return await custom_handler(captured)

            reply: _ProgrammedReply | None = None
            for key in (path, "*"):
                q = self._queues.get(key)
                if q:
                    reply = q.popleft()
                    break
            if reply is None:
                reply = self._defaults.get(path) or _ProgrammedReply(
                    status=404,
                    json_body={"error": f"unhandled path {path}"},
                )

            if reply.delay_sec > 0:
                await asyncio.sleep(reply.delay_sec)

            if reply.drop_connection:
                if request.transport is not None:
                    request.transport.close()
                raise web.HTTPInternalServerError(text="connection dropped")

            if reply.raw_body is not None:
                return web.Response(
                    status=reply.status,
                    body=reply.raw_body,
                    content_type="application/json",
                )
            return web.json_response(
                reply.json_body if reply.json_body is not None else {},
                status=reply.status,
            )
        finally:
            self.active_concurrent -= 1

    async def start(self) -> MockDecisionServer:
        if self._runner is not None:
            return self
        app = web.Application(client_max_size=32 * 1024 * 1024)
        app.router.add_post("/v1/systemone", self._handle)
        app.router.add_post("/v1beta/decisions", self._handle)
        app.router.add_route("*", "/{tail:.*}", self._handle)
        self._app = app
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await self._site.start()
        sockets = self._site._server.sockets if self._site._server else []
        if not sockets:
            raise RuntimeError("Failed to bind MockDecisionServer socket")
        self.port = int(sockets[0].getsockname()[1])
        return self

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
        self._runner = None
        self._site = None
        self._app = None
        self.port = 0

    async def __aenter__(self) -> MockDecisionServer:
        return await self.start()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop()


class FakeProvider(Provider):
    """Authentic ``Provider`` subclass recording ``text_chat`` invocations."""

    def __init__(
        self,
        provider_id: str,
        responses: list[LLMResponse | Exception] | None = None,
    ) -> None:
        super().__init__(
            {
                "id": provider_id,
                "type": "openai_chat_completion",
                "model": f"mock-{provider_id}",
            },
            {},
        )
        self.provider_id = provider_id
        self.model_name = f"mock-{provider_id}"
        self._responses: deque[LLMResponse | Exception] = deque(responses or [])
        self.calls: list[dict[str, Any]] = []
        self._key = "mock-provider-key"

    def meta(self) -> ProviderMeta:
        return ProviderMeta(
            id=self.provider_id,
            model=self.model_name,
            type="openai_chat_completion",
            provider_type=ProviderType.CHAT_COMPLETION,
        )

    def get_current_key(self) -> str:
        return self._key

    def set_key(self, key: str) -> None:
        self._key = key

    async def get_models(self) -> list[str]:
        return [self.model_name]

    def enqueue(self, item: LLMResponse | Exception) -> None:
        self._responses.append(item)

    async def text_chat(
        self,
        prompt: str | None = None,
        session_id: str | None = None,
        image_urls: list[str] | None = None,
        audio_urls: list[str] | None = None,
        func_tool: ToolSet | None = None,
        contexts: list[dict] | None = None,
        system_prompt: str | None = None,
        tool_calls_result: Any = None,
        model: str | None = None,
        extra_user_content_parts: list[Any] | None = None,
        tool_choice: str = "auto",
        request_max_retries: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append(
            {
                "prompt": prompt,
                "session_id": session_id,
                "image_urls": list(image_urls) if image_urls is not None else None,
                "audio_urls": list(audio_urls) if audio_urls is not None else None,
                "func_tool": func_tool,
                "contexts": contexts,
                "system_prompt": system_prompt,
                "tool_calls_result": tool_calls_result,
                "model": model,
                "extra_user_content_parts": (
                    list(extra_user_content_parts)
                    if extra_user_content_parts is not None
                    else None
                ),
                "tool_choice": tool_choice,
                "request_max_retries": request_max_retries,
                "kwargs": dict(kwargs),
            }
        )
        if self._responses:
            nxt = self._responses.popleft()
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt
        return LLMResponse(
            role="assistant",
            completion_text=f"response from {self.provider_id}",
        )


class FakeConversationManager:
    """In-memory ``ConversationManager`` returning authentic ``Conversation`` rows."""

    def __init__(self) -> None:
        self._curr_cids: dict[str, str] = {}
        self._conversations: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def seed_history(
        self,
        umo: str,
        messages: list[dict[str, Any]],
        cid: str = "conv-1",
    ) -> None:
        self._curr_cids[umo] = cid
        self._conversations[(umo, cid)] = list(messages)

    async def get_curr_conversation_id(self, umo: str) -> str | None:
        return self._curr_cids.get(umo)

    async def get_conversation(
        self,
        umo: str,
        conversation_id: str | None,
        create_if_not_exists: bool = False,
    ) -> Conversation | None:
        if not conversation_id:
            return None
        msgs = self._conversations.get((umo, conversation_id))
        if msgs is None:
            if not create_if_not_exists:
                return None
            msgs = []
            self._conversations[(umo, conversation_id)] = msgs
        return Conversation(
            platform_id="mock",
            user_id=umo,
            cid=conversation_id,
            history=json.dumps(msgs, ensure_ascii=False),
        )


class FakePersonaManager:
    """Test double supporting AstrBot ``>=4.24.0`` sync & async persona lookups."""

    def __init__(self) -> None:
        self.personas: list[Persona] = []
        self.personas_v3: list[dict[str, Any]] = []

    def add_persona(self, persona_id: str, system_prompt: str) -> Persona:
        persona = Persona(
            persona_id=persona_id,
            system_prompt=system_prompt,
        )
        self.personas.append(persona)
        self.personas_v3.append(
            {
                "name": persona_id,
                "prompt": system_prompt,
                "begin_dialogs": [],
                "mood_imitation_dialogs": [],
                "tools": None,
                "skills": None,
                "custom_error_message": None,
                "_begin_dialogs_processed": [],
                "_mood_imitation_dialogs_processed": "",
            }
        )
        return persona

    async def get_persona(self, persona_id: str) -> Persona:
        for p in self.personas:
            if p.persona_id == persona_id:
                return p
        raise ValueError(f"Persona {persona_id!r} not found")

    def get_persona_v3_by_id(self, persona_id: str | None) -> dict[str, Any] | None:
        if not persona_id:
            return None
        for p in self.personas_v3:
            if p.get("name") == persona_id:
                return p
        return None


class FakeContext(Context):
    """Minimal authentic ``Context`` surface used by AstrBot Star plugins."""

    def __init__(self, *, wake_prefixes: Sequence[str] = ()) -> None:
        self.conversation_manager = FakeConversationManager()
        self.persona_manager = FakePersonaManager()
        self.provider_manager = SimpleNamespace(
            inst_map={},
            provider_insts=[],
        )
        self._wake_prefixes: list[str] = [str(p) for p in wake_prefixes if str(p)]
        self._legacy_personas: list[dict[str, str]] = []

    def register_provider(
        self,
        provider_id: str,
        responses: list[LLMResponse | Exception] | None = None,
    ) -> FakeProvider:
        provider = FakeProvider(provider_id=provider_id, responses=responses)
        self.provider_manager.inst_map[provider_id] = provider
        self.provider_manager.provider_insts = [
            p for p in self.provider_manager.provider_insts if p.provider_id != provider_id
        ]
        self.provider_manager.provider_insts.append(provider)
        return provider

    def get_provider_by_id(self, provider_id: str) -> FakeProvider | None:
        return self.provider_manager.inst_map.get(provider_id)

    def get_all_providers(self) -> list[FakeProvider]:
        return list(self.provider_manager.provider_insts)

    def set_wake_prefixes(self, prefixes: Sequence[str]) -> None:
        self._wake_prefixes = [str(p) for p in prefixes if str(p)]

    def add_legacy_persona(self, persona_id: str, prompt: str) -> None:
        self._legacy_personas.append({"name": persona_id, "prompt": prompt})

    def get_config(self, umo: str | None = None) -> dict[str, Any]:
        return {
            "wake_prefix": list(self._wake_prefixes),
            "persona": list(self._legacy_personas),
        }

    def get_registered_star(self, star_name: str) -> StarMetadata | None:
        for meta in star_map.values():
            if meta.name == star_name:
                return meta
        return None

    def get_all_stars(self) -> list[StarMetadata]:
        return list(star_map.values())


def build_event(
    *,
    message_str: str = "",
    components: list[Any] | None = None,
    is_private: bool = True,
    is_wake: bool = True,
    self_id: str = "bot_1001",
    user_id: str = "user_2002",
    session_id: str = "sess_1",
    group_id: str = "group_9001",
    extras: dict[str, Any] | None = None,
) -> AstrMessageEvent:
    """Build an authentic AstrBot 4.29.0 ``AstrMessageEvent``."""
    msg = AstrBotMessage()
    msg.self_id = str(self_id)
    msg.session_id = str(session_id)
    msg.message_id = f"msg_{uuid.uuid4().hex[:8]}"
    msg.type = MessageType.FRIEND_MESSAGE if is_private else MessageType.GROUP_MESSAGE
    msg.sender = MessageMember(user_id=str(user_id), nickname=f"nick_{user_id}")
    msg.group = None if is_private else Group(group_id=str(group_id), group_name="test-group")
    if components is not None:
        msg.message = list(components)
    elif message_str:
        msg.message = [Plain(text=message_str)]
    else:
        msg.message = []
    msg.message_str = message_str
    msg.raw_message = {}

    platform_meta = PlatformMetadata(
        name="mock_platform",
        description="E2E Mock Platform",
        id="mock_platform",
    )
    event = AstrMessageEvent(
        message_str=message_str,
        message_obj=msg,
        platform_meta=platform_meta,
        session_id=str(session_id),
    )
    event.is_wake = bool(is_wake)
    event.is_at_or_wake_command = bool(is_wake)
    event.session = MessageSession(
        platform_name=platform_meta.id,
        message_type=msg.type,
        session_id=str(session_id),
    )
    if extras:
        for k, v in extras.items():
            event.set_extra(k, v)
    return event


def _async_return(value: str) -> Callable[[], Awaitable[str]]:
    async def _fn() -> str:
        return value

    return _fn


def _async_raise(err: Exception) -> Callable[[], Awaitable[str]]:
    async def _fn() -> str:
        raise err

    return _fn


def make_media_image(
    file_path: str | Path | None = None,
    *,
    convert_result: str | None = None,
    convert_error: Exception | None = None,
) -> Image:
    """Create an authentic ``Image`` component with optional ``convert_to_file_path`` hook."""
    if file_path is not None:
        comp = Image.fromFileSystem(str(file_path))
    else:
        comp = Image.fromBytes(TINY_PNG_BYTES)
    if convert_error is not None:
        object.__setattr__(comp, "convert_to_file_path", _async_raise(convert_error))
    elif convert_result is not None:
        object.__setattr__(comp, "convert_to_file_path", _async_return(convert_result))
    return comp


def make_media_record(
    file_path: str | Path | None = None,
    *,
    convert_result: str | None = None,
    convert_error: Exception | None = None,
) -> Record:
    """Create an authentic ``Record`` component with optional ``convert_to_file_path`` hook."""
    if file_path is not None:
        comp = Record.fromFileSystem(str(file_path))
    else:
        import base64

        comp = Record.fromBase64(base64.b64encode(TINY_WAV_BYTES).decode("ascii"))
    if convert_error is not None:
        object.__setattr__(comp, "convert_to_file_path", _async_raise(convert_error))
    elif convert_result is not None:
        object.__setattr__(comp, "convert_to_file_path", _async_return(convert_result))
    return comp


def make_media_audio(
    *,
    convert_result: str | None = None,
    convert_error: Exception | None = None,
) -> Any:
    """Create a component whose ``type(comp).__name__ == 'Audio'`` for edge testing."""
    audio_cls = type("Audio", (), {})
    comp = audio_cls()
    if convert_error is not None:
        comp.convert_to_file_path = _async_raise(convert_error)
    elif convert_result is not None:
        comp.convert_to_file_path = _async_return(convert_result)
    else:
        comp.convert_to_file_path = _async_return("")
    return comp


def build_provider_request(
    *,
    prompt: str = "hello",
    system_prompt: str = "BASE_SYSTEM",
    session_id: str = "sess_1",
    func_tool: ToolSet | None = None,
    extra_user_content_parts: list[Any] | None = None,
    contexts: list[dict] | None = None,
    image_urls: list[str] | None = None,
    audio_urls: list[str] | None = None,
) -> ProviderRequest:
    """Build an authentic ``ProviderRequest``."""
    return ProviderRequest(
        prompt=prompt,
        session_id=session_id,
        system_prompt=system_prompt,
        func_tool=func_tool,
        extra_user_content_parts=(
            list(extra_user_content_parts)
            if extra_user_content_parts is not None
            else []
        ),
        contexts=list(contexts) if contexts is not None else [],
        image_urls=list(image_urls) if image_urls is not None else [],
        audio_urls=list(audio_urls) if audio_urls is not None else [],
    )


def build_toolset(specs: Sequence[tuple[str, str | None]]) -> ToolSet:
    """Build an authentic ``ToolSet`` of ``FunctionTool`` objects from ``(name, module_path)`` pairs."""
    tools: list[FunctionTool] = []
    for name, module_path in specs:
        tools.append(
            FunctionTool(
                name=name,
                description=f"Mock tool {name}",
                parameters={"type": "object", "properties": {}},
                handler_module_path=module_path,
            )
        )
    return ToolSet(tools=tools)


@contextmanager
def registered_star_plugins(module_to_plugin: dict[str, str]) -> Iterator[None]:
    """Temporarily populate ``star_map`` entries for tool-plugin ownership tests."""
    previous: dict[str, StarMetadata | None] = {}
    for mod_path, plugin_name in module_to_plugin.items():
        previous[mod_path] = star_map.get(mod_path)
        star_map[mod_path] = StarMetadata(
            name=plugin_name,
            module_path=mod_path,
            activated=True,
        )
    try:
        yield
    finally:
        for mod_path, old_meta in previous.items():
            if old_meta is None:
                star_map.pop(mod_path, None)
            else:
                star_map[mod_path] = old_meta


def build_run_context(
    context: FakeContext,
    event: AstrMessageEvent,
    messages: Sequence[tuple[str, Any] | Message],
) -> ContextWrapper[AstrAgentContext]:
    """Build an authentic ``ContextWrapper[AstrAgentContext]`` for ``on_agent_done``."""
    built_msgs: list[Message] = []
    for item in messages:
        if isinstance(item, Message):
            built_msgs.append(item)
        else:
            role, content = item
            if isinstance(content, str):
                built_msgs.append(Message(role=role, content=[TextPart(text=content)]))
            else:
                built_msgs.append(Message(role=role, content=content))
    agent_ctx = AstrAgentContext(context=context, event=event)
    return ContextWrapper(context=agent_ctx, messages=built_msgs)


@contextmanager
def capture_astrbot_logs(level: int = logging.DEBUG) -> Iterator[list[logging.LogRecord]]:
    """Capture log records emitted via ``astrbot.api.logger``."""
    records: list[logging.LogRecord] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _ListHandler(level=level)
    targets: list[logging.Logger] = []
    seen_ids: set[int] = set()
    candidates: list[Any] = [astrbot_api_logger, logging.getLogger("astrbot")]
    try:
        from astrbot.core.log import LogManager

        candidates.append(LogManager.get_plugin_logger(PLUGIN_NAME))
    except Exception:
        pass
    for candidate in candidates:
        if isinstance(candidate, logging.Logger) and id(candidate) not in seen_ids:
            seen_ids.add(id(candidate))
            targets.append(candidate)

    old_levels = {id(lg): lg.level for lg in targets}
    for lg in targets:
        if lg.level == logging.NOTSET or lg.level > level:
            lg.setLevel(level)
        lg.addHandler(handler)
    try:
        yield records
    finally:
        for lg in targets:
            lg.removeHandler(handler)
            lg.setLevel(old_levels[id(lg)])


def load_plugin_class(
    plugin_root: Path = PLUGIN_ROOT,
    *,
    reload_module: bool = False,
) -> type[Star]:
    """Dynamically load ``SnippetRouterPlugin`` from ``main.py`` at test execution time."""
    main_path = plugin_root / "main.py"
    if not main_path.is_file():
        raise PluginNotReadyError(f"Plugin entrypoint not found: {main_path}")

    resolved_main = main_path.resolve()
    mod: Any = None

    if not reload_module:
        for mod_name in (_LOADED_MODULE_NAME, "main"):
            existing = sys.modules.get(mod_name)
            existing_file = getattr(existing, "__file__", None)
            if existing_file and Path(existing_file).resolve() == resolved_main:
                mod = existing
                break

    if mod is None:
        mod_name = _LOADED_MODULE_NAME
        if reload_module:
            stale_handlers = [
                h
                for h in star_handlers_registry._handlers
                if h.handler_module_path == mod_name
            ]
            for h in stale_handlers:
                star_handlers_registry.remove(h)
            for full_name, h in list(star_handlers_registry.star_handlers_map.items()):
                if h.handler_module_path == mod_name:
                    star_handlers_registry.star_handlers_map.pop(full_name, None)
            if mod_name in sys.modules:
                sys.modules.pop(mod_name, None)

        spec = importlib.util.spec_from_file_location(mod_name, str(resolved_main))
        if spec is None or spec.loader is None:
            raise PluginNotReadyError(f"Cannot create module spec for {resolved_main}")

        mod = importlib.util.module_from_spec(spec)
        added_sys_path = False
        root_str = str(plugin_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
            added_sys_path = True
        try:
            sys.modules[mod_name] = mod
            if reload_module:
                code = compile(
                    resolved_main.read_text(encoding="utf-8"),
                    str(resolved_main),
                    "exec",
                )
                exec(code, mod.__dict__)
            else:
                spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
        finally:
            if added_sys_path and root_str in sys.path:
                sys.path.remove(root_str)

    plugin_cls = getattr(mod, "SnippetRouterPlugin", None)
    if plugin_cls is not None and isinstance(plugin_cls, type) and issubclass(plugin_cls, Star):
        return plugin_cls

    candidates = [
        obj
        for obj in vars(mod).values()
        if isinstance(obj, type)
        and issubclass(obj, Star)
        and obj is not Star
        and obj.__module__ == mod.__name__
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise PluginNotReadyError(
        f"No SnippetRouterPlugin(Star) subclass found in {resolved_main}"
    )


def _unwrap_partial(fn: Any) -> Any:
    while isinstance(fn, functools.partial):
        fn = fn.func
    return fn


def _bind_plugin_handlers(plugin_instance: Star, config: Any) -> str:
    """Bind ``star_handlers_registry`` methods to ``plugin_instance`` cleanly."""
    mod_name = plugin_instance.__class__.__module__
    cls_name = plugin_instance.__class__.__name__

    # Prevent duplicate stale registrations of the same plugin class from firing.
    for other_mod, other_meta in list(star_map.items()):
        if other_mod != mod_name and (
            other_meta.name == PLUGIN_NAME
            or (
                other_meta.star_cls_type is not None
                and other_meta.star_cls_type.__name__ == cls_name
            )
        ):
            other_meta.activated = False

    meta = star_map.get(mod_name)
    if meta is None:
        meta = StarMetadata(
            name=PLUGIN_NAME,
            star_cls_type=plugin_instance.__class__,
            module_path=mod_name,
            activated=True,
            star_cls=plugin_instance,
            config=config if isinstance(config, AstrBotConfig) else None,
        )
        star_map[mod_name] = meta
    else:
        meta.name = PLUGIN_NAME
        meta.activated = True
        meta.star_cls_type = plugin_instance.__class__
        meta.star_cls = plugin_instance
        if isinstance(config, AstrBotConfig):
            meta.config = config

    for handler in star_handlers_registry.get_handlers_by_module_name(mod_name):
        raw_fn = _unwrap_partial(handler.handler)
        handler.handler = functools.partial(raw_fn, plugin_instance)

    return mod_name


def get_plugin_handlers(plugin_instance: Star) -> dict[EventType, list[Any]]:
    """Return ``star_handlers_registry`` handlers for ``plugin_instance``, sorted by priority."""
    mod_name = plugin_instance.__class__.__module__
    grouped: dict[EventType, list[Any]] = {}
    for handler in star_handlers_registry.get_handlers_by_module_name(mod_name):
        grouped.setdefault(handler.event_type, []).append(handler)
    for et, items in grouped.items():
        items.sort(key=lambda h: -int(h.extras_configs.get("priority", 0)))
    return grouped


class PluginHarness:
    """End-to-end driver wiring ``MockDecisionServer``, ``FakeContext``, and ``SnippetRouterPlugin``."""

    def __init__(
        self,
        *,
        server: MockDecisionServer,
        context: FakeContext,
        plugin: Star,
        plugin_module: str,
        temp_dir: tempfile.TemporaryDirectory[str],
    ) -> None:
        self.server = server
        self.context = context
        self.plugin = plugin
        self.plugin_module = plugin_module
        self._temp_dir = temp_dir

    @classmethod
    async def create(
        cls,
        config: dict[str, Any] | None | object = _DEFAULT_CONFIG_SENTINEL,
        *,
        agents: list[dict[str, Any]] | None = None,
        config_factory: Callable[[MockDecisionServer], dict[str, Any] | None] | None = None,
        wake_prefixes: Sequence[str] = (),
    ) -> PluginHarness:
        server = await MockDecisionServer().start()
        temp_dir = tempfile.TemporaryDirectory(prefix="astrbot_e2e_media_")
        context = FakeContext(wake_prefixes=wake_prefixes)
        try:
            plugin_cls = load_plugin_class()
            if config_factory is not None:
                cfg: Any = config_factory(server)
                if isinstance(cfg, dict) and agents is not None:
                    cfg = dict(cfg)
                    cfg["agents"] = agents
            elif config is _DEFAULT_CONFIG_SENTINEL:
                cfg = {
                    "decision_backend": "jev",
                    "typesafe_api_key": "test-jev-key",
                    "api_url": server.jev_url,
                    "allow_insecure_http": False,
                    "jev_model": "jev-latest",
                    "gemini_api_key": "test-gemini-key",
                    "gemini_model": "gemini-decision-1",
                    "gemini_api_url": server.gemini_url,
                    "gemini_multimodal": True,
                    "media_max_mb": 10.0,
                    "jev_timeout": 3.0,
                    "min_confidence": 0.55,
                    "share_context_with_jev": False,
                    "skip_commands": True,
                    "only_wake_in_group": True,
                    "history_rounds": 2,
                    "max_concurrency": 4,
                    "agents": list(agents) if agents is not None else [],
                }
            elif config is None:
                cfg = None
            else:
                cfg = dict(config)
                if agents is not None:
                    cfg["agents"] = list(agents)

            plugin = plugin_cls(context, cfg)
            mod_name = _bind_plugin_handlers(plugin, cfg)
            return cls(
                server=server,
                context=context,
                plugin=plugin,
                plugin_module=mod_name,
                temp_dir=temp_dir,
            )
        except Exception:
            await server.stop()
            temp_dir.cleanup()
            raise

    def make_temp_file(self, name: str, data: bytes) -> Path:
        path = Path(self._temp_dir.name) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def _ensure_event_plugin_scope(self, event: AstrMessageEvent) -> None:
        if getattr(event, "plugins_name", None) is None:
            event.plugins_name = [PLUGIN_NAME]

    async def run_message_route(self, event: AstrMessageEvent) -> None:
        self._ensure_event_plugin_scope(event)
        handlers = [
            h
            for h in star_handlers_registry.get_handlers_by_event_type(
                EventType.AdapterMessageEvent,
                only_activated=True,
                plugins_name=event.plugins_name,
            )
            if h.handler_module_path == self.plugin_module
        ]
        cfg = getattr(self.plugin, "config", None) or {}
        for handler in handlers:
            passed = True
            for flt in handler.event_filters:
                passed = flt.filter(event, cfg)
                if not passed:
                    break
            if not passed:
                continue
            async for _ in call_handler(event, handler.handler):
                if event.is_stopped():
                    return

    async def run_llm_request(
        self,
        event: AstrMessageEvent,
        req: ProviderRequest,
        *,
        mid_priority_hook: Callable[[AstrMessageEvent, ProviderRequest], Awaitable[None]] | None = None,
    ) -> None:
        self._ensure_event_plugin_scope(event)
        if event.get_extra("provider_request") is None:
            event.set_extra("provider_request", req)

        if mid_priority_hook is None:
            await call_event_hook(event, EventType.OnLLMRequestEvent, req)
            return

        handlers = [
            h
            for h in star_handlers_registry.get_handlers_by_event_type(
                EventType.OnLLMRequestEvent,
                only_activated=True,
                plugins_name=event.plugins_name,
            )
            if h.handler_module_path == self.plugin_module
        ]
        high = [h for h in handlers if int(h.extras_configs.get("priority", 0)) > 0]
        low = [h for h in handlers if int(h.extras_configs.get("priority", 0)) <= 0]

        for h in high:
            await h.handler(event, req)
            if event.is_stopped():
                return
        await mid_priority_hook(event, req)
        if event.is_stopped():
            return
        for h in low:
            await h.handler(event, req)
            if event.is_stopped():
                return

    async def run_llm_response(
        self,
        event: AstrMessageEvent,
        resp: LLMResponse,
    ) -> None:
        self._ensure_event_plugin_scope(event)
        await call_event_hook(event, EventType.OnLLMResponseEvent, resp)

    async def run_agent_done(
        self,
        event: AstrMessageEvent,
        run_context: ContextWrapper[AstrAgentContext],
        resp: LLMResponse,
    ) -> None:
        self._ensure_event_plugin_scope(event)
        await call_event_hook(event, EventType.OnAgentDoneEvent, run_context, resp)

    async def run_full_turn(
        self,
        event: AstrMessageEvent,
        req: ProviderRequest,
        *,
        primary_response: LLMResponse | None = None,
        run_context: ContextWrapper[AstrAgentContext] | None = None,
        mid_priority_hook: Callable[[AstrMessageEvent, ProviderRequest], Awaitable[None]] | None = None,
    ) -> tuple[LLMResponse, ContextWrapper[AstrAgentContext]]:
        await self.run_message_route(event)
        event.set_extra("provider_request", req)
        await self.run_llm_request(event, req, mid_priority_hook=mid_priority_hook)

        resp = primary_response or LLMResponse(
            role="assistant",
            completion_text="primary ok",
        )
        if run_context is None:
            initial_text = (
                resp.completion_text
                if resp.completion_text is not None
                else "error response"
            )
            run_context = build_run_context(
                self.context,
                event,
                [
                    ("user", req.prompt or ""),
                    ("assistant", initial_text),
                ],
            )
        await MainAgentHooks().on_agent_done(run_context, resp)
        return resp, run_context

    async def close(self) -> None:
        try:
            terminate = getattr(self.plugin, "terminate", None)
            if terminate is not None:
                await terminate()
        finally:
            await self.server.stop()
            try:
                self._temp_dir.cleanup()
            except Exception:
                shutil.rmtree(self._temp_dir.name, ignore_errors=True)


__all__ = [
    "PLUGIN_NAME",
    "PLUGIN_ROOT",
    "TINY_PNG_BYTES",
    "TINY_WAV_BYTES",
    "CapturedRequest",
    "FakeContext",
    "FakeConversationManager",
    "FakePersonaManager",
    "FakeProvider",
    "MockDecisionServer",
    "PluginHarness",
    "PluginNotReadyError",
    "TextPart",
    "build_event",
    "build_provider_request",
    "build_run_context",
    "build_toolset",
    "capture_astrbot_logs",
    "dump_messages_with_checkpoints",
    "get_plugin_handlers",
    "load_plugin_class",
    "make_media_audio",
    "make_media_image",
    "make_media_record",
    "registered_star_plugins",
]
