"""Non-mutating, deterministically ordered ToolSet whitelist filter."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

def _get_toolset_cls() -> Any:
    try:
        from astrbot.core.agent.tool import ToolSet

        return ToolSet
    except Exception:  # pragma: no cover - fallback for isolated unit tests
        return None


def _get_default_star_map() -> Any:
    try:
        from astrbot.core.star.star import star_map

        return star_map
    except Exception:  # pragma: no cover
        try:
            from astrbot.core.star.star_handler import star_map

            return star_map
        except Exception:
            return None


def parse_allowlist(raw: Iterable[str] | str | None) -> set[str] | None:
    """Parse tool whitelist config.

    Returns ``None`` when wildcard ``"*"`` is present (allow all tools),
    otherwise a ``set[str]`` (empty set = fail-closed, deny all tools).
    """
    items: list[str] = []
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, Iterable) and not isinstance(raw, (bytes, bytearray)):
        items = [
            entry.strip()
            for entry in raw
            if isinstance(entry, str) and entry.strip()
        ]
    if "*" in items:
        return None
    return set(items)


def is_tool_allowed(
    tool: Any,
    allow: set[str],
    *,
    star_map: Mapping[str, Any] | None = None,
    logger: Any = None,
    warn_state: dict[str, bool] | None = None,
) -> bool:
    """Fail-closed match by exact tool name or owning plugin name via ``star_map``."""
    name = str(getattr(tool, "name", "") or "").strip()
    if name and name in allow:
        return True

    mp = getattr(tool, "handler_module_path", None)
    if not mp:
        return False

    active_map = _get_default_star_map() if star_map is None else star_map
    if active_map is None:
        if logger is not None and (warn_state is None or not warn_state.get("star_map")):
            logger.warning(
                "[SnippetRouter] 无法读取插件映射（star_map 不可用），"
                "白名单只能按工具名精确匹配"
            )
            if warn_state is not None:
                warn_state["star_map"] = True
        return False

    plugin = active_map.get(mp)
    if plugin is None:
        return False
    plugin_name = str(getattr(plugin, "name", "") or "").strip()
    return bool(plugin_name) and plugin_name in allow


def _new_toolset(original: Any, tools: list[Any]) -> Any:
    """Construct a fresh ToolSet instance without mutating *original*."""
    toolset_cls = _get_toolset_cls()
    if toolset_cls is not None and isinstance(original, toolset_cls):
        return toolset_cls(tools=tools)
    cls = type(original)
    try:
        return cls(tools=tools)
    except TypeError:
        try:
            return cls(tools)
        except TypeError:
            if toolset_cls is not None:
                return toolset_cls(tools=tools)
            raise


def filter_toolset(
    func_tool: Any,
    tools_config: Iterable[str] | str | None,
    *,
    mode: str = "whitelist",
    star_map: Mapping[str, Any] | None = None,
    logger: Any = None,
    warn_state: dict[str, bool] | None = None,
) -> Any:
    """Return a fresh, deterministically sorted ToolSet matching *tools_config*.

    - Whitelist mode (default):
      - Wildcard ``"*"``: returns *func_tool* untouched.
      - Empty allowlist: returns a fresh empty ``ToolSet`` (fail-closed).
      - Non-empty allowlist: keeps matching tools sorted by ``(tool.name, handler_module_path)``.
    - Blacklist mode:
      - Wildcard ``"*"``: returns a fresh empty ``ToolSet`` (exclude all).
      - Empty blacklist: returns *func_tool* untouched (exclude nothing).
      - Non-empty blacklist: excludes matching tools and sorts the remainder.
    - Never mutates ``func_tool`` or ``func_tool.tools`` in place.
    """
    if func_tool is None:
        return None

    norm_mode = str(mode or "whitelist").strip().lower()
    if norm_mode not in ("whitelist", "blacklist"):
        norm_mode = "whitelist"

    selected = parse_allowlist(tools_config)

    raw_tools = getattr(func_tool, "tools", None)
    if not isinstance(raw_tools, Sequence) or isinstance(
        raw_tools, (str, bytes, bytearray)
    ):
        return func_tool

    if norm_mode == "whitelist":
        if selected is None:
            return func_tool
        if not selected:
            return _new_toolset(func_tool, [])
        kept = [
            tool
            for tool in raw_tools
            if is_tool_allowed(
                tool,
                selected,
                star_map=star_map,
                logger=logger,
                warn_state=warn_state,
            )
        ]
    else:
        if selected is None:
            return _new_toolset(func_tool, [])
        if not selected:
            return func_tool
        kept = [
            tool
            for tool in raw_tools
            if not is_tool_allowed(
                tool,
                selected,
                star_map=star_map,
                logger=logger,
                warn_state=warn_state,
            )
        ]

    kept.sort(
        key=lambda t: (
            str(getattr(t, "name", "") or ""),
            str(getattr(t, "handler_module_path", "") or ""),
        )
    )
    return _new_toolset(func_tool, kept)


def _resolve_tool_owner(
    tool: Any,
    star_map: Mapping[str, Any] | None,
) -> str:
    mp = getattr(tool, "handler_module_path", None)
    if mp and star_map is not None:
        plugin = star_map.get(mp)
        if plugin is not None:
            plugin_name = str(getattr(plugin, "name", "") or "").strip()
            if plugin_name:
                return plugin_name
    return "MCP/内建"


def _iter_registered_tools(context: Any) -> list[Any]:
    if context is None:
        return []
    llm_tools = None
    get_mgr = getattr(context, "get_llm_tool_manager", None)
    if callable(get_mgr):
        try:
            llm_tools = get_mgr()
        except Exception:
            llm_tools = None
    if llm_tools is None:
        pm = getattr(context, "provider_manager", None)
        llm_tools = getattr(pm, "llm_tools", None)
    if llm_tools is None:
        return []
    raw = getattr(llm_tools, "func_list", None)
    if raw is None:
        raw = getattr(llm_tools, "tools", None)
    if isinstance(raw, Iterable) and not isinstance(raw, (str, bytes, bytearray, Mapping)):
        return list(raw)
    return []


def collect_registered_tool_options(
    context: Any,
    *,
    star_map: Mapping[str, Any] | None = None,
    extra_selected: Iterable[str] = (),
) -> tuple[list[str], list[str]]:
    """Collect ``(options, labels)`` for all currently registered AstrBot tools."""
    options: list[str] = ["*"]
    labels: list[str] = ["*（全部工具）"]

    active_map = _get_default_star_map() if star_map is None else star_map
    discovered: list[tuple[str, str]] = []
    seen_names: set[str] = {"*"}

    for tool in _iter_registered_tools(context):
        name = str(getattr(tool, "name", "") or "").strip()
        if not name or name in seen_names:
            continue
        seen_names.add(name)
        owner = _resolve_tool_owner(tool, active_map)
        discovered.append((owner, name))

    discovered.sort(key=lambda item: (item[0], item[1]))
    for owner, name in discovered:
        options.append(name)
        labels.append(f"{name} ({owner})")

    for raw in extra_selected:
        if not isinstance(raw, str):
            continue
        item = raw.strip()
        if not item or item in seen_names:
            continue
        seen_names.add(item)
        options.append(item)
        labels.append(f"{item} (已配置)")

    return options, labels


def sync_tools_schema_options(
    config: Any,
    context: Any,
    *,
    star_map: Mapping[str, Any] | None = None,
    logger: Any = None,
) -> bool:
    """Populate in-memory ``config.schema`` tool options without modifying disk schema."""
    schema = getattr(config, "schema", None)
    if not isinstance(schema, dict):
        return False

    try:
        tools_meta = schema["agents"]["templates"]["agent"]["items"]["tools"]
    except (KeyError, TypeError):
        return False
    if not isinstance(tools_meta, dict):
        return False

    extra_selected: list[str] = []
    raw_agents = config.get("agents", []) if isinstance(config, Mapping) else []
    if isinstance(raw_agents, Iterable) and not isinstance(raw_agents, (str, bytes, bytearray)):
        for entry in raw_agents:
            if not isinstance(entry, Mapping):
                continue
            inner = entry.get("agent")
            agent_map = inner if isinstance(inner, Mapping) else entry
            raw_tools = agent_map.get("tools")
            if isinstance(raw_tools, str):
                extra_selected.extend(p.strip() for p in raw_tools.split(",") if p.strip())
            elif isinstance(raw_tools, Iterable) and not isinstance(raw_tools, (bytes, bytearray)):
                extra_selected.extend(
                    t.strip() for t in raw_tools if isinstance(t, str) and t.strip()
                )

    options, labels = collect_registered_tool_options(
        context,
        star_map=star_map,
        extra_selected=extra_selected,
    )
    tools_meta["options"] = options
    tools_meta["labels"] = labels
    if logger is not None:
        logger.debug(f"[SnippetRouter] 已同步 {len(options) - 1} 个可用工具到配置选项")
    return True
