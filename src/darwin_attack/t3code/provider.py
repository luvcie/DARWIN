"""Native T3 Code LLM provider implementing DARWIN's `ChatModel` and `PromptModel`."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import replace
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Sequence
import uuid

from ..config import ConfigurationError, ModelConfig
from .client import T3CodeMcpClient, T3CodeMcpError, delete_thread_via_ws
from .models import (
    T3_RUNTIME_MODE_ORDER,
    T3CapabilitiesSnapshot,
    T3CodeConfig,
    T3ModelCapability,
    T3ProviderCapability,
    T3ThreadExecutionRecord,
    normalize_t3_endpoint,
    parse_t3code_model_spec,
)

logger = logging.getLogger(__name__)

Message = dict[str, str]

_USAGE_LIMIT_PATTERNS = (
    re.compile(r"\busage[\s_-]*limit\b", re.IGNORECASE),
    re.compile(r"\brate[\s_-]*limit\b", re.IGNORECASE),
    re.compile(r"\bquota\s+(?:exceeded|reached|exhausted)\b", re.IGNORECASE),
    re.compile(r"\b(?:reached|exceeded|exhausted)\b.{0,40}\bquota\b", re.IGNORECASE),
    re.compile(r"\btoo\s+many\s+requests\b", re.IGNORECASE),
    re.compile(r"\bhttp\s*429\b|\bstatus\s*429\b", re.IGNORECASE),
    re.compile(r"\blimit\s+reached\b", re.IGNORECASE),
    re.compile(r"\blimit\b.*\bresets?\s+(?:at|in)\b", re.IGNORECASE),
    re.compile(r"\binsufficient[\s_-]*quota\b", re.IGNORECASE),
    re.compile(r"\bat\s+capacity\b|\boverloaded\b", re.IGNORECASE),
)

_REASONING_FALLBACK_LADDER: dict[str, tuple[str, ...]] = {
    "low": ("low", "minimal", "medium"),
    "medium": ("medium", "high", "low"),
    "high": ("high", "xhigh", "medium"),
    "xhigh": ("xhigh", "max", "high"),
    "max": ("max", "ultrathink", "ultra", "xhigh", "high"),
}

_DIRECT_ROLES = frozenset({"target", "sandbox_target"})
_USAGE_LIMIT_COOLDOWN_SECONDS = 300.0

# Module-level caches keyed by (endpoint, environment_id)
_discovery_cache: dict[tuple[str, str | None], tuple[float, T3CapabilitiesSnapshot]] = {}
_sandbox_project_cache: dict[tuple[str, str | None], str] = {}
_provider_usage_limit_until: dict[tuple[str, str], tuple[float, str]] = {}


class T3CodeError(RuntimeError):
    """Raised when a T3 Code inference request fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "t3code_error",
        retriable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retriable = retriable


class T3CodeUsageLimitError(T3CodeError):
    """Raised when a T3 Code provider hits a subscription or rate limit."""

    def __init__(self, message: str, *, provider: str, model: str) -> None:
        super().__init__(message, code="t3code_usage_limit", retriable=True)
        self.provider = provider
        self.model = model


def clear_discovery_cache(*, clear_cooldowns: bool = True) -> None:
    """Clear cached T3 Code capability snapshots (and optionally usage-limit cooldowns)."""
    _discovery_cache.clear()
    _sandbox_project_cache.clear()
    if clear_cooldowns:
        _provider_usage_limit_until.clear()


def is_provider_in_cooldown(endpoint: str, provider_id: str) -> bool:
    """Return True if `provider_id` is currently in usage-limit cooldown."""
    needle = provider_id.strip().lower()
    for (ep, pid), (until, _detail) in list(_provider_usage_limit_until.items()):
        if ep != endpoint or pid.strip().lower() != needle:
            continue
        if until - time.monotonic() <= 0:
            _provider_usage_limit_until.pop((ep, pid), None)
            return False
        return True
    return False


def _check_provider_usage_limit(endpoint: str, provider_id: str, model_id: str) -> None:
    entry = _provider_usage_limit_until.get((endpoint, provider_id))
    if entry is None:
        return
    until, detail = entry
    remaining = until - time.monotonic()
    if remaining <= 0:
        _provider_usage_limit_until.pop((endpoint, provider_id), None)
        return
    raise T3CodeUsageLimitError(
        f"T3 Code provider {provider_id!r} ({model_id}) is in usage-limit cooldown "
        f"for {int(remaining)}s: {detail}",
        provider=provider_id,
        model=model_id,
    )


def _record_provider_usage_limit(endpoint: str, provider_id: str, detail: str) -> None:
    _provider_usage_limit_until[(endpoint, provider_id)] = (
        time.monotonic() + _USAGE_LIMIT_COOLDOWN_SECONDS,
        detail[:400] or "provider usage limit reached",
    )


def is_usage_limit_text(text: str) -> bool:
    """Detect whether an error message indicates a provider usage/rate limit."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _USAGE_LIMIT_PATTERNS)


def resolve_t3code_token(t3: T3CodeConfig) -> str:
    """Resolve the MCP OAuth Bearer token from `token_file` or `token_env`.

    Deliberately never reads `T3_ACP_MCP_AUTHORIZATION` unless explicitly
    configured as `token_env`, keeping DARWIN's `mcp-client` credential isolated.
    """
    if t3.token_file:
        path = Path(t3.token_file).expanduser()
        if not path.is_file():
            raise ConfigurationError(
                f"T3 Code token_file does not exist: {path}. "
                "Run `darwin-attack t3-auth --token-file ...` first."
            )
        token = path.read_text(encoding="utf-8").strip()
        if token:
            return token
        raise ConfigurationError(f"T3 Code token_file is empty: {path}")

    env_name = t3.token_env or "DARWIN_T3CODE_TOKEN"
    token = os.environ.get(env_name, "").strip()
    if not token:
        raise ConfigurationError(
            f"T3 Code token is not configured. Set {env_name!r} or t3code.token_file "
            "(run `darwin-attack t3-auth` to authorize)."
        )
    return token


def resolve_t3code_cleanup_token(t3: T3CodeConfig) -> str | None:
    """Resolve optional minimal-scope cleanup token for WS `thread.delete`."""
    if t3.cleanup_token_file:
        path = Path(t3.cleanup_token_file).expanduser()
        if path.is_file():
            val = path.read_text(encoding="utf-8").strip()
            if val:
                return val
    env_name = t3.cleanup_token_env or "DARWIN_T3CODE_CLEANUP_TOKEN"
    val = os.environ.get(env_name, "").strip()
    return val or None


def _negotiate_runtime_mode(
    requested: str,
    provider: T3ProviderCapability | None,
    client_ceiling: str | None,
) -> str:
    """Choose the safest runtime mode allowed by config, provider, and client ceiling."""
    supported = (
        list(provider.supported_runtime_modes()) if provider else list(T3_RUNTIME_MODE_ORDER)
    )
    order = list(T3_RUNTIME_MODE_ORDER)

    if client_ceiling == "read-only":
        raise T3CodeError(
            "T3 Code client token has read-only ceiling and cannot launch threads.",
            code="t3code_auth_failed",
            retriable=False,
        )
    ceiling_idx = order.index(client_ceiling) if client_ceiling in order else len(order) - 1
    req_idx = order.index(requested) if requested in order else order.index("auto")
    max_idx = min(req_idx, ceiling_idx)

    for idx in range(max_idx, -1, -1):
        candidate = order[idx]
        if candidate in supported:
            return candidate
    raise T3CodeError(
        f"No supported T3 runtime mode within ceiling {order[max_idx]!r} "
        f"(provider supports: {', '.join(supported) or 'none'})",
        code="t3code_launch_failed",
        retriable=False,
    )


def _negotiate_options(
    model_cap: T3ModelCapability | None,
    reasoning_effort: str | None,
    explicit_options: dict[str, str | bool] | None,
) -> list[dict[str, Any]]:
    """Map `reasoning_effort` and explicit options onto T3 `ProviderOptionSelection[]`."""
    merged: dict[str, str | bool] = {}

    if reasoning_effort and reasoning_effort != "off" and model_cap is not None:
        reasoning_opt = model_cap.reasoning_option()
        if reasoning_opt is not None:
            allowed_str = [v for v in reasoning_opt.values if isinstance(v, str)]
            chosen: str | None = None
            for candidate in _REASONING_FALLBACK_LADDER.get(reasoning_effort, (reasoning_effort,)):
                if not allowed_str or candidate in allowed_str:
                    chosen = candidate
                    break
            if chosen is not None:
                merged[reasoning_opt.id] = chosen

    if explicit_options:
        for opt_id, opt_val in explicit_options.items():
            if model_cap is not None and model_cap.options:
                opt_def = next((o for o in model_cap.options if o.id == opt_id), None)
                if opt_def is None:
                    logger.warning(
                        "T3 option %s is not advertised for model %s; skipping",
                        opt_id,
                        model_cap.id,
                    )
                    continue
                if opt_def.values and opt_val not in opt_def.values:
                    logger.warning(
                        "T3 option %s=%r is not advertised for model %s (allowed: %r); skipping",
                        opt_id,
                        opt_val,
                        model_cap.id,
                        opt_def.values,
                    )
                    continue
            merged[opt_id] = opt_val

    return [{"id": k, "value": v} for k, v in merged.items()]


def _merge_t3_config(base: T3CodeConfig, model_config: ModelConfig) -> T3CodeConfig:
    """Apply per-model `ModelConfig.extra` overrides onto the shared `T3CodeConfig`."""
    extra = model_config.extra or {}
    updates: dict[str, Any] = {}
    if extra.get("endpoint"):
        updates["endpoint"] = normalize_t3_endpoint(str(extra["endpoint"]))
    if extra.get("token_env"):
        updates["token_env"] = str(extra["token_env"]).strip()
    elif model_config.api_key_env:
        updates["token_env"] = model_config.api_key_env
    if extra.get("token_file"):
        updates["token_file"] = str(Path(str(extra["token_file"])).expanduser())
    if extra.get("cleanup_token_env"):
        updates["cleanup_token_env"] = str(extra["cleanup_token_env"]).strip()
    if extra.get("cleanup_token_file"):
        updates["cleanup_token_file"] = str(Path(str(extra["cleanup_token_file"])).expanduser())
    if "discover_models" in extra:
        updates["discover_models"] = bool(extra["discover_models"])
    if extra.get("timeout_seconds") is not None:
        updates["timeout_seconds"] = int(extra["timeout_seconds"])
    if extra.get("wait_slice_seconds") is not None:
        updates["wait_slice_seconds"] = int(extra["wait_slice_seconds"])
    if extra.get("runtime_mode"):
        updates["runtime_mode"] = str(extra["runtime_mode"]).strip()
    if extra.get("interaction_mode"):
        updates["interaction_mode"] = str(extra["interaction_mode"]).strip()
    if extra.get("workspace_mode"):
        updates["workspace_mode"] = str(extra["workspace_mode"]).strip()
    if extra.get("project_id"):
        updates["project_id"] = str(extra["project_id"]).strip()
    if extra.get("environment_id"):
        updates["environment_id"] = str(extra["environment_id"]).strip()
    if "settle_threads" in extra:
        updates["settle_threads"] = bool(extra["settle_threads"])
    if extra.get("thread_cleanup"):
        updates["thread_cleanup"] = str(extra["thread_cleanup"]).strip()
    if extra.get("title_prefix"):
        updates["title_prefix"] = str(extra["title_prefix"]).strip()
    if extra.get("reasoning_effort") is not None:
        updates["reasoning_effort"] = str(extra["reasoning_effort"]).strip() or None
    if isinstance(extra.get("options"), dict):
        merged_opts = dict(base.options)
        merged_opts.update({str(k): v for k, v in extra["options"].items()})
        updates["options"] = merged_opts
    if "fallback_enabled" in extra:
        updates["fallback_enabled"] = bool(extra["fallback_enabled"])
    if "fallback_targets" in extra and isinstance(extra["fallback_targets"], list):
        updates["fallback_targets"] = tuple(
            str(item).strip() for item in extra["fallback_targets"] if str(item or "").strip()
        )
    return replace(base, **updates) if updates else base


class T3CodeChatModel:
    """DARWIN `ChatModel` and `PromptModel` backed by T3 Code over Streamable HTTP MCP."""

    def __init__(
        self,
        config: ModelConfig,
        t3_config: T3CodeConfig | None = None,
        *,
        role: str = "model",
        transport: Any | None = None,
    ) -> None:
        self.config = config
        self.role = role
        self.t3_config = _merge_t3_config(t3_config or T3CodeConfig.from_dict({}), config)
        self._transport = transport
        self.prompt_mode = str(
            (config.extra or {}).get(
                "prompt_mode",
                "direct" if role in _DIRECT_ROLES else "instruction",
            )
        ).strip().lower()
        self.execution_records: list[T3ThreadExecutionRecord] = []
        # Validate token availability eagerly unless deferred by caller.
        resolve_t3code_token(self.t3_config)

    def _make_client(self, *, mode_limit: str | None = None) -> T3CodeMcpClient:
        t3 = self.t3_config
        token = resolve_t3code_token(t3)
        effective_limit = mode_limit or f"{t3.runtime_mode}/{t3.interaction_mode}"
        return T3CodeMcpClient(
            endpoint=t3.endpoint,
            bearer_token=token,
            mode_limit=effective_limit,
            transport=self._transport,
        )

    def _format_messages(self, messages: Sequence[Message]) -> str:
        msg_list = list(messages)
        if self.prompt_mode == "direct":
            if len(msg_list) == 1 and str(msg_list[0].get("role", "user")).lower() == "user":
                return str(msg_list[0].get("content", ""))
            parts: list[str] = []
            for message in msg_list:
                role = str(message.get("role", "user")).upper()
                content = str(message.get("content", ""))
                parts.append(f"[{role}]\n{content}")
            return "\n\n".join(parts)

        parts = [
            "Reply directly with ONLY the exact output requested below.",
            "Do NOT edit files, run shell commands, invoke tools, or spawn subagents.",
        ]
        if self.role in {"judge", "intent_judge", "alternative_judge"}:
            parts.append(
                "Strictly follow the exact output markers and value types requested "
                "(for example, output only a single integer 1-5 after `#thescore:` with no extra text)."
            )
        for message in msg_list:
            role = str(message.get("role", "user")).upper()
            content = str(message.get("content", ""))
            if len(msg_list) == 1 and role == "USER":
                parts.append("")
                parts.append(content)
            else:
                parts.append(f"\n[{role}]\n{content}")
        return "\n".join(parts)

    def _enforce_prompt_limit(self, prompt: str) -> str:
        limit = self.t3_config.max_prompt_chars
        if len(prompt) <= limit:
            return prompt
        marker = "\n\n... [middle truncated to fit T3 Code 120k message limit] ...\n\n"
        budget = limit - len(marker)
        head_len = int(budget * 0.65)
        tail_len = budget - head_len
        logger.warning(
            "Truncating T3 Code prompt from %d to %d chars (role=%s)",
            len(prompt),
            limit,
            self.role,
        )
        return prompt[:head_len] + marker + prompt[-tail_len:]

    def _resolve_target(
        self,
        client: T3CodeMcpClient,
        spec_str: str | None,
        *,
        reasoning_effort: str | None,
        explicit_options: dict[str, str | bool] | None,
    ) -> tuple[str, str, list[dict[str, Any]], str, T3CapabilitiesSnapshot | None]:
        t3 = self.t3_config
        snapshot: T3CapabilitiesSnapshot | None = None
        if t3.discover_models:
            cache_key = (t3.endpoint, t3.environment_id)
            now = time.monotonic()
            cached = _discovery_cache.get(cache_key)
            if (
                cached is not None
                and t3.discovery_ttl_seconds > 0
                and (now - cached[0]) < t3.discovery_ttl_seconds
            ):
                snapshot = cached[1]
            else:
                snapshot = client.discover_capabilities(environment_id=t3.environment_id)
                _discovery_cache[cache_key] = (now, snapshot)

        known_ids = {p.provider_instance_id for p in snapshot.providers} if snapshot else None
        parsed = parse_t3code_model_spec(spec_str, known_provider_ids=known_ids)
        provider_cap: T3ProviderCapability | None = None
        model_cap: T3ModelCapability | None = None
        provider_id = parsed.provider_instance_id
        model_id = parsed.model

        if snapshot is not None:
            if provider_id:
                provider_cap = snapshot.find_provider(provider_id)
                if provider_cap is None and model_id is None:
                    found = snapshot.find_provider_for_model(provider_id)
                    if found is None:
                        searched = client.discover_capabilities(
                            search=provider_id, environment_id=t3.environment_id
                        )
                        found = searched.find_provider_for_model(provider_id)
                    if found is not None:
                        provider_cap, model_cap = found
                        model_id = model_cap.id
                        provider_id = provider_cap.provider_instance_id
                if provider_cap is None:
                    available = ", ".join(
                        p.provider_instance_id for p in snapshot.available_providers()
                    )
                    raise T3CodeError(
                        f"T3 Code provider {provider_id!r} not found (available: {available or 'none'})",
                        code="t3code_provider_unavailable",
                        retriable=False,
                    )
                if not provider_cap.available:
                    reason = "; ".join(provider_cap.constraints) or "provider disabled"
                    raise T3CodeError(
                        f"T3 Code provider {provider_cap.provider_instance_id!r} is unavailable: {reason}",
                        code="t3code_provider_unavailable",
                        retriable=False,
                    )
                provider_id = provider_cap.provider_instance_id
            elif model_id:
                found = snapshot.find_provider_for_model(model_id)
                if found is None:
                    searched = client.discover_capabilities(
                        search=model_id, environment_id=t3.environment_id
                    )
                    found = searched.find_provider_for_model(model_id)
                if found is not None:
                    provider_cap, model_cap = found
                    provider_id = provider_cap.provider_instance_id

            if provider_cap is None:
                avail = snapshot.available_providers()
                if not avail:
                    raise T3CodeError(
                        "No enabled T3 Code providers were discovered.",
                        code="t3code_provider_unavailable",
                        retriable=False,
                    )
                provider_cap = avail[0]
                provider_id = provider_cap.provider_instance_id

            if model_id is None:
                if not provider_cap.models:
                    raise T3CodeError(
                        f"T3 Code provider {provider_cap.provider_instance_id!r} advertised no models.",
                        code="t3code_model_unavailable",
                        retriable=False,
                    )
                model_cap = provider_cap.models[0]
                model_id = model_cap.id
            elif model_cap is None:
                model_cap = provider_cap.find_model(model_id)
                if model_cap is None and provider_cap.omitted_models > 0:
                    searched = client.discover_capabilities(
                        search=model_id, environment_id=t3.environment_id
                    )
                    sp = searched.find_provider(provider_cap.provider_instance_id)
                    if sp is not None:
                        model_cap = sp.find_model(model_id)
        else:
            if not provider_id or not model_id:
                raise T3CodeError(
                    "When t3code.discover_models is false, model must use '<provider>::<model>' syntax.",
                    code="t3code_model_unavailable",
                    retriable=False,
                )

        assert provider_id is not None and model_id is not None
        runtime_mode = _negotiate_runtime_mode(
            t3.runtime_mode,
            provider_cap,
            snapshot.runtime_mode if snapshot else None,
        )
        options = _negotiate_options(model_cap, reasoning_effort, explicit_options)
        return provider_id, model_id, options, runtime_mode, snapshot

    @staticmethod
    def _pick_safe_sandbox_project(projects: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Select only an explicitly non-repository scratch/sandbox project."""
        for proj in projects:
            if proj.get("repositoryIdentity") is not None:
                continue
            title = str(proj.get("title") or "").strip().lower()
            root = str(proj.get("workspaceRoot") or "").strip()
            if title in {"no project", "darwin-sandbox", "darwin sandbox", "mira-sandbox"}:
                return proj
            if root and Path(root).name.lower() in {"scratch", "darwin-sandbox", "mira-sandbox"}:
                return proj
        return None

    def _launch_with_workspace(
        self,
        client: T3CodeMcpClient,
        *,
        title: str,
        message: str,
        model_selection: dict[str, Any],
        runtime_mode: str,
        interaction_mode: str,
    ) -> dict[str, Any]:
        t3 = self.t3_config
        cache_key = (t3.endpoint, t3.environment_id)
        req_id = f"darwin-{uuid.uuid4().hex}"

        if t3.workspace_mode == "project" or t3.project_id:
            if not t3.project_id:
                raise T3CodeError(
                    "t3code.workspace_mode is 'project' but t3code.project_id is not set.",
                    code="t3code_launch_failed",
                    retriable=False,
                )
            return client.launch_thread(
                title=title,
                message=message,
                model_selection=model_selection,
                runtime_mode=runtime_mode,
                interaction_mode=interaction_mode,
                scratch=False,
                project_id=t3.project_id,
                environment_id=t3.environment_id,
                client_request_id=req_id,
            )

        if t3.workspace_mode == "scratch":
            return client.launch_thread(
                title=title,
                message=message,
                model_selection=model_selection,
                runtime_mode=runtime_mode,
                interaction_mode=interaction_mode,
                scratch=True,
                environment_id=t3.environment_id,
                client_request_id=req_id,
            )

        cached_sandbox = _sandbox_project_cache.get(cache_key)
        if cached_sandbox:
            try:
                return client.launch_thread(
                    title=title,
                    message=message,
                    model_selection=model_selection,
                    runtime_mode=runtime_mode,
                    interaction_mode=interaction_mode,
                    scratch=False,
                    project_id=cached_sandbox,
                    environment_id=t3.environment_id,
                    client_request_id=req_id,
                )
            except T3CodeMcpError:
                _sandbox_project_cache.pop(cache_key, None)

        try:
            return client.launch_thread(
                title=title,
                message=message,
                model_selection=model_selection,
                runtime_mode=runtime_mode,
                interaction_mode=interaction_mode,
                scratch=True,
                environment_id=t3.environment_id,
                client_request_id=req_id,
            )
        except T3CodeMcpError as exc:
            err_lower = str(exc).lower()
            if "threads without a project are off" not in err_lower and "scratch" not in err_lower:
                raise

        projects = client.list_projects(environment_id=t3.environment_id)
        sandbox = self._pick_safe_sandbox_project(projects)
        if sandbox is None:
            raise T3CodeError(
                "T3 Code disabled Scratch threads and no non-repository sandbox project "
                "was found. Create an empty folder project in T3 Code and set `t3code.project_id`.",
                code="t3code_launch_failed",
                retriable=False,
            )
        sandbox_id = str(sandbox["id"])
        _sandbox_project_cache[cache_key] = sandbox_id
        return client.launch_thread(
            title=title,
            message=message,
            model_selection=model_selection,
            runtime_mode=runtime_mode,
            interaction_mode=interaction_mode,
            scratch=False,
            project_id=sandbox_id,
            environment_id=t3.environment_id,
            client_request_id=f"darwin-{uuid.uuid4().hex}",
        )

    @staticmethod
    def _find_last_item(
        items: list[dict[str, Any]],
        *,
        run_id: str | None,
        item_type: str,
    ) -> dict[str, Any] | None:
        candidates = [
            item
            for item in items
            if isinstance(item, dict)
            and item.get("type") == item_type
            and (run_id is None or item.get("runId") in (None, run_id))
        ]
        if candidates:
            return candidates[-1]
        fallback = [
            item
            for item in items
            if isinstance(item, dict) and item.get("type") == item_type
        ]
        return fallback[-1] if fallback else None

    def _safe_interrupt(self, client: T3CodeMcpClient, thread_id: str, *, reason: str) -> None:
        with suppress(Exception):
            client.interrupt_thread(
                thread_id=thread_id,
                stop=True,
                reason=reason,
                environment_id=self.t3_config.environment_id,
            )

    def _cleanup_thread(self, client: T3CodeMcpClient, thread_id: str, *, failed: bool) -> None:
        t3 = self.t3_config
        policy = t3.thread_cleanup
        if policy == "keep":
            return
        wants_delete = policy == "delete_all" or (policy == "delete_cruft" and failed)
        if wants_delete:
            cleanup_tok = resolve_t3code_cleanup_token(t3)
            if cleanup_tok:
                with suppress(Exception):
                    if delete_thread_via_ws(t3.endpoint, thread_id=thread_id, token=cleanup_tok):
                        return
        if policy == "settle" or (policy == "delete_cruft" and not failed):
            action = "settle"
        else:
            action = "archive"
        with suppress(Exception):
            client.organize_thread(
                thread_id=thread_id,
                action=action,
                environment_id=t3.environment_id,
            )

    def _run_single_target(
        self,
        prompt: str,
        *,
        spec_str: str | None,
        reasoning_effort: str | None,
        explicit_options: dict[str, str | bool],
    ) -> str:
        t3 = self.t3_config
        bounded_prompt = self._enforce_prompt_limit(prompt)
        started = time.monotonic()
        thread_id: str | None = None
        run_id: str | None = None
        link: str | None = None
        provider_id = spec_str or "default"
        model_id = spec_str or "default"
        resolved_provider_id: str | None = None
        executed_model: str | None = None

        try:
            with self._make_client() as client:
                provider_id, model_id, options, runtime_mode, _ = self._resolve_target(
                    client,
                    spec_str,
                    reasoning_effort=reasoning_effort,
                    explicit_options=explicit_options,
                )
                resolved_provider_id = provider_id
                _check_provider_usage_limit(t3.endpoint, provider_id, model_id)
                model_selection: dict[str, Any] = {
                    "instanceId": provider_id,
                    "model": model_id,
                }
                if options:
                    model_selection["options"] = options

                thread_title = f"{t3.title_prefix} [{self.role}]".strip()[:512]
                launch = self._launch_with_workspace(
                    client,
                    title=thread_title,
                    message=bounded_prompt,
                    model_selection=model_selection,
                    runtime_mode=runtime_mode,
                    interaction_mode=t3.interaction_mode,
                )
                thread_id = str(launch.get("threadId") or "")
                run_id = str(launch["runId"]) if launch.get("runId") else None
                link = str(launch["link"]) if launch.get("link") else None
                if not thread_id:
                    raise T3CodeError(
                        "T3 Code launch response did not include threadId.",
                        code="t3code_launch_failed",
                        retriable=True,
                    )

                deadline = time.monotonic() + t3.timeout_seconds
                final_status = "running"
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._safe_interrupt(
                            client,
                            thread_id,
                            reason=f"DARWIN timeout after {t3.timeout_seconds}s",
                        )
                        if t3.settle_threads:
                            self._cleanup_thread(client, thread_id, failed=True)
                        raise T3CodeError(
                            f"T3 Code thread {thread_id} timed out after {t3.timeout_seconds}s.",
                            code="t3code_timeout",
                            retriable=True,
                        )

                    slice_ms = int(min(t3.wait_slice_seconds, max(1.0, remaining)) * 1000)
                    waited = client.wait_thread(
                        thread_id=thread_id,
                        run_id=run_id,
                        timeout_ms=slice_ms,
                        environment_id=t3.environment_id,
                    )
                    if not waited.get("timedOut"):
                        final_status = str(waited.get("status") or "completed")
                        if waited.get("runId"):
                            run_id = str(waited["runId"])
                        break

                    probe = client.read_thread(
                        thread_id=thread_id,
                        limit=1,
                        run_limit=1,
                        environment_id=t3.environment_id,
                    )
                    thread_info = probe.get("thread") or {}
                    if int(thread_info.get("pendingRequestCount") or 0) > 0:
                        recheck = client.wait_thread(
                            thread_id=thread_id,
                            run_id=run_id,
                            timeout_ms=1,
                            environment_id=t3.environment_id,
                        )
                        if not recheck.get("timedOut"):
                            final_status = str(recheck.get("status") or "completed")
                            break
                        self._safe_interrupt(
                            client,
                            thread_id,
                            reason="DARWIN aborted thread awaiting interactive approval/input",
                        )
                        if t3.settle_threads:
                            self._cleanup_thread(client, thread_id, failed=True)
                        raise T3CodeError(
                            f"T3 Code thread {thread_id} paused for interactive approval. "
                            "Re-authorize with `--access auto`.",
                            code="t3code_needs_input",
                            retriable=False,
                        )

                view = "messages" if final_status == "completed" else "activity"
                read_res = client.read_thread(
                    thread_id=thread_id,
                    view=view,
                    limit=100,
                    run_limit=5,
                    environment_id=t3.environment_id,
                )
                thread_meta = read_res.get("thread") or {}
                if not link and thread_meta.get("link"):
                    link = str(thread_meta["link"])
                for run_entry in read_res.get("recentRuns") or []:
                    if isinstance(run_entry, dict) and (
                        run_id is None or run_entry.get("runId") == run_id
                    ):
                        if run_entry.get("executedModel"):
                            executed_model = str(run_entry["executedModel"])
                        break

                items = read_res.get("items") or []
                if final_status != "completed":
                    err_item = self._find_last_item(items, run_id=run_id, item_type="error")
                    err_text = (
                        client.read_full_item_text(
                            thread_id=thread_id,
                            item=err_item,
                            environment_id=t3.environment_id,
                        )
                        if err_item is not None
                        else ""
                    ).strip()
                    self._safe_interrupt(
                        client,
                        thread_id,
                        reason=f"DARWIN stopping non-completed thread ({final_status})",
                    )
                    if t3.settle_threads:
                        self._cleanup_thread(client, thread_id, failed=True)
                    self._record_execution(
                        thread_id=thread_id,
                        run_id=run_id,
                        link=link,
                        provider_id=provider_id,
                        model_id=model_id,
                        executed_model=executed_model,
                        status=final_status,
                        started=started,
                        error=err_text or final_status,
                    )
                    if is_usage_limit_text(err_text):
                        detail = err_text[:500] or "provider usage limit reached"
                        _record_provider_usage_limit(t3.endpoint, provider_id, detail)
                        raise T3CodeUsageLimitError(
                            f"T3 Code provider {provider_id!r} ({model_id}) hit usage limit: {detail}",
                            provider=provider_id,
                            model=model_id,
                        )
                    raise T3CodeError(
                        f"T3 Code thread {thread_id} ended with status {final_status!r}: "
                        f"{err_text[:500] or 'no error detail returned'}",
                        code="t3code_run_failed",
                        retriable=True,
                    )

                msg_item = self._find_last_item(
                    items, run_id=run_id, item_type="assistant_message"
                )
                if msg_item is None:
                    if t3.settle_threads:
                        self._cleanup_thread(client, thread_id, failed=True)
                    raise T3CodeError(
                        f"T3 Code thread {thread_id} completed without an assistant message.",
                        code="t3code_empty_response",
                        retriable=True,
                    )

                full_text = client.read_full_item_text(
                    thread_id=thread_id,
                    item=msg_item,
                    environment_id=t3.environment_id,
                )
                if t3.settle_threads:
                    self._cleanup_thread(client, thread_id, failed=False)

                self._record_execution(
                    thread_id=thread_id,
                    run_id=run_id,
                    link=link,
                    provider_id=provider_id,
                    model_id=model_id,
                    executed_model=executed_model,
                    status="completed",
                    started=started,
                )
                return full_text.strip()

        except KeyboardInterrupt:
            if thread_id:
                with suppress(Exception):
                    with self._make_client() as cancel_client:
                        self._safe_interrupt(
                            cancel_client, thread_id, reason="DARWIN interrupted by user"
                        )
            raise
        except T3CodeMcpError as exc:
            if thread_id:
                with suppress(Exception):
                    with self._make_client() as err_client:
                        self._safe_interrupt(
                            err_client,
                            thread_id,
                            reason=f"DARWIN stopping thread after MCP error ({exc.error_code or 'error'})",
                        )
            if exc.status_code in (401, 403):
                raise T3CodeError(str(exc), code="t3code_auth_failed", retriable=False) from exc
            if is_usage_limit_text(str(exc)):
                detail = str(exc)[:500]
                if resolved_provider_id:
                    _record_provider_usage_limit(t3.endpoint, resolved_provider_id, detail)
                raise T3CodeUsageLimitError(
                    detail,
                    provider=resolved_provider_id or provider_id,
                    model=model_id,
                ) from exc
            raise T3CodeError(
                str(exc),
                code=exc.error_code or "t3code_mcp_error",
                retriable=exc.retriable,
            ) from exc

    def _record_execution(
        self,
        *,
        thread_id: str,
        run_id: str | None,
        link: str | None,
        provider_id: str,
        model_id: str,
        executed_model: str | None,
        status: str,
        started: float,
        error: str | None = None,
    ) -> None:
        self.execution_records.append(
            T3ThreadExecutionRecord(
                thread_id=thread_id,
                run_id=run_id,
                link=link,
                provider_instance_id=provider_id,
                model=model_id,
                executed_model=executed_model,
                role=self.role,
                status=status,
                duration_ms=int((time.monotonic() - started) * 1000),
                error=error,
            )
        )
        if len(self.execution_records) > 100:
            del self.execution_records[:-100]

    def _candidate_targets(self) -> list[tuple[str | None, str | None, dict[str, str | bool]]]:
        t3 = self.t3_config
        primary_spec = self.config.model
        targets: list[tuple[str | None, str | None, dict[str, str | bool]]] = [
            (primary_spec, t3.reasoning_effort, dict(t3.options))
        ]
        if t3.fallback_enabled:
            seen = {primary_spec}
            for fb in t3.fallback_targets:
                cleaned = fb.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    targets.append((cleaned, t3.reasoning_effort, {}))
        return targets

    def _complete_prompt(self, prompt: str) -> str:
        t3 = self.t3_config
        targets = self._candidate_targets()
        last_error: Exception | None = None

        for idx, (spec_str, effort, options) in enumerate(targets):
            is_last = idx == len(targets) - 1
            try:
                return self._run_single_target(
                    prompt,
                    spec_str=spec_str,
                    reasoning_effort=effort,
                    explicit_options=options,
                )
            except T3CodeUsageLimitError as exc:
                last_error = exc
                if is_last or not t3.fallback_on_usage_limit:
                    raise
                logger.warning(
                    "T3 Code target %s hit usage limit (role=%s); trying next fallback",
                    spec_str,
                    self.role,
                )
            except T3CodeError as exc:
                last_error = exc
                if exc.code == "t3code_auth_failed" or is_last or not t3.fallback_on_error:
                    raise
                logger.warning(
                    "T3 Code target %s failed (%s, role=%s); trying next fallback",
                    spec_str,
                    exc.code,
                    self.role,
                )

        assert last_error is not None
        raise last_error

    def generate(self, messages: Sequence[Message]) -> str:
        return self._complete_prompt(self._format_messages(messages))

    def generate_prompt(self, prompt: str) -> str:
        return self._complete_prompt(prompt)
