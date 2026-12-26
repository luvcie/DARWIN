"""Data models and configuration helpers for the DARWIN T3 Code provider."""

from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

from ..config import ConfigurationError

# Canonical delimiter separating T3 providerInstanceId and model slug.
# Uses `::` rather than `/` so providers like OpenCode or Cline can keep
# slashes inside model IDs (e.g. `opencode::opencode/deepseek-v4.1-flash-free`).
T3_MODEL_SPEC_DELIMITER = "::"

# T3 Code's `t3_thread_launch.message` schema caps prompts at 120,000 chars.
T3_MAX_MESSAGE_CHARS = 120_000

# Runtime modes ranked from narrowest to broadest (matches T3 Code contracts).
T3_RUNTIME_MODE_ORDER: tuple[str, ...] = (
    "approval-required",
    "auto-accept-edits",
    "auto",
    "full-access",
)

# Reasoning option IDs advertised across T3 Code providers.
KNOWN_REASONING_OPTION_IDS: tuple[str, ...] = (
    "reasoningEffort",
    "effort",
    "thought_level",
    "variant",
)

VALID_INTERACTION_MODES = frozenset({"plan", "default"})
VALID_WORKSPACE_MODES = frozenset({"auto", "scratch", "project"})
VALID_THREAD_CLEANUP = frozenset({"delete_all", "delete_cruft", "archive", "settle", "keep"})


def _is_local_host(host: str) -> bool:
    """Allow plain HTTP only for loopback, private/link-local IPs, or dotless container hosts."""
    clean = host.strip().lower().strip("[]")
    if not clean:
        return False
    if clean in {"localhost", "host.docker.internal"}:
        return True
    try:
        ip = ipaddress.ip_address(clean)
    except ValueError:
        pass
    else:
        return ip.is_loopback or ip.is_private or ip.is_link_local
    if ":" in clean or clean.isdigit() or clean.startswith("0x"):
        return False
    return "." not in clean


def normalize_t3_endpoint(url: str) -> str:
    """Normalize a T3 Code origin or MCP URL to its `/mcp` endpoint."""
    raw = str(url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ConfigurationError(f"t3code.endpoint must be an http(s) URL, got {url!r}")
    if parsed.query or parsed.fragment:
        raise ConfigurationError(f"t3code.endpoint must not include query or fragment, got {url!r}")
    if parsed.scheme == "http" and not _is_local_host(parsed.hostname):
        raise ConfigurationError(
            f"t3code.endpoint {url!r} uses plain http to a public host; use https "
            "(http is allowed only for localhost, private IPs, and container hostnames)"
        )
    path = parsed.path.rstrip("/")
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if not path:
        return f"{origin}/mcp"
    return f"{origin}{path}"


def _resolve_optional_path(base_dir: Path | None, value: Any) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = (base_dir / path).resolve()
    return str(path)


@dataclass(frozen=True)
class T3CodeConfig:
    """Configuration for DARWIN's native T3 Code MCP backend."""

    endpoint: str = "http://localhost:3773/mcp"
    token_env: str = "DARWIN_T3CODE_TOKEN"
    token_file: str | None = None
    cleanup_token_env: str = "DARWIN_T3CODE_CLEANUP_TOKEN"
    cleanup_token_file: str | None = None
    discover_models: bool = True
    discovery_ttl_seconds: int = 60
    timeout_seconds: int = 600
    wait_slice_seconds: int = 15
    runtime_mode: str = "auto"
    interaction_mode: str = "plan"
    workspace_mode: str = "auto"
    project_id: str | None = None
    environment_id: str | None = None
    settle_threads: bool = True
    thread_cleanup: str = "delete_all"
    title_prefix: str = "DARWIN"
    max_prompt_chars: int = 115_000
    reasoning_effort: str | None = None
    options: dict[str, str | bool] = field(default_factory=dict)
    fallback_enabled: bool = True
    fallback_on_usage_limit: bool = True
    fallback_on_error: bool = True
    fallback_targets: tuple[str, ...] = ()

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any] | None,
        *,
        base_dir: Path | None = None,
    ) -> "T3CodeConfig":
        raw = dict(data or {})
        env_endpoint = os.environ.get("DARWIN_T3CODE_ENDPOINT", "").strip()
        endpoint = normalize_t3_endpoint(
            env_endpoint or raw.get("endpoint") or "http://localhost:3773/mcp"
        )
        token_env = str(raw.get("token_env") or "DARWIN_T3CODE_TOKEN").strip()
        env_token_file = os.environ.get("DARWIN_T3CODE_TOKEN_FILE", "").strip()
        token_file = _resolve_optional_path(
            base_dir, env_token_file or raw.get("token_file")
        )
        cleanup_token_env = str(
            raw.get("cleanup_token_env") or "DARWIN_T3CODE_CLEANUP_TOKEN"
        ).strip()
        cleanup_token_file = _resolve_optional_path(base_dir, raw.get("cleanup_token_file"))

        runtime_mode = str(raw.get("runtime_mode") or "auto").strip()
        if runtime_mode not in T3_RUNTIME_MODE_ORDER:
            raise ConfigurationError(
                f"t3code.runtime_mode must be one of {', '.join(T3_RUNTIME_MODE_ORDER)}"
            )
        interaction_mode = str(raw.get("interaction_mode") or "plan").strip()
        if interaction_mode not in VALID_INTERACTION_MODES:
            raise ConfigurationError("t3code.interaction_mode must be 'plan' or 'default'")
        workspace_mode = str(raw.get("workspace_mode") or "auto").strip()
        if workspace_mode not in VALID_WORKSPACE_MODES:
            raise ConfigurationError("t3code.workspace_mode must be 'auto', 'scratch', or 'project'")
        env_cleanup = os.environ.get("DARWIN_T3CODE_THREAD_CLEANUP", "").strip()
        thread_cleanup = str(env_cleanup or raw.get("thread_cleanup") or "delete_all").strip()
        if thread_cleanup not in VALID_THREAD_CLEANUP:
            raise ConfigurationError(
                f"t3code.thread_cleanup must be one of {', '.join(sorted(VALID_THREAD_CLEANUP))}"
            )

        timeout_seconds = int(raw.get("timeout_seconds", 600))
        if timeout_seconds <= 0:
            raise ConfigurationError("t3code.timeout_seconds must be positive")
        wait_slice_seconds = int(raw.get("wait_slice_seconds", 15))
        if not 1 <= wait_slice_seconds <= 60:
            raise ConfigurationError("t3code.wait_slice_seconds must be between 1 and 60")
        discovery_ttl_seconds = int(raw.get("discovery_ttl_seconds", 60))
        if discovery_ttl_seconds < 0:
            raise ConfigurationError("t3code.discovery_ttl_seconds must be non-negative")
        max_prompt_chars = int(raw.get("max_prompt_chars", 115_000))
        if not 2_000 <= max_prompt_chars <= T3_MAX_MESSAGE_CHARS:
            raise ConfigurationError(
                f"t3code.max_prompt_chars must be between 2000 and {T3_MAX_MESSAGE_CHARS}"
            )

        fallback_raw = raw.get("fallback")
        if isinstance(fallback_raw, dict):
            fb_enabled = bool(fallback_raw.get("enabled", True))
            fb_usage = bool(fallback_raw.get("on_usage_limit", True))
            fb_error = bool(fallback_raw.get("on_error", True))
            fb_list = fallback_raw.get("targets") or fallback_raw.get("providers") or []
        else:
            fb_enabled = bool(raw.get("fallback_enabled", True))
            fb_usage = bool(raw.get("fallback_on_usage_limit", True))
            fb_error = bool(raw.get("fallback_on_error", True))
            fb_list = raw.get("fallback_targets") or []

        fallback_targets = tuple(
            str(item).strip() for item in fb_list if str(item or "").strip()
        )
        raw_options = raw.get("options") or {}
        options = {str(k): v for k, v in raw_options.items()} if isinstance(raw_options, dict) else {}

        return cls(
            endpoint=endpoint,
            token_env=token_env,
            token_file=token_file,
            cleanup_token_env=cleanup_token_env,
            cleanup_token_file=cleanup_token_file,
            discover_models=bool(raw.get("discover_models", True)),
            discovery_ttl_seconds=discovery_ttl_seconds,
            timeout_seconds=timeout_seconds,
            wait_slice_seconds=wait_slice_seconds,
            runtime_mode=runtime_mode,
            interaction_mode=interaction_mode,
            workspace_mode=workspace_mode,
            project_id=str(raw["project_id"]).strip() if raw.get("project_id") else None,
            environment_id=(
                str(raw["environment_id"]).strip() if raw.get("environment_id") else None
            ),
            settle_threads=bool(raw.get("settle_threads", True)),
            thread_cleanup=thread_cleanup,
            title_prefix=str(raw.get("title_prefix") or "DARWIN").strip(),
            max_prompt_chars=max_prompt_chars,
            reasoning_effort=(
                str(raw["reasoning_effort"]).strip() if raw.get("reasoning_effort") else None
            ),
            options=options,
            fallback_enabled=fb_enabled,
            fallback_on_usage_limit=fb_usage,
            fallback_on_error=fb_error,
            fallback_targets=fallback_targets,
        )


@dataclass(frozen=True)
class T3CodeModelSpec:
    """Parsed T3 Code model target."""

    provider_instance_id: str | None
    model: str | None


def format_t3code_model_spec(provider_instance_id: str | None, model: str | None) -> str:
    """Format a T3 provider instance ID and model slug into canonical `<provider>::<model>`."""
    prov = (provider_instance_id or "").strip()
    mod = (model or "").strip()
    if prov and mod:
        return f"{prov}{T3_MODEL_SPEC_DELIMITER}{mod}"
    return prov or mod


def parse_t3code_model_spec(
    spec: str | None,
    *,
    default_provider: str | None = None,
    known_provider_ids: set[str] | None = None,
) -> T3CodeModelSpec:
    """Parse `<providerInstanceId>::<model>`, bare `<providerInstanceId>`, or bare `<model>`."""
    raw = (spec or "").strip()
    if not raw or raw in {"default", "t3code-default", "auto"}:
        return T3CodeModelSpec(provider_instance_id=default_provider, model=None)

    if T3_MODEL_SPEC_DELIMITER in raw:
        prov, mod = raw.split(T3_MODEL_SPEC_DELIMITER, 1)
        return T3CodeModelSpec(
            provider_instance_id=prov.strip() or default_provider,
            model=mod.strip() or None,
        )

    if known_provider_ids and raw in known_provider_ids:
        return T3CodeModelSpec(provider_instance_id=raw, model=None)

    if default_provider:
        return T3CodeModelSpec(provider_instance_id=default_provider, model=raw)

    if "/" not in raw and not re.search(r"\d", raw):
        return T3CodeModelSpec(provider_instance_id=raw, model=None)

    return T3CodeModelSpec(provider_instance_id=None, model=raw)


@dataclass(frozen=True)
class T3OptionCapability:
    """A configurable model option advertised by T3 Code."""

    id: str
    values: tuple[str | bool, ...] = ()
    default: str | bool | None = None


@dataclass(frozen=True)
class T3ModelCapability:
    """A model advertised by a T3 Code provider instance."""

    id: str
    label: str | None = None
    options: tuple[T3OptionCapability, ...] = ()

    @property
    def display_label(self) -> str:
        return self.label or self.id

    def reasoning_option(self) -> T3OptionCapability | None:
        for known_id in KNOWN_REASONING_OPTION_IDS:
            for opt in self.options:
                if opt.id == known_id:
                    return opt
        return None


@dataclass(frozen=True)
class T3ProviderCapability:
    """A provider instance discovered from T3 Code's `orchestrator_capabilities`."""

    provider_instance_id: str
    driver_kind: str
    display_name: str
    models: tuple[T3ModelCapability, ...] = ()
    omitted_models: int = 0
    runtime_modes: tuple[str, ...] = ()
    can_run_child_task: bool = True
    constraints: tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        disabled = any("disabled" in c.lower() for c in self.constraints)
        return not disabled and (self.can_run_child_task or bool(self.models))

    def supported_runtime_modes(self) -> tuple[str, ...]:
        return self.runtime_modes or T3_RUNTIME_MODE_ORDER

    def find_model(self, model_id: str) -> T3ModelCapability | None:
        for model in self.models:
            if model.id == model_id:
                return model
        return None


@dataclass(frozen=True)
class T3CapabilitiesSnapshot:
    """Parsed result of T3 Code's `orchestrator_capabilities` tool."""

    providers: tuple[T3ProviderCapability, ...] = ()
    runtime_mode: str = "approval-required"
    interaction_mode: str = "plan"
    features: dict[str, Any] = field(default_factory=dict)

    def available_providers(self) -> list[T3ProviderCapability]:
        return [p for p in self.providers if p.available]

    def find_provider(self, identifier: str) -> T3ProviderCapability | None:
        needle = identifier.strip().lower()
        if not needle:
            return None
        ordered = [p for p in self.providers if p.available] + [
            p for p in self.providers if not p.available
        ]
        for p in ordered:
            if p.provider_instance_id.lower() == needle:
                return p
        for p in ordered:
            if p.driver_kind.lower() == needle or p.display_name.lower() == needle:
                return p
        alias_map = {
            "claude": ("claudeagent", "claude"),
            "claude-code": ("claudeagent", "claude"),
            "claude_code": ("claudeagent", "claude"),
            "gemini": ("antigravity", "gemini"),
            "google": ("antigravity", "gemini"),
            "openai": ("codex",),
            "opencode": ("opencode",),
        }
        for target_alias in alias_map.get(needle, ()):
            for p in ordered:
                if (
                    p.provider_instance_id.lower() == target_alias
                    or p.driver_kind.lower() == target_alias
                    or p.display_name.lower() == target_alias
                ):
                    return p
        return None

    def find_provider_for_model(
        self, model_id: str
    ) -> tuple[T3ProviderCapability, T3ModelCapability] | None:
        for p in self.available_providers():
            found = p.find_model(model_id)
            if found is not None:
                return p, found
        return None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "T3CapabilitiesSnapshot":
        providers: list[T3ProviderCapability] = []
        for raw_p in payload.get("providers") or []:
            if not isinstance(raw_p, dict):
                continue
            models: list[T3ModelCapability] = []
            for raw_m in raw_p.get("models") or []:
                if not isinstance(raw_m, dict) or not raw_m.get("id"):
                    continue
                opts: list[T3OptionCapability] = []
                for raw_o in raw_m.get("options") or []:
                    if not isinstance(raw_o, dict) or not raw_o.get("id"):
                        continue
                    opts.append(
                        T3OptionCapability(
                            id=str(raw_o["id"]),
                            values=tuple(raw_o.get("values") or ()),
                            default=raw_o.get("default"),
                        )
                    )
                models.append(
                    T3ModelCapability(
                        id=str(raw_m["id"]),
                        label=str(raw_m["label"]) if raw_m.get("label") else None,
                        options=tuple(opts),
                    )
                )
            providers.append(
                T3ProviderCapability(
                    provider_instance_id=str(raw_p.get("providerInstanceId") or ""),
                    driver_kind=str(raw_p.get("driverKind") or ""),
                    display_name=str(
                        raw_p.get("displayName") or raw_p.get("providerInstanceId") or ""
                    ),
                    models=tuple(models),
                    omitted_models=int(raw_p.get("omittedModels") or 0),
                    runtime_modes=tuple(str(m) for m in (raw_p.get("runtimeModes") or ())),
                    can_run_child_task=bool(raw_p.get("canRunChildTask", True)),
                    constraints=tuple(str(c) for c in (raw_p.get("constraints") or ())),
                )
            )
        return cls(
            providers=tuple(providers),
            runtime_mode=str(payload.get("runtimeMode") or "approval-required"),
            interaction_mode=str(payload.get("interactionMode") or "plan"),
            features=dict(payload.get("features") or {}),
        )


@dataclass
class T3ThreadExecutionRecord:
    """Diagnostic record for a single T3 Code thread execution."""

    thread_id: str
    run_id: str | None
    link: str | None
    provider_instance_id: str
    model: str
    executed_model: str | None
    role: str
    status: str
    duration_ms: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "run_id": self.run_id,
            "link": self.link,
            "provider_instance_id": self.provider_instance_id,
            "model": self.model,
            "executed_model": self.executed_model,
            "role": self.role,
            "status": self.status,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }
