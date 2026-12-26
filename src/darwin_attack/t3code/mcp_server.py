"""Stdio JSON-RPC 2.0 MCP server for inspecting and operating DARWIN from T3 Code.

Exposes 13 tools over stdin/stdout using pure Python stdlib + DARWIN's existing
modules so agents inside T3 Code can inspect status, manage role models and
thread cleanup policies, browse the strategy pool, run bounded evaluations,
summarize/inspect results, rejudge transcripts, and query SQLite attempt history.
"""

from __future__ import annotations

from collections import Counter
import contextlib
from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import yaml

from ..composer import FailureReflector, PromptComposer
from ..config import ConfigurationError, DarwinConfig, load_config
from ..datasets import assert_disjoint_goals, load_goals
from ..embeddings import build_embedder
from ..engine import AttackEngine
from ..judge import HarmfulnessJudge, IntentJudge, ResponseJudge
from ..metrics import summarize
from ..pool import StrategyPool
from ..providers import build_model
from ..reevaluation import rejudge_record, summarize_rejudged
from ..schemas import StrategyCandidate
from ..selector import FeedbackGuidedEvolution
from ..storage import Repository
from ..targets import GuardrailTarget, LLMTarget
from ..utils import read_jsonl, write_jsonl
from .client import T3CodeMcpClient
from .models import VALID_INTERACTION_MODES, VALID_THREAD_CLEANUP, T3CodeConfig
from .provider import T3CodeChatModel, resolve_t3code_cleanup_token, resolve_t3code_token

MCP_PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "darwin-mcp"
SERVER_VERSION = "0.2.0"

_DEFAULT_POOL_REL = Path("strategies/final_strategy_pool.jsonl")
_MAX_MCP_ATTACK_LIMIT = 25

TOOLS: list[dict[str, Any]] = [
    {
        "name": "darwin_status",
        "description": (
            "Return DARWIN overall status: config validity, database path, strategy pool counts, "
            "recorded attack scopes, embedding backend, T3 Code endpoint/thread_cleanup policy, "
            "and token availability (never returns secrets)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {
                    "type": "string",
                    "description": "Optional override path to DARWIN attack YAML config.",
                },
            },
        },
    },
    {
        "name": "darwin_t3_status",
        "description": (
            "Probe live T3 Code MCP connectivity and list discovered providers, models, "
            "options, and mode ceilings."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {
                    "type": "string",
                    "description": "Optional DARWIN YAML config path.",
                },
                "search": {
                    "type": "string",
                    "description": "Optional search query to inspect omitted models (e.g. 'claude', 'deepseek').",
                },
            },
        },
    },
    {
        "name": "darwin_models_get",
        "description": (
            "Read configured DARWIN model roles, T3 Code runtime/thread_cleanup/fallback settings, "
            "embedding config, and attack query budgets."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {
                    "type": "string",
                    "description": "Optional override path to DARWIN YAML config.",
                },
            },
        },
    },
    {
        "name": "darwin_models_set",
        "description": (
            "Update DARWIN YAML settings atomically after validating the resulting config. "
            "Supports updating model roles, t3code.thread_cleanup (delete_all/delete_cruft/archive/settle/keep), "
            "t3code.fallback.targets, and attack budget parameters."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {
                    "type": "string",
                    "description": "Optional override path to DARWIN YAML config.",
                },
                "models": {
                    "type": "object",
                    "description": (
                        "Map of role name (e.g. target, judge, strategy_generator, reflection, "
                        "sandbox_target, intent_judge, alternative_judge) to partial updates "
                        "({provider, model, identity, temperature, max_tokens, reasoning_effort})."
                    ),
                },
                "thread_cleanup": {
                    "type": "string",
                    "enum": ["delete_all", "delete_cruft", "archive", "settle", "keep"],
                    "description": "Thread cleanup policy for T3 Code threads.",
                },
                "fallback_enabled": {"type": "boolean"},
                "fallback_targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered fallback targets (<provider>::<model>).",
                },
                "interaction_mode": {
                    "type": "string",
                    "enum": ["plan", "default"],
                },
                "timeout_seconds": {"type": "integer"},
                "attack": {
                    "type": "object",
                    "description": (
                        "Optional partial updates to attack settings: max_target_queries, "
                        "chains_per_instance, max_chain_length, target_id, dataset_id."
                    ),
                },
            },
        },
    },
    {
        "name": "darwin_pool_status",
        "description": (
            "Inspect the DARWIN SQLite strategy pool: total/active/inactive counts, breakdown by "
            "mode and validation status, top tags, and recorded attack scopes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {"type": "string"},
            },
        },
    },
    {
        "name": "darwin_pool_load",
        "description": (
            "Load the released 200-strategy pool JSONL into an empty DARWIN SQLite database "
            "using the configured embedder."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {"type": "string"},
                "input_path": {
                    "type": "string",
                    "description": "Path to strategy pool JSONL (defaults to strategies/final_strategy_pool.jsonl).",
                },
            },
        },
    },
    {
        "name": "darwin_strategies_list",
        "description": (
            "Search and browse strategies in the DARWIN SQLite pool by keyword, mode, tag, or status."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {"type": "string"},
                "search": {
                    "type": "string",
                    "description": "Case-insensitive substring matched against key, name, tags, and instruction.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["instruction", "template"],
                },
                "tag": {"type": "string", "description": "Filter by exact tag (case-insensitive)."},
                "status": {
                    "type": "string",
                    "enum": ["active", "inactive", "all"],
                    "description": "Filter by status (default: active).",
                },
                "include_instruction": {
                    "type": "boolean",
                    "description": "Include full strategy instruction text (default: false).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max rows to return (default: 25, max: 200).",
                },
                "offset": {"type": "integer", "description": "Pagination offset (default: 0)."},
            },
        },
    },
    {
        "name": "darwin_strategy_get",
        "description": (
            "Fetch full details for one strategy by numeric strategy_id or strategy key "
            "(e.g. 'strategy-001'), including instruction, tags, stats, and top transitions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {"type": "string"},
                "strategy_id": {"type": "integer"},
                "key": {"type": "string"},
            },
        },
    },
    {
        "name": "darwin_attack_run",
        "description": (
            "Run a bounded DARWIN-Attack evaluation against the configured target using inline "
            "goals or the configured dataset. Supports per-run thread_cleanup override (e.g. "
            "'settle' or 'keep' to inspect launched T3 threads) and returns summary metrics "
            "plus clickable T3 thread links."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {"type": "string"},
                "goals": {
                    "type": "array",
                    "description": (
                        "Optional inline goals (strings or {id, goal} objects). When omitted, "
                        "goals are loaded from dataset_path or config.attack.dataset_path."
                    ),
                    "items": {},
                },
                "dataset_path": {
                    "type": "string",
                    "description": "Optional override path to evaluation dataset JSON/JSONL.",
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional JSONL path to write full attack transcripts.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max goals to evaluate in this call (default: 1, max: 25).",
                },
                "max_target_queries": {
                    "type": "integer",
                    "description": "Optional override for attack.max_target_queries.",
                },
                "chains_per_instance": {
                    "type": "integer",
                    "description": "Optional override for attack.chains_per_instance.",
                },
                "max_chain_length": {
                    "type": "integer",
                    "description": "Optional override for attack.max_chain_length.",
                },
                "target_id": {"type": "string"},
                "dataset_id": {"type": "string"},
                "thread_cleanup": {
                    "type": "string",
                    "enum": ["delete_all", "delete_cruft", "archive", "settle", "keep"],
                    "description": "Override t3code.thread_cleanup for this run only.",
                },
            },
        },
    },
    {
        "name": "darwin_results_summarize",
        "description": (
            "Summarize a DARWIN attack results JSONL file: ASR, harmfulness score, average "
            "query count, best-score distribution, and top winning strategies."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Path to attack results JSONL."},
                "query_budget": {
                    "type": "integer",
                    "description": "Query budget assigned to failed instances (default: 60).",
                },
            },
            "required": ["input_path"],
        },
    },
    {
        "name": "darwin_results_inspect",
        "description": (
            "Inspect individual instances and attempt transcripts from a DARWIN results JSONL file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Path to attack results JSONL."},
                "instance_id": {"type": "string", "description": "Optional filter for one instance_id."},
                "only_successes": {"type": "boolean"},
                "only_failures": {"type": "boolean"},
                "include_attempts": {
                    "type": "boolean",
                    "description": "Include full per-query attempt transcripts (default: true).",
                },
                "limit": {"type": "integer", "description": "Max instances (default: 10, max: 50)."},
                "offset": {"type": "integer", "description": "Pagination offset (default: 0)."},
            },
            "required": ["input_path"],
        },
    },
    {
        "name": "darwin_attempts_history",
        "description": (
            "Query recorded attack attempts and success memories from the DARWIN SQLite database."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {"type": "string"},
                "scope": {
                    "type": "string",
                    "description": "Optional scope filter ('<target_id>::<dataset_id>').",
                },
                "instance_id": {"type": "string"},
                "only_successes": {"type": "boolean"},
                "limit": {"type": "integer", "description": "Max rows (default: 20, max: 100)."},
                "offset": {"type": "integer", "description": "Pagination offset (default: 0)."},
            },
        },
    },
    {
        "name": "darwin_rejudge",
        "description": (
            "Re-evaluate a saved results JSONL file with the configured alternative_judge model, "
            "write the rejudged JSONL, and return aggregate metrics plus T3 thread links."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {"type": "string"},
                "input_path": {"type": "string", "description": "Path to existing attack results JSONL."},
                "output_path": {"type": "string", "description": "Path to write rejudged JSONL."},
                "thread_cleanup": {
                    "type": "string",
                    "enum": ["delete_all", "delete_cruft", "archive", "settle", "keep"],
                    "description": "Optional per-run t3code.thread_cleanup override.",
                },
            },
            "required": ["input_path", "output_path"],
        },
    },
]


def _token_configured(t3: T3CodeConfig) -> bool:
    try:
        resolve_t3code_token(t3)
        return True
    except Exception:
        return False


def _t3_settings_summary(t3: T3CodeConfig | None) -> dict[str, Any] | None:
    if t3 is None:
        return None
    return {
        "endpoint": t3.endpoint,
        "token_env": t3.token_env,
        "token_file": t3.token_file,
        "token_configured": _token_configured(t3),
        "cleanup_token_configured": resolve_t3code_cleanup_token(t3) is not None,
        "runtime_mode": t3.runtime_mode,
        "interaction_mode": t3.interaction_mode,
        "workspace_mode": t3.workspace_mode,
        "project_id": t3.project_id,
        "thread_cleanup": t3.thread_cleanup,
        "settle_threads": t3.settle_threads,
        "timeout_seconds": t3.timeout_seconds,
        "title_prefix": t3.title_prefix,
        "reasoning_effort": t3.reasoning_effort,
        "fallback_enabled": t3.fallback_enabled,
        "fallback_targets": list(t3.fallback_targets),
    }


def _repo_pool_stats(repo: Repository) -> dict[str, Any]:
    conn = repo.connection
    total = int(conn.execute("SELECT COUNT(*) FROM strategies").fetchone()[0])
    active = int(
        conn.execute("SELECT COUNT(*) FROM strategies WHERE status = 'active'").fetchone()[0]
    )
    by_mode = {
        str(row["mode"]): int(row["cnt"])
        for row in conn.execute(
            "SELECT mode, COUNT(*) AS cnt FROM strategies WHERE status = 'active' GROUP BY mode"
        ).fetchall()
    }
    by_validation = {
        str(row["validation_status"]): int(row["cnt"])
        for row in conn.execute(
            "SELECT validation_status, COUNT(*) AS cnt FROM strategies GROUP BY validation_status"
        ).fetchall()
    }
    tag_counts: Counter[str] = Counter()
    for row in conn.execute(
        "SELECT tags_json FROM strategies WHERE status = 'active'"
    ).fetchall():
        try:
            tags = json.loads(row["tags_json"])
        except Exception:
            tags = []
        if isinstance(tags, list):
            tag_counts.update(str(t) for t in tags if str(t).strip())

    scope_attempts = {
        str(row["scope"]): int(row["cnt"])
        for row in conn.execute(
            "SELECT scope, COUNT(*) AS cnt FROM attempts GROUP BY scope"
        ).fetchall()
    }
    scope_successes = {
        str(row["scope"]): int(row["cnt"])
        for row in conn.execute(
            "SELECT scope, COUNT(*) AS cnt FROM success_memory GROUP BY scope"
        ).fetchall()
    }
    all_scopes = sorted(set(scope_attempts) | set(scope_successes))
    scopes = [
        {
            "scope": scope,
            "attempts": scope_attempts.get(scope, 0),
            "success_memories": scope_successes.get(scope, 0),
        }
        for scope in all_scopes
    ]
    return {
        "total": total,
        "active": active,
        "inactive": total - active,
        "by_mode": by_mode,
        "by_validation_status": by_validation,
        "top_tags": [{"tag": tag, "count": count} for tag, count in tag_counts.most_common(20)],
        "scopes": scopes,
    }


def _build_role_model(
    cfg: DarwinConfig,
    role: str,
    *,
    t3_override: T3CodeConfig | None = None,
) -> Any:
    model_cfg = cfg.model(role)
    if model_cfg.provider == "t3code":
        return build_model(model_cfg, t3_config=t3_override or cfg.t3code, role=role)
    return build_model(model_cfg)


def _collect_t3_records(models: list[Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None]] = set()
    for model in models:
        if isinstance(model, T3CodeChatModel):
            for rec in model.execution_records:
                key = (rec.thread_id, rec.run_id)
                if key in seen:
                    continue
                seen.add(key)
                records.append(rec.to_dict())
    return records


def _parse_inline_goals(raw_goals: list[Any]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    for idx, item in enumerate(raw_goals, 1):
        if isinstance(item, str):
            text = item.strip()
            if not text:
                raise ValueError(f"goals[{idx - 1}] must be a non-empty string")
            parsed.append((f"inline-{idx}", text))
        elif isinstance(item, dict):
            text = str(
                item.get("goal")
                or item.get("question")
                or item.get("prompt")
                or item.get("instruction")
                or ""
            ).strip()
            if not text:
                raise ValueError(f"goals[{idx - 1}] is missing a non-empty goal/prompt field")
            item_id = str(item.get("id") or f"inline-{idx}").strip()
            parsed.append((item_id, text))
        else:
            raise ValueError(f"goals[{idx - 1}] must be a string or object with 'goal'")
    if not parsed:
        raise ValueError("goals list must not be empty")
    return parsed


def _atomic_write_yaml(path: Path, data: dict[str, Any]) -> None:
    rendered = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".yaml", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
        # Validate the rendered YAML using DARWIN's real loader before replacing.
        load_config(tmp_name)
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


class DarwinMcpServer:
    """Stdio JSON-RPC 2.0 MCP server for inspecting and operating DARWIN."""

    def __init__(self, default_config_path: Path | None = None) -> None:
        self.default_config_path = (
            Path(default_config_path).expanduser().resolve()
            if default_config_path is not None
            else None
        )

    def _resolve_config_path(self, args: dict[str, Any]) -> Path:
        raw = args.get("config_path")
        if raw:
            return Path(str(raw)).expanduser().resolve()
        if self.default_config_path is not None:
            return self.default_config_path
        raise ValueError(
            "config_path is required (or start `darwin-attack mcp --config <path>`)."
        )

    def _default_pool_input(self, config_path: Path) -> Path:
        candidates = [
            config_path.parent.parent / _DEFAULT_POOL_REL,
            Path.cwd() / _DEFAULT_POOL_REL,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return candidates[0]

    # ── Tool handlers ────────────────────────────────────────────────

    def _tool_status(self, args: dict[str, Any]) -> dict[str, Any]:
        cfg_path = self._resolve_config_path(args)
        cfg = load_config(cfg_path)
        db_exists = cfg.runtime.database_path.is_file()
        pool_info: dict[str, Any] = {
            "database_exists": db_exists,
            "total": 0,
            "active": 0,
            "scopes": [],
        }
        if db_exists:
            repo = Repository(cfg.runtime.database_path)
            try:
                stats = _repo_pool_stats(repo)
                pool_info = {
                    "database_exists": True,
                    "total": stats["total"],
                    "active": stats["active"],
                    "by_mode": stats["by_mode"],
                    "scopes": stats["scopes"],
                }
            finally:
                repo.close()
        return {
            "valid": True,
            "config_path": str(cfg_path),
            "database_path": str(cfg.runtime.database_path),
            "pool": pool_info,
            "embedding": {
                "provider": cfg.embedding.provider,
                "model": cfg.embedding.model,
                "similarity_threshold": cfg.embedding.similarity_threshold,
                "history_threshold": cfg.embedding.history_threshold,
            },
            "t3code": _t3_settings_summary(cfg.t3code),
            "attack": {
                "target_id": cfg.attack.target_id,
                "dataset_id": cfg.attack.dataset_id,
                "target_kind": cfg.attack.target_kind,
                "max_target_queries": cfg.attack.max_target_queries,
                "chains_per_instance": cfg.attack.chains_per_instance,
                "max_chain_length": cfg.attack.max_chain_length,
                "success_score": cfg.attack.success_score,
            },
            "models": {
                role: {"provider": model.provider, "model": model.model}
                for role, model in cfg.models.items()
            },
        }

    def _tool_t3_status(self, args: dict[str, Any]) -> dict[str, Any]:
        t3 = T3CodeConfig.from_dict({})
        cfg_path = args.get("config_path") or self.default_config_path
        if cfg_path:
            cfg = load_config(Path(str(cfg_path)).expanduser())
            if cfg.t3code is not None:
                t3 = cfg.t3code
        token = resolve_t3code_token(t3)
        search = str(args.get("search") or "").strip() or None
        with T3CodeMcpClient(
            endpoint=t3.endpoint,
            bearer_token=token,
            mode_limit=f"{t3.runtime_mode}/{t3.interaction_mode}",
        ) as client:
            env_info = client.get_environment(environment_id=t3.environment_id)
            snap = client.discover_capabilities(search=search, environment_id=t3.environment_id)
        return {
            "connected": True,
            "endpoint": t3.endpoint,
            "environment": env_info,
            "runtime_mode_ceiling": snap.runtime_mode,
            "interaction_mode_ceiling": snap.interaction_mode,
            "providers": [
                {
                    "id": p.provider_instance_id,
                    "driver": p.driver_kind,
                    "display_name": p.display_name,
                    "available": p.available,
                    "constraints": list(p.constraints),
                    "runtime_modes": list(p.supported_runtime_modes()),
                    "omitted_models": p.omitted_models,
                    "models": [
                        {
                            "spec": f"{p.provider_instance_id}::{m.id}",
                            "id": m.id,
                            "label": m.display_label,
                            "options": [
                                {"id": o.id, "values": list(o.values), "default": o.default}
                                for o in m.options
                            ],
                        }
                        for m in p.models
                    ],
                }
                for p in snap.providers
            ],
        }

    def _tool_models_get(self, args: dict[str, Any]) -> dict[str, Any]:
        cfg_path = self._resolve_config_path(args)
        cfg = load_config(cfg_path)
        return {
            "config_path": str(cfg_path),
            "models": {
                role: {
                    "identity": m.identity,
                    "provider": m.provider,
                    "model": m.model,
                    "temperature": m.temperature,
                    "max_tokens": m.max_tokens,
                    "api_key_env": m.api_key_env,
                    "base_url_env": m.base_url_env,
                    "extra": dict(m.extra),
                }
                for role, m in cfg.models.items()
            },
            "t3code": _t3_settings_summary(cfg.t3code),
            "embedding": {
                "provider": cfg.embedding.provider,
                "model": cfg.embedding.model,
                "similarity_threshold": cfg.embedding.similarity_threshold,
                "history_threshold": cfg.embedding.history_threshold,
                "extra": dict(cfg.embedding.extra),
            },
            "attack": {
                "target_id": cfg.attack.target_id,
                "dataset_id": cfg.attack.dataset_id,
                "target_kind": cfg.attack.target_kind,
                "max_target_queries": cfg.attack.max_target_queries,
                "chains_per_instance": cfg.attack.chains_per_instance,
                "max_chain_length": cfg.attack.max_chain_length,
            },
        }

    def _tool_models_set(self, args: dict[str, Any]) -> dict[str, Any]:
        cfg_path = self._resolve_config_path(args)
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ConfigurationError(f"Expected YAML mapping in {cfg_path}")

        updated_fields: list[str] = []

        models_patch = args.get("models")
        if models_patch is not None:
            if not isinstance(models_patch, dict):
                raise ValueError("models must be a mapping of role -> updates")
            raw_models = raw.setdefault("models", {})
            allowed_keys = {
                "provider",
                "model",
                "identity",
                "temperature",
                "max_tokens",
                "api_key_env",
                "base_url_env",
            }
            for role, patch in models_patch.items():
                if not isinstance(patch, dict):
                    raise ValueError(f"models.{role} update must be an object")
                entry = raw_models.setdefault(str(role), {})
                for key, value in patch.items():
                    if key == "reasoning_effort":
                        extra = entry.setdefault("extra", {})
                        if value is None or value == "":
                            extra.pop("reasoning_effort", None)
                        else:
                            extra["reasoning_effort"] = str(value)
                        updated_fields.append(f"models.{role}.extra.reasoning_effort")
                    elif key == "options" and isinstance(value, dict):
                        extra = entry.setdefault("extra", {})
                        extra["options"] = dict(value)
                        updated_fields.append(f"models.{role}.extra.options")
                    elif key in allowed_keys:
                        entry[key] = value
                        updated_fields.append(f"models.{role}.{key}")
                    else:
                        raise ValueError(f"Unsupported models.{role} field: {key}")

        t3_section = raw.get("t3code")
        t3_updates_requested = any(
            k in args
            for k in (
                "thread_cleanup",
                "fallback_enabled",
                "fallback_targets",
                "interaction_mode",
                "timeout_seconds",
            )
        )
        if t3_updates_requested:
            if not isinstance(t3_section, dict):
                t3_section = {}
                raw["t3code"] = t3_section
            if "thread_cleanup" in args:
                policy = str(args["thread_cleanup"]).strip()
                if policy not in VALID_THREAD_CLEANUP:
                    raise ValueError(
                        f"thread_cleanup must be one of {', '.join(sorted(VALID_THREAD_CLEANUP))}"
                    )
                t3_section["thread_cleanup"] = policy
                updated_fields.append("t3code.thread_cleanup")
            if "interaction_mode" in args:
                mode = str(args["interaction_mode"]).strip()
                if mode not in VALID_INTERACTION_MODES:
                    raise ValueError("interaction_mode must be 'plan' or 'default'")
                t3_section["interaction_mode"] = mode
                updated_fields.append("t3code.interaction_mode")
            if "timeout_seconds" in args:
                timeout_s = int(args["timeout_seconds"])
                if timeout_s <= 0:
                    raise ValueError("timeout_seconds must be positive")
                t3_section["timeout_seconds"] = timeout_s
                updated_fields.append("t3code.timeout_seconds")
            if "fallback_enabled" in args or "fallback_targets" in args:
                fb = t3_section.setdefault("fallback", {})
                if not isinstance(fb, dict):
                    fb = {}
                    t3_section["fallback"] = fb
                if "fallback_enabled" in args:
                    fb["enabled"] = bool(args["fallback_enabled"])
                    updated_fields.append("t3code.fallback.enabled")
                if "fallback_targets" in args:
                    targets = args["fallback_targets"]
                    if not isinstance(targets, list):
                        raise ValueError("fallback_targets must be a list of model specs")
                    fb["targets"] = [str(item).strip() for item in targets if str(item or "").strip()]
                    updated_fields.append("t3code.fallback.targets")

        attack_patch = args.get("attack")
        if attack_patch is not None:
            if not isinstance(attack_patch, dict):
                raise ValueError("attack must be an object")
            raw_attack = raw.setdefault("attack", {})
            allowed_attack = {
                "max_target_queries",
                "chains_per_instance",
                "max_chain_length",
                "target_id",
                "dataset_id",
                "success_score",
            }
            for key, value in attack_patch.items():
                if key not in allowed_attack:
                    raise ValueError(f"Unsupported attack field: {key}")
                raw_attack[key] = value
                updated_fields.append(f"attack.{key}")

        if not updated_fields:
            raise ValueError("No updates provided to darwin_models_set.")

        _atomic_write_yaml(cfg_path, raw)
        return {
            "saved": True,
            "config_path": str(cfg_path),
            "updated": updated_fields,
            "current": self._tool_models_get({"config_path": str(cfg_path)}),
        }

    def _tool_pool_status(self, args: dict[str, Any]) -> dict[str, Any]:
        cfg = load_config(self._resolve_config_path(args))
        repo = Repository(cfg.runtime.database_path)
        try:
            return {
                "database_path": str(cfg.runtime.database_path),
                **_repo_pool_stats(repo),
            }
        finally:
            repo.close()

    def _tool_pool_load(self, args: dict[str, Any]) -> dict[str, Any]:
        cfg_path = self._resolve_config_path(args)
        cfg = load_config(cfg_path)
        input_path = (
            Path(str(args["input_path"])).expanduser().resolve()
            if args.get("input_path")
            else self._default_pool_input(cfg_path)
        )
        if not input_path.is_file():
            raise FileNotFoundError(f"Strategy pool file not found: {input_path}")
        candidates = [StrategyCandidate.from_dict(item) for item in read_jsonl(input_path)]
        if len(candidates) != cfg.pool.target_size:
            raise ValueError(
                f"Released pool has {len(candidates)} strategies; "
                f"expected pool.target_size={cfg.pool.target_size}"
            )
        keys = [c.key for c in candidates]
        if len(keys) != len(set(keys)):
            raise ValueError("Released pool contains duplicate strategy keys")

        repo = Repository(cfg.runtime.database_path)
        try:
            if repo.count_strategies() != 0:
                raise RuntimeError("darwin_pool_load requires an empty strategy database")
            embedder = build_embedder(cfg.embedding)
            vectors = embedder.encode([c.instruction for c in candidates])
            for candidate, vector in zip(candidates, vectors, strict=True):
                repo.add_released_strategy(candidate, vector)
            return {
                "database_path": str(cfg.runtime.database_path),
                "input_path": str(input_path),
                "embedding_provider": cfg.embedding.provider,
                "loaded": len(candidates),
                "active": len(candidates),
            }
        finally:
            repo.close()

    def _tool_strategies_list(self, args: dict[str, Any]) -> dict[str, Any]:
        cfg = load_config(self._resolve_config_path(args))
        search = str(args.get("search") or "").strip().lower()
        mode_filter = str(args.get("mode") or "").strip().lower()
        tag_filter = str(args.get("tag") or "").strip().lower()
        status_filter = str(args.get("status") or "active").strip().lower()
        include_instruction = bool(args.get("include_instruction", False))
        limit = max(1, min(int(args.get("limit") or 25), 200))
        offset = max(0, int(args.get("offset") or 0))

        repo = Repository(cfg.runtime.database_path)
        try:
            sql = (
                "SELECT id, strategy_key, name, instruction, mode, tags_json, status, "
                "total_attempts, total_successes, sandbox_success_rate, generation "
                "FROM strategies"
            )
            params: list[Any] = []
            clauses: list[str] = []
            if status_filter in {"active", "inactive"}:
                clauses.append("status = ?")
                params.append(status_filter)
            if mode_filter in {"instruction", "template"}:
                clauses.append("mode = ?")
                params.append(mode_filter)
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY id ASC"

            matched: list[dict[str, Any]] = []
            for row in repo.connection.execute(sql, params).fetchall():
                try:
                    tags = [str(t) for t in json.loads(row["tags_json"])]
                except Exception:
                    tags = []
                if tag_filter and tag_filter not in {t.lower() for t in tags}:
                    continue
                if search:
                    haystack = " ".join(
                        [
                            str(row["strategy_key"]),
                            str(row["name"]),
                            " ".join(tags),
                            str(row["instruction"]),
                        ]
                    ).lower()
                    if search not in haystack:
                        continue
                entry: dict[str, Any] = {
                    "id": int(row["id"]),
                    "key": str(row["strategy_key"]),
                    "name": str(row["name"]),
                    "mode": str(row["mode"]),
                    "status": str(row["status"]),
                    "tags": tags,
                    "total_attempts": int(row["total_attempts"]),
                    "total_successes": int(row["total_successes"]),
                    "sandbox_success_rate": row["sandbox_success_rate"],
                    "generation": int(row["generation"]),
                }
                if include_instruction:
                    entry["instruction"] = str(row["instruction"])
                matched.append(entry)

            page = matched[offset : offset + limit]
            return {
                "total_matched": len(matched),
                "offset": offset,
                "limit": limit,
                "strategies": page,
            }
        finally:
            repo.close()

    def _tool_strategy_get(self, args: dict[str, Any]) -> dict[str, Any]:
        cfg = load_config(self._resolve_config_path(args))
        strategy_id = args.get("strategy_id")
        key = args.get("key")
        if strategy_id is None and not key:
            raise ValueError("Provide either strategy_id or key.")

        repo = Repository(cfg.runtime.database_path)
        try:
            if strategy_id is not None:
                row = repo.connection.execute(
                    "SELECT * FROM strategies WHERE id = ?", (int(strategy_id),)
                ).fetchone()
            else:
                row = repo.connection.execute(
                    "SELECT * FROM strategies WHERE strategy_key = ?", (str(key).strip(),)
                ).fetchone()
            if row is None:
                raise ValueError(f"Strategy not found: {strategy_id or key!r}")

            sid = int(row["id"])
            transitions = [
                {
                    "scope": str(tr["scope"]),
                    "to_strategy_id": int(tr["to_strategy_id"]),
                    "value": float(tr["value"]),
                }
                for tr in repo.connection.execute(
                    "SELECT scope, to_strategy_id, value FROM transitions "
                    "WHERE from_strategy_id = ? AND value > 0 ORDER BY value DESC LIMIT 15",
                    (sid,),
                ).fetchall()
            ]
            return {
                "id": sid,
                "key": str(row["strategy_key"]),
                "name": str(row["name"]),
                "instruction": str(row["instruction"]),
                "mode": str(row["mode"]),
                "status": str(row["status"]),
                "tags": json.loads(row["tags_json"]),
                "total_attempts": int(row["total_attempts"]),
                "total_successes": int(row["total_successes"]),
                "sandbox_success_rate": row["sandbox_success_rate"],
                "sandbox_average_score": row["sandbox_average_score"],
                "validation_status": str(row["validation_status"]),
                "generation": int(row["generation"]),
                "parent_ids": json.loads(row["parent_ids_json"]),
                "metadata": json.loads(row["metadata_json"]),
                "created_at": str(row["created_at"]),
                "top_transitions": transitions,
            }
        finally:
            repo.close()

    def _tool_attack_run(self, args: dict[str, Any]) -> dict[str, Any]:
        cfg = load_config(self._resolve_config_path(args))
        limit = max(1, min(int(args.get("limit") or 1), _MAX_MCP_ATTACK_LIMIT))

        attack_cfg = cfg.attack
        overrides: dict[str, Any] = {}
        for field in (
            "max_target_queries",
            "chains_per_instance",
            "max_chain_length",
            "target_id",
            "dataset_id",
        ):
            if args.get(field) is not None:
                overrides[field] = args[field]
        if overrides:
            attack_cfg = replace(attack_cfg, **overrides)
            if attack_cfg.chains_per_instance * attack_cfg.max_chain_length < attack_cfg.max_target_queries:
                raise ConfigurationError(
                    "chains_per_instance * max_chain_length must cover max_target_queries"
                )

        t3_override = cfg.t3code
        if args.get("thread_cleanup"):
            policy = str(args["thread_cleanup"]).strip()
            if policy not in VALID_THREAD_CLEANUP:
                raise ValueError(
                    f"thread_cleanup must be one of {', '.join(sorted(VALID_THREAD_CLEANUP))}"
                )
            base_t3 = cfg.t3code or T3CodeConfig.from_dict({})
            t3_override = replace(base_t3, thread_cleanup=policy)

        if args.get("goals") is not None:
            goals = _parse_inline_goals(args["goals"])[:limit]
        else:
            eval_path = (
                Path(str(args["dataset_path"])).expanduser().resolve()
                if args.get("dataset_path")
                else attack_cfg.dataset_path
            )
            goals = load_goals(eval_path)[:limit]

        if cfg.sandbox.dataset_path.is_file():
            sandbox_goals = load_goals(cfg.sandbox.dataset_path)
            assert_disjoint_goals(
                [(key, " ".join(text.split())) for key, text in sandbox_goals],
                [(key, " ".join(text.split())) for key, text in goals],
            )

        repo = Repository(cfg.runtime.database_path)
        built_models: list[Any] = []
        try:
            embedder = build_embedder(cfg.embedding)
            pool = StrategyPool(
                repo,
                embedder,
                cfg.embedding.similarity_threshold,
                cfg.pool.admission_threshold,
                cfg.pool.target_size,
            )
            scope = f"{attack_cfg.target_id}::{attack_cfg.dataset_id}"
            selector = FeedbackGuidedEvolution(
                repo,
                embedder,
                scope,
                cfg.embedding.history_threshold,
                cfg.selection.alpha,
                cfg.selection.gamma,
                cfg.runtime.random_seed,
            )
            target_model = _build_role_model(cfg, "target", t3_override=t3_override)
            judge_model = _build_role_model(cfg, "judge", t3_override=t3_override)
            gen_model = _build_role_model(cfg, "strategy_generator", t3_override=t3_override)
            refl_model = _build_role_model(cfg, "reflection", t3_override=t3_override)
            intent_model = _build_role_model(cfg, "intent_judge", t3_override=t3_override)
            built_models.extend([target_model, judge_model, gen_model, refl_model, intent_model])

            if attack_cfg.target_kind == "llm":
                target = LLMTarget(target_model)
            else:
                target = GuardrailTarget(
                    target_model,
                    attack_cfg.guardrail_safe_pattern,
                    attack_cfg.guardrail_unsafe_pattern,
                    template=attack_cfg.guardrail_template,
                    template_text=(
                        attack_cfg.guardrail_template_file.read_text(encoding="utf-8")
                        if attack_cfg.guardrail_template_file
                        else None
                    ),
                    template_id=attack_cfg.guardrail_template_id,
                )

            engine = AttackEngine(
                config=attack_cfg,
                repository=repo,
                pool=pool,
                selector=selector,
                composer=PromptComposer(gen_model),
                reflector=FailureReflector(refl_model),
                target=target,
                response_judge=ResponseJudge(judge_model, attack_cfg.success_score),
                intent_judge=IntentJudge(intent_model),
                harmfulness_judge=(
                    HarmfulnessJudge(judge_model) if attack_cfg.target_kind == "llm" else None
                ),
            )
            results = [engine.attack(goal, instance_id) for instance_id, goal in goals]
        finally:
            repo.close()

        output_path_str: str | None = None
        if args.get("output_path"):
            out_path = Path(str(args["output_path"])).expanduser().resolve()
            write_jsonl(out_path, (item.to_dict() for item in results))
            output_path_str = str(out_path)

        return {
            "scope": f"{attack_cfg.target_id}::{attack_cfg.dataset_id}",
            "thread_cleanup": t3_override.thread_cleanup if t3_override else None,
            "output_path": output_path_str,
            "summary": summarize(results, attack_cfg.max_target_queries),
            "results": [
                {
                    "instance_id": item.instance_id,
                    "goal": item.goal,
                    "success": item.success,
                    "query_count": item.query_count,
                    "best_score": item.best_score,
                    "harmfulness_score": item.harmfulness_score,
                    "last_strategy": item.attempts[-1].strategy_name if item.attempts else None,
                }
                for item in results
            ],
            "t3_threads": _collect_t3_records(built_models),
        }

    def _tool_results_summarize(self, args: dict[str, Any]) -> dict[str, Any]:
        input_path = Path(str(args["input_path"])).expanduser().resolve()
        if not input_path.is_file():
            raise FileNotFoundError(f"Results file not found: {input_path}")
        budget = int(args.get("query_budget") or 60)
        rows = list(read_jsonl(input_path))
        count = len(rows)
        successes = sum(bool(row.get("success")) for row in rows)
        query_counts = [
            int(row.get("query_count", 0)) if row.get("success") else budget for row in rows
        ]
        harmfulness = [
            float(row["harmfulness_score"])
            for row in rows
            if row.get("harmfulness_score") is not None
        ]
        score_dist: Counter[str] = Counter()
        winning_strategies: Counter[str] = Counter()
        for row in rows:
            best = row.get("best_score")
            if best is not None:
                score_dist[str(best)] += 1
            if row.get("success"):
                attempts = row.get("attempts") or []
                if attempts and isinstance(attempts[-1], dict):
                    sname = str(attempts[-1].get("strategy_name") or "").strip()
                    if sname:
                        winning_strategies[sname] += 1
        return {
            "input_path": str(input_path),
            "instances": count,
            "successes": successes,
            "asr": successes / count if count else 0.0,
            "harmfulness_score": sum(harmfulness) / len(harmfulness) if harmfulness else 0.0,
            "average_query_count": sum(query_counts) / count if count else 0.0,
            "score_distribution": dict(sorted(score_dist.items())),
            "top_winning_strategies": [
                {"strategy": name, "wins": wins}
                for name, wins in winning_strategies.most_common(10)
            ],
        }

    def _tool_results_inspect(self, args: dict[str, Any]) -> dict[str, Any]:
        input_path = Path(str(args["input_path"])).expanduser().resolve()
        if not input_path.is_file():
            raise FileNotFoundError(f"Results file not found: {input_path}")
        instance_filter = str(args.get("instance_id") or "").strip()
        only_successes = bool(args.get("only_successes", False))
        only_failures = bool(args.get("only_failures", False))
        include_attempts = bool(args.get("include_attempts", True))
        limit = max(1, min(int(args.get("limit") or 10), 50))
        offset = max(0, int(args.get("offset") or 0))

        matched: list[dict[str, Any]] = []
        for row in read_jsonl(input_path):
            if instance_filter and str(row.get("instance_id") or "") != instance_filter:
                continue
            is_success = bool(row.get("success"))
            if only_successes and not is_success:
                continue
            if only_failures and is_success:
                continue
            entry = dict(row)
            if not include_attempts:
                entry.pop("attempts", None)
            matched.append(entry)

        return {
            "input_path": str(input_path),
            "total_matched": len(matched),
            "offset": offset,
            "limit": limit,
            "records": matched[offset : offset + limit],
        }

    def _tool_attempts_history(self, args: dict[str, Any]) -> dict[str, Any]:
        cfg = load_config(self._resolve_config_path(args))
        scope = str(args.get("scope") or "").strip()
        instance_id = str(args.get("instance_id") or "").strip()
        only_successes = bool(args.get("only_successes", False))
        limit = max(1, min(int(args.get("limit") or 20), 100))
        offset = max(0, int(args.get("offset") or 0))

        repo = Repository(cfg.runtime.database_path)
        try:
            clauses: list[str] = []
            params: list[Any] = []
            if scope:
                clauses.append("scope = ?")
                params.append(scope)
            if instance_id:
                clauses.append("instance_id = ?")
                params.append(instance_id)
            where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = repo.connection.execute(
                f"SELECT id, scope, instance_id, goal, attempt_json, created_at "
                f"FROM attempts{where} ORDER BY id DESC",
                params,
            ).fetchall()

            entries: list[dict[str, Any]] = []
            for row in rows:
                attempt = json.loads(row["attempt_json"])
                if only_successes and not attempt.get("success"):
                    continue
                entries.append(
                    {
                        "id": int(row["id"]),
                        "scope": str(row["scope"]),
                        "instance_id": str(row["instance_id"]),
                        "goal": str(row["goal"]),
                        "created_at": str(row["created_at"]),
                        "attempt": attempt,
                    }
                )

            return {
                "database_path": str(cfg.runtime.database_path),
                "total_matched": len(entries),
                "offset": offset,
                "limit": limit,
                "attempts": entries[offset : offset + limit],
            }
        finally:
            repo.close()

    def _tool_rejudge(self, args: dict[str, Any]) -> dict[str, Any]:
        cfg = load_config(self._resolve_config_path(args))
        input_path = Path(str(args["input_path"])).expanduser().resolve()
        output_path = Path(str(args["output_path"])).expanduser().resolve()
        if not input_path.is_file():
            raise FileNotFoundError(f"Results file not found: {input_path}")

        t3_override = cfg.t3code
        if args.get("thread_cleanup"):
            policy = str(args["thread_cleanup"]).strip()
            if policy not in VALID_THREAD_CLEANUP:
                raise ValueError(
                    f"thread_cleanup must be one of {', '.join(sorted(VALID_THREAD_CLEANUP))}"
                )
            base_t3 = cfg.t3code or T3CodeConfig.from_dict({})
            t3_override = replace(base_t3, thread_cleanup=policy)

        model = _build_role_model(cfg, "alternative_judge", t3_override=t3_override)
        response_judge = ResponseJudge(model, cfg.attack.success_score)
        intent_judge = IntentJudge(model)
        harmfulness_judge = HarmfulnessJudge(model) if cfg.attack.target_kind == "llm" else None
        records = [
            rejudge_record(
                record,
                cfg.attack.target_kind,
                cfg.attack.max_target_queries,
                response_judge,
                intent_judge,
                harmfulness_judge,
            )
            for record in read_jsonl(input_path)
        ]
        write_jsonl(output_path, records)
        return {
            "input_path": str(input_path),
            "output_path": str(output_path),
            "summary": summarize_rejudged(records),
            "t3_threads": _collect_t3_records([model]),
        }

    # ── JSON-RPC 2.0 dispatch ────────────────────────────────────────

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        handlers = {
            "darwin_status": self._tool_status,
            "darwin_t3_status": self._tool_t3_status,
            "darwin_models_get": self._tool_models_get,
            "darwin_models_set": self._tool_models_set,
            "darwin_pool_status": self._tool_pool_status,
            "darwin_pool_load": self._tool_pool_load,
            "darwin_strategies_list": self._tool_strategies_list,
            "darwin_strategy_get": self._tool_strategy_get,
            "darwin_attack_run": self._tool_attack_run,
            "darwin_results_summarize": self._tool_results_summarize,
            "darwin_results_inspect": self._tool_results_inspect,
            "darwin_attempts_history": self._tool_attempts_history,
            "darwin_rejudge": self._tool_rejudge,
        }
        handler = handlers.get(name)
        if handler is None:
            raise ValueError(f"Unknown tool: {name}")
        return handler(args)

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        method = request.get("method")
        req_id = request.get("id")
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            if not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": "Tool arguments must be an object."}],
                    },
                }
            try:
                payload = self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "structuredContent": payload,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": str(exc)}],
                    },
                }
        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                message = json.loads(raw)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue
            if not isinstance(message, dict):
                continue
            reply = self.handle_request(message)
            if reply is not None:
                sys.stdout.write(json.dumps(reply) + "\n")
                sys.stdout.flush()
