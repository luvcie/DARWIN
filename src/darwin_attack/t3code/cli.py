"""CLI subcommands for T3 Code authentication, discovery, and MCP serving.

Registered onto `darwin_attack.cli` with a minimal hook so upstream merges stay clean.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import yaml

from .client import T3CodeMcpClient
from .models import T3CodeConfig, normalize_t3_endpoint
from .oauth import authorize_interactive, authorize_with_approval_code, write_token_file
from .provider import resolve_t3code_token


def _load_t3_config_from_args(args: argparse.Namespace) -> T3CodeConfig:
    raw_t3: dict[str, Any] = {}
    base_dir: Path | None = None
    config_path = getattr(args, "config", None)
    if config_path is not None:
        resolved = Path(config_path).expanduser().resolve()
        parsed = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
        if isinstance(parsed.get("t3code"), dict):
            raw_t3 = dict(parsed["t3code"])
        base_dir = resolved.parent
    if getattr(args, "endpoint", None):
        raw_t3["endpoint"] = normalize_t3_endpoint(args.endpoint)
    if getattr(args, "token_file", None):
        raw_t3["token_file"] = str(args.token_file)
    return T3CodeConfig.from_dict(raw_t3, base_dir=base_dir)


def cmd_t3_auth(args: argparse.Namespace) -> None:
    endpoint = normalize_t3_endpoint(
        args.endpoint
        or os.environ.get("DARWIN_T3CODE_ENDPOINT")
        or "http://localhost:3773/mcp"
    )
    if args.approval_code:
        result = authorize_with_approval_code(
            endpoint,
            approval_code=args.approval_code,
            access=args.access,
        )
    else:
        result = authorize_interactive(
            endpoint,
            on_authorize_url=lambda url: print(
                f"Open this URL in your browser to approve DARWIN in T3 Code:\n  {url}\n",
                flush=True,
            ),
        )

    if args.token_file:
        saved = write_token_file(args.token_file, result.access_token)
        print(f"Saved T3 Code MCP OAuth token (0600) to {saved}")
    else:
        print("Authorization succeeded. Export this token for DARWIN:")
        print(f"export DARWIN_T3CODE_TOKEN={result.access_token}")


def cmd_t3_status(args: argparse.Namespace) -> None:
    t3 = _load_t3_config_from_args(args)
    token = resolve_t3code_token(t3)
    with T3CodeMcpClient(
        endpoint=t3.endpoint,
        bearer_token=token,
        mode_limit=f"{t3.runtime_mode}/{t3.interaction_mode}",
    ) as client:
        env_info = client.get_environment(environment_id=t3.environment_id)
        snap = client.discover_capabilities(
            search=args.search,
            environment_id=t3.environment_id,
        )

    info = {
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

    if args.as_json:
        print(json.dumps(info, indent=2))
        return

    print(f"T3 Code endpoint: {info['endpoint']}")
    print(f"Mode ceiling: {info['runtime_mode_ceiling']}/{info['interaction_mode_ceiling']}")
    for p in info["providers"]:
        status = "available" if p["available"] else f"unavailable ({', '.join(p['constraints'])})"
        print(f"\n- {p['display_name']} ({p['id']}) [{status}]")
        for m in p["models"]:
            opts = ", ".join(o["id"] for o in m["options"])
            opt_suffix = f" [options: {opts}]" if opts else ""
            print(f"    • {p['id']}::{m['id']} ({m['label']}){opt_suffix}")
        if p["omitted_models"]:
            print(f"    … +{p['omitted_models']} more (use --search to inspect)")


def cmd_mcp(args: argparse.Namespace) -> None:
    from .mcp_server import DarwinMcpServer

    config_path = getattr(args, "mcp_config", None) or args.config
    server = DarwinMcpServer(default_config_path=config_path)
    try:
        server.serve_stdio()
    except KeyboardInterrupt:
        sys.exit(0)


T3_NO_CONFIG_REQUIRED = frozenset({"t3-auth", "t3-status", "mcp"})

T3_HANDLERS = {
    "t3-auth": cmd_t3_auth,
    "t3-status": cmd_t3_status,
    "mcp": cmd_mcp,
}


def register_t3_subcommands(commands: Any) -> None:
    """Attach `t3-auth`, `t3-status`, and `mcp` subcommands to `darwin-attack`."""
    auth = commands.add_parser(
        "t3-auth",
        help="Authorize DARWIN as a least-privilege MCP OAuth 2.1 client of T3 Code",
    )
    auth.add_argument(
        "--endpoint",
        default=None,
        help="T3 Code server origin or /mcp URL (default: http://localhost:3773/mcp)",
    )
    auth.add_argument(
        "--approval-code",
        default=None,
        help="One-time T3 Code pairing/approval code for headless authorization",
    )
    auth.add_argument(
        "--access",
        choices=["read-only", "approval-required", "auto-accept-edits", "auto", "full-access"],
        default="auto",
        help="Requested MCP client access ceiling when using --approval-code (default: auto)",
    )
    auth.add_argument(
        "--token-file",
        type=Path,
        default=None,
        help="Write the issued mcp-client Bearer token to this file with 0600 permissions",
    )

    status = commands.add_parser(
        "t3-status",
        help="Inspect T3 Code MCP connectivity and discovered providers/models",
    )
    status.add_argument("--endpoint", default=None, help="T3 Code origin or /mcp URL")
    status.add_argument("--token-file", type=Path, default=None, help="Path to 0600 OAuth token file")
    status.add_argument("--search", default=None, help="Optional model search filter")
    status.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    mcp_parser = commands.add_parser(
        "mcp",
        help="Run DARWIN's stdio MCP server for inspecting and operating DARWIN from T3 Code",
    )
    mcp_parser.add_argument(
        "--config",
        dest="mcp_config",
        type=Path,
        default=None,
        help="Default DARWIN attack YAML config path for MCP tool calls",
    )
