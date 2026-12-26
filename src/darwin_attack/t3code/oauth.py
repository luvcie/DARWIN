"""Official MCP OAuth 2.1 + PKCE helper for authenticating DARWIN with T3 Code.

Uses T3 Code's RFC 7591 dynamic client registration and PKCE S256 endpoints
(`/oauth/mcp/register`, `/oauth/mcp/authorize`, `/oauth/mcp/decision`,
`/oauth/mcp/token`) to obtain a dedicated, revocable, least-privilege
`subject: "mcp-client"` Bearer token.
"""

from __future__ import annotations

import base64
import contextlib
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs, urlencode, urlparse

from .client import _import_httpx
from .models import normalize_t3_endpoint


@dataclass(frozen=True)
class T3OAuthTokenResult:
    """Result of completing the T3 Code MCP OAuth 2.1 flow."""

    access_token: str
    token_type: str
    expires_in: int | None
    scope: str | None
    client_id: str


def _origin_from_endpoint(endpoint: str) -> str:
    normalized = normalize_t3_endpoint(endpoint)
    parsed = urlparse(normalized)
    return f"{parsed.scheme}://{parsed.netloc}"


def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def register_mcp_client(
    origin: str,
    *,
    redirect_uri: str,
    client_name: str = "DARWIN Safety Evaluator",
    transport: Any | None = None,
) -> dict[str, Any]:
    """Dynamically register DARWIN as a public PKCE MCP OAuth client (RFC 7591)."""
    httpx = _import_httpx()
    with httpx.Client(timeout=20.0, transport=transport) as client:
        resp = client.post(
            f"{origin.rstrip('/')}/oauth/mcp/register",
            json={
                "client_name": client_name,
                "redirect_uris": [redirect_uri],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        resp.raise_for_status()
        return dict(resp.json())


def exchange_authorization_code(
    origin: str,
    *,
    client_id: str,
    code: str,
    redirect_uri: str,
    code_verifier: str,
    transport: Any | None = None,
) -> T3OAuthTokenResult:
    """Exchange an approved PKCE authorization code for an `mcp-client` Bearer token."""
    httpx = _import_httpx()
    with httpx.Client(timeout=20.0, transport=transport) as client:
        resp = client.post(
            f"{origin.rstrip('/')}/oauth/mcp/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": code_verifier,
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        return T3OAuthTokenResult(
            access_token=str(payload["access_token"]),
            token_type=str(payload.get("token_type") or "Bearer"),
            expires_in=(
                int(payload["expires_in"]) if payload.get("expires_in") is not None else None
            ),
            scope=str(payload["scope"]) if payload.get("scope") else None,
            client_id=client_id,
        )


def authorize_with_approval_code(
    endpoint: str,
    *,
    approval_code: str,
    access: str = "auto",
    client_name: str = "DARWIN Safety Evaluator",
    transport: Any | None = None,
) -> T3OAuthTokenResult:
    """Headless MCP OAuth 2.1 flow approved via a T3 Code one-time approval code."""
    httpx = _import_httpx()
    origin = _origin_from_endpoint(endpoint)
    redirect_uri = "http://localhost:43120/darwin-t3-callback"
    reg = register_mcp_client(
        origin, redirect_uri=redirect_uri, client_name=client_name, transport=transport
    )
    client_id = str(reg["client_id"])
    verifier, challenge = _pkce_pair()
    state = secrets.token_urlsafe(24)

    auth_params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": state,
        "resource": normalize_t3_endpoint(endpoint),
    }
    with httpx.Client(timeout=20.0, transport=transport, follow_redirects=False) as client:
        auth_resp = client.get(f"{origin}/oauth/mcp/authorize", params=auth_params)
        if auth_resp.status_code not in (302, 303, 307):
            auth_resp.raise_for_status()
            raise RuntimeError(f"Unexpected authorize status: {auth_resp.status_code}")
        location = auth_resp.headers.get("location") or ""
        query = parse_qs(urlparse(location).query)
        redirect_state = query.get("state", [""])[0]
        if not secrets.compare_digest(redirect_state, state):
            raise RuntimeError("T3 Code OAuth authorize state mismatch.")
        authorization: dict[str, str] = {
            "client_id": query.get("client_id", [client_id])[0],
            "redirect_uri": query.get("redirect_uri", [redirect_uri])[0],
            "response_type": query.get("response_type", ["code"])[0],
            "code_challenge": query.get("code_challenge", [challenge])[0],
            "code_challenge_method": query.get("code_challenge_method", ["S256"])[0],
            "state": state,
            "resource": query.get("resource", [auth_params["resource"]])[0],
        }
        if "scope" in query:
            authorization["scope"] = query["scope"][0]

        decision_payload: dict[str, Any] = {
            "authorization": authorization,
            "decision": {
                "_tag": "pairing-code",
                "access": access,
                "code": approval_code.strip(),
            },
        }
        decision_resp = client.post(f"{origin}/oauth/mcp/decision", json=decision_payload)
        decision_resp.raise_for_status()
        decided = decision_resp.json()
        redirect_to = str(decided.get("redirectTo") or "")
        callback_query = parse_qs(urlparse(redirect_to).query)
        if "error" in callback_query:
            err_desc = callback_query.get("error_description", callback_query["error"])[0]
            raise RuntimeError(f"T3 Code OAuth approval rejected: {err_desc}")
        callback_state = callback_query.get("state", [""])[0]
        if not secrets.compare_digest(callback_state, state):
            raise RuntimeError("T3 Code OAuth callback state mismatch.")
        code = callback_query.get("code", [""])[0]
        if not code:
            raise RuntimeError("T3 Code OAuth decision did not return an authorization code.")

    return exchange_authorization_code(
        origin,
        client_id=client_id,
        code=code,
        redirect_uri=redirect_uri,
        code_verifier=verifier,
        transport=transport,
    )


def authorize_interactive(
    endpoint: str,
    *,
    client_name: str = "DARWIN Safety Evaluator",
    on_authorize_url: Callable[[str], None] | None = None,
    timeout_seconds: float = 180.0,
) -> T3OAuthTokenResult:
    """Interactive browser MCP OAuth 2.1 flow using a temporary localhost callback."""
    origin = _origin_from_endpoint(endpoint)
    verifier, challenge = _pkce_pair()
    state = secrets.token_urlsafe(24)
    done = threading.Event()
    result: dict[str, str | None] = {"code": None, "error": None}

    class _CallbackHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/callback":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            params = parse_qs(parsed.query)
            returned_state = params.get("state", [""])[0]
            if not secrets.compare_digest(returned_state, state):
                body = "State mismatch. Please retry `darwin-attack t3-auth`."
                result["error"] = "OAuth state mismatch"
            elif "error" in params:
                err = params.get("error_description", params["error"])[0]
                body = f"Authorization failed: {err}"
                result["error"] = err
            else:
                code = params.get("code", [""])[0]
                body = "DARWIN is now authorized with T3 Code. You may close this tab."
                if code:
                    result["code"] = code
                else:
                    result["error"] = "Missing code"
            encoded = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            done.set()

    server = HTTPServer(("127.0.0.1", 0), _CallbackHandler)
    server.timeout = 0.5
    try:
        port = int(server.server_address[1])
        redirect_uri = f"http://localhost:{port}/callback"
        reg = register_mcp_client(origin, redirect_uri=redirect_uri, client_name=client_name)
        client_id = str(reg["client_id"])
        authorize_url = f"{origin}/oauth/mcp/authorize?" + urlencode(
            {
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": state,
                "resource": normalize_t3_endpoint(endpoint),
            }
        )
        if callable(on_authorize_url):
            on_authorize_url(authorize_url)

        deadline = time.monotonic() + timeout_seconds
        while not done.is_set():
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {int(timeout_seconds)}s waiting for T3 Code OAuth approval."
                )
            server.handle_request()

        if result["error"] or not result["code"]:
            raise RuntimeError(f"T3 Code OAuth failed: {result['error'] or 'missing code'}")
    finally:
        server.server_close()

    return exchange_authorization_code(
        origin,
        client_id=client_id,
        code=result["code"],
        redirect_uri=redirect_uri,
        code_verifier=verifier,
    )


def write_token_file(path: Path | str, token: str) -> Path:
    """Persist a T3 Code OAuth token atomically with strict `0600` permissions."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            if hasattr(os, "fchmod"):
                os.fchmod(fh.fileno(), 0o600)
            fh.write(token.strip() + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return target
