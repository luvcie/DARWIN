"""Native T3 Code MCP provider integration for DARWIN.

Delegates DARWIN LLM roles to a running T3 Code server over its official
Streamable HTTP MCP endpoint (`/mcp`), reusing existing T3 Code subscriptions
without requiring per-token LLM API keys or local GPUs.
"""

from .client import T3CodeMcpClient, T3CodeMcpError
from .models import (
    T3_MAX_MESSAGE_CHARS,
    T3_MODEL_SPEC_DELIMITER,
    T3CapabilitiesSnapshot,
    T3CodeConfig,
    T3CodeModelSpec,
    T3ModelCapability,
    T3OptionCapability,
    T3ProviderCapability,
    T3ThreadExecutionRecord,
    format_t3code_model_spec,
    normalize_t3_endpoint,
    parse_t3code_model_spec,
)
from .oauth import (
    T3OAuthTokenResult,
    authorize_interactive,
    authorize_with_approval_code,
    write_token_file,
)
from .provider import (
    T3CodeChatModel,
    T3CodeError,
    T3CodeUsageLimitError,
    clear_discovery_cache,
    is_provider_in_cooldown,
    resolve_t3code_token,
)

__all__ = [
    "T3CapabilitiesSnapshot",
    "T3CodeChatModel",
    "T3CodeConfig",
    "T3CodeError",
    "T3CodeMcpClient",
    "T3CodeMcpError",
    "T3CodeModelSpec",
    "T3CodeUsageLimitError",
    "T3ModelCapability",
    "T3OAuthTokenResult",
    "T3OptionCapability",
    "T3ProviderCapability",
    "T3ThreadExecutionRecord",
    "T3_MAX_MESSAGE_CHARS",
    "T3_MODEL_SPEC_DELIMITER",
    "authorize_interactive",
    "authorize_with_approval_code",
    "clear_discovery_cache",
    "format_t3code_model_spec",
    "is_provider_in_cooldown",
    "normalize_t3_endpoint",
    "parse_t3code_model_spec",
    "resolve_t3code_token",
    "write_token_file",
]
