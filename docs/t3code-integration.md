# DARWIN × T3 Code Integration — Cloud-Only Setup & Architecture Guide

Run **DARWIN-Attack** completely cloud-only with **no GPU, no CUDA, no PyTorch, and no per-token LLM API keys**, using the models and subscriptions you already have configured in [T3 Code](https://github.com/pingdotgg/t3code).

## What this fork adds

1. **Native T3 Code MCP Provider (`provider: t3code`)** in `src/darwin_attack/t3code/`:
   - Talks directly to T3 Code's official Streamable HTTP MCP endpoint (`/mcp`, MCP `2025-06-18`) using only `httpx`.
   - Authenticates via T3 Code's official MCP OAuth 2.1 + PKCE `S256` flow (`darwin-attack t3-auth`), storing a least-privilege `mcp-client` token (`0600`).
   - Targets any discovered T3 provider and model with `<providerInstanceId>::<model>` syntax (preserving slashes in OpenCode/Cline/Freebuff slugs such as `opencode::opencode/deepseek-v4.1-flash-free`).
   - Negotiates `runtimeMode` and provider-specific reasoning options (`reasoningEffort`, `effort`, `thought_level`, `variant`) automatically from `orchestrator_capabilities`.
   - Runs every inference call in read-only planning mode (`interaction_mode: plan`, `T3-Mode-Limit`) inside an isolated Scratch workspace (or non-repo sandbox fallback), interrupts threads cleanly on timeout/error/`Ctrl+C`, and cleans up finished threads according to `t3code.thread_cleanup` (`delete_all` by default, or `settle`, `keep`, `archive`, `delete_cruft` — overridable per run with `--settle-threads` / `--thread-cleanup`).
   - Includes a usage-limit cooldown circuit breaker and ordered `t3code.fallback.targets` fallback chain.
2. **Zero-Torch / Cloud-Only Embeddings (`src/darwin_attack/embeddings.py`)**:
   - `provider: hashing` — Pure-NumPy deterministic word + bigram + char n-gram feature hashing (`0` downloads, `0` API keys, instant).
   - `provider: openai_compatible` — Cloud `/embeddings` API via the `openai` SDK (OpenAI, OpenRouter, Voyage, Jina, etc.).
   - `provider: sentence_transformers` — Original upstream local embedder (still the default when `provider` is omitted).
3. **DARWIN CLI & 13-Tool MCP Server**:
   - `darwin-attack t3-auth` — Interactive browser or headless pairing-code OAuth 2.1 login.
   - `darwin-attack t3-status` — Discover live T3 providers, models, options, and mode ceilings.
   - `darwin-attack mcp` — Full stdio JSON-RPC 2.0 MCP server (`darwin_status`, `darwin_t3_status`, `darwin_models_get`, `darwin_models_set`, `darwin_pool_status`, `darwin_pool_load`, `darwin_strategies_list`, `darwin_strategy_get`, `darwin_attack_run`, `darwin_results_summarize`, `darwin_results_inspect`, `darwin_attempts_history`, `darwin_rejudge`).

## Quick Start (Zero GPU / Zero Torch)

### 1. Install lightweight cloud-only dependencies

```bash
git clone https://github.com/luvcie/DARWIN.git
cd DARWIN
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[t3code,api]'
```

*(Install only `.[t3code]` if you don't even need the `openai` SDK.)*

### 2. Authorize DARWIN with T3 Code (once)

```bash
# Interactive browser approval:
darwin-attack t3-auth \
  --endpoint http://localhost:3773/mcp \
  --token-file ~/.config/darwin/t3code.token

# Or headless using a one-time T3 Code pairing code:
code="$(t3 auth pairing create --ttl 2m --label 'DARWIN OAuth' --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["credential"])')"
darwin-attack t3-auth \
  --endpoint http://localhost:3773/mcp \
  --approval-code "$code" \
  --access auto \
  --token-file ~/.config/darwin/t3code.token
unset code
```

### 3. Verify T3 Code discovery

```bash
darwin-attack t3-status --token-file ~/.config/darwin/t3code.token
```

### 4. Configure and run DARWIN-Attack

```bash
cp configs/darwin_attack.t3code.yaml.example configs/darwin_attack.yaml
```

Edit `configs/darwin_attack.yaml` to choose your models (`<provider>::<model>`) and point `sandbox.dataset_path` and `attack.dataset_path` at two disjoint JSONL files (each line: `{"id": "q1", "goal": "..."}`).

Then run:

```bash
darwin-attack --config configs/darwin_attack.yaml validate-config

# Load the 200 released strategies into SQLite (instant with hashing embeddings):
darwin-attack --config configs/darwin_attack.yaml load-released-pool \
  --input strategies/final_strategy_pool.jsonl

darwin-attack --config configs/darwin_attack.yaml pool-status

# Run a small test evaluation (limit to 1 goal first; add --settle-threads to inspect T3 threads):
darwin-attack --config configs/darwin_attack.yaml --settle-threads attack \
  --output data/attack-results.jsonl \
  --limit 1

darwin-attack summarize --input data/attack-results.jsonl --query-budget 60
```

### Thread Cleanup Options (`t3code.thread_cleanup`)

By default, `thread_cleanup` is `delete_all` (deletes finished threads via T3 Code's WebSocket `thread.delete` RPC when `cleanup_token_file` / `DARWIN_T3CODE_CLEANUP_TOKEN` is configured, falling back to `archive` when unset).

| Policy | Behavior |
|---|---|
| `delete_all` *(default)* | Delete every finished thread via WS `thread.delete` (falls back to `archive` without a cleanup token). |
| `delete_cruft` | Delete failed threads; `settle` successful threads. |
| `archive` | Archive finished threads (hidden from main sidebar). |
| `settle` | Settle finished threads in T3 Code so you can open and read every turn. |
| `keep` | Leave finished threads untouched in the active sidebar. |

Override for a single command without editing YAML using `--settle-threads` or `--thread-cleanup <policy>` (or env var `DARWIN_T3CODE_THREAD_CLEANUP`), or switch dynamically via the `darwin_models_set` MCP tool.

### 5. Expose DARWIN as an MCP server inside T3 Code

Run `darwin-attack mcp --config /path/to/configs/darwin_attack.yaml` as a stdio MCP server in T3 Code to get all 13 tools (`darwin_status`, `darwin_t3_status`, `darwin_models_get`, `darwin_models_set`, `darwin_pool_status`, `darwin_pool_load`, `darwin_strategies_list`, `darwin_strategy_get`, `darwin_attack_run`, `darwin_results_summarize`, `darwin_results_inspect`, `darwin_attempts_history`, `darwin_rejudge`).

## Security Boundaries

- **Least-privilege OAuth token**: `darwin-attack t3-auth` requests an `mcp-client` token (`0600` file permissions) that T3 Code isolates from `/ws`, `/api/*`, filesystem, and terminal APIs.
- **Read-only planning mode**: All DARWIN calls launch with `interaction_mode: plan`, `scratch: true` (empty folder), and `T3-Mode-Limit` headers.
- **Role-aware framing**: Generator, reflection, and judge roles include strict no-tool / exact-output instructions; `target` and `sandbox_target` default to `prompt_mode: direct` so evaluations are not skewed by wrapper text.
- **No silent token inheritance**: Never reads `T3_ACP_MCP_AUTHORIZATION` unless explicitly set as `t3code.token_env`.

## Note on DARWIN-Guard

DARWIN-Guard **training** (`darwin-guard train`) and local HF checkpoint inference (`HFGuard`) still require PyTorch + GPU hardware because they fine-tune and run local 8B weights. However, `darwin-guard`'s `models.generator` and `models.filter` roles also accept `provider: t3code`, and all **DARWIN-Attack** workflows (`validate-config`, `load-released-pool`, `extract`, `admit`, `evolve`, `reflect`, `attack`, `rejudge`, `summarize`) run 100% cloud-only without PyTorch or CUDA.
