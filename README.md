![Kratos MCP hero](assets/hero.jpg)

# Kratos MCP

**v0.3.0 · 26 tools · 4 resources · 6 prompts**

Kratos MCP helps coding assistants find the right context before they edit. It combines local code search, repository maps, an Obsidian knowledge base, safe checks, and optional free AI providers. `kratos-mcp` is the MCP server; `kratos-pack` is the command line tool for preparing a task before a chat.

## Architecture

![Kratos MCP architecture](assets/kratos-mcp-architecture.svg)

![Architecture overview](assets/architecture.jpg)

```mermaid
flowchart LR
    Developer --> Pack[kratos-pack]
    Developer --> Client[Codex / Claude / Antigravity]
    Pack --> Client
    Client --> MCP[kratos-mcp]
    MCP --> Code[Code and graph]
    MCP --> Notes[Obsidian]
    MCP --> Checks[Checks and Codex]
    MCP --> Prod[Production logs and issues]
    Checks --> Quota[QuotaGovernor]
    Quota --> Free[Optional free AI]
    MCP --> Ops[ops.jsonl]
```

Local search starts with a small repository map. BM25 ranks text matches, then exact line slices keep the context short. Optional AI calls pass through secret redaction, provider selection, and a response cache. `QuotaGovernor.mark_degraded` gives a failing provider a cooldown before another provider is tried.

```mermaid
flowchart TD
    A[Search notes and graph] --> B[Map repository and rank matches]
    B --> C[Read only relevant lines]
    C --> D[Edit]
    D --> E[Run checks and review diff]
    E --> F[Save useful lessons]
```

## Tool catalog

### Code & Graph (8)

| Tool | What it does |
| --- | --- |
| `repo_overview` | Shows a short directory overview. |
| `repo_map` | Ranks important files and symbols with PageRank. |
| `detect_hotspots` | Finds large or risky areas before a change. |
| `code_search` | Searches code with BM25 ranking and pagination. |
| `code_outline` | Lists symbols and line numbers without full bodies. |
| `code_read_slice` | Reads an exact line range or logical block. |
| `graph_summary` | Summarizes an existing repository graph. |
| `graph_query` | Answers a focused question from that graph. |

### Obsidian & Ideas (6)

| Tool | What it does |
| --- | --- |
| `obsidian_search` | Finds notes by topic. |
| `obsidian_read_section` | Reads one note section. |
| `obsidian_upsert_note` | Creates or updates a section. |
| `obsidian_capture_idea` | Captures an idea in the vault. |
| `obsidian_reindex_graph` | Refreshes links, MOCs, and graph colors. |
| `record_lesson` | Saves a solved problem under `Troubleshooting/`. |

### Offload & Codex (6)

| Tool | What it does |
| --- | --- |
| `llm_summarize` | Shortens long text with an optional free AI provider. |
| `run_check` | Runs one allowed check and returns a compact result. |
| `verification_loop` | Runs relevant checks and summarizes failures. |
| `review_git_diff` | Reviews the current diff by severity. |
| `codex_exec` | Runs a bounded Codex task and reports usage. |
| `pack_task` | Builds a short task prompt from local context. |

### Production Logs & Issues (4)

| Tool | What it does |
| --- | --- |
| `audit_logs` | Reads configured audit events with redaction. |
| `audit_dates` | Reads audit events for a date range. |
| `railway_prod_logs` | Reads bounded Railway deploy, build, or HTTP logs. It does not change production. |
| `kratos_issue` | Builds a redacted issue draft; `publish=true` can publish through GitHub CLI. |

### Observability (2)

| Tool | What it does |
| --- | --- |
| `ops_diagnose` | Summarizes `ops.jsonl`, errors, and p95 latency. |
| `harness_budget` | Checks always-on instruction size and context cost. |

## Resources and prompts

The four MCP resources are `kratos://quota` (provider headroom), `kratos://ops/summary` (recent operations), `kratos://obsidian/{project}` (project notes), and `kratos://graph/{project}` (project graph).

The six prompts are `analyze_before_edit`, `review_diff`, `spec_driven_task`, `mode_dev`, `mode_review`, and `mode_research`. They give the assistant a short workflow for the named task.

## Prerequisites

- **All systems:** Python 3.10 or newer, Git, and an MCP client. Install `uv` for the commands below.
- **Linux:** a terminal and Python available on `PATH`.
- **Windows:** PowerShell and Python available on `PATH`; use Windows paths when setting environment variables.
- **macOS:** Terminal and Python from Homebrew or another current Python installation.
- **Optional:** Obsidian for notes, Railway CLI for production log reads, and GitHub CLI (`gh`) for issue publishing. Log in to those CLIs before using their tools.

## Installation & Free LLM `.env` Guide

From the project directory:

```sh
uv venv
uv pip install -e .
kratos-pack --help
```

If you do not use `uv`, create a Python virtual environment and run `python -m pip install -e .`. On Windows, activate `.venv\\Scripts\\Activate.ps1`; on Linux and macOS, use `source .venv/bin/activate`.

The local code and graph tools do not need an AI key. For optional free AI, create a local `.env` file and add only providers you use. Get keys from the provider's own dashboard: [Google AI Studio](https://aistudio.google.com/), [Groq](https://console.groq.com/), [NVIDIA NIM](https://build.nvidia.com/), [Cloudflare](https://dash.cloudflare.com/), [OpenRouter](https://openrouter.ai/), or [Mistral](https://console.mistral.ai/). Free limits can change; check each provider before relying on it.

```dotenv
# Add only the providers you use. Keep real values private.
GEMINI_API_KEY=
GROQ_API_KEY=
NVIDIA_API_KEY=
CLOUDFLARE_ACCOUNT_ID=
CLOUDFLARE_API_TOKEN=
OPENROUTER_API_KEY=
MISTRAL_API_KEY=
```

Optional production settings belong in the same local `.env`. Supply your own endpoints, paths, account, and allowed projects. Never commit this file.

```dotenv
KRATOS_AUDIT_API_BASE_URL=
KRATOS_AUDIT_LOGIN_BASE_URL=
KRATOS_AUDIT_LOGIN_PATH=
KRATOS_AUDIT_LOGS_PATH=
KRATOS_AUDIT_DATES_PATH=
KRATOS_AUDIT_EMAIL=
KRATOS_AUDIT_PASSWORD=
KRATOS_AUDIT_PROFILE_ROLE=
KRATOS_AUDIT_PROFILE_ORIGEM=
KRATOS_AUDIT_PROFILE_ORIGEM_ID=
KRATOS_AUDIT_TIMEOUT_SEC=30
KRATOS_RAILWAY_ALLOWED_PROJECTS=
KRATOS_GITHUB_DEFAULT_REPO=
```

`KRATOS_AUDIT_LOGIN_BASE_URL` is optional when login and audit calls share a base URL. Profile headers are optional. Set `KRATOS_RAILWAY_ALLOWED_PROJECTS` to a comma-separated allowlist. Set `KRATOS_GITHUB_DEFAULT_REPO` to an `owner/repo` value if you want issue publishing without passing a repository each time. Audit and Railway results are bounded and redacted, but only grant the credentials they need.

## Integration guides

Run the commands from the project directory. Replace the example path with your checkout's absolute path. Restart your client after adding the server.

### Antigravity

```sh
agy mcp add kratos-hub -- uv run --directory /absolute/path/to/mcp kratos-mcp
```

### Codex

```sh
codex mcp add kratos-hub -- uv run --directory /absolute/path/to/mcp kratos-mcp
codex mcp list
```

A short global `AGENTS.md` helps Codex use the server across repositories. Put it in your Codex home directory and adjust it to your own workflow:

```markdown
# Global workflow
- Start with obsidian_search, graph_query, or code_search.
- Use repo_map and code_outline before code_read_slice; read only the lines needed.
- For a spec in Specs/, follow its Non-Goals and complete only the next open task.
- Use run_check or verification_loop, then review_git_diff.
- Use codex_exec for a bounded task when useful. Check quota headroom first; let degraded providers cool down.
- Save useful decisions with obsidian_upsert_note and solved bugs with record_lesson.
```

This is a lean BMAD style workflow: discover, plan, build, and review with small context at each step. Keep global instructions short so they do not consume the task budget.

### Claude Code and Claude Desktop

```sh
claude mcp add kratos-hub -- uv run --directory /absolute/path/to/mcp kratos-mcp
```

For Claude Desktop, add a `kratos-hub` entry to its MCP configuration using `uv` as the command and `run --directory /absolute/path/to/mcp kratos-mcp` as the arguments. Use an absolute path, save the configuration, and restart Claude Desktop. On Windows, use the full path to `uv.exe` if it is not on `PATH`.

## `kratos-pack` CLI

`kratos-pack` gathers local context and builds a sectioned prompt. `assemble_sectioned_prompt` gives each section a budget, so a long source section cannot crowd out the task. The CLI can work without a free AI key.

```sh
kratos-pack "Explain the login flow" --repo /path/to/repo --no-ai
kratos-pack "Fix the failing request" --repo /path/to/repo --save
kratos-pack "Add a feature" --repo /path/to/repo --spec feature-name --harness codex
kratos-pack --init-codex --repo /path/to/repo
kratos-pack --session-context --repo /path/to/repo
kratos-pack --reindex-obsidian
kratos-pack --diagnose --no-ai
```

Use `--repo` more than once for a task that spans repositories. `--spec` writes `spec.md`, `plan.md`, and `tasks.md` to the Obsidian `Specs/` area. `--init-codex` creates local Codex agent roles and a session hook.

## Daily workflow

1. Search relevant notes and the graph, then map the repository.
2. Search code, inspect outlines, and read exact slices.
3. Pack a large task or follow the next open task in an existing spec.
4. Make the change and run the checks that fit it.
5. Review the diff, inspect `ops_diagnose` if a tool failed, and save a useful lesson.

The project reports **73 passing tests** for v0.3.0. Run checks only when they fit your change.

## Archify diagrams

The diagram source is `archify-out/kratos-mcp.architecture.json`. The rendered HTML is `archify-out/kratos-mcp-architecture.html`. The README uses `assets/kratos-mcp-architecture.svg` for the export and `assets/architecture.jpg` for a second view. Export the SVG after updating the source JSON.

## References & Books Applied

- [Model Context Protocol](https://modelcontextprotocol.io/) defines the tool, resource, and prompt model used here.
- [BM25](https://en.wikipedia.org/wiki/Okapi_BM25) informs text match ranking; PageRank informs the repository map.
- *Prompt Engineering for Generative AI* by James Phoenix and Mike Taylor informs short, structured prompts.
- *AI Engineering: Building Applications with Foundation Models* by Chip Huyen informs retrieval quality, provider fallback, p95 latency, and evaluation. Here those ideas appear as BM25 reranking, degraded provider cooldown, and `ops_diagnose` p95 reporting.
- *AI Agents with MCP* by Kyle Stratis informs the MCP integration pattern.
- *Building Applications with AI Agents* by Michael Albada informs bounded agent workflows and review steps.
- The sectioned prompt budget in `assemble_sectioned_prompt` keeps task instructions visible while limiting background text.
