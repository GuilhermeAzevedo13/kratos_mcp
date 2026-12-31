![Kratos MCP hero](assets/hero.jpg)

# Kratos MCP

**v0.3.2 · 35 Tools · 4 Resources · 6 Prompts**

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
| `code_search` | Searches code with BM25 ranking, pagination, and optional `path_prefix` / `extension` filters. |
| `code_outline` | Lists symbols and line numbers without full bodies. |
| `code_read_slice` | Reads an exact line range or logical block. |
| `graph_summary` | Summarizes an existing repository graph. |
| `graph_query` | Answers a focused question from that graph. |

### Obsidian, Meetings & Documents (8)

| Tool | What it does |
| --- | --- |
| `obsidian_search` | Finds notes with BM25 + Reciprocal Rank Fusion (RRF) and metadata filters (`folder`, `tag`, `modified_after`). |
| `obsidian_read_section` | Reads one note section. |
| `obsidian_upsert_note` | Creates or updates a section. |
| `obsidian_capture_idea` | Captures an idea in the vault. |
| `obsidian_reindex_graph` | Incrementally refreshes links, MOCs, and graph colors using SHA-256 change detection. |
| `record_lesson` | Saves a solved problem under `Troubleshooting/`. |
| `meeting_capture` | Turns meeting or voice transcripts into structured Obsidian `Meetings/` notes with summaries and Action Items. |
| `doc_extract_structured` | Extracts headings, tables, dates, amounts, and validated key-value JSON from local documents (`.md`, `.txt`, `.json`, `.csv`, `.tsv`, `.pdf`). |

### Offload, Checkpoints & Codex (7)

| Tool | What it does |
| --- | --- |
| `llm_summarize` | Shortens long text with an optional free AI provider. |
| `run_check` | Runs one allowed check and returns a compact result. |
| `verification_loop` | Runs relevant checks and summarizes failures. |
| `review_git_diff` | Reviews the current diff by severity. |
| `codex_exec` | Runs a bounded Codex task and reports usage. |
| `pack_task` | Builds a short task prompt from local context. |
| `workflow_checkpoint` | Saves, loads, lists, or deletes durable multi-agent checkpoints (`state/checkpoints/`) to resume long tasks cleanly. |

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
| `ops_diagnose` | Summarizes `ops.jsonl`, errors, p95 latency, `>80%` provider budget alerts, and estimated tokens saved. |
| `harness_budget` | Checks always-on instruction size, context cost, and `>80%` utilization alerts. |

### Security & Compliance (3)

| Tool | What it does |
| --- | --- |
| `guardrail_check` | Detects prompt injections, redacts PII (CPF, email, phone, card) and secrets, scores risk (`0–1`), applies `allow`/`review`/`block` policy, and logs to `guardrail_audit.jsonl`. |
| `iso27001_verify` | Checks a repository or diff against stack-agnostic ISO 27001 Annex A controls. Findings are guidance, not certification. |
| `host_security_check` | Runs read-only local Blue Team checks for host and network signals. |

### Notion Study Planner (3)

| Tool | What it does |
| --- | --- |
| `study_edital_plan` | Splits compound syllabus subtopics into atomic items, diffs old vs. new exam syllabi (`Mantido`, `Novo`, `Removido`), and creates/syncs the exam hub under Notion `Concursos > <Exam>`. |
| `study_log_session` | Logs study hours, questions, and mock exams; triggers adaptive spaced repetition (`D+1`/`D+2`) with an explicit reason on errors and syncs Notion databases. |
| `study_daily_brief` | Generates today's and tomorrow's review queue, weak-spot radar, and smoothly reschedules missed days without piling up. |

For a security review, call `iso27001_verify(repo_path="/path/to/repo", scope="diff")` to check changed files, or use `scope="repo"` for the whole repository. Call `host_security_check()` to inspect local firewall status, listening ports, network neighbors, DNS, Wi-Fi security, sessions, and recent authentication failures.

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

## Use your laptop from your phone with T3 Code

T3 Code runs on your laptop. The Android app is only a remote screen. Your code and your MCP tools stay on the laptop, so using it costs no extra tokens.

### 1. Keep the server running (survives reboot)

```bash
t3 up          # sets up remote access and the background service
t3 status      # shows service, T3 Connect and local network settings
```

`t3 up` installs a background service (`t3code.service`), so it starts when the laptop turns on. You do not need to open the desktop app.

### 2. Connect the Android app

1. Install the T3 Code app on your phone and sign in with the same T3 account.
2. With **T3 Connect** on, the laptop appears in the app. You can use it from outside your home network.
3. Without T3 Connect, use pairing: run `t3 pair` on the laptop. It prints a QR code. Scan it in the app.
4. On the same Wi-Fi, the "Local network" mode also works. The pairing code is the only lock, so do not share it.

> [!WARNING]
> With local network access on, anyone on your LAN or tailnet can reach the port. Keep your pairing codes private.

### 3. Add repositories and folders

Each repository is a *project* in T3. Add them from the laptop:

```bash
t3 project add ~/Documentos/mcp
t3 project add ~/Documentos/APPIS
t3 project add ~/Documentos/TCC/extrator_markdown
t3 project rename <project> "Kratos MCP"   # optional friendly name
t3 project remove <project>                # remove a project you no longer need
```

Run `t3 project --help` for the exact arguments of your version. A project can also be added in the desktop app with **Add project**.

### 4. Sync and daily use

- Projects and threads live on the laptop. The phone shows the same state, so there is nothing to copy by hand.
- Code changes are normal files in the repository. Use `git pull` / `git push` as usual to sync with GitHub.
- The laptop must be on and awake. Check with `t3 status` or `systemctl --user status t3code.service`.
- Start a thread from the terminal with `t3 thread --help`, and read usage limits with `t3 usage`.
- Update T3 with `t3 update`. Restart the service with `t3 service --help` if needed.

### 5. Use Kratos tools inside T3

T3 can use this MCP server too. Run `t3 mcp --help` to see how to connect agents, then register the server with the command from [Integration guides](#integration-guides).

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

The project reports **121 passing tests** for v0.3.2. Run checks only when they fit your change.

## Archify diagrams

The diagram source is `archify-out/kratos-mcp.architecture.json`. The rendered HTML is `archify-out/kratos-mcp-architecture.html`. The README uses `assets/kratos-mcp-architecture.svg` for the export and `assets/architecture.jpg` for a second view. Export the SVG after updating the source JSON.

## References & Books Applied

Every design choice in `kratos-mcp` is grounded in engineering literature and cataloged in the Obsidian `Books/` vault:

### Core Architecture, Agents & Prompt Engineering
- ***AI Agents with MCP*** (Kyle Stratis) — *MCP Tools, Resources, Prompts, and stdio transport* (`server.py` tool/resource/prompt architecture).
- ***Building Applications with AI Agents*** (Michael Albada):
  - *Chapter 4 (Tool Use)* & *Chapter 5 (Orchestration)*: clean tool schemas and routing between local tools, Free LLMs, and `codex_exec`.
  - *Chapter 6 (Knowledge and Memory)*: entity/relationship extraction, MOCs, and automatic graph linking in `obsidian_capture_idea` and `obsidian_upsert_note`.
  - *Chapters 9–11 (Validation, Monitoring & Improvement Loops)*: `verification_loop`, `ops_diagnose`, and automatic cooldown for degraded providers (`QuotaGovernor.mark_degraded`).
  - *Chapter 12 (Protecting Agentic Systems)*: DLP secret redaction (`redact_text`), path/command guardrails (`is_unsafe_command`), and prompt-injection filtering.
- ***Designing Multi-Agent Systems*** (Victor Dibia) — Multi-agent role separation (`.codex/agents/`), post-task telemetry (`p95_ms`, fallback rate in `ops_diagnose`), and strict parameter validation.
- ***Prompt Engineering for LLMs*** (John Berryman & Albert Ziegler):
  - *Chapters 5–6 (Prompt Content & Assembling the Prompt)*: priority-based section budgeting (`assemble_sectioned_prompt` in `cli.py`).
  - *Chapters 7 & 10 (Taming the Model & Evaluation)*: structured outputs, safe fallbacks, and regression testing.
- ***Prompt Engineering for Generative AI*** (James Phoenix & Mike Taylor) — Compact prompt normalization and token-efficient task packing (`pack_task`).

### Retrieval, LLMOps & Software Engineering
- ***AI Engineering: Building Applications with Foundation Models*** (Chip Huyen) & ***Designing Machine Learning Systems*** (Chip Huyen, *Chapters 6–9*) — Latency monitoring (`p95`), provider headroom routing (`QuotaGovernor`), and production telemetry (`ops.jsonl`).
- ***LLM Engineer's Handbook*** (Paul Iusztin & Maxime Labonne), ***Building LLMs for Production*** (Louis-François Bouchard), and ***Hands-On Large Language Models*** (Jay Alammar & Maarten Grootendorst) — Retrieval reranking via zero-dependency Okapi BM25 (`ranking.py` in `obsidian_search` and `code_search`), response caching (`ResponseCache`), and structured error handling.
- ***Building Event-Driven Microservices*** (Adam Bellemare) — Append-only event telemetry (`ops.jsonl`) and decoupled audit logging.
- ***Engenharia de Software: Uma Abordagem Profissional*** (Roger S. Pressman) — Spec-driven workflow (`kratos-pack --spec`), automated verification gates (`verification_loop`), diff review (`review_git_diff`), and standardized issue templates (`kratos_issue`).

### Security Books

These three books are in the local `Seguranca` folder. They were used to design the two security tools:

| Book | Author | Used for |
| --- | --- | --- |
| *ISO 27001 Foundation – Study Guide* | Erik Rorstorm | `iso27001_verify`: Chapters 1–6 and Annex A controls, checked in a stack-agnostic way (any backend). |
| *Pentest em Redes Sem Fio* | Daniel Moreno | `host_security_check`: wireless and network attack patterns, turned into defensive, read-only checks. |
| *Técnicas de Invasão* | Bruno Fraga | `host_security_check`: real intrusion techniques, turned into Blue Team checks for your own machine. |

Both tools are for defense only. They do not attack other systems.

### Additional Knowledge Base Books (Cataloged in Obsidian `Books/`)
- *Build a Large Language Model (From Scratch)* (Sebastian Raschka)
- *Deep Learning* (Goodfellow, Bengio & Courville)
- *Pattern Recognition and Machine Learning* (Christopher M. Bishop)
- *Linear Algebra and Its Applications* (Gilbert Strang)
- *Sistemas de Banco de Dados* (Elmasri & Navathe)
- *Redis* (Tutorials Point) & *Hikvision ISAPI Core Protocol*
