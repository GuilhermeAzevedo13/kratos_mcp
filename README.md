<p align="center">
  <img src="assets/hero.jpg" alt="Kratos MCP - Token-Saving Hub, PageRank & Obsidian Graph" width="100%" />
</p>

# Kratos MCP (`kratos-mcp` + `kratos-pack`)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-20%20Tools%20%C2%B7%204%20Resources%20%C2%B7%206%20Prompts-8A2BE2)
![Zero-Token Core](https://img.shields.io/badge/Local%20Core-0%20LLM%20Tokens%20(PageRank%20%2B%20Hotspots)-10B981)
![Free AI Pool](https://img.shields.io/badge/Free%20AI%20Pool-11%20Slots%20(Headroom--First)-06B6D4)
![Obsidian](https://img.shields.io/badge/Memory-Obsidian%20Knowledge%20Graph-A855F7)

**Hub de economia de tokens, Mapa PageRank, Legacy-Shielding, Offload em LLMs gratuitos e Grafo de Conhecimento no Obsidian para Codex, Claude Code, Antigravity e OpenCode.**

O Kratos MCP **não substitui** o Codex ou o Claude — ele atua como um plano de controle local (`stdio`) e pré-empacotador (`kratos-pack`) para que agentes autônomos naveguem repositórios com precisão cirúrgica, gastem o mínimo possível de tokens pagos e preservem memória técnica entre sessões.

---

## Por que o Kratos MCP existe

Quando agentes de código trabalham em repositórios reais, três falhas acontecem o tempo todo:

1. **Inchaço de contexto e leitura às cegas:** o agente queima milhares de tokens lendo arquivos inteiros, `lockfiles` e `graph.json` gigantes antes de achar os módulos centrais.
2. **Logs e diffs caros no histórico:** rodar `lint`/`build`/`test` ou revisar `git diff` diretamente no modelo pago polui a janela de contexto e acelera o consumo de cota.
3. **Amnésia entre sessões e refatoração de legado:** ao trocar de chat ou harness, decisões arquiteturais se perdem e regras legadas críticas acabam sendo "limpas" por engano.

O **Kratos MCP** resolve isso combinando um **núcleo local de 0 tokens** (PageRank, hotspots legados, `code_outline`, `code_read_slice`, orçamento *always-on*, DLP) + **pool de 11 slots gratuitos de LLM** + **grafo vivo no Obsidian**.

---

## Arquitetura

<p align="center">
  <img src="assets/architecture.jpg" alt="Kratos MCP Architecture" width="100%" />
</p>

```text
  Developer (PT-BR / Prompt)
        │
        ├──► kratos-pack CLI (--spec · --init-codex · --session-context)
        │
        ▼
  Codex / Claude Code / Antigravity / OpenCode
        │
        │  MCP stdio
        ▼
 ┌─────────────────────────────────────────────────────────────────────────┐
 │                Núcleo Local — 0 Tokens Pagos (kratos-mcp)               │
 │                                                                         │
 │  • Privacy & Guardrails : DLP · sandbox · anti-injection · harness_budget│
 │  • Code & PageRank      : repo_map · detect_hotspots · outline · slice  │
 │  • Obsidian Graph       : auto-split · PT↔EN · MOCs · cores · lessons   │
 │  • Observability/Cache  : ops.jsonl · Codex usage · SHA-256 cache       │
 └───────────────────────────────────┬─────────────────────────────────────┘
                                     │  somente texto sanitizado
                                     ▼
 ┌─────────────────────────────────────────────────────────────────────────┐
 │              Camada Gratuita (QuotaGovernor — margem 80%)               │
 │  NVIDIA NIM (5) · Groq · Gemini · Cloudflare · Mistral · OpenRouter     │
 └─────────────────────────────────────────────────────────────────────────┘
```

---

## Catálogo Completo (`20 Tools · 4 Resources · 6 Prompts`)

### MCP Tools

| Categoria | Tools | O que fazem |
| :--- | :--- | :--- |
| **Código & PageRank (0 tokens)** | `repo_overview`, `repo_map`, `detect_hotspots`, `code_search`, `code_outline`, `code_read_slice` | Mapa PageRank com `token_budget`, detecção de `LEGACY`/`HACK`/alto acoplamento, busca paginada (`rg`), outline AST e leitura por fatia (`expand_block=True`). |
| **Grafo de Código** | `graph_summary`, `graph_query` | Consulta `graphify-out/graph.json` com `--budget` rígido e fallback BFS local. |
| **Obsidian & Grafo** | `obsidian_search`, `obsidian_read_section`, `obsidian_upsert_note`, `obsidian_reindex_graph`, `record_lesson` | Busca por recência, leitura por seção, descentralização automática por tópico, links bidirecionais, sinônimos PT↔EN, MOCs (`_Index.md`), cores no `graph.json`, arquivamento (`Archive/`) e lições em `Troubleshooting/`. |
| **Offload, Verify & Review (Free AI)** | `pack_task`, `llm_summarize`, `run_check`, `verification_loop`, `review_git_diff` | Sumarização com Map-Reduce/Cache, gate completo `typecheck/lint/build/test + git diff --stat` e code review de `git diff` por severidade após redação DLP. |
| **Observabilidade & Budget** | `ops_diagnose`, `harness_budget` | Telemetria `ops.jsonl`, leitura de sessões do Codex, detector de *friction loops* e auditoria de tokens *always-on* (`< 20k tokens`). |

### MCP Resources & Prompts

- **Resources (`kratos://`):** `kratos://quota`, `kratos://ops/summary`, `kratos://obsidian/{project}`, `kratos://graph/{project}`.
- **Prompts:** `mode_dev`, `mode_review`, `mode_research`, `analyze_before_edit`, `review_diff`, `spec_driven_task`.

### CLI `kratos-pack`

| Comando | Função |
| :--- | :--- |
| `kratos-pack "tarefa" --repo <path>` | Empacota contexto (`Obsidian + Graphify + code_search + outline`) e decide rota `FREE_AI` vs `CODEX`. |
| `kratos-pack "tarefa" --repo <path> --spec <nome>` | Gera `spec.md`, `plan.md` e `tasks.md` no Obsidian com validação anti-tool-call. |
| `kratos-pack --init-codex --repo <path>` | Cria `.codex/config.toml` (`multi_agent = true`), 5 papéis (`explorer`, `reviewer`, `docs-researcher`, `coder`, `tester`) e hook `SessionStart`. |
| `kratos-pack --session-context --repo <path>` | Imprime contexto compacto de abertura (Git, checks da stack, notas do Obsidian). |
| `kratos-pack --reindex-obsidian` | Reindexa o vault inteiro (links quebrados, frontmatter, MOCs, compactação e cores). |
| `kratos-pack --diagnose` | Exibe estatísticas, cota dos provedores e diagnóstico de falhas. |

---

## Pré-requisitos no computador (Linux, Windows e macOS)

### Obrigatórios

- **Python `>= 3.10`** (o `uv` também pode gerenciar/baixar automaticamente).
- **`uv`** (gerenciador de pacotes e execução usado pelo `kratos-mcp` e `kratos-pack`).
- **Git** (usado para detectar automaticamente a raiz dos repositórios).
- **Cliente MCP / Agente:** Codex, Claude Code, Claude Desktop, Cursor, Antigravity ou compatível.

### Recomendados (opcionais)

- **`ripgrep` (`rg`):** acelera bastante o `code_search` (sem ele, o MCP usa busca nativa em Python como fallback).
- **Obsidian + Vault local:** necessário apenas se quiser usar a memória persistente, notas por tópico e grafo de conhecimento (`KRATOS_OBSIDIAN_VAULT` no `.env`).
- **`graphify`:** opcional para consultar grafos `graphify-out/graph.json` (sem ele, há fallback BFS local).
- **Chaves de API gratuitas no `.env`:** recomendadas para o `kratos-pack` / `llm_summarize` / `run_check` (sem chaves, `kratos-pack --no-ai` continua funcionando localmente).

### Comandos de instalação por sistema operacional

#### Linux (Ubuntu / Debian)

```bash
sudo apt update && sudo apt install -y python3 git ripgrep
curl -LsSf https://astral.sh/uv/install.sh | sh
```

> *Obsidian (opcional):* baixe o AppImage/`.deb` em <https://obsidian.md/download> ou via Flatpak (`flatpak install flathub md.obsidian.Obsidian`).

#### Windows (PowerShell)

```powershell
winget install --id Python.Python.3.12 -e
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
winget install --id BurntSushi.ripgrep.MSVC -e
```

> *Obsidian (opcional):* `winget install --id Obsidian.Obsidian -e`.  
> Após instalar o `uv`, reabra o terminal para atualizar o `PATH`.

#### macOS (Homebrew)

```bash
brew install python@3.12 git uv ripgrep
```

> *Obsidian (opcional):* `brew install --cask obsidian`.

---

## 1. Instalação

```bash
cd /home/guilherme/Documentos/mcp
uv sync --extra dev
cp .env.example .env
```

---

## 2. Tutorial: Como pegar as API Keys gratuitas (`.env`)

Você **não precisa de todas** — configurar 2 ou 3 já garante ótima rotação. Chaves vazias no `.env` são ignoradas automaticamente.

### A) Google AI Studio (`GEMINI_API_KEY`) — *sem cartão, ótima janela (`250k TPM`)*

1. Acesse <https://aistudio.google.com/apikey> e entre com sua conta Google.
2. Clique em **Create API key**.
3. Selecione ou crie um projeto padrão e copie a chave (`AIza...`).
4. Cole em `GEMINI_API_KEY=` no `.env`.

### B) Groq (`GROQ_API_KEY`) — *sem cartão, muito rápido*

1. Acesse <https://console.groq.com/keys> e entre com sua conta.
2. Vá em **API Keys** → **Create API Key**.
3. Dê um nome (ex.: `kratos-mcp`) e clique em **Submit**.
4. Copie a chave (`gsk_...`, ela aparece uma única vez) para `GROQ_API_KEY=` no `.env`.

### C) NVIDIA NIM (`NVIDIA_API_KEY`) — *1 única chave libera vários modelos (`40 RPM`)*
>
> Exige verificação por número de telefone. Uma única `NVIDIA_API_KEY` dá acesso a todos os modelos *Free Endpoint* configurados (`minimax-m3.1-flash`, `kimi-k3.1-pro`, `nemotron-3-ultra-550b-a55b`, `laguna-xs-2.1`, `nemotron-3.5-lightning-30b-a3b`).

1. Acesse <https://build.nvidia.com/explore/discover> e faça login.
2. Filtre por **Free Endpoint**, abra qualquer modelo (ex.: `minimax-m3.1-flash`) e clique em **Get API Key**.
3. Copie a chave (`nvapi-...`) para `NVIDIA_API_KEY=` no `.env`.

### D) Cloudflare Workers AI (`CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN`) — *sem cartão (`10.000 neurons/dia`)*

1. Acesse <https://dash.cloudflare.com/> e entre na sua conta.
2. **Account ID:** olhe a URL do painel (`dash.cloudflare.com/<ACCOUNT_ID>/...`) ou a coluna lateral direita em *Account home* e copie os 32 caracteres para `CLOUDFLARE_ACCOUNT_ID=`.
3. **API Token:** clique no ícone do perfil (canto superior direito) → **My Profile** → **API Tokens** → **Create Token** (ou acesse `https://dash.cloudflare.com/profile/api-tokens`).
4. Clique em **Start from scratch (`Custom`)**, dê um nome (ex.: `kratos_mcp`) e adicione as permissões:
   - **Account** → **Workers AI** → **Read**
   - **Account** → **Workers AI** → **Edit**
5. Em *Account resources*, deixe sua conta selecionada; em *Token expiration*, escolha **No expiration** (ou **1 year**).
6. Clique em **Continue to summary** → **Create Token** e cole o token em `CLOUDFLARE_API_TOKEN=` no `.env`.

### E) OpenRouter (`OPENROUTER_API_KEY`) — *sem cartão para modelos `:free` (`50 req/dia`)*

1. Acesse <https://openrouter.ai/settings/keys> e faça login.
2. Clique em **Create API Key**, dê um nome e deixe *Credit limit* em branco.
3. Copie a chave (`sk-or-...`) para `OPENROUTER_API_KEY=` no `.env`.

### F) Mistral / Codestral (`MISTRAL_API_KEY`) — *exige verificação de telefone (`2.000 req/dia`)*

1. Acesse <https://codestral.mistral.ai/> (ou <https://console.mistral.ai/api-keys/>).
2. Faça a verificação de telefone e gere uma chave em **API Keys** → **Create new key**.
3. Cole em `MISTRAL_API_KEY=` no `.env`.

### G) Observações sobre Cerebras e Kilo Gateway

- **Cerebras (`CEREBRAS_API_KEY`):** passou a exigir cadastro de método de pagamento como verificação anti-abuso antes de liberar a API. Se não quiser cadastrar cartão, deixe `CEREBRAS_API_KEY=` vazio.
- **Kilo Gateway:** funciona **sem conta e sem chave**, mas pode usar prompts para treinamento. Por segurança vem desligado (`KRATOS_ALLOW_KEYLESS_KILO=0`). Para ativar apenas para textos/logs sanitizados, mude para `KRATOS_ALLOW_KEYLESS_KILO=1`.

### Verificar provedores ativos

```bash
uv run --directory /home/guilherme/Documentos/mcp kratos-pack --diagnose --no-ai
```

Na seção `Quota status (configured providers)` devem aparecer os provedores configurados com `100% free`.

---

## 3. Integrar ao Codex (Global — qualquer chat e repositório)

### A) Via CLI (`codex mcp add`)

- **Linux:**

  ```bash
  /usr/lib/chatgpt/resources/codex mcp add kratos_hub -- /home/guilherme/.local/bin/uv run --directory /home/guilherme/Documentos/mcp kratos-mcp
  ```

- **macOS:**

  ```bash
  codex mcp add kratos_hub -- "$(which uv)" run --directory /caminho/para/mcp kratos-mcp
  ```

- **Windows (PowerShell):**

  ```powershell
  codex mcp add kratos_hub -- "$env:USERPROFILE\.local\bin\uv.exe" run --directory C:\caminho\para\mcp kratos-mcp
  ```

### B) Alternativa manual (`config.toml`)

- **Linux / macOS:** `~/.codex/config.toml`
- **Windows:** `%USERPROFILE%\.codex\config.toml`

```toml
# Exemplo Linux/macOS (no Windows use C:\\caminho\\para\\mcp e uv.exe)
[mcp_servers.kratos_hub]
command = "/home/guilherme/.local/bin/uv"
args = ["run", "--directory", "/home/guilherme/Documentos/mcp", "kratos-mcp"]
```

### Confirmar integração e o que deve aparecer

Rode `codex mcp list` (no Linux com app desktop: `/usr/lib/chatgpt/resources/codex mcp list`):

```text
Name        Command                        Args                                                      Cwd  Status   Auth
kratos_hub  /home/guilherme/.local/bin/uv  run --directory /home/guilherme/Documentos/mcp kratos-mcp -    enabled  Unsupported
```

> **`Auth: Unsupported` é esperado** para servidores MCP locais via `stdio` (o mesmo aparece para `node_repl` e `cua_repl`). O importante é `Status: enabled`.

### Configurar instruções globais (`AGENTS.md`)

Para não precisar repetir em todo chat que o Codex deve usar o `kratos_hub`:

- **Linux / macOS:** `~/.codex/AGENTS.md`
- **Windows:** `%USERPROFILE%\.codex\AGENTS.md`

```bash
# Linux / macOS
cat << 'EOF' > ~/.codex/AGENTS.md
# Regras globais de economia de tokens (kratos_hub)
- **Spec-Driven (`.specs/`):** se existir `.specs/<feature>/tasks.md`, leia `spec.md` (respeite estritamente `Non-Goals`), `plan.md` e execute APENAS a próxima task `- [ ]`, marcando `- [x]` ao concluir.
- **Planejamento inicial:** em tarefas grandes/multi-repo sem `.specs/`, chame `pack_task` antes de explorar arquivos.
- **Memória e grafo primeiro:** consulte `obsidian_search` / `obsidian_read_section` (ou Resource `kratos://obsidian/{project}`) e `graph_summary` / `graph_query` (ou `kratos://graph/{project}`) antes de varrer código.
- **Leitura progressiva:** nunca leia arquivos inteiros nem `graphify-out/graph.json`. Use `repo_overview` → `code_search` (com `offset` para paginar) → `code_outline` → `code_read_slice` (use `expand_block=True` para funções/blocos inteiros).
- **Offload e checks na camada Free:** use `llm_summarize` para arquivos/logs grandes e `run_check` para `lint`, `build` e `test` (nunca despeje logs longos no histórico).
- **Segurança:** nunca leia `.env`, chaves ou segredos; respeite a fronteira do repositório.
- **Memória persistente e diagnóstico:** ao finalizar uma tarefa relevante, registre arquivos, decisões e `tags` via `obsidian_upsert_note`. Use `ops_diagnose` (ou `kratos://ops/summary`, `kratos://quota`) se houver falhas repetidas.
EOF
```

### Reiniciar o Codex

Após adicionar o `kratos_hub` e criar o `~/.codex/AGENTS.md`, **feche e reabra o Codex** (ou inicie uma nova sessão/chat). A partir daí, qualquer conversa em qualquer repositório já terá as tools, resources e prompts do `kratos_hub` ativos automaticamente.

---

## 4. Integrar ao Claude (Claude Code / Claude Desktop)

### A) Claude Code (CLI)

Para registrar globalmente (`--scope user`) em qualquer projeto:

```bash
claude mcp add --scope user kratos_hub -- /home/guilherme/.local/bin/uv run --directory /home/guilherme/Documentos/mcp kratos-mcp
```

Para confirmar:

```bash
claude mcp list
```

*(Deve listar `kratos_hub` conectado via `stdio`.)*

**Instruções globais no Claude Code (`~/.claude/CLAUDE.md`):**

```bash
mkdir -p ~/.claude
cat << 'EOF' >> ~/.claude/CLAUDE.md
# Regras de economia de tokens (kratos_hub)
- Antes de ler arquivos diretamente, consulte `obsidian_search`, `graph_query` ou `code_search` do MCP `kratos_hub`.
- Nunca leia arquivos inteiros nem `graphify-out/graph.json`: use `code_outline` e `code_read_slice`.
- Use `run_check` para lint/build/test e `obsidian_upsert_note` ao concluir tarefas relevantes.
EOF
```

### B) Claude Desktop

Edite o arquivo de configuração do Claude Desktop:

- **Linux:** `~/.config/Claude/claude_desktop_config.json`
- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

Adicione o bloco abaixo dentro de `"mcpServers"`:

```json
{
  "mcpServers": {
    "kratos_hub": {
      "command": "/home/guilherme/.local/bin/uv",
      "args": ["run", "--directory", "/home/guilherme/Documentos/mcp", "kratos-mcp"]
    }
  }
}
```

Depois, **feche completamente e reabra o Claude Desktop** (verifique pelo ícone de ferramentas/martelo ou conectores se `kratos_hub` aparece ativo).

---

## 5. Uso no dia a dia

### Antes do Codex (`kratos-pack` — zero tokens pagos na descoberta)

Organiza o contexto localmente (`Obsidian` + `Graphify` + `code_search` + IA free) e gera um prompt curto para colar no Codex:

```bash
uv run --directory /home/guilherme/Documentos/mcp kratos-pack "alterar card em condominios - acesso rapido - reconhecedores faciais" --repo /home/guilherme/Documentos/APPIS/interfone-virtual-web
```

Adicione `--save` para já salvar o resumo estruturado no Obsidian (`kratos-knowledge/Appis/<repo>.md` ou `Projects/<repo>.md`):

```bash
uv run --directory /home/guilherme/Documentos/mcp kratos-pack "sua tarefa" --repo /caminho/do/repo --save
```

### Observabilidade e testes

```bash
# Modo Spec-Driven (gera spec.md, plan.md e tasks.md no Obsidian sem sujar o repo)
uv run --directory /home/guilherme/Documentos/mcp kratos-pack "sua tarefa" --repo /caminho/do/repo --spec minha-feature --harness codex

# Inicializar multi-agentes e SessionStart hook do Codex em um repo (5 papéis: explorer, reviewer, docs-researcher, coder, tester)
uv run --directory /home/guilherme/Documentos/mcp kratos-pack --init-codex --repo /caminho/do/repo

# Dica para repositórios da empresa/equipe: ignorar .codex/ apenas localmente sem sujar o .gitignore nem commits
echo ".codex/" >> /caminho/do/repo/.git/info/exclude

# Reindexar grafo de conhecimento, MOCs e cores do Obsidian
uv run --directory /home/guilherme/Documentos/mcp kratos-pack --reindex-obsidian

# Diagnóstico de falhas em logs/ops.jsonl (com análise por IA free)
uv run --directory /home/guilherme/Documentos/mcp kratos-pack --diagnose

# Rodar suíte de testes (27 testes)
cd /home/guilherme/Documentos/mcp && uv run pytest -v
```

---

## 6. Diagrama da Arquitetura (`Archify`)

Para abrir o diagrama interativo direto no Google Chrome (evitando que `xdg-open` abra no editor/Codex):

```bash
google-chrome /home/guilherme/Documentos/mcp/archify-out/kratos-mcp-architecture.html &
```

Para re-renderizar após editar `archify-out/kratos-mcp.architecture.json`:

```bash
node /home/guilherme/Documentos/archify_mcp/archify/bin/archify.mjs render architecture /home/guilherme/Documentos/mcp/archify-out/kratos-mcp.architecture.json /home/guilherme/Documentos/mcp/archify-out/kratos-mcp-architecture.html --quality showcase
```

---

## 7. Referências, Repositórios e Base Teórica

### Repositórios e ferramentas integradas

| Origem | Papel no `kratos-mcp` |
| :--- | :--- |
| **`graphifyy` (`APPIS/*/graphify-out`)** | Consultas de grafo de conhecimento com `--budget` rígido e fallback BFS local, evitando carregar arquivos `graph.json` de vários MB no contexto. |
| **`free-llm-api-resources`** | Base de limites reais (TPM/RPM/RPD) e alertas de privacidade/treinamento usados para configurar o `QuotaGovernor` (margem de 80%, headers HTTP e rotação por folga). |
| **Obsidian (`kratos-knowledge`)** | Memória persistente de longo prazo, descentralização automática por tópico, sinônimos PT↔EN, MOCs (`_Index.md`), cores automáticas no `graph.json` e `Troubleshooting/`. |
| **`ECC` (`everything-claude-code`)** | Inspiração para `verification_loop`, `review_git_diff`, modos de contexto (`mode_dev`/`mode_review`/`mode_research`), papéis multi-agente `.codex/agents/*.toml` e hook `SessionStart`. |
| **`sophiacode-go`** | Inspiração para o núcleo local de 0 tokens: `repo_map` com PageRank, `detect_hotspots` (Legacy-Shielding), `record_lesson` e auditoria `harness_budget`. |
| **`archify_mcp` (Archify v3.4.0)** | Validação de layout e geração do diagrama arquitetural interativo offline (`archify-out/kratos-mcp-architecture.html`). |

### Livros, capítulos e conceitos aplicados

#### 1. *Prompt Engineering for Generative AI* (James Phoenix & Mike Taylor)

- **Cap. 1 (*The Five Principles of Prompting*):** *Divide Labor*, *Meta-Prompting*, *Specify Format* e métricas de *Cost / Latency / Calls / Hallucinations* → `normalize_task`, `pack_prompt`, `_validate_referenced_files` e telemetria em `logs/ops.jsonl`.
- **Cap. 3 (*Standard Practices for Text Generation with ChatGPT*):** formato enxuto tipo YAML (menos tokens que JSON) e *chunking* controlado → MCP Resources em formato YAML-like compacto e truncamento por linha/caractere.
- **Cap. 4 (*Advanced Techniques with LangChain*):** `LengthBasedExampleSelector` → orçamento adaptativo multi-repo no `kratos-pack`.
- **Cap. 5 (*Vector Databases with FAISS and Pinecone*):** *Ensemble Retriever*, *Parent Document Retriever* e *Time-Weighted Retriever* → `_dedup_and_rank_files`, `code_read_slice(..., expand_block=True)` e ordenação por `mtime` no `obsidian_search`.
- **Cap. 6 (*Autonomous Agents with Memory and Tools*):** *Parallel Tool Calling* → execução paralela com `ThreadPoolExecutor` no `kratos-pack`.

#### 2. *AI Engineering: Building Applications with Foundation Models* (Chip Huyen)

- **Cap. 5 (*Prompt Engineering*):** efeito *Lost in the Middle* (NIAH) e *Defensive Prompt Engineering* → `Structured Task` no início, delimitadores `<findings>` no meio, instruções no final e filtro `sanitize_prompt_injection`.
- **Cap. 6 (*RAG and Agents*):** *Contextual Retrieval*, *Reranking* e *Agent Failure Modes / Efficiency* → metadados contextuais no `obsidian_upsert_note`, ranqueamento no `kratos-pack` e contagem de chamadas no `ops_diagnose`.
- **Cap. 8 (*Dataset Engineering*):** *Deduplicate Data* → deduplicação de matches em `_dedup_and_rank_files`.
- **Cap. 9 (*Inference Optimization*):** *Prompt Caching* e redução de latência (TTFT) → `ResponseCache` local por SHA-256 (`llm_cache.json`).
- **Cap. 10 (*AI Engineering Architecture and User Feedback*):** *Input/Output Guardrails*, *Model Router & Gateway* e *Implicit Feedback / Degenerate Loops* → `privacy.py` (DLP, bloqueio de comandos no `run_check`, fronteira de diretório), barreira `FREE_AI vs CODEX` e detector `friction_loops`.

#### 3. *AI Agents with MCP (First Early Release)* (Kyle Stratis)

- **Cap. 1 (*Agentic AI and MCP*):** resolução do problema $M \times N \to M + N$ → 1 servidor único (`kratos_hub`) para Codex, Claude Code, Claude Desktop e OpenCode.
- **Cap. 2 (*Hosting Clients*):** uso completo das primitivas **Tools**, **Resources** (`kratos://quota`, `kratos://ops/summary`, `kratos://obsidian/{project}`, `kratos://graph/{project}`), **Prompts** (`analyze_before_edit`, `review_diff`), **Paginating Results** (`offset` em `code_search`), **Roots** (validação de diretório) e **Security / HITL**.

#### 4. *Building Applications with AI Agents (Fifth Early Release)* (Michael Albada)

- **Caps. 2 e 5 (*Design & Orchestration*):** equilíbrio custo vs. valor, paralelismo e adaptação de plano.
- **Cap. 6 (*Knowledge and Memory*):** memória híbrida (*keyword + working memory*), *Graph RAG* e *Note Taking* → integração `Obsidian + Graphify + normalize_task`.
- **Cap. 7 (*Learning in Agentic Systems*):** *Non-Parametric Exemplar Learning* e *Reflexion* → `[Obsidian / Past Exemplars]` no `kratos-pack` e `Fix hint` (reflexão de falha) no `run_check`.
