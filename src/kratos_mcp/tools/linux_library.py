"""Structured Linux command reference for chapters 2–12 of *Começando com o Linux*.

The catalog is a study aid. Only the separate, closed read-only runner executes commands.
"""

from __future__ import annotations

import difflib
import json
import shlex
import subprocess
import unicodedata
from pathlib import Path

from kratos_mcp.core.privacy import is_sensitive_path, is_unsafe_command, redact_text
from kratos_mcp.core.telemetry import OpTimer, log_op


# category: (chapter, command, risk, Portuguese summary, syntax, flags, examples, keywords)
_ROWS: dict[str, list[tuple[int, str, str, str, str, str, str, str]]] = {
    "navigation": [
        (2, "pwd", "safe_read", "Mostra o diretório atual.", "pwd", "-L,-P", "pwd", "diretorio atual caminho current directory path"),
        (2, "ls", "safe_read", "Lista arquivos e diretórios.", "ls [opções] [caminho]", "-l,-a,-h", "ls -lah", "listar arquivos list files directory"),
        (2, "cd", "caution_write", "Muda o diretório da sessão shell.", "cd [diretório]", "-L,-P", "cd /tmp", "mudar diretorio change directory"),
        (2, "find", "safe_read", "Busca arquivos por critérios.", "find [caminho] [expressão]", "-name,-type,-maxdepth", "find . -name '*.py'", "buscar localizar arquivos search files"),
        (2, "which", "safe_read", "Localiza um executável no PATH.", "which comando", "-a", "which python", "localizar executavel path executable"),
        (2, "whereis", "safe_read", "Localiza binários, fontes e manuais.", "whereis comando", "-b,-m,-s", "whereis python", "localizar binario manual binary source"),
        (2, "man", "safe_read", "Abre o manual de um comando.", "man comando", "-k,-f", "man ls", "ajuda manual help documentation"),
        (2, "whatis", "safe_read", "Mostra uma descrição curta do manual.", "whatis comando", "-r,-w", "whatis ls", "descricao ajuda manual description"),
    ],
    "files": [
        (2, "mkdir", "caution_write", "Cria diretórios.", "mkdir [opções] diretório", "-p,-m", "mkdir -p projeto/src", "criar pasta diretorio create directory"),
        (2, "rmdir", "caution_write", "Remove diretórios vazios.", "rmdir diretório", "-p,-v", "rmdir pasta_vazia", "remover pasta vazia remove directory"),
        (2, "cp", "caution_write", "Copia arquivos ou diretórios.", "cp [opções] origem destino", "-r,-i,-a", "cp arquivo.txt copia.txt", "copiar backup copy files"),
        (2, "mv", "caution_write", "Move ou renomeia arquivos.", "mv [opções] origem destino", "-i,-n,-v", "mv antigo.txt novo.txt", "mover renomear move rename"),
        (2, "rm", "caution_write", "Remove arquivos ou diretórios.", "rm [opções] arquivo", "-i,-r,-f", "rm -i arquivo.txt", "apagar excluir remover delete remove"),
        (2, "touch", "caution_write", "Cria arquivo vazio ou atualiza horário.", "touch arquivo", "-c,-t", "touch notas.txt", "criar arquivo timestamp create file"),
        (2, "cat", "safe_read", "Mostra ou concatena conteúdo de arquivos.", "cat arquivo", "-n,-A", "cat notas.txt", "ler mostrar conteudo read file"),
        (2, "head", "safe_read", "Mostra as primeiras linhas.", "head [opções] arquivo", "-n,-c", "head -n 10 notas.txt", "primeiras linhas inicio first lines"),
        (2, "tail", "safe_read", "Mostra as últimas linhas.", "tail [opções] arquivo", "-n,-f", "tail -n 10 notas.txt", "ultimas linhas fim last lines log"),
        (3, "nano", "caution_write", "Edita texto no terminal.", "nano arquivo", "-l,-R", "nano notas.txt", "editar texto editor terminal"),
        (3, "vim", "caution_write", "Edita texto com Vim.", "vim arquivo", "-R,-u", "vim notas.txt", "editar texto editor terminal"),
        (8, "ln", "caution_write", "Cria links físicos ou simbólicos.", "ln [opções] alvo link", "-s,-f", "ln -s alvo link", "link simbolico atalho symbolic link"),
        (8, "wc", "safe_read", "Conta linhas, palavras e bytes.", "wc [opções] arquivo", "-l,-w,-c", "wc -l notas.txt", "contar linhas palavras count lines words"),
        (8, "grep", "safe_read", "Filtra linhas que correspondem a um padrão.", "grep [opções] padrão arquivo", "-i,-n,-r", "grep -n erro log.txt", "buscar texto filtrar search text pattern"),
        (8, "sort", "safe_read", "Ordena linhas de texto.", "sort [opções] arquivo", "-n,-r,-u", "sort nomes.txt", "ordenar linhas sort text"),
    ],
    "compression": [
        (4, "tar", "caution_write", "Agrupa e extrai arquivos de um arquivo tar.", "tar [opções] arquivo [caminhos]", "-c,-x,-f,-z", "tar -czf backup.tar.gz pasta", "compactar arquivar extrair archive extract"),
        (4, "gzip", "caution_write", "Compacta arquivo com gzip.", "gzip arquivo", "-k,-d,-l", "gzip -k dados.txt", "compactar comprimir compress"),
        (4, "gunzip", "caution_write", "Descompacta arquivo gzip.", "gunzip arquivo.gz", "-k,-c", "gunzip dados.txt.gz", "descompactar extrair decompress"),
        (4, "zip", "caution_write", "Cria arquivo ZIP.", "zip arquivo.zip arquivos", "-r,-9,-q", "zip -r backup.zip pasta", "compactar zip compress archive"),
        (4, "unzip", "caution_write", "Extrai arquivo ZIP.", "unzip arquivo.zip", "-l,-d,-o", "unzip backup.zip", "descompactar extrair decompress"),
        (4, "du", "safe_read", "Mostra uso de espaço por arquivos e pastas.", "du [opções] [caminho]", "-h,-s,-a", "du -sh pasta", "espaco disco tamanho disk usage size"),
    ],
    "users_permissions": [
        (6, "sudo", "admin_root", "Executa comando com privilégios de administrador.", "sudo comando", "-u,-l,-k", "sudo -l", "administrador root privilegios privilege"),
        (6, "passwd", "admin_root", "Altera senha de usuário.", "passwd [usuário]", "-l,-u,-S", "passwd", "senha usuario password account"),
        (6, "chmod", "caution_write", "Altera permissões de arquivo.", "chmod modo arquivo", "-R,-v", "chmod 644 arquivo.txt", "permissoes acesso permissions mode"),
        (6, "chown", "admin_root", "Altera proprietário de arquivo.", "chown usuário arquivo", "-R,-v", "chown usuario arquivo.txt", "dono proprietario owner ownership"),
        (6, "chgrp", "admin_root", "Altera grupo de arquivo.", "chgrp grupo arquivo", "-R,-v", "chgrp equipe arquivo.txt", "grupo permissao group ownership"),
        (6, "adduser", "admin_root", "Cria conta de usuário.", "adduser usuário", "--disabled-password,--ingroup", "adduser novo_usuario", "criar usuario conta create user"),
        (6, "groupadd", "admin_root", "Cria grupo de usuários.", "groupadd grupo", "-g,-r", "groupadd equipe", "criar grupo create group"),
        (6, "id", "safe_read", "Mostra IDs de usuário e grupos.", "id [usuário]", "-u,-g,-G", "id", "identidade usuario grupo identity uid gid"),
        (6, "groups", "safe_read", "Lista grupos de um usuário.", "groups [usuário]", "", "groups", "grupos usuario memberships groups"),
        (6, "whoami", "safe_read", "Mostra o usuário atual.", "whoami", "", "whoami", "usuario atual current user identity"),
    ],
    "packages": [
        (7, "apt", "admin_root", "Gerencia pacotes em distribuições Debian.", "apt subcomando [pacote]", "install,update,search", "apt search nginx", "pacotes instalar atualizar package manager"),
        (7, "apt-get", "admin_root", "Instala e atualiza pacotes via APT.", "apt-get subcomando [pacote]", "install,update,remove", "apt-get update", "pacotes instalar atualizar package manager"),
        (7, "apt-cache", "safe_read", "Consulta metadados de pacotes APT.", "apt-cache subcomando [pacote]", "search,show,policy", "apt-cache show nginx", "consultar pacote metadados package metadata"),
        (7, "dpkg", "admin_root", "Gerencia pacotes .deb locais.", "dpkg [opções] pacote", "-i,-r,-l", "dpkg -l", "pacote debian instalar package deb"),
    ],
    "services": [
        (8, "systemctl", "admin_root", "Consulta ou gerencia serviços systemd.", "systemctl subcomando [unidade]", "status,is-active,list-units", "systemctl status ssh", "servico daemon estado service status systemd"),
        (8, "service", "admin_root", "Consulta ou gerencia serviços init.", "service nome ação", "status,start,stop", "service ssh status", "servico daemon estado service status"),
        (12, "monit", "admin_root", "Monitora processos e serviços.", "monit [opções] [ação]", "status,summary,restart", "monit status", "monitorar servico processo monitor service"),
    ],
    "processes": [
        (9, "ps", "safe_read", "Lista processos.", "ps [opções]", "-e,-f,-u", "ps aux", "processos lista process list"),
        (9, "top", "safe_read", "Mostra processos e recursos em tempo real.", "top [opções]", "-b,-n,-p", "top", "processos cpu memoria process monitor"),
        (9, "htop", "safe_read", "Mostra processos em interface interativa.", "htop [opções]", "-u,-p", "htop", "processos cpu memoria process monitor"),
        (9, "kill", "caution_write", "Envia sinal a processo por PID.", "kill [sinal] PID", "-9,-TERM,-l", "kill -TERM 1234", "encerrar processo sinal terminate process"),
        (9, "killall", "caution_write", "Envia sinal a processos por nome.", "killall [opções] nome", "-9,-i,-s", "killall -i programa", "encerrar processos terminate process"),
        (9, "nice", "caution_write", "Inicia processo com prioridade ajustada.", "nice -n prioridade comando", "-n", "nice -n 10 tarefa", "prioridade processo priority scheduling"),
        (9, "renice", "caution_write", "Altera prioridade de processo existente.", "renice prioridade -p PID", "-p,-u,-g", "renice 10 -p 1234", "prioridade processo priority scheduling"),
        (9, "free", "safe_read", "Mostra uso de memória.", "free [opções]", "-h,-m,-s", "free -h", "memoria ram memory usage"),
        (9, "df", "safe_read", "Mostra espaço disponível em sistemas de arquivos.", "df [opções]", "-h,-T,-i", "df -h", "espaco disco filesystem disk free"),
        (9, "uptime", "safe_read", "Mostra tempo ligado e carga do sistema.", "uptime [opções]", "-p,-s", "uptime", "tempo ligado carga uptime load"),
        (9, "uname", "safe_read", "Mostra informações do sistema e kernel.", "uname [opções]", "-a,-r,-m", "uname -a", "sistema kernel arquitetura system information"),
    ],
    "shell_script": [
        (10, "crontab", "caution_write", "Lista ou edita tarefas agendadas.", "crontab [opções]", "-l,-e,-r", "crontab -l", "agendar tarefa cron schedule job"),
        (10, "date", "safe_read", "Mostra ou ajusta data e hora.", "date [opções] [+formato]", "+%F,-u,-d", "date +%F", "data hora calendario date time"),
        (10, "export", "caution_write", "Exporta variável de ambiente no shell.", "export NOME=valor", "-p,-n", "export LANG=pt_BR.UTF-8", "variavel ambiente environment variable"),
        (10, "alias", "caution_write", "Define atalho de comando no shell.", "alias nome='comando'", "-p", "alias ll='ls -l'", "atalho apelido command shortcut"),
        (10, "source", "caution_write", "Executa script no shell atual.", "source arquivo", "", "source ./config.sh", "executar script carregar shell script"),
        (10, "history", "safe_read", "Mostra histórico de comandos do shell.", "history [n]", "-c,-d", "history 10", "historico comandos command history"),
        (10, "echo", "safe_read", "Imprime texto ou valores de variáveis.", "echo [opções] texto", "-n,-e", "echo Olá", "imprimir texto print output"),
    ],
    "build": [
        (11, "configure", "caution_write", "Prepara configuração de compilação de código fonte.", "./configure [opções]", "--prefix,--help", "./configure --prefix=/usr/local", "compilar configurar fonte build source"),
        (11, "make", "caution_write", "Executa alvos de um Makefile.", "make [alvo]", "-j,-f,-n", "make -j2", "compilar construir build compile"),
    ],
    "network_remote": [
        (12, "ssh", "caution_write", "Abre sessão remota segura.", "ssh usuário@host", "-p,-i,-L", "ssh usuario@servidor", "acesso remoto seguro remote login"),
        (12, "ssh-keygen", "caution_write", "Cria par de chaves SSH.", "ssh-keygen [opções]", "-t,-f,-C", "ssh-keygen -t ed25519", "chave criptografia key pair ssh"),
        (12, "scp", "caution_write", "Copia arquivos via SSH.", "scp origem destino", "-r,-P,-i", "scp arquivo usuario@host:/tmp/", "copiar remoto transferencia secure copy"),
        (12, "iptables", "admin_root", "Consulta ou altera regras de firewall.", "iptables [opções]", "-L,-A,-D", "iptables -L", "firewall rede regras network rules"),
    ],
}


def _entry(category: str, row: tuple[int, str, str, str, str, str, str, str]) -> dict:
    chapter, command, risk, summary, syntax, flags, example, keywords = row
    return {
        "command": command,
        "chapter": chapter,
        "category": category,
        "risk": risk,
        "summary_pt": summary,
        "syntax": syntax,
        "flags": flags.split(",") if flags else [],
        "examples": [example],
        "keywords": keywords.split(),
    }


CATALOG = {row[1]: _entry(category, row) for category, rows in _ROWS.items() for row in rows}
READONLY_COMMANDS = frozenset({
    "pwd", "ls", "df", "du", "free", "ps", "uptime", "id", "groups", "whoami",
    "date", "which", "whereis", "wc", "head", "tail", "find", "uname", "systemctl",
})
_SYSTEMCTL_ACTIONS = frozenset({"status", "is-active", "is-enabled", "list-units", "list-unit-files"})
_FIND_WRITES = frozenset({"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fls", "-fprintf"})


def _json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))


def _search(query: str, category: str | None) -> str:
    if category and category not in _ROWS:
        return _json({"error": "unknown category", "categories": list(_ROWS)})
    terms = _fold(query).split()
    ranked = []
    for entry in CATALOG.values():
        if category and entry["category"] != category:
            continue
        corpus = _fold(" ".join((entry["command"], entry["summary_pt"], *entry["keywords"])))
        if terms and not all(term in corpus for term in terms):
            continue
        score = sum(10 if term == entry["command"] else 3 if term in _fold(" ".join(entry["keywords"])) else 1 for term in terms)
        ranked.append((-score, entry["command"], entry))
    ranked.sort()
    return _json({"matches": [
        {key: entry[key] for key in ("command", "chapter", "category", "risk", "summary_pt")}
        for _, _, entry in ranked[:8]
    ]})


def _blocked(command: str, error: str) -> str:
    return _json({"allowed": False, "error": error, "reference": CATALOG.get(command)})


def _run_readonly(command: str, args: list[str] | None, cwd: str | None) -> tuple[str, int]:
    if command not in READONLY_COMMANDS:
        return _blocked(command, "command is not in the read-only allowlist"), 0
    if args is None:
        args = []
    if not isinstance(args, list) or any(not isinstance(arg, str) or "\x00" in arg for arg in args):
        return _blocked(command, "args must be a list of valid strings"), 0
    if cwd is not None and (not isinstance(cwd, str) or "\x00" in cwd or is_sensitive_path(cwd)):
        return _blocked(command, "sensitive or invalid cwd"), 0
    if any(is_sensitive_path(arg) for arg in args):
        return _blocked(command, "sensitive path in arguments"), 0
    if command == "systemctl" and (not args or args[0] not in _SYSTEMCTL_ACTIONS):
        return _blocked(command, "systemctl action is not read-only"), 0
    if command == "find" and any(arg.split("=", 1)[0] in _FIND_WRITES for arg in args):
        return _blocked(command, "find action may write or execute"), 0
    unsafe = is_unsafe_command(shlex.join([command, *args]))
    if unsafe:
        return _blocked(command, f"unsafe command: {unsafe}"), 0
    try:
        result = subprocess.run(
            [command, *args], cwd=Path(cwd) if cwd else None,
            capture_output=True, text=True, errors="replace", timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _json({"allowed": True, "exit_code": None, "stdout": "", "stderr": str(exc)[:4000], "redactions": 0}), 0
    stdout, stdout_count = redact_text(result.stdout)
    stderr, stderr_count = redact_text(result.stderr)
    redactions = stdout_count + stderr_count
    return _json({
        "allowed": True, "exit_code": result.returncode,
        "stdout": stdout[:4000], "stderr": stderr[:4000], "redactions": redactions,
    }), redactions


def linux_cmd_library(
    action: str = "search", query: str = "", command: str = "",
    args: list[str] | None = None, category: str | None = None, cwd: str | None = None,
) -> str:
    """Search, explain, list, or safely execute selected Linux commands."""
    timer = OpTimer()
    status = "ok"
    redactions = 0
    try:
        if action == "search":
            output = _search(query, category)
        elif action == "explain":
            entry = CATALOG.get(command)
            output = _json(entry if entry else {
                "error": "unknown command",
                "suggestions": difflib.get_close_matches(command, CATALOG, n=3),
            })
        elif action == "categories":
            output = _json({name: {"count": len(rows), "commands": [row[1] for row in rows]} for name, rows in _ROWS.items()})
        elif action == "run_readonly":
            output, redactions = _run_readonly(command, args, cwd)
            if not json.loads(output)["allowed"]:
                status = "blocked"
        else:
            status = "error"
            output = _json({"error": "unknown action", "actions": ["search", "explain", "categories", "run_readonly"]})
        return output
    except Exception:
        status = "error"
        raise
    finally:
        log_op(repo="linux", tool="linux_cmd_library", status=status, duration_ms=timer.elapsed_ms(), redactions=redactions)
