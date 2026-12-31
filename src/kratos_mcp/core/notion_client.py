"""Small, dependency-free client for the Notion API used by exam workspaces."""

from __future__ import annotations

import json
import os
from urllib import parse, request


_BASE_URL = "https://api.notion.com/v1"
_VERSION = "2022-06-28"


def _select(*options: str) -> dict:
    return {"select": {"options": [{"name": name} for name in options]}}


def _database_schemas() -> dict[str, tuple[str, dict]]:
    return {
        "edital": ("Edital & Subtópicos", {
            "Assunto": {"title": {}}, "Matéria": _select(),
            "Subtópico": {"rich_text": {}},
            "Status": _select("A Estudar", "Em Andamento", "Em Revisão", "Dominado"),
            "Edital": _select("Antigo", "Novo", "Mantido", "Removido"),
            "Data Planejada": {"date": {}}, "Próxima Revisão": {"date": {}},
            "Motivo da Revisão": {"rich_text": {}},
            "Acerto (%)": {"number": {"format": "percent"}},
            "Concluído": {"checkbox": {}},
        }),
        "diary": ("Diário de Estudos & Horas", {
            "Registro": {"title": {}}, "Data": {"date": {}},
            "Matéria": _select(), "Assunto": {"rich_text": {}},
            "Tipo": _select("Teoria", "Revisão", "Questões", "Simulado"),
            "Horas": {"number": {"format": "number"}},
            "Observações": {"rich_text": {}},
        }),
        "questions": ("Questões & Simulados", {
            "Caderno": {"title": {}}, "Data": {"date": {}},
            "Matéria": _select(), "Assunto": {"rich_text": {}},
            "Total": {"number": {"format": "number"}},
            "Acertos": {"number": {"format": "number"}},
            "Erros": {"number": {"format": "number"}},
            "Acerto (%)": {"number": {"format": "percent"}},
            "Observações": {"rich_text": {}},
        }),
    }


class NotionClient:
    """Minimal synchronous Notion client. API errors are propagated to callers."""

    def __init__(self, token: str | None = None) -> None:
        self.token = token or os.getenv("KRATOS_NOTION_TOKEN") or os.getenv("NOTION_TOKEN")

    def is_configured(self) -> bool:
        return bool(self.token)

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        if not self.is_configured():
            raise ValueError("Notion token is not configured")
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = request.Request(
            _BASE_URL + path, data=data, method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Notion-Version": _VERSION,
                "Content-Type": "application/json",
            },
        )
        with request.urlopen(req, timeout=30) as response:
            return json.load(response)

    def _children(self, parent_id: str) -> list[dict]:
        children: list[dict] = []
        cursor: str | None = None
        while True:
            query = "?page_size=100"
            if cursor:
                query += "&start_cursor=" + parse.quote(cursor)
            page = self._request("GET", f"/blocks/{parse.quote(parent_id)}/children{query}")
            children.extend(page.get("results", []))
            cursor = page.get("next_cursor") if page.get("has_more") else None
            if not cursor:
                return children

    def find_concursos_page(self, page_id: str | None = None) -> dict | None:
        page_id = page_id or os.getenv("KRATOS_NOTION_CONCURSOS_PAGE_ID")
        if page_id:
            return self._request("GET", f"/pages/{parse.quote(page_id)}")
        matches: list[dict] = []
        cursor: str | None = None
        while True:
            payload: dict = {"query": "Concursos", "filter": {"property": "object", "value": "page"}, "page_size": 100}
            if cursor:
                payload["start_cursor"] = cursor
            result = self._request("POST", "/search", payload)
            for page in result.get("results", []):
                title = "".join(part.get("plain_text", "") for value in page.get("properties", {}).values()
                                for part in value.get("title", []))
                if title.casefold() == "concursos":
                    matches.append(page)
            cursor = result.get("next_cursor") if result.get("has_more") else None
            if not cursor:
                break
        return max(matches, key=lambda page: (
            page.get("parent", {}).get("type") == "workspace",
            page.get("last_edited_time", ""),
        ), default=None)

    def find_child_page(self, parent_id: str, title: str) -> dict | None:
        for block in self._children(parent_id):
            if block.get("type") == "child_page" and block.get("child_page", {}).get("title", "").casefold() == title.casefold():
                return block
        return None

    def create_page(self, parent_id: str, title: str, icon_emoji: str = "🎯", children: list[dict] | None = None) -> dict:
        payload: dict = {
            "parent": {"type": "page_id", "page_id": parent_id},
            "properties": {"title": {"type": "title", "title": [{"type": "text", "text": {"content": title}}]}},
            "icon": {"type": "emoji", "emoji": icon_emoji},
        }
        if children is not None:
            payload["children"] = children
        return self._request("POST", "/pages", payload)

    def create_database(self, parent_id: str, title: str, properties: dict) -> dict:
        return self._request("POST", "/databases", {
            "parent": {"type": "page_id", "page_id": parent_id},
            "title": [{"type": "text", "text": {"content": title}}],
            "properties": properties,
        })

    def create_db_row(self, database_id: str, properties: dict) -> dict:
        return self._request("POST", "/pages", {
            "parent": {"type": "database_id", "database_id": database_id},
            "properties": properties,
        })

    def update_page_properties(self, page_id: str, properties: dict) -> dict:
        return self._request("PATCH", f"/pages/{parse.quote(page_id)}", {"properties": properties})

    def append_blocks(self, block_id: str, children: list[dict]) -> dict:
        return self._request("PATCH", f"/blocks/{parse.quote(block_id)}/children", {"children": children})

    def ensure_exam_workspace(self, exam_name: str, concursos_page_id: str | None = None) -> dict:
        concursos = self.find_concursos_page(concursos_page_id)
        if not concursos:
            raise ValueError("Concursos page was not found in Notion")
        parent_id = concursos["id"]
        child = self.find_child_page(parent_id, exam_name)
        if child:
            exam_id = child["id"]
            exam_page = self._request("GET", f"/pages/{parse.quote(exam_id)}")
        else:
            exam_page = self.create_page(parent_id, exam_name)
            exam_id = exam_page["id"]
        existing = {
            block.get("child_database", {}).get("title", "").casefold(): block["id"]
            for block in self._children(exam_id) if block.get("type") == "child_database"
        }
        databases: dict[str, str] = {}
        for key, (title, properties) in _database_schemas().items():
            databases[key] = existing.get(title.casefold()) or self.create_database(exam_id, title, properties)["id"]
        return {
            "concursos_page_id": parent_id, "exam_page_id": exam_id,
            "exam_page_url": exam_page.get("url", f"https://www.notion.so/{exam_id.replace('-', '')}"),
            "databases": databases,
        }
