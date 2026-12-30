"""Tests for capturing ideas in an isolated Obsidian vault."""

import json
from datetime import datetime

import pytest

from kratos_mcp.tools import obsidian


@pytest.fixture
def vault(tmp_path, monkeypatch):
    monkeypatch.setattr(obsidian, "OBSIDIAN_VAULT", tmp_path)
    (tmp_path / ".obsidian").mkdir()
    return tmp_path


@pytest.mark.parametrize("kwargs", [
    {"title": "", "summary": "something"},
    {"title": "idea", "summary": "  "},
    {"title": "idea", "summary": "something", "origin": "audio"},
    {"title": "idea", "summary": "something", "status": "draft"},
])
def test_validation(vault, kwargs):
    with pytest.raises(ValueError):
        obsidian.obsidian_capture_idea(**kwargs)
    assert not (vault / "Ideas").exists()


def test_sections_frontmatter_redaction_links_moc_and_graph(vault):
    book = vault / "Books" / "Garden Planning.md"
    book.parent.mkdir()
    book.write_text("# Garden Planning\n\nGarden planning for small spaces.\n", encoding="utf-8")

    result = obsidian.obsidian_capture_idea(
        title="Garden Planning App",
        summary="Help people with garden planning.",
        problem_or_opportunity="Small spaces need a plan.",
        next_steps=["Interview gardeners", "Sketch a prototype"],
        raw_transcript="The API key is sk-abcdefghijklmnopqrstuvwxyz1234567890.",
        project="Garden",
        origin="text",
        status="validated",
        tags=["Product Idea"],
    )

    today = datetime.now().strftime("%Y-%m-%d")
    rel = f"Ideas/{today}-garden-planning-app"
    note = (vault / f"{rel}.md").read_text(encoding="utf-8")
    assert f"Captured {rel}.md" in result
    for expected in (
        "type: idea", "status: validated", "origin: text", 'project: "Garden"',
        f"created_at: {today}", "  - idea", "  - origin/text", "  - project",
        "  - product-idea", "# Garden Planning App", "## Ideia Central",
        "Help people with garden planning.", "## Problema / Oportunidade",
        "Small spaces need a plan.", "## Próximos Passos", "- [ ] Interview gardeners",
        "- [ ] Sketch a prototype", "## Transcrição Original", "## Related Notes",
        "[[Books/Garden Planning",
    ):
        assert expected in note
    assert "sk-abcdefghijklmnopqrstuvwxyz1234567890" not in note
    assert "[[Ideas/" in book.read_text(encoding="utf-8")
    moc = (vault / "Ideas" / "_MOC_Ideas.md").read_text(encoding="utf-8")
    assert f"- [[{rel}|Garden Planning App]] (validated, text)" in moc
    graph = json.loads((vault / ".obsidian" / "graph.json").read_text(encoding="utf-8"))
    assert any(group["query"] == "path:Ideas" for group in graph["colorGroups"])
