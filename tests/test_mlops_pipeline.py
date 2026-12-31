"""Fast coverage for the local, privacy-aware dataset mining pipeline."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlops import mine_datasets


class MineDatasetsPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.vault = self.root / "vault"
        self.out = self.root / "out"
        self.codex = self.root / ".codex" / "sessions"
        self.logs = self.root / "logs"
        self.state = self.root / "state"
        for directory in (self.vault / "Troubleshooting", self.vault / ".obsidian", self.codex, self.logs, self.state):
            directory.mkdir(parents=True, exist_ok=True)

        (self.vault / "Troubleshooting" / "pipeline.md").write_text(
            "# Pipeline Error\nThe parser.py fix failed near kratos_mcp.core.\n"
            "Related note: [[Router Guide]]\nAPI key: sk-1234567890abcdefghijklmnop\n",
            encoding="utf-8",
        )
        (self.vault / ".obsidian" / "hidden.md").write_text(
            "# Hidden\nThis hidden vault content must not appear.\n", encoding="utf-8"
        )
        (self.vault / ".env").write_text("API_KEY=never-read-this-secret\n", encoding="utf-8")
        (self.logs / "ops.jsonl").write_text(
            json.dumps({"level": "error", "message": "Error in parser.py", "traceback": "Traceback (most recent call last)"}) + "\n"
            + json.dumps({"message": "Traceback: worker failed"}) + "\n"
            + json.dumps({"status": "error", "message": "Security check failed"}) + "\n"
            + json.dumps({"status": "ok", "message": "Routine task completed"}) + "\n"
            + json.dumps({"status": "ok", "message": "Routine task completed"}) + "\n"
            + json.dumps({"tool": "codex_exec", "summary": "Implement parser recovery", "status": "ok"}) + "\n"
            + json.dumps({"tool": "repo_map", "repo": "sample", "status": "ok"}) + "\n",
            encoding="utf-8",
        )
        (self.codex / "s1.jsonl").write_text(
            json.dumps({"type": "user_message", "payload": {"role": "user", "content": "Please route this parser.py request"}}) + "\n"
            + json.dumps({"type": "user_message", "payload": {"role": "user", "content": "Fix parser.py and add tests"}}) + "\n"
            + json.dumps({"type": "user_message", "payload": {"role": "user", "content": "Fix parser.py and add tests"}}) + "\n",
            encoding="utf-8",
        )
        (self.state / "distill_buffer.jsonl").write_text(
            json.dumps({"slot": "router_norm", "text": "route an issue to the coding assistant"}) + "\n"
            + json.dumps({"slot": "log_salience", "text": "database timeout needs context"}) + "\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _run_main(self, *extra_args: str) -> str:
        argv = [
            "mine_datasets.py", "--vault", str(self.vault), "--ops-log", str(self.logs / "ops.jsonl"),
            "--codex-dir", str(self.codex), "--distill-buffer", str(self.state / "distill_buffer.jsonl"),
            "--out-dir", str(self.out), *extra_args,
        ]
        capture = io.StringIO()
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(capture):
            mine_datasets.main()
        return capture.getvalue()

    def test_writes_all_redacted_training_datasets(self) -> None:
        self._run_main()
        filenames = ("router.jsonl", "issues.jsonl", "retriever_pairs.jsonl", "ner_guard.jsonl", "log_salience.jsonl")
        self.assertEqual({path.name for path in self.out.iterdir()}, set(filenames))
        contents = []
        for filename in filenames:
            content = (self.out / filename).read_text(encoding="utf-8")
            self.assertTrue(content.strip(), filename)
            contents.append(content)
        combined = "\n".join(contents)
        self.assertIn("[REDACTED_API_KEY]", combined)
        self.assertNotIn("sk-1234567890abcdefghijklmnop", combined)
        self.assertNotIn("never-read-this-secret", combined)
        self.assertNotIn("hidden vault content", combined)
        self.assertNotIn(".obsidian", combined)

    def test_multiclass_labels_and_deduplication(self) -> None:
        self._run_main()
        datasets = {
            name: [json.loads(line) for line in (self.out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
            for name in ("router", "log_salience", "issues", "ner_guard")
        }
        self.assertEqual({row["label"] for row in datasets["router"]}, {"CODEX", "FREE_AI"})
        self.assertEqual({row["label"] for row in datasets["log_salience"]}, {"ERROR_CRITICAL", "CONTEXT", "NOISE"})
        for name in ("router", "log_salience", "issues"):
            texts = [row["text"] for row in datasets[name]]
            self.assertEqual(len(texts), len(set(texts)), name)
        ner_keys = [(row["text"], json.dumps(row["spans"], sort_keys=True)) for row in datasets["ner_guard"]]
        self.assertEqual(len(ner_keys), len(set(ner_keys)))
        positives = sum(bool(row["spans"]) for row in datasets["ner_guard"])
        negatives = len(datasets["ner_guard"]) - positives
        self.assertLessEqual(negatives, positives // 2 + 1)
        self.assertGreater(negatives, 0)

    def test_stats_only_prints_counts_without_creating_output(self) -> None:
        printed = self._run_main("--stats-only")
        counts = json.loads(printed)
        self.assertGreater(counts["router"], 0)
        self.assertGreater(counts["issues"], 0)
        self.assertGreater(counts["retriever_pairs"], 0)
        self.assertGreater(counts["ner_guard"], 0)
        self.assertGreater(counts["log_salience"], 0)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
