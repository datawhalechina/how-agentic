"""用本地词项检索核对展开后的原文和高亮范围。"""
from html import escape
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class SourceContextTests(unittest.TestCase):
    def run_case(self, text, size):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            knowledge = root / "knowledge"
            knowledge.mkdir()
            (knowledge / "guide.md").write_text(text, encoding="utf-8")
            output = root / "result"
            subprocess.run([
                sys.executable, str(Path(__file__).with_name("run_experiment.py")),
                "--knowledge", str(knowledge), "--output", str(output), "--modes", "lexical",
                "--query", "九溪村", "--size", str(size), "--overlap", "0",
            ], check=True, stdout=subprocess.DEVNULL)
            result = json.loads((output / "result.json").read_text(encoding="utf-8"))
            hit, = result["records"][0]["rankings"]["lexical"]
            self.assertLessEqual(hit["end"], hit["source"]["end"])
            page = (output / "experience.html").read_text(encoding="utf-8")
            self.assertIn(f'<mark>{escape(hit["text"])}</mark>', page)
            return hit["source"]

    def test_match_at_end_of_second_chunk(self):
        text = "甲" * 2000 + "乙" * 1997 + "九溪村" + "丙" * 300
        source = self.run_case(text, 2000)
        self.assertEqual((source["start"], source["end"]), (1750, 4250))
        self.assertEqual(source["text"], text[1750:4250])
        self.assertTrue(source["partial"])

    def test_whole_document_spans_multiple_reads(self):
        text = "甲" * 4000 + "<九溪村>"
        source = self.run_case(text, len(text))
        self.assertEqual(source["text"], text)
        self.assertFalse(source["partial"])


if __name__ == "__main__":
    unittest.main()
