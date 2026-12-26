"""离线核对工具请求、结果和证据页的对应关系。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "travel_assistant"))
from experience import evidence, page, save


def request(**tools):
    return {"role": "assistant", "tool_calls": [
        {"id": key, "function": {"name": name}} for key, name in tools.items()
    ]}


def reply(key, **data):
    return {"role": "tool", "tool_call_id": key, "content": json.dumps(data)}


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.user = {"role": "user", "content": "在哪里接人？"}
        self.hit = {"name": "station.md", "start": 0, "end": 2, "text": "东门"}
        self.source = {**self.hit, "ok": True, "end": 4, "text": "东门接人"}

    def test_reused_id_renders_search_and_read(self):
        save(self.root / "messages.json", [
            self.user, request(call_0="search_knowledge"), reply("call_0", ok=True, hits=[self.hit]),
            request(call_0="read_source"), reply("call_0", **self.source),
        ])
        record = {"id": "station", "question": self.user["content"], "answer": "东门。",
                  "evidence": evidence(self.root)}
        page(self.root, [record], "rag", 4)
        html = (self.root / "experience.html").read_text(encoding="utf-8")
        self.assertIn("本轮回读 1 段原文，累计 4 字符", html)
        transcript = json.loads((self.root / "transcript.json").read_text(encoding="utf-8"))
        self.assertEqual(transcript[0]["evidence"], [
            {"action": "检索命中", **self.hit}, {"action": "回读原文", **self.source},
        ])

    def test_latest_question_and_multiple_calls(self):
        save(self.root / "messages.json", [
            self.user, request(old="read_source"), reply("old", **self.source),
            {"role": "assistant", "content": "东门。"}, self.user,
            request(a="search_knowledge", b="read_source", c="read_source", d="read_document"),
            reply("b", **self.source), reply("a", ok=False, error="invalid_query"),
            reply("d", ok=True, text="其他工具结果"), reply("c", ok=False, error="source_changed"),
            request(b="search_knowledge"), reply("b", ok=True, hits=[self.hit]),
        ])
        self.assertEqual(evidence(self.root), [
            {"action": "回读原文", **self.source}, {"action": "检索命中", **self.hit},
        ])


if __name__ == "__main__":
    unittest.main()
