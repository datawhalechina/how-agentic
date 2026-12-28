"""离线核对文档变更后，归档回读是否仍能作为当前依据。"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from context import Archive, ContextBuilder, TaskState
from harness import build_input
from knowledge import documents, read_source, refresh_evidence, search


class ArchivedEvidenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "station.md"
        self.file.write_text("旧规定：东门接人。" + "请留意车次。" * 100, encoding="utf-8")
        self.config = {"plugins": {"knowledge": True}, "knowledge_dir": self.root}
        # 只测试归档与刷新，按字符估算长度，不下载分词表。
        with patch("context.tiktoken.get_encoding") as encoding:
            encoding.return_value.encode.side_effect = lambda text, **kwargs: text
            self.builder = ContextBuilder(TaskState(), Archive(self.root / "archive"))

    def history(self, name, result):
        """连续追问两次，每次都使用上轮长结果压缩后实际出现的归档标识。"""
        messages = [{"role": "user", "content": "在哪里接人？"}]
        for step in range(3):
            if step:
                messages.extend([{"role": "assistant", "content": "核对完毕。"},
                                 {"role": "user", "content": "请回读上次的归档。"}])
                view, _ = build_input(self.builder, messages, [], self.config)
                key = json.loads(view[-3]["content"])["archive_key"]
                name, result = "read_archive", self.builder.archive.read(key)
            call = {"id": str(step), "function": {"name": name}}
            messages.append({"role": "assistant", "tool_calls": [call]})
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, ensure_ascii=False)})
        return messages

    def check_stale(self, messages):
        original = copy.deepcopy(messages)
        view, _ = build_input(self.builder, messages, [], self.config)
        results = [json.loads(m["content"]) for m in view if m["role"] == "tool"]
        self.assertEqual([r.get("error") for r in results], ["source_changed"] * 3)
        self.assertTrue(all(r["sources"] == [self.file.name] for r in results))
        self.assertEqual(messages, original)

    def test_changed_source(self):
        doc = documents(self.root)[self.file.name]
        messages = self.history("read_source", read_source(self.root, doc["name"], doc["version"]))
        self.assertEqual(refresh_evidence(messages, self.root), messages)
        self.file.write_text("新规定：西门接人。", encoding="utf-8")
        self.check_stale(messages)

    def test_deleted_search_hit(self):
        hits = search(self.root, "东门接人")
        messages = self.history("search_knowledge", {"ok": True, "query": "东门接人", "hits": hits})
        self.file.unlink()
        self.check_stale(messages)

    def test_other_tool_text_is_not_an_archive(self):
        text = json.dumps({"name": self.file.name, "version": "old", "note": "x" * 600})
        messages = self.history("read_document", {"ok": True, "name": "notes.txt", "text": text})
        self.assertEqual(refresh_evidence(messages, self.root), messages)


if __name__ == "__main__":
    unittest.main()
