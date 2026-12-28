"""Run the experiment loop and local file tools without map, model or tokenizer downloads."""
from contextlib import nullcontext, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import run_experiment as experiment


READ = ("read_plan", {})


def save(text, previous=None):
    version = "missing" if previous is None else hashlib.sha256(previous.encode()).hexdigest()
    return "save_plan", {"text": text, "expected_version": version}


def replies(turns):
    for turn in turns:
        for i, step in enumerate(turn):
            if callable(step):
                step()  # Simulate another editor changing the file between tool calls.
                continue
            name, args = step
            call = {"id": str(i), "type": "function", "function": {
                "name": name, "arguments": json.dumps({"name": "itinerary.md", **args})}}
            yield None, {"choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [call]}}]}
        yield None, {"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": "模型声称已完成。"}}]}


class ContextRecoveryTests(unittest.TestCase):
    def run_case(self, turns, budget=12000):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "experiment"
        args = ["run_experiment.py", "--output", str(self.out), "--budget", str(budget)]
        env = dict(BOOK_MODEL="test", BOOK_API_KEY="unused", BOOK_BASE_URL="unused", AMAP_API_KEY="unused")
        client = Mock()
        client.complete.side_effect = replies(turns)
        # Count characters locally to make the budget boundary deterministic.
        encoder = Mock()
        encoder.encode.side_effect = lambda text, **kwargs: text
        with (
            patch.object(sys, "argv", args), patch.dict(os.environ, env),
            patch.object(experiment, "load_dotenv"),
            patch.object(experiment, "ChatCompletionsClient", return_value=client),
            patch("plugins.maps.map_service", return_value=nullcontext()),
            patch("tiktoken.get_encoding", return_value=encoder),
            redirect_stdout(io.StringIO()),
        ):
            try:
                experiment.main()
                status = 0
            except SystemExit as exc:
                status = exc.code
        self.page = (self.out / "experience.html").read_text(encoding="utf-8")
        self.panels = json.loads((self.out / "comparison.json").read_text(encoding="utf-8"))
        return status

    def test_same_content_and_retry_after_conflict_are_valid(self):
        status = self.run_case([
            [save("原行程"), READ], [save("原行程", "原行程"), READ],
            [save("错误版本"), READ, save("新行程", "原行程"), READ],
            [save("宽预算结果", "新行程"), READ], [save("紧预算结果", "新行程"), READ],
        ])
        self.assertEqual(status, 0)
        self.assertEqual([p["text"] for p in self.panels],
                         ["原行程", "原行程", "新行程", "宽预算结果", "紧预算结果"])
        self.assertNotIn("本组未完成", self.page)

    def test_old_plan_is_not_a_new_preparation_turn(self):
        status = self.run_case([
            [save("旧行程"), READ], [READ], [save("三", "旧行程"), READ],
            [save("宽预算结果", "三"), READ], [save("紧预算结果", "三"), READ],
        ])
        self.assertNotEqual(status, 0)
        self.assertIn("第 2 轮未完成", self.page)
        self.assertIn("未调用 save_plan", self.panels[-1]["details"]["error"])
        self.assertFalse((self.out / "conversation/turn-2.md").exists())
        self.assertFalse((self.out / "28000").exists())

    def test_each_branch_must_read_back_its_final_save(self):
        status = self.run_case([
            [save("一"), READ], [save("二", "一"), READ], [save("三", "二"), READ],
            [save("已核对", "三"), READ, save("未核对", "已核对")],
            [save("过期修改"), READ],
        ])
        self.assertEqual(status, 1)
        wide, tight = self.panels[-2:]
        self.assertIn("未回读", wide["details"]["error"])
        self.assertIn("版本冲突", tight["details"]["error"])
        self.assertEqual([wide["text"], tight["text"]], ["", ""])
        self.assertEqual(self.page.count("本组未完成"), 2)
        self.assertEqual((self.out / "12000/itinerary.md").read_text(encoding="utf-8"), "三")

    def test_both_branches_start_from_the_verified_snapshot(self):
        def change_preparation():
            (self.out / "conversation/itinerary.md").write_text("另一个版本", encoding="utf-8")

        # 行程里的 Unicode 分隔符不应被当作 JSONL 记录边界。
        final = "出发\u2028返回"
        status = self.run_case([
            [save("一"), READ], [save("二", "一"), READ], [save("三", "二"), READ],
            [READ, save("宽", "三"), READ, change_preparation],
            [READ, save(final, "三"), READ],
        ])
        self.assertEqual(status, 0)
        self.assertEqual([p["text"] for p in self.panels[-2:]], ["宽", final])

    def test_tight_budget_failure_keeps_the_successful_branch(self):
        status = self.run_case([
            [save("一"), READ], [save("二", "一"), READ], [save("三", "二"), READ],
            [save("宽预算结果", "三"), READ],
        ], budget=1000)
        self.assertEqual(status, 1)
        self.assertEqual(self.panels[-2]["text"], "宽预算结果")
        self.assertEqual(self.panels[-1]["details"]["error"], "ContextBudgetExceeded")
        self.assertEqual(self.panels[-1]["text"], "")

    def test_readback_version_and_current_file_must_both_match(self):
        def restore(budget):
            (self.out / budget / "itinerary.md").write_text("三", encoding="utf-8")

        replace = os.replace

        def edit_after_write(src, dest):
            replace(src, dest)
            if dest.parent.name == "28000":
                restore("28000")  # 写入之后、保存工具返回版本之前被改回旧稿。

        with patch("plan_tools.os.replace", edit_after_write):
            status = self.run_case([
                [save("一"), READ], [save("二", "一"), READ], [save("三", "二"), READ],
                [save("宽预算结果", "三"), READ],
                [save("紧预算结果", "三"), READ, lambda: restore("12000")],
            ])
        self.assertEqual(status, 1)
        self.assertIn("同一版本", self.panels[-2]["details"]["error"])
        self.assertIn("不一致", self.panels[-1]["details"]["error"])


if __name__ == "__main__":
    unittest.main()
