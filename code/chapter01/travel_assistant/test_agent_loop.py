"""用固定模型回复核对行动循环，不调用外部服务。"""
import io
import json
import unittest
from unittest.mock import Mock, patch

import main


class AgentLoopTest(unittest.TestCase):
    def test_check_entire_batch_before_execution(self):
        for invalid in ({}, {"id": "a"}, {"id": " "}, {"id": 1}, None):
            with self.subTest(invalid=invalid):
                reply = {"role": "assistant", "tool_calls": [{"id": "a"}, invalid]}
                messages = []
                execute = Mock(return_value="ok")
                with self.assertRaisesRegex(RuntimeError, "ID"):
                    main.agent_loop(messages, lambda _: reply, execute)
                execute.assert_not_called()
                self.assertEqual(messages, [reply])

    def test_invalid_batch_is_not_a_final_answer(self):
        reply = {"role": "assistant", "content": "准备检查", "tool_calls": {}}
        with self.assertRaisesRegex(RuntimeError, "列表"):
            main.agent_loop([], lambda _: reply, self.fail)

    def test_only_nonblank_text_can_finish(self):
        for content in (None, "", " \n", ["行程"]):
            with self.subTest(content=content):
                reply = {"role": "assistant", "content": content}
                with self.assertRaisesRegex(RuntimeError, "回答文本"):
                    main.agent_loop([], lambda _: reply, self.fail)

    def test_inconsistent_model_response(self):
        config = {"BOOK_BASE_URL": "https://example.invalid", "BOOK_MODEL": "test", "BOOK_API_KEY": ""}
        for reason, role in (("tool_calls", "assistant"), ("stop", "user"), ("length", "assistant")):
            with self.subTest(reason=reason, role=role), patch.object(main, "build_opener") as build:
                choice = {"finish_reason": reason, "message": {"role": role, "content": "准备查询"}}
                build.return_value.open.return_value = io.BytesIO(json.dumps({"choices": [choice]}).encode())
                with self.assertRaises(RuntimeError):
                    main.call_model([], config)

    def test_bad_arguments_still_receive_feedback(self):
        calls = [
            {"id": "a", "function": {"name": "read_document", "arguments": "{}"}},
            {"id": "b", "function": {"name": "read_document", "arguments": '{"name":"A.md"}'}},
        ]
        replies = iter([{"role": "assistant", "content": None, "tool_calls": calls},
                        {"role": "assistant", "tool_calls": [], "content": "行程\n"}])
        messages = []
        counts = {"tools": 0, "searches": 0}
        answer = main.agent_loop(messages, lambda _: next(replies),
                                 lambda call: main.run_tool(call, None, counts))
        self.assertEqual(answer, "行程\n")
        self.assertEqual([(m["tool_call_id"], json.loads(m["content"])["ok"])
                          for m in messages if m["role"] == "tool"], [("a", False), ("b", True)])


if __name__ == "__main__":
    unittest.main()
