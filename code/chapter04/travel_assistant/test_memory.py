"""持久记忆与本轮临时状态合并时的回归测试。"""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from context import Archive, ContextBuilder, TaskState
from harness import assemble
from memory import build_with_memory, confirm, current


class MemoryStateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "preferences.sqlite"
        self.scope = {"user_id": "traveler-a", "task_id": "hangzhou"}
        confirm(self.path, **self.scope, field="budget_yuan", value=3000,
                source="用户确认总预算", expected_revision=0)
        confirm(self.path, **self.scope, field="walk_km_per_day", value=5,
                source="用户确认步行上限", expected_revision=0)
        confirm(self.path, **self.scope, field="walk_km_per_day", value=4,
                source="用户修订步行上限", expected_revision=1)

    def build_state(self, current_values):
        state = TaskState()
        for field, value, source in current_values:
            state.confirm(field, value, source)
        builder = ContextBuilder(state, Archive(self.root / "archive"),
                                 max_tokens=4000, reserve_tokens=0)
        messages = [
            {"role": "system", "content": "测试系统提示"},
            {"role": "user", "content": "测试当前任务"},
        ]
        view, _ = build_with_memory(builder, messages, [], self.path, **self.scope)
        state_message = view[1]
        self.assertEqual(state_message["role"], "user")
        self.assertTrue(state_message["content"].startswith("以下是用户已明确确认的当前约束"))
        return json.loads(state_message["content"].split("\n", 1)[1]), state

    def test_temporary_override_gets_session_metadata_and_other_fields_stay_saved(self):
        values, _ = self.build_state([
            ("walk_km_per_day", 2, "/walk 2"),
        ])
        self.assertEqual(values, {
            "budget_yuan": {
                "value": 3000,
                "source": "用户确认总预算",
                "origin": "saved_memory",
                "revision": 1,
            },
            "walk_km_per_day": {
                "value": 2,
                "source": "/walk 2",
                "origin": "current_session",
                "revision": None,
            },
        })

    def test_session_override_after_saved_retraction_gets_session_metadata(self):
        confirm(self.path, **self.scope, field="walk_km_per_day", value=None,
                source="用户撤回步行上限", expected_revision=2)
        saved = current(self.path, **self.scope, include_retracted=True)
        self.assertIsNone(saved["walk_km_per_day"]["value"])
        self.assertEqual(saved["walk_km_per_day"]["revision"], 3)

        values, _ = self.build_state([
            ("walk_km_per_day", 2, "/walk 2"),
        ])
        self.assertEqual(values["walk_km_per_day"], {
            "value": 2,
            "source": "/walk 2",
            "origin": "current_session",
            "revision": None,
        })

    def test_new_temporary_field_gets_session_metadata(self):
        values, _ = self.build_state([
            ("travel_interests", ["茶文化"], "本轮临时兴趣"),
        ])
        self.assertEqual(values["travel_interests"], {
            "value": ["茶文化"],
            "source": "本轮临时兴趣",
            "origin": "current_session",
            "revision": None,
        })
        self.assertEqual(values["walk_km_per_day"]["origin"], "saved_memory")
        self.assertEqual(values["walk_km_per_day"]["revision"], 2)

    def test_unoverridden_fields_keep_saved_metadata(self):
        values, _ = self.build_state([])
        self.assertEqual(values["walk_km_per_day"], {
            "value": 4,
            "source": "用户修订步行上限",
            "origin": "saved_memory",
            "revision": 2,
        })
        self.assertEqual(values["budget_yuan"]["origin"], "saved_memory")
        self.assertEqual(values["budget_yuan"]["revision"], 1)

    def test_building_view_does_not_mutate_session_state(self):
        _, state = self.build_state([
            ("walk_km_per_day", 2, "/walk 2"),
        ])
        self.assertEqual(state.values, {
            "walk_km_per_day": {"value": 2, "source": "/walk 2"},
        })


class MemoryPromptTests(unittest.TestCase):
    def test_system_prompt_explains_origin_and_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {
                "max_tools": 8,
                "max_searches": 1,
                "plugins": {
                    "knowledge": False,
                    "memory": True,
                    "skill": False,
                    "mcp": False,
                    "maps": False,
                    "discovery": False,
                },
                "memory_path": Path(directory) / "preferences.sqlite",
                "scope": {"user_id": "traveler-a", "task_id": "hangzhou"},
            }

            async def get_system():
                async with assemble(config, Path(directory)) as (_, system):
                    return system

            system = asyncio.run(get_system())
        self.assertIn("current_session", system)
        self.assertIn("saved_memory", system)
        self.assertIn("revision 为 null", system)
        self.assertIn("当前会话内、未持久保存的约束", system)
        self.assertIn("配置默认值", system)


if __name__ == "__main__":
    unittest.main()
