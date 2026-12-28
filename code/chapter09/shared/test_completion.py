"""Exercise the policy completion timer without a renderer, assets or model."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from write_evaluation_report import write_report

with mock.patch.dict(sys.modules, {name: mock.Mock() for name in ('sapien', 'scene_builder', 'numpy')}):
    from food_scene import FoodServingScene


class TimedScene(FoodServingScene):
    """Keep the real tick and hold loops, substituting a timed sensor signal."""
    def __init__(self, stable_ticks, interruption=None, drop=None):
        self.completion_seconds = stable_ticks / 250
        self.tick = 0
        self.interruption = interruption
        self.drop = drop
        self.robot = mock.Mock()
        self.scene = SimpleNamespace(step=self.advance, get_timestep=lambda: 1 / 250)

    def advance(self):
        self.tick += 1

    def grade(self):
        stable = self.tick != self.interruption
        return {'physical_completion': stable,
                'completion_confirmed': stable and self.completion_seconds >= 1,
                'dropped': self.tick == self.drop}


class CompletionTests(unittest.TestCase):
    def test_hold_cannot_supply_missing_time(self):
        for ticks in (0, 1, 249, 250, 255):
            with self.subTest(stable_ticks=ticks):
                scene = TimedScene(ticks)
                final, passed = scene.settle_and_check()
                self.assertEqual(scene.tick, 250)
                self.assertTrue(final['completion_confirmed'])
                self.assertEqual(final['confirmed_before_settle'], ticks >= 250)
                self.assertEqual(passed, ticks >= 250)

    def test_interruption_resets_time_even_if_food_recovers(self):
        for tick in (1, 125, 250):
            with self.subTest(tick=tick):
                final, passed = TimedScene(250, interruption=tick).settle_and_check()
                self.assertTrue(final['confirmed_before_settle'])
                self.assertFalse(final['completion_confirmed'])
                self.assertFalse(passed)

    def test_drop_cannot_pass(self):
        for tick in (0, 250):
            with self.subTest(tick=tick):
                _, passed = TimedScene(250, drop=tick).settle_and_check()
                self.assertFalse(passed)

    def test_report_distinguishes_late_completion_and_keeps_old_verdicts(self):
        final, passed = TimedScene(249).settle_and_check()
        summary = {'completed': 2, 'planned': 2, 'split': 'development',
                   'policy': {'checkpoint': 'test'},
                   'episodes': [{'seed': 1, 'successful': passed, 'grade': final},
                                {'seed': 2, 'successful': True, 'grade': {'completion_confirmed': True}}]}
        with tempfile.TemporaryDirectory() as folder:
            page = write_report(Path(folder), summary).read_text(encoding='utf-8')
        self.assertIn('1/2 个场景完成装盘', page)
        self.assertIn('动作预算内连续稳定一秒：尚未确认', page)
        self.assertIn('静置结束时连续稳定一秒：已确认', page)
        self.assertIn('持续满足全部完成条件：已确认', page)


if __name__ == '__main__':
    unittest.main()
