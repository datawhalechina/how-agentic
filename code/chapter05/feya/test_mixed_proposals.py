"""Exercise real proposal storage with an offline writer and a temporary SQLite file."""
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from engine import Engine
from store import Store


SCOPE = '读书计划'
TIMED = 'daily_reading_minutes'
ORDINARY = 'answer_style'


class MixedProposalTests(unittest.TestCase):
    def batch(self, order, managed_scope=SCOPE):
        folder = self.enterContext(TemporaryDirectory())
        store = Store(Path(folder) / 'feya.sqlite')
        store.temporal.record(dict(id='schedule', key=TIMED, scope=managed_scope,
            operation='set', value='20', valid_from='2026-06-01', received_on='2026-06-01',
            quote='每天读书二十分钟', source_text='每天读书二十分钟。'))
        session = store.new_session('新对话', SCOPE)
        source = store.add_message(session['id'], 'user', '每天读书三十分钟，回答先说结论。')
        values = {TIMED: '每天读书三十分钟', ORDINARY: '回答先说结论', 'other': '原文中没有'}
        items = [dict(key=k, title=k, scope=SCOPE, value=values[k],
                      kind='preference', quote=values[k]) for k in order]
        writer = Mock()
        writer.call.return_value = {'content': json.dumps({'items': items})}
        return store, Engine(store, writer), source

    def test_timed_candidate_never_blocks_or_leaves_an_unusable_proposal(self):
        for auto in (False, True):
            for order in ((TIMED, ORDINARY), (ORDINARY, TIMED), (TIMED,)):
                with self.subTest(auto=auto, order=order):
                    store, engine, source = self.batch(order)
                    before = store.rows('SELECT * FROM temporal_events')
                    result = engine.extract('run', source, SCOPE, auto_save=auto)
                    self.assertEqual(len(result['rejected']), 1)
                    rejected = result['rejected'][0]
                    self.assertEqual(rejected['candidate']['key'], TIMED)
                    self.assertIn('有时间范围的安排', rejected['reason'])
                    expected = [ORDINARY] if ORDINARY in order else []
                    self.assertEqual([p['data']['key'] for p in result['proposals']], expected)
                    self.assertEqual(len(store.rows('SELECT id FROM proposals')), len(expected))
                    self.assertEqual([p['data']['key'] for p in store.proposals()],
                                     [] if auto else expected)
                    if expected:
                        proposal, = result['proposals']
                        self.assertEqual(proposal['status'], 'accepted' if auto else 'pending')
                        if not auto:
                            self.assertEqual(store.active(SCOPE), [])
                            store.decide(proposal['id'], True)
                    self.assertEqual([m['key'] for m in store.active(SCOPE)], expected)
                    self.assertEqual(store.rows('SELECT * FROM temporal_events'), before)

    def test_global_schedule_and_invalid_quote_have_distinct_reasons(self):
        store, engine, source = self.batch(('other', TIMED, ORDINARY), 'global')
        result = engine.extract('run', source, SCOPE, auto_save=True)
        reasons = {p['candidate']['key']: p['reason'] for p in result['rejected']}
        self.assertIn('原文', reasons['other'])
        self.assertIn('有时间范围的安排', reasons[TIMED])
        self.assertEqual([m['key'] for m in store.active(SCOPE)], [ORDINARY])

    def test_another_project_does_not_block_the_same_key(self):
        store, engine, source = self.batch((TIMED,), '另一个项目')
        result = engine.extract('run', source, SCOPE, auto_save=True)
        self.assertEqual(result['rejected'], [])
        self.assertEqual([m['key'] for m in store.active(SCOPE)], [TIMED])

    def test_unexpected_storage_error_is_not_a_candidate_rejection(self):
        store, engine, source = self.batch((ORDINARY,))
        with patch.object(store, 'decide', side_effect=sqlite3.OperationalError('busy')):
            with self.assertRaises(sqlite3.OperationalError):
                engine.extract('run', source, SCOPE, auto_save=True)


if __name__ == '__main__':
    unittest.main()
