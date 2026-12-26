"""Check the records that actually reach Feya's chat and comparison requests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from engine import Engine
from store import Store


SCOPE = '读书计划'
PAST = '2000-01-01'
FUTURE = '2999-01-01'


class MemoryBudgetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / 'feya.sqlite')
        self.session = self.store.new_session('原始对话', SCOPE)
        self.provider = Mock()
        self.provider.call.return_value = {'content': '本地测试', 'tool_calls': []}
        self.engine = Engine(self.store, self.provider)

    def save(self, key, text, day=1, scope=SCOPE, kind='preference'):
        session = self.session if scope == SCOPE else self.store.new_session('日常', scope)
        source = self.store.add_message(session['id'], 'user', text, f'2020-01-{day:02}')
        proposal = self.store.propose(dict(key=key, title=key, scope=scope,
            value=text, kind=kind, quote=text, source_id=source['id'],
            event_time=source['event_time']))
        self.store.decide(proposal['id'], True)

    def schedule(self, key, quote, scope=SCOPE, start=PAST, operation='set', received=PAST):
        self.store.temporal.record(dict(id=f'{key}-{scope}-{start}', key=key, scope=scope,
            operation=operation, value='20' if operation == 'set' else '',
            valid_from=start, received_on=received, quote=quote, source_text=quote))

    def release_pair(self, key):
        self.schedule(key, '一般每天阅读二十分钟。', scope='global')
        self.schedule(key, '取消专属安排。', operation='release')

    def selected(self, query):
        snapshot = self.engine.snapshot(SCOPE, query)
        for mode in ('memory', 'readback'):
            self.engine.respond('test', query, snapshot, mode, [])
            messages = self.provider.call.call_args.args[2]
            context = json.loads(messages[1]['content'])['context']
            self.assertEqual(context['memories'], snapshot['memories'])
            self.assertLessEqual(len(context['memories']), 12)
        return [item['key'] for item in snapshot['memories']]

    def test_ordinary_ranking_and_limit(self):
        for i in range(13):
            self.save(f'book{i}', '优先选纸质版。', day=i + 1)
        self.assertEqual(self.selected('book0'), ['book0'] + [f'book{i}' for i in range(12, 1, -1)])

    def test_timed_record_found_by_quote_shares_the_limit(self):
        for i in range(12):
            self.save(f'book{i}', '优先选纸质版。', day=i + 1)
        self.schedule('duration', '每天读书二十分钟。')
        selected = self.selected('每天读书多久？')
        self.assertIn('duration', selected)
        self.assertEqual(len(selected), 12)

    def test_unrelated_schedules_do_not_hide_relevant_ordinary_memory(self):
        for i in range(13):
            self.schedule(f'book{i}', '每天读书二十分钟。')
        self.save('expense', '预算八元。', scope='global', kind='fact')
        self.assertIn('expense', self.selected('预算'))

    def test_managed_keys_are_removed_before_ranking(self):
        self.save('style', '先给出摘要。')
        for i in range(12):
            self.save(f'book{i}', '每天读书一小时。')
            self.schedule(f'book{i}', '改为每天读书二十分钟。', start=FUTURE)
        self.assertEqual(self.selected('每天读书多久？'), ['style'])

    def test_only_effective_and_known_override_is_ranked(self):
        self.schedule('duration', '一般每天阅读二十分钟。', scope='global')
        self.schedule('duration', '只读诗歌二十分钟。')
        self.schedule('duration', '阅读小说二十分钟。', start='2001-01-01', received=FUTURE)
        self.schedule('duration', '取消阅读计划。', start=FUTURE, operation='release')
        snapshot = self.engine.snapshot(SCOPE, '一般阅读小说多久？')
        self.assertEqual([r['quote'] for r in snapshot['memories']], ['只读诗歌二十分钟。'])

    def test_released_overrides_keep_both_sources(self):
        for i in range(13):
            self.release_pair(f'book{i}')
        selected = self.selected('book12')
        self.assertEqual(len(selected), 12)
        self.assertEqual(selected.count('book12'), 2)
        self.assertTrue(all(selected.count(key) == 2 for key in selected))

    def test_one_remaining_slot_skips_pair_and_takes_next_record(self):
        for i in range(11):
            self.schedule(f'book{i}', '阅读计划每天二十分钟。')
        self.release_pair('duration')
        self.save('style', '先给摘要。')
        selected = self.selected('阅读计划')
        self.assertEqual(len(selected), 12)
        self.assertNotIn('duration', selected)
        self.assertIn('style', selected)

    def test_explicit_date_only_uses_the_requested_sources(self):
        self.save('style', '先给出摘要。')
        self.release_pair('duration')
        self.schedule('duration', '将来改为二十分钟。', start=FUTURE)
        when = {'key': 'duration', 'effective_at': PAST, 'known_at': PAST}
        snapshot = self.engine.snapshot(SCOPE, '摘要', when)
        self.engine.respond('test', '摘要', snapshot, 'readback', self.store.messages(self.session['id']))
        messages = self.provider.call.call_args.args[2]
        context = json.loads(messages[1]['content'])['context']
        self.assertEqual([r['operation'] for r in context['memories']], ['set', 'release'])
        self.assertEqual(context['resolved_requirements'][0]['value'], '20')
        self.assertEqual(context['recent_messages'], [])
        self.assertNotIn('source_catalog', context)
        self.assertEqual({m['id'] for m in snapshot['history']},
                         {r['source_id'] for r in context['memories']})


if __name__ == '__main__':
    unittest.main()
