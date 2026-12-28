"""Offline regression checks for explicit historical questions in the web app and 5-2."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest import mock

import httpx
from app import create_app
from engine import ModelError


class TemporalQueryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.enterContext(mock.patch.dict(os.environ, {
            'LLM_API_KEY': 'offline', 'LLM_BASE_URL': 'https://example.invalid', 'LLM_MODEL_ID': 'stub'}))
        self.provider = mock.Mock()
        self.provider.call.return_value = {'content': '历史回答', 'tool_calls': []}
        app = create_app(self.folder, access_token='test', provider_factory=lambda *_: self.provider)
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url='http://test',
            headers={'Authorization': 'Bearer test'}))
        self.store = app.state.store
        self.scope = '读书计划'
        self.session = self.store.new_session('日常会话', self.scope)['id']
        self.original = self.store.add_message(self.session, 'user', '日常原话')
        self.store.temporal.record(dict(id='initial', key='daily_reading_minutes', scope=self.scope,
            valid_from='2026-06-05', received_on='2026-06-05', operation='set', value='10',
            source_text='每天十分钟', quote='每天十分钟'))
        self.query = dict(session_id=self.session, text='历史提问', temporal_key='daily_reading_minutes',
                          effective_at='2026-06-12', known_at='2026-06-12', remember=True)
        self.history = self.store.history(self.scope)
        self.sessions = self.store.rows('SELECT * FROM sessions ORDER BY id')

    def check_run(self, run_id, status):
        self.assertEqual(self.store.history(self.scope), self.history)
        self.assertEqual(self.store.rows('SELECT * FROM sessions ORDER BY id'), self.sessions)
        run = self.store.run(run_id)
        self.assertEqual((run['kind'], run['status']), ('temporal', status))
        self.assertEqual(run['data']['question'], '历史提问')
        snapshot = run['data']['snapshot']
        self.assertEqual([m['text'] for m in snapshot['history']], ['每天十分钟'])
        self.assertEqual(snapshot['temporal_query']['known_at'], '2026-06-12')
        if status == 'completed':
            self.assertEqual(run['data']['answer']['text'], '历史回答')
        else:
            self.assertTrue(run['data']['error'])

    async def test_web_query_does_not_enter_the_next_reply_or_writer(self):
        response = await self.client.post('/api/chat', json=self.query)
        self.assertEqual(response.status_code, 200)
        self.check_run(response.json()['run_id'], 'completed')
        self.provider.call.assert_called_once()
        self.provider.call.side_effect = [{'content': '普通回答', 'tool_calls': []}, {'content': '{"items":[]}'}]
        ordinary = await self.client.post('/api/chat', json={'session_id': self.session, 'text': '普通提问'})
        self.assertEqual(ordinary.status_code, 200)
        reply, writer = self.provider.call.call_args_list[-2:]
        context = json.loads(reply.args[2][1]['content'])['context']
        self.assertEqual(context['recent_messages'], [self.original])
        self.assertNotIn('历史提问', [m['preview'] for m in context['source_catalog']])
        payload = json.loads(writer.args[2][1]['content'])
        self.assertEqual([m['text'] for m in payload['recent_user_messages']], ['日常原话', '普通提问'])
        messages = self.store.messages(self.session)
        self.assertEqual([m['text'] for m in messages], ['日常原话', '普通提问', '普通回答'])

    async def test_failed_query_leaves_no_orphan_question(self):
        self.provider.call.side_effect = ModelError('模拟失败')
        response = await self.client.post('/api/chat', json=self.query)
        self.assertEqual(response.status_code, 502)
        self.check_run(response.json()['detail']['run_id'], 'failed')

    def test_cli_answer_never_creates_a_chat_session(self):
        script = Path(__file__).resolve().parents[1] / '5-2_temporal_memory' / 'run.py'
        argv = [str(script), 'answer', '--data-dir', self.folder, '--question', '历史提问',
                '--effective-at', '2026-06-12', '--known-at', '2026-06-12']
        with mock.patch('engine.Provider', return_value=self.provider), mock.patch.object(sys, 'argv', argv), \
             mock.patch.object(sys, 'path', sys.path.copy()), redirect_stdout(io.StringIO()):
            runpy.run_path(str(script), run_name='__main__')
            self.provider.call.side_effect = ModelError('模拟失败')
            with self.assertRaises(ModelError):
                runpy.run_path(str(script), run_name='__main__')
        runs = self.store.rows('SELECT id,status FROM runs ORDER BY rowid')
        self.assertEqual([r['status'] for r in runs], ['completed', 'failed'])
        for run in runs:
            self.check_run(run['id'], run['status'])


if __name__ == '__main__':
    unittest.main()
