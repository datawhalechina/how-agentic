"""Regression tests for model response validation and safe tool dispatch."""
import io
import json
import ssl
import tempfile
import unittest
import urllib.error
from unittest.mock import Mock, patch

from agent import Harness, Model
from store import Store


MISSING = object()


def tool_call(ident='call-1', name='write_file', arguments=None):
    return {
        'id': ident,
        'type': 'function',
        'function': {
            'name': name,
            'arguments': arguments if arguments is not None else json.dumps(
                {'path': 'output/index.html', 'content': '<html>完整页面</html>'},
                ensure_ascii=False),
        },
    }


class ModelCompleteTests(unittest.TestCase):
    def setUp(self):
        self.model = Model('https://model.example/v1', 'test-model', 'test-secret-key')

    def complete(self, finish_reason=MISSING, tool_calls=MISSING, content='done', usage=None):
        message = {'role': 'assistant', 'content': content}
        if tool_calls is not MISSING:
            message['tool_calls'] = tool_calls
        choice = {'message': message}
        if finish_reason is not MISSING:
            choice['finish_reason'] = finish_reason
        payload = {'choices': [choice], 'usage': usage if usage is not None else {'total_tokens': 12}}
        return self.complete_payload(payload)

    def complete_payload(self, payload):
        with patch('agent.urllib.request.urlopen') as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(
                payload, ensure_ascii=False).encode('utf-8')
            return self.model.complete([{'role': 'user', 'content': 'make a page'}])

    def assert_rejected(self, finish_reason=MISSING, **response):
        secret = 'provider-private-response-detail'
        with self.assertRaises(RuntimeError) as raised:
            self.complete(content=secret, **response)
        text = str(raised.exception)
        self.assertIn('模型响应未正常完成', text)
        self.assertIn('用量未知', text)
        self.assertNotIn(secret, text)
        self.assertNotIn(self.model.key, text)

    def test_invalid_model_configuration_is_rejected(self):
        invalid = [
            ('https://user:secret@model.example/v1', 'test-model', 'test-key'),
            ('https://model.example/v1?key=secret', 'test-model', 'test-key'),
            ('http://model.example/v1', 'test-model', 'test-key'),
            ('file:///tmp/model', 'test-model', 'test-key'),
            ('https://model.example/v1', ' ', 'test-key'),
            ('https://model.example/v1', 'test-model', ' '),
        ]
        for base, model, key in invalid:
            with self.subTest(base=base, model=model, key=key), self.assertRaises(ValueError):
                Model(base, model, key)

    def test_local_http_endpoint_is_allowed(self):
        self.assertEqual(Model('http://127.0.0.1:8080/v1/', 'test-model', 'test-key').identity(),
                         {'base': 'http://127.0.0.1:8080/v1', 'model': 'test-model'})

    def test_transport_errors_are_sanitized(self):
        http_error = urllib.error.HTTPError(
            'https://model.example/v1', 401, 'unauthorized', {}, io.BytesIO(b''))
        self.addCleanup(http_error.close)
        errors = [
            http_error,
            urllib.error.URLError('provider-private-response-detail'),
            urllib.error.URLError(ssl.SSLError('provider-private-response-detail')),
            urllib.error.URLError(TimeoutError('provider-private-response-detail')),
            TimeoutError('provider-private-response-detail'),
            RuntimeError('provider-private-response-detail'),
        ]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                with patch('agent.urllib.request.urlopen', side_effect=error):
                    with self.assertRaises(RuntimeError) as raised:
                        self.model.complete([])
                self.assertNotIn('provider-private-response-detail', str(raised.exception))
                self.assertNotIn(self.model.key, str(raised.exception))

    def test_invalid_json_is_sanitized(self):
        with patch('agent.urllib.request.urlopen') as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = b'provider-private-response-detail'
            with self.assertRaises(RuntimeError) as raised:
                self.model.complete([])
        self.assertNotIn('provider-private-response-detail', str(raised.exception))

    def test_stop_returns_final_text_and_usage(self):
        self.assertEqual(self.complete('stop'), (
            {'role': 'assistant', 'content': 'done'}, 12, True))

    def test_stop_does_not_forward_tool_calls(self):
        self.assertEqual(self.complete('stop', tool_calls=[tool_call()]), (
            {'role': 'assistant', 'content': 'done'}, 12, True))

    def assert_malformed_rejected(self, payload):
        with self.assertRaises(RuntimeError) as raised:
            self.complete_payload(payload)
        text = str(raised.exception)
        self.assertIn('模型响应未正常完成', text)
        self.assertIn('用量未知', text)
        self.assertNotIn('provider-private-response-detail', text)
        self.assertNotIn(self.model.key, text)
        self.assertIsNone(raised.exception.__cause__)
        self.assertTrue(raised.exception.__suppress_context__)

    def test_malformed_response_shapes_are_rejected(self):
        valid = {'choices': [{'finish_reason': 'stop', 'message': {
            'role': 'assistant', 'content': 'done'}}], 'usage': {'total_tokens': 12}}
        malformed = [None, [], 'provider-private-response-detail', 123]
        for choices in (MISSING, None, {}, (), 'provider-private-response-detail', [],
                        [None], ['provider-private-response-detail'], [123]):
            payload = dict(valid)
            if choices is MISSING:
                del payload['choices']
            else:
                payload['choices'] = choices
            malformed.append(payload)
        for message in (MISSING, None, [], 'provider-private-response-detail', 123):
            payload = {'choices': [{'finish_reason': 'stop'}], 'usage': {'total_tokens': 12}}
            if message is not MISSING:
                payload['choices'][0]['message'] = message
            malformed.append(payload)
        for field, values in (
                ('content', ({}, [], 123, True)),
                ('usage', (None, [], 'provider-private-response-detail', 123, True)),
                ('total_tokens', (None, True, False, 1.5, '12', {}, []))):
            for value in values:
                payload = {'choices': [{'finish_reason': 'stop', 'message': {
                    'role': 'assistant', 'content': 'done'}}], 'usage': {'total_tokens': 12}}
                if field == 'total_tokens':
                    payload['usage'][field] = value
                elif field == 'usage':
                    payload[field] = value
                else:
                    payload['choices'][0]['message'][field] = value
                malformed.append(payload)
        for payload in malformed:
            with self.subTest(payload=payload):
                self.assert_malformed_rejected(payload)

    def test_missing_usage_is_reported_as_unknown(self):
        self.assertEqual(self.complete('stop', usage={}), (
            {'role': 'assistant', 'content': 'done'}, 0, False))

    def test_tool_calls_returns_complete_call(self):
        calls = [tool_call()]
        self.assertEqual(self.complete('tool_calls', tool_calls=calls), (
            {'role': 'assistant', 'content': 'done', 'tool_calls': calls}, 12, True))

    def test_length_rejects_truncated_tool_call(self):
        self.assert_rejected('length', tool_calls=[tool_call(arguments='{"path":')])

    def test_content_filter_rejects_tool_call(self):
        self.assert_rejected('content_filter', tool_calls=[tool_call()])

    def test_unknown_finish_reason_is_rejected(self):
        self.assert_rejected('provider-specific-error', tool_calls=[tool_call()])

    def test_missing_finish_reason_is_rejected(self):
        self.assert_rejected(tool_calls=[tool_call()])

    def test_empty_tool_list_is_rejected(self):
        self.assert_rejected('tool_calls', tool_calls=[])

    def test_tool_calls_must_be_a_nonempty_list(self):
        for calls in (None, {}, 'not-a-list', [None], [{}]):
            with self.subTest(calls=calls):
                self.assert_rejected('tool_calls', tool_calls=calls)

    def test_tool_call_structure_must_be_complete(self):
        invalid = []
        for field in ('id', 'type', 'function'):
            call = tool_call()
            del call[field]
            invalid.append(call)
        for value in ('', None, 123):
            call = tool_call()
            call['id'] = value
            invalid.append(call)
        call = tool_call()
        call['type'] = 'other'
        invalid.append(call)
        for value in (None, 'write_file', []):
            call = tool_call()
            call['function'] = value
            invalid.append(call)
        for field in ('name', 'arguments'):
            call = tool_call()
            del call['function'][field]
            invalid.append(call)
        for value in ('', None, 123):
            call = tool_call()
            call['function']['name'] = value
            invalid.append(call)
        for value in ('', None, 123, {}):
            call = tool_call()
            call['function']['arguments'] = value
            invalid.append(call)
        for call in invalid:
            with self.subTest(call=call):
                self.assert_rejected('tool_calls', tool_calls=[call])


class HarnessResponseTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = Store(self.directory.name)
        self.task = self.store.create('test', 'make a page', self.model_identity())
        self.store.update(self.task['id'], status='running')
        self.model = Model('https://model.example/v1', 'test-model', 'test-secret-key')
        self.runtime = Mock()
        self.harness = Harness(self.store, self.runtime)

    @staticmethod
    def model_identity():
        return {'base': 'https://model.example/v1', 'model': 'test-model'}

    def respond(self, finish_reason, tool_calls):
        payload = {'choices': [{'finish_reason': finish_reason, 'message': {
            'role': 'assistant', 'content': 'partial', 'tool_calls': tool_calls}}],
            'usage': {'total_tokens': 20}}
        with patch('agent.urllib.request.urlopen') as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(
                payload).encode('utf-8')
            return self.harness.step(self.task['id'], self.model)

    def test_stop_response_finishes_without_tool_execution(self):
        model = Mock(model='test-model')
        model.complete.return_value = ({'role': 'assistant', 'content': 'done'}, 5, True)
        with patch.object(self.harness, 'execute_tool') as execute_tool:
            self.assertEqual(self.harness.step(self.task['id'], model), 'continue')
            self.assertEqual(self.harness.step(self.task['id'], model), 'finished')
        execute_tool.assert_not_called()
        model.complete.assert_called_once()

    def test_unknown_tool_is_rejected(self):
        with self.assertRaises(ValueError):
            self.harness.execute_tool(self.task['id'], 'unknown_tool', {})

    def test_truncated_response_is_not_committed_or_executed(self):
        with patch.object(self.harness, 'execute_tool') as execute_tool:
            with self.assertRaises(RuntimeError):
                self.respond('length', [tool_call(arguments='{"path":')])
        execute_tool.assert_not_called()
        self.runtime.file.assert_not_called()
        task = self.store.get(self.task['id'])
        self.assertFalse(any(message['role'] == 'assistant' for message in task['messages']))
        with self.store.connect() as db:
            rows = db.execute('SELECT name,status,result FROM operations WHERE task=?',
                              (self.task['id'],)).fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['name'], 'model_request')
        self.assertEqual(rows[0]['status'], 'returned')
        self.assertIn('usage unknown', rows[0]['result'])
        kinds = [event['kind'] for event in self.store.events(self.task['id'])]
        self.assertNotIn('model_returned', kinds)
        self.assertNotIn('tool_started', kinds)

    def test_complete_tool_call_is_committed_and_executed(self):
        calls = [tool_call()]
        with patch.object(self.harness, 'execute_tool', return_value={'ok': True}) as execute_tool:
            result = self.respond('tool_calls', calls)
            self.assertEqual(result, 'continue')
            execute_tool.assert_not_called()
            result = self.harness.step(self.task['id'], self.model)
        self.assertEqual(result, 'continue')
        execute_tool.assert_called_once()
        messages = self.store.get(self.task['id'])['messages']
        self.assertEqual(messages[-2]['tool_calls'], calls)
        self.assertEqual(messages[-1]['role'], 'tool')
        self.assertEqual(messages[-1]['tool_call_id'], 'call-1')


if __name__ == '__main__':
    unittest.main()
