"""Exercise the streaming reader with in-memory SSE, without calling a provider."""
import io
import json
import unittest
from unittest.mock import Mock, patch

from experiment import extract, stream_request

ANSWER = '{"marker":"VERSION-A"}'
USAGE = {'prompt_tokens': 12, 'prompt_cache_hit_tokens': 8, 'prompt_cache_miss_tokens': 4}


def event(content='', reason=None, index=0):
    choice = {'index': index, 'delta': {'content': content}, 'finish_reason': reason}
    return 'data: ' + json.dumps({'choices': [choice]}) + '\n\n'


def measure(*events, tail='data: [DONE]\n\n'):
    service = Mock(profile={'chat_endpoint': 'https://example.invalid'})
    response = io.BytesIO((''.join(events) + tail).encode())
    response.status = 200
    response.headers = {'Content-Type': 'text/event-stream'}
    service.opener.open.return_value = response
    with patch.dict('os.environ', {'BOOK_API_KEY': ''}):
        transport = stream_request(service, {}, 60)
    return extract({'condition': {'marker': 'VERSION-A'}, 'transport': transport})


class StreamAnswerTest(unittest.TestCase):
    def test_split_text_and_separate_usage(self):
        usage = 'data: ' + json.dumps({'choices': [], 'usage': USAGE}) + '\n\n'
        row = measure(event(ANSWER[:5]), event(ANSWER[5:], 'stop'), usage)
        self.assertTrue(row['answer_exact'])
        self.assertTrue(row['usage_consistent'])
        self.assertEqual(row['cache_hit_fraction'], 8 / 12)

    def test_exact_text_before_interrupted_stream(self):
        for tail in ('', 'data: broken\n\n'):
            with self.subTest(tail=tail):
                row = measure(event(ANSWER, 'stop'), tail=tail)
                self.assertEqual(row['content'], ANSWER)
                self.assertFalse(row['answer_exact'])

    def test_finish_must_be_normal_and_belong_to_the_answer(self):
        for reason in (None, 'length', 'content_filter'):
            with self.subTest(reason=reason):
                row = measure(event(ANSWER, reason), event(reason='stop', index=1))
                self.assertEqual(row['finish_reason'], reason)
                self.assertFalse(row['answer_exact'])
        self.assertFalse(measure(event(ANSWER, 'length'), event(reason='stop'))['answer_exact'])
        self.assertTrue(measure(event(ANSWER, 'stop'), event(reason='length', index=1))['answer_exact'])

    def test_completion_alone_does_not_prove_correctness(self):
        for text in ('', '{', '{"marker":"VERSION-B"}', '{"marker":"VERSION-A","extra":1}'):
            with self.subTest(text=text):
                self.assertFalse(measure(event(text, 'stop'))['answer_exact'])


if __name__ == '__main__':
    unittest.main()
