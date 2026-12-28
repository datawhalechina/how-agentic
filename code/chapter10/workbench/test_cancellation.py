"""Cancellation across worker shutdown and scheduler polls. No Docker or API."""
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

WORKBENCH = Path(__file__).resolve().parent
if str(WORKBENCH) not in sys.path:
    sys.path.insert(0, str(WORKBENCH))

from controller import Controller
from store import Store


class CancellationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Store(folder.name)
        self.runtime = Mock(spec=['provision', 'file', 'export', 'stop'])
        self.runtime.provision.return_value = {'running': True}
        self.runtime.export.return_value = (b'', [])
        self.model = Mock(model='offline')
        self.model.identity.return_value = {'model': self.model.model}
        self.model.complete.side_effect = RuntimeError('model failed')
        self.controller = Controller(self.store, self.runtime, slots=1)
        self.addCleanup(self.controller.shutdown)
        self.controller.configure(self.model)
        self.ident = self.submit()['id']

    def submit(self):
        return self.controller.create('任务', '生成摘要', request_key='cancel-retry')

    def tick(self):
        # Run one real dispatch cycle without racing a wall-clock timer.
        with patch.object(self.controller.halt, 'wait', side_effect=[False, True]):
            self.controller.schedule()

    def dispatch(self):
        with self.controller.lock:
            self.tick()
            return self.controller.active[self.ident]

    def gate(self, function):
        # Stop immediately after a particular operation, not after an arbitrary sleep.
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def blocked(*args):
            result = function(*args)
            entered.set()
            if not release.wait(10):
                raise TimeoutError('test did not release worker')
            return result

        return blocked, entered, release

    def hold_request(self):
        blocked, entered, reply = self.gate(
            lambda messages: ({'role': 'assistant', 'content': 'done'}, 3, True))
        self.model.complete.side_effect = blocked
        future = self.dispatch()
        self.assertTrue(entered.wait(10))
        return future, reply

    def assert_cancelled(self):
        self.tick()
        self.assertNotIn(self.ident, self.controller.active)
        self.assertEqual(self.store.get(self.ident)['status'], 'cancelled')
        self.assertFalse(self.store.pending(self.ident))
        retry = self.submit()
        self.assertEqual((retry['id'], retry['status']), (self.ident, 'cancelled'))
        self.model.complete.assert_called_once()
        with self.assertRaises(ValueError):
            self.controller.action(self.ident, 'resume')

    def test_cancel_failed_task_before_next_poll(self):
        self.dispatch().result(timeout=10)
        self.assertEqual(self.store.get(self.ident)['status'], 'failed')
        self.controller.action(self.ident, 'cancel')
        self.assert_cancelled()

    def test_cancel_when_paused_but_future_not_done_yet(self):
        # Widen the gap between the last state transition and Future completion.
        run, settled, exit_worker = self.gate(self.controller.run)
        with patch.object(self.controller, 'run', run):
            future, reply = self.hold_request()
        self.controller.action(self.ident, 'pause')
        reply.set()
        self.assertTrue(settled.wait(10))
        self.assertEqual(self.store.get(self.ident)['status'], 'paused')
        self.assertFalse(future.done())
        self.controller.action(self.ident, 'cancel')
        exit_worker.set()
        future.result(timeout=10)
        self.assert_cancelled()

    def test_cancel_while_failed_task_is_still_archiving(self):
        self.runtime.export.side_effect, entered, finish = self.gate(lambda ident: (b'', []))
        future = self.dispatch()
        self.assertTrue(entered.wait(10))
        self.assertEqual(self.store.get(self.ident)['status'], 'failed')
        task = self.controller.action(self.ident, 'cancel')
        self.assertEqual(task['status'], 'cancelling')
        self.assertIn(self.ident, self.controller.active)
        finish.set()
        future.result(timeout=10)
        self.assert_cancelled()

    def test_cancel_during_request_waits_for_worker(self):
        future, reply = self.hold_request()
        self.assertEqual(self.controller.action(self.ident, 'cancel')['status'], 'cancelling')
        self.runtime.stop.assert_called_once_with(self.ident)
        reply.set()
        future.result(timeout=10)
        self.assert_cancelled()
        self.assertEqual(self.store.get(self.ident)['tokens'], 3)

    def test_worker_can_finish_after_immediate_stop_fails(self):
        future, reply = self.hold_request()
        self.runtime.stop.side_effect = [RuntimeError('stop failed'), None]
        with self.assertRaisesRegex(RuntimeError, 'stop failed'):
            self.controller.action(self.ident, 'cancel')
        self.assertEqual(self.store.get(self.ident)['status'], 'cancelling')
        reply.set()
        future.result(timeout=10)
        self.assert_cancelled()

    def test_cancel_after_stop_failed(self):
        self.runtime.stop.side_effect = [RuntimeError('stop failed'), None]
        self.dispatch().result(timeout=10)
        self.assertEqual(self.store.get(self.ident)['status'], 'needs_review')
        self.controller.action(self.ident, 'cancel')
        self.assert_cancelled()
        self.assertEqual(self.store.get(self.ident)['error'], '')
        self.assertTrue(any('stop failed' in e['body'] for e in self.store.events(self.ident)
                            if e['kind'] == 'failed'))
        self.assertNotIn(self.ident, self.controller.endpoints)

    def test_failed_stop_retry_does_not_report_cancelled(self):
        self.runtime.stop.side_effect = RuntimeError('stop failed')
        self.dispatch().result(timeout=10)
        self.tick()
        with self.assertRaisesRegex(RuntimeError, 'stop failed'):
            self.controller.action(self.ident, 'cancel')
        self.assertEqual(self.store.get(self.ident)['status'], 'needs_review')
        self.assertIn(self.ident, self.controller.endpoints)

    def test_cancel_inspection_stops_once_per_attempt(self):
        self.controller.action(self.ident, 'pause')
        self.controller.action(self.ident, 'open_desktop')
        self.runtime.stop.side_effect = RuntimeError('stop failed')
        with self.assertRaisesRegex(RuntimeError, 'stop failed'):
            self.controller.action(self.ident, 'cancel')
        self.assertIn(self.ident, self.controller.inspections)
        self.assertIn(self.ident, self.controller.endpoints)
        self.runtime.stop.side_effect = None
        task = self.controller.action(self.ident, 'cancel')
        self.assertEqual(task['status'], 'cancelled')
        self.assertEqual(self.runtime.stop.call_count, 2)
        self.assertNotIn(self.ident, self.controller.inspections)
        self.assertNotIn(self.ident, self.controller.endpoints)
        self.model.complete.assert_not_called()


if __name__ == '__main__':
    unittest.main()
