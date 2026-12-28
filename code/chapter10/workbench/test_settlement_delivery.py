"""Chapter 10.5.4. Real journal, controller and ZIPs, no provider or Docker."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import Mock
import zipfile

WORKBENCH = Path(__file__).resolve().parent
if str(WORKBENCH) not in sys.path:
    sys.path.insert(0, str(WORKBENCH))

from controller import Controller
from runtime import Runtime
from settlement import BRIEF, material
from store import Store
from tasks import prepare

GOOD = 'screening,paid_orders,revenue\n家庭场,2,200.50\n午夜场,2,45.05\n'
BAD = GOOD.replace('200.50', '200.51')


class Workspace(Runtime):
    """In-memory sandbox. Never run submitted Python on the host."""
    def __init__(self):
        self.visual = set()
        self.files = {'output/summary.csv': GOOD, 'output/report.md': '仅计 paid',
                      'output/summarize.py': 'working script'}
        self.targets = []
        self.rerun_summary = GOOD
        self.change_during_rerun = False

    def provision(self, ident):
        return {}

    def stop(self, ident):
        pass

    def upload(self, ident, item):
        self.files['input/materials/' + item['name']] = base64.b64decode(item['data']).decode()

    def file(self, ident, op, path='.', content=None):
        if op == 'write':
            self.files[path] = content
            return {'path': path}
        if op == 'read':
            return {'content': self.files[path]}
        if op == 'export':
            return [dict(path=name[7:], size=len(text.encode()),
                         data=base64.b64encode(text.encode()).decode(),
                         sha256=hashlib.sha256(text.encode()).hexdigest())
                    for name, text in self.files.items() if name.startswith('output/')]
        raise ValueError(op)

    def shell(self, ident, command):
        _, script, source, target = shlex.split(command)
        self.targets.append(target)
        if self.files[script] == 'working script':
            self.files[target] = self.rerun_summary if self.files[source] == self.files['input/materials/orders.csv'] else BAD
        if self.change_during_rerun and len(self.targets) == 2:
            self.files['output/summary.csv'] = BAD
        return {'exit_code': 0}


def reply(*actions):
    calls = [{'id': str(i), 'type': 'function',
              'function': {'name': name, 'arguments': json.dumps(args)}}
             for i, (name, args) in enumerate(actions)]
    return {'role': 'assistant', 'content': '', 'tool_calls': calls}, 10, True


CHECK = ('check_delivery', {})


class SettlementDeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(tmp.name)
        self.runtime = Workspace()
        self.controller = Controller(self.store, self.runtime, slots=1)
        self.addCleanup(self.controller.shutdown)
        self.model = Mock(model='offline')
        self.model.identity.return_value = {'model': 'offline'}
        self.controller.configure(self.model)

    def execute(self, *responses, limit=2, kind='settlement', prompt=BRIEF):
        self.model.complete.side_effect = responses
        task = self.controller.create('周末收入', prompt, kind=kind, attachments=[material('weekend')],
                                      budget={'max_calls': limit})
        self.store.update(task['id'], status='running')
        self.controller.run(task['id'], self.model)
        return self.store.get(task['id'])

    def test_last_request_can_deliver_after_all_tools(self):
        task = self.execute(reply(CHECK, ('read_file', {'path': 'output/report.md'})), limit=1)
        self.assertEqual((task['status'], task['calls']), ('completed', 1))
        self.assertEqual(self.store.budget_state(task['id'])['reserved_calls'], 1)
        with zipfile.ZipFile(self.store.root / 'artifacts' / (task['id'] + '.zip')) as archive:
            self.assertEqual(set(archive.namelist()), {'summary.csv', 'report.md', 'summarize.py'})
            self.assertEqual(archive.read('summary.csv').decode(), GOOD)

    def test_unavailable_summary_cannot_lose_a_valid_delivery(self):
        task = self.execute(reply(CHECK), RuntimeError('summary unavailable'))
        self.assertEqual((task['status'], task['unknown_usage']), ('completed', 0))
        self.model.complete.assert_called_once()

    def test_resume_uses_the_journal_but_never_reopens_an_exhausted_budget(self):
        for limit in (1, 2):
            with self.subTest(limit=limit):
                task = self.controller.create('周末收入', BRIEF, kind='settlement',
                                              attachments=[material('weekend')], budget={'max_calls': limit})
                ident = task['id']
                self.model.complete.side_effect = [reply(CHECK), RuntimeError('unexpected summary')]
                self.store.update(ident, status='running')
                prepare(self.runtime, task)
                self.controller.harness.step(ident, self.model)
                self.controller.harness.step(ident, self.model)
                self.store.update(ident, status='paused')
                if limit == 1:
                    with self.assertRaisesRegex(ValueError, '调用上限'):
                        self.controller.action(ident, 'resume')
                    self.assertEqual(self.store.get(ident)['status'], 'paused')
                else:
                    self.controller.action(ident, 'resume')
                    self.store.update(ident, status='running')
                    self.controller.run(ident, self.model)
                    self.assertEqual(self.store.get(ident)['status'], 'completed')
                self.assertEqual(self.store.budget_state(ident)['reserved_calls'], 1)

    def test_failed_check_can_be_corrected(self):
        self.runtime.files['output/summary.csv'] = BAD
        fix = ('write_file', {'path': 'output/summary.csv', 'content': GOOD})
        task = self.execute(reply(CHECK), reply(fix, CHECK))
        self.assertEqual((task['status'], task['calls']), ('completed', 2))

    def test_changed_after_check_requires_fresh_acceptance(self):
        change = ('write_file', {'path': 'output/summary.csv', 'content': BAD})
        task = self.execute(reply(CHECK, change), reply())
        self.assertEqual(task['status'], 'failed')
        self.assertTrue(any(e['kind'] == 'delivery_check_failed' for e in self.store.events(task['id'])))
        self.assertIsNone(task['artifact']['check'])

    def test_successful_exit_without_a_fresh_csv_is_a_failed_check(self):
        change = ('write_file', {'path': 'output/summarize.py', 'content': 'no output'})
        task = self.execute(reply(CHECK, change, CHECK), reply())
        self.assertEqual((task['status'], task['calls']), ('failed', 2))
        self.assertEqual(len(set(self.runtime.targets)), len(self.runtime.targets))

    def test_change_during_final_rerun_invalidates_the_bundle(self):
        self.runtime.change_during_rerun = True
        task = self.execute(reply(CHECK), reply())
        self.assertEqual(task['status'], 'failed')
        self.assertIsNone(task['artifact']['check'])

    def test_revenue_must_not_be_rounded_into_a_match(self):
        self.runtime.files['output/summary.csv'] = GOOD.replace('200.50', '200.501')
        task = self.execute(reply(CHECK), reply())
        self.assertEqual(task['status'], 'failed')

    def test_missing_or_malformed_counts_fail_in_both_csv_files(self):
        missing = 'screening,revenue,paid_orders\n家庭场,200.50,2\n午夜场,45.05\n'
        for text in (missing, GOOD.replace(',2,', ',0_2,')):
            for rerun in (False, True):
                with self.subTest(text=text, rerun=rerun):
                    self.runtime.files['output/summary.csv'] = GOOD if rerun else text
                    self.runtime.rerun_summary = text if rerun else GOOD
                    task = self.execute(reply(CHECK), reply())
                    self.assertEqual(task['status'], 'failed')
                    events = self.store.events(task['id'])
                    self.assertTrue(any(e['kind'] == 'delivery_check_failed' for e in events))
                    self.assertIsNone(task['artifact']['check'])

    def test_file_presence_and_custom_instructions_still_need_the_model(self):
        for kind in ('general', 'settlement'):
            with self.subTest(kind=kind):
                task = self.execute(reply(CHECK), reply(), kind=kind, prompt=BRIEF + '\n另需解释结果。')
                self.assertEqual((task['status'], task['calls']), ('completed', 2))


if __name__ == '__main__':
    unittest.main()
