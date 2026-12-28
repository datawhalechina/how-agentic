"""Offline regression tests for the 7-2 checker and its saved feedback."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'town'))
import component


class CheckerFeedbackTests(unittest.TestCase):
    def check_candidate(self, body):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'candidate.py'
            source.write_text('def check(plan, task):\n    ' + body + '\n', encoding='utf8')
            subprocess.run([sys.executable, '-B', '-X', 'utf8', str(HERE / 'run.py'),
                            '--workspace', str(root), 'check', '--source', str(source)],
                           check=True, capture_output=True)
            operation, = (root / 'operations').iterdir()
            self.assertFalse(json.loads((operation / 'gate.json').read_text('utf8'))['passed'])
            self.assertFalse((operation / 'validation.json').exists())
            return json.loads((operation / 'development.json').read_text('utf8'))

    def test_missing_field_does_not_erase_other_decisions(self):
        report = self.check_candidate("return plan['chairs'] >= 6")
        self.assertEqual(report['execution_failures'], 1)
        self.assertEqual(report['false_rejections'], 2)
        self.assertEqual(report['missed_violations'], 22)
        rows = {row['case']: row for row in report['cases']}
        self.assertIs(rows['1-None-lanterns']['actual'], True)
        self.assertIsNone(rows['missing-fields']['actual'])
        self.assertEqual(rows['missing-fields']['error_type'], 'KeyError')
        self.assertIs(rows['bool-is-not-count']['actual'], False)

    def test_non_boolean_is_not_a_correct_rejection(self):
        report = self.check_candidate('return False if plan else 0')
        self.assertEqual(report['execution_failures'], 1)
        self.assertEqual(report['false_rejections'], report['valid_cases'])
        self.assertEqual(report['missed_violations'], 0)
        row = next(r for r in report['cases'] if r['case'] == 'missing-fields')
        self.assertIsNone(row['actual'])
        self.assertEqual(row['error_type'], 'TypeError')

    def test_invalid_source_still_fails_the_batch(self):
        report = self.check_candidate('return (')
        self.assertEqual(report['error_type'], 'SyntaxError')
        self.assertEqual(report['execution_failures'], len(report['cases']))

    def test_live_runner_remains_strict(self):
        cases = [{'plan': {'chairs': 6}, 'task': {}}, {'plan': {}, 'task': {}}]
        with patch('component.subprocess.run', wraps=subprocess.run) as worker:
            self.assertEqual(component.run_many('def check(plan, task): return bool(plan)', cases), [True, False])
        worker.assert_called_once()
        self.assertIn('-I', worker.call_args.args[0])
        self.assertEqual(worker.call_args.kwargs['timeout'], 4)
        for expr in ("plan['chairs'] >= 6", 'False if plan else 0'):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                component.run_many('def check(plan, task): return ' + expr, cases)

    def test_worker_cannot_supply_a_grade_or_a_non_boolean_decision(self):
        for row in ({'actual': 0}, {'actual': True, 'expected': True}, {'actual': None},
                    {'actual': None, 'error_type': 1}, {'actual': True, 'error_type': 'KeyError'}):
            response = subprocess.CompletedProcess([], 0, stdout=json.dumps([row]))
            with self.subTest(row=row), patch('component.subprocess.run', return_value=response):
                with self.assertRaises(ValueError):
                    component.run_with_feedback('def check(plan, task): return True', [{'plan': {}, 'task': {}}])


if __name__ == '__main__':
    unittest.main()
