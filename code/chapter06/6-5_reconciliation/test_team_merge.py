"""Offline handoff tests. Simulate member verdicts without supplying a solution."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import lab


class TeamMergeTests(unittest.TestCase):
    def run_team(self, failed=None, changed=None):
        output = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'run'

        def member(agent):
            w = agent.workspace
            if w.name == failed:
                raise RuntimeError('member stopped')
            if w.name != 'final':
                path = w.folder / (w.name + '.py')
                path.write_bytes(path.read_bytes() + b'\n# Local edit\n')
            # Use real submission checks; only the member's passing result is a fixture.
            w.receipts['local'] = dict(passed=True, group=agent.group, hashes=w.hashes(),
                evaluator_sha=lab.digest(lab.HERE / 'evaluator.py'),
                contract_sha=lab.digest(lab.HERE / 'CONTRACT.md'))
            w.submit({'receipt': 'local', 'summary': w.name}, agent.group)
            if w.name == 'ledger' and changed:
                path = output / 'work' / changed / 'ledger.py'
                path.write_bytes(path.read_bytes() + b'\n# External edit\n')
            return w.submitted

        with patch.object(lab, 'Backend', return_value=lab.Backend(live=False)), \
             patch.object(lab.CodingAgent, 'run', member):
            lab.execute('team', output)
        summary = json.loads((output / 'summary.json').read_text(encoding='utf8'))
        events = json.loads((output / 'events.json').read_text(encoding='utf8'))
        self.assertEqual(summary['model_requests'], 0)
        return output, summary, [e for e in events if e['kind'] == 'merged']

    def assert_no_merge(self, output, summary, merged):
        self.assertFalse(summary['workflow_completed'])
        self.assertEqual(merged, [])
        self.assertFalse((output / 'after_merge.json').exists())
        self.assertEqual(set(summary['members']), {'normalizer', 'ledger'})
        self.assertEqual(lab.digest(output / 'work/final/normalizer.py'),
                         summary['baseline']['hashes']['normalizer.py'])

    def test_either_failure_keeps_both_results_and_leaves_final_untouched(self):
        for failed, other in [('ledger', 'normalizer'), ('normalizer', 'ledger')]:
            with self.subTest(failed=failed):
                output, summary, merged = self.run_team(failed=failed)
                self.assert_no_merge(output, summary, merged)
                self.assertEqual(summary['members'][failed]['error'], 'member stopped')
                self.assertEqual(summary['members'][other]['receipt'], 'local')
                self.assertEqual((output / 'changes.diff').read_bytes(), b'')

    def test_second_target_conflict_preserves_external_edit(self):
        output, summary, merged = self.run_team(changed='final')
        self.assert_no_merge(output, summary, merged)
        self.assertIn('merge_conflict', summary['error'])
        self.assertIn(b'# External edit', (output / 'work/final/ledger.py').read_bytes())

    def test_source_changed_after_submission(self):
        output, summary, merged = self.run_team(changed='ledger')
        self.assert_no_merge(output, summary, merged)
        self.assertIn('ledger.py', summary['error'])
        self.assertEqual((output / 'changes.diff').read_bytes(), b'')

    def test_integrated_files_match_both_submissions(self):
        output, summary, merged = self.run_team()
        self.assertEqual(len(merged), 2)
        after = json.loads((output / 'after_merge.json').read_text(encoding='utf8'))
        for name in ('normalizer', 'ledger'):
            path = name + '.py'
            self.assertEqual(after['hashes'][path], summary['members'][name]['hashes'][path])


if __name__ == '__main__':
    unittest.main()
