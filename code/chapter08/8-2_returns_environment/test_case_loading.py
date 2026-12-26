"""CPU-only checks for the case identities shared with experiment 8-3."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

STUDY = Path(__file__).resolve().parents[1] / 'shared/training/study-20261129/returns-v3'
sys.path.insert(0, str(STUDY))
from native_adapter import ReturnsBatch
from prepare_data import build
from verify_environment import check


class CaseLoadingTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.splits = build(self.data)['splits']

    def test_counts_order_and_fingerprints(self):
        passed = check(self.data)['reference_paths_passed']
        for split, expected in self.splits.items():
            batch = ReturnsBatch(self.data, split, 1)
            self.assertEqual(passed[split], expected['cases'])
            self.assertEqual(batch.fingerprint, expected['sha256'])
            rows = (self.data / f'{split}.jsonl').read_bytes().splitlines()
            self.assertEqual(list(batch.cases.values()), [json.loads(line) for line in rows])

    def assert_rejected(self, split, message):
        with self.assertRaisesRegex(ValueError, message):
            check(self.data)
        with self.assertRaisesRegex(ValueError, message):
            ReturnsBatch(self.data, split, 1)

    def test_duplicate_id_on_distinct_orders(self):
        path = self.data / 'train.jsonl'
        first, second = [json.loads(line) for line in path.read_bytes().splitlines()[:2]]
        self.assertNotEqual(first['source_order_id'], second['source_order_id'])
        second['case_id'] = first['case_id']
        path.write_text(json.dumps(first) + '\n' + json.dumps(second), encoding='utf-8')
        self.assert_rejected('train', 'train.jsonl:2: duplicate case_id')

    def test_missing_id_or_empty_split(self):
        path = self.data / 'train.jsonl'
        case = json.loads(path.read_bytes().splitlines()[0])
        del case['case_id']
        path.write_text(json.dumps(case), encoding='utf-8')
        self.assert_rejected('train', 'train.jsonl:1: missing or invalid case_id')
        path.write_bytes(b'')
        self.assert_rejected('train', 'train.jsonl: empty split')

    def test_native_id_column(self):
        path = self.data / 'train.jsonl'
        rows = [json.loads(line) for line in path.read_bytes().splitlines()[:3]]
        valid_ids = ([-(2**63), 0, 2**63 - 1], ['甲', '乙', '丙'])
        invalid_ids = (['A', 2, 'B'], [1, True, 3], [1, 2**63, 3], ['A', ' ', 'B'])
        for ids in valid_ids + invalid_ids:
            with self.subTest(ids=ids):
                for row, key in zip(rows, ids):
                    row['case_id'] = key
                path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
                if ids in valid_ids:
                    self.assertEqual(list(ReturnsBatch(self.data, 'train', 1).cases), ids)
                else:
                    self.assert_rejected('train', 'train.jsonl:2: .*case_id')

    def test_optimized_python_cannot_report_unchecked_invariants(self):
        report = self.data / 'report.json'
        result = subprocess.run([sys.executable, '-B', '-O', str(STUDY / 'verify_environment.py'),
                                 '--data', str(self.data), '--report', str(report)], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'Run without -O', result.stderr)
        self.assertFalse(report.exists())


if __name__ == '__main__':
    unittest.main()
