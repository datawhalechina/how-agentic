"""Offline checks for the link between each storyboard and its review."""
import unittest

from run import fingerprint, workflow


def shots(ids, action):
    return {'shots': [
        dict(id=sid, action=action, start_state='开始', end_state='结束', transition='切出')
        for sid in ids
    ]}


class StoryboardReviewTest(unittest.TestCase):
    def setUp(self):
        self.brief = {'shots': [{'id': sid} for sid in ('s01', 's02', 's03', 's04')]}
        self.outputs = {}

    def test_model_cannot_override_the_plan_version(self):
        def ask(role, instruction, material):
            if 'assigned' in material:
                return shots(material['assigned'], '初稿')
            return {'approved': True, 'issues': [], 'plan_sha256': 'unknown'}

        workflow(self.brief, ask, self.outputs.__setitem__)

        review = self.outputs['review-v1.json']
        self.assertEqual(review['plan_sha256'], fingerprint(self.outputs['plan-v1.json']))

    def test_second_review_cannot_reuse_the_first_plan_version(self):
        def ask(role, instruction, material):
            if 'assigned' in material:
                return shots(material['assigned'], '初稿')
            if 'requested' in material:
                return shots(material['requested'], '倒水后举起水壶')
            if 'review-v1.json' not in self.outputs:
                issue = dict(shot_id='s02', problem='动作不明', suggestion='补充倒水动作')
                return {'approved': False, 'issues': [issue]}
            previous = self.outputs['review-v1.json']['plan_sha256']
            return {'approved': True, 'issues': [], 'plan_sha256': previous}

        workflow(self.brief, ask, self.outputs.__setitem__)

        first, second = self.outputs['plan-v1.json'], self.outputs['plan-v2.json']
        self.assertNotEqual(first, second)
        self.assertEqual(self.outputs['review-v1.json']['plan_sha256'], fingerprint(first))
        self.assertEqual(self.outputs['review-v2.json']['plan_sha256'], fingerprint(second))


if __name__ == '__main__':
    unittest.main()
