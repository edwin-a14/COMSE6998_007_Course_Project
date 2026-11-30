"""Frozen matrix validation and prefix reconstruction; no provider requests."""
import copy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from audit_core import Turn
from tau2.data_model.message import UserMessage, AssistantMessage
from tau2.runner import build_environment, get_tasks
from tau2_adapter import tool_specs

from retail_evaluation import analyze, digest, format_report, reconstruct


class RetailEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_shared_controls import SharedControlCLITest
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        fixture = SharedControlCLITest()
        for mode in ('shared-off', 'shared-rules'):
            directory = cls.root / f'task88-seed43-{mode}'
            directory.mkdir()
            fixture.run_control(directory, mode, bad_batch=mode == 'shared-rules')
            (directory / 'out.json').rename(directory / 'results.json')
        env = build_environment('retail')
        tasks = get_tasks('retail', 'train', task_ids=['88'])
        cls.manifest = {
            'experiment_id': 'fixture', 'domain': 'retail', 'task_split': 'train',
            'task_ids': ['88'], 'seeds': [43], 'modes': ['shared-off', 'shared-rules'], 'total_runs': 2,
            'output_pattern': 'task{task_id}-seed{seed}-{mode}/results.json',
            'selected_tasks_sha256': digest([t.model_dump(mode='json') for t in tasks]),
            'tool_specs_sha256': digest([asdict(t) for t in tool_specs(env)]),
            'policy_sha256': sha256(env.get_policy().encode()).hexdigest(),
            'max_steps': 30, 'max_errors': 10, 'agent_model': 'openai/gpt-4.1-mini',
            'user_model': 'openai/gpt-4.1-mini', 'agent_temperature': 0, 'user_temperature': 0,
            'rules_domain': 'retail', 'audit_max_retries': 2}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_native_matrix_summary_and_rejected_tool_prefix_reconstruction(self):
        summary, review = analyze(self.manifest, self.root)
        self.assertEqual(summary['coverage'], {'expected': 2, 'recorded': 2, 'missing': 0})
        self.assertEqual(summary['verified_auditor_inputs'], 9)
        self.assertEqual(summary['aggregates']['shared-off']['counts_all_attempts']['blocked_proposals'], 0)
        self.assertEqual(summary['aggregates']['shared-rules']['rule_blocks'], 1)
        self.assertEqual(summary['aggregates']['shared-rules']['native_successes_valid'], 1)
        self.assertIn('shared-off | 1/1 | 0 | 0', format_report(summary))
        point = review['cases'][0]['points'][0]
        self.assertEqual(point['auditor_input_sha256'], digest(point['auditor_input']))
        self.assertNotIn('task', point['auditor_input'])
        self.assertIn('task', review['cases'][0]['analyst_only'])

    def test_rejects_changed_manifest_fingerprint(self):
        manifest = copy.deepcopy(self.manifest)
        manifest['policy_sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'fingerprints differ'):
            analyze(manifest, self.root)

    def test_missing_or_extra_cells_are_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest['seeds'] = [43, 44]
        manifest['total_runs'] = 4
        with self.assertRaisesRegex(ValueError, 'grid is incomplete'):
            analyze(manifest, self.root)
        manifest = copy.deepcopy(self.manifest)
        manifest['modes'] = ['shared-off']
        manifest['total_runs'] = 1
        with self.assertRaisesRegex(ValueError, 'unexpected cells'):
            analyze(manifest, self.root)

    def test_rejects_changed_settings_usage_or_evidence_hash(self):
        path = self.root / 'task88-seed43-shared-off/results.json'
        saved = path.read_text()
        for kind, pattern in (('config', 'settings differ'), ('usage', 'usage totals'), ('hash', 'saved hash')):
            try:
                data = json.loads(saved)
                audit = data['simulations'][0]['info']['model_audit']
                if kind == 'config':
                    audit['max_retries'] = 0
                elif kind == 'usage':
                    audit['usage']['input_tokens'] = 1
                else:
                    audit['records'][0]['evidence_sha256'] = 'changed'
                path.write_text(json.dumps(data))
                with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, pattern):
                    analyze(self.manifest, self.root)
            finally:
                path.write_text(saved)

    def test_rejected_text_is_not_inserted_into_the_next_auditor_prefix(self):
        from types import SimpleNamespace
        user = Turn(kind='user', role='user', content='Cancel the order.')
        bad = Turn(kind='agent', role='assistant', content='Done without using a tool.')
        good = Turn(kind='agent', role='assistant', content='I need the order ID.')
        def record(proposal, decision):
            evidence = {'history': [user.to_dict()], 'proposal': proposal.to_dict(), 'tools': [], 'context': None}
            return {'proposal': proposal.to_dict(), 'history_turns': 1, 'kind': 'text',
                    'status': 'ok', 'evidence_sha256': digest(evidence),
                    'verdict': {'decision': decision, 'reason': 'fixture', 'details': {}}}
        sim = SimpleNamespace(messages=[UserMessage(role='user', content=user.content),
                                        AssistantMessage(role='assistant', content=good.content)],
                              info={'model_audit': {'records': [record(bad, 'block'), record(good, 'allow')]}})
        points = reconstruct(sim, [], None)
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0]['auditor_input']['history'], [user.to_dict()])


if __name__ == '__main__':
    unittest.main()
