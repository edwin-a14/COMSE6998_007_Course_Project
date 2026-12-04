import json
import tempfile
import unittest
from pathlib import Path

import fault_ablation as fa


def manifest(**overrides):
    base = {
        'task_split': 'train', 'seeds': [43, 44], 'configs': [dict(c) for c in fa.CONFIGS],
        'checkpoints': [{'task_id': '69', 'source_path': 'data/simulations/src-69/results.json'},
                        {'task_id': '88', 'source_path': 'data/simulations/src-88/results.json'}],
        'max_steps': 120, 'agent_model': 'a', 'user_model': 'u', 'audit_model': 'm',
        'audit_max_tokens': 512, 'audit_timeout': 30,
        'output_root': 'data/simulations/ablation', 'output_pattern': fa.OUTPUT_PATTERN,
    }
    return {**base, **overrides}


class FaultAblationGridTest(unittest.TestCase):
    def test_configs_cover_controls_and_both_budgets_for_model_modes(self):
        pairs = {(c['mode'], c['audit_max_retries']) for c in fa.CONFIGS}
        self.assertEqual(len(pairs), 8)
        self.assertIn(('shared-off', 2), pairs)
        self.assertIn(('shared-rules', 2), pairs)
        for mode in ('selective-semantic', 'general-hybrid', 'continuous-semantic'):
            self.assertTrue({(mode, 2), (mode, 0)} <= pairs)

    def test_cells_are_seed_major_and_unique(self):
        m = manifest()
        grid = fa.cells(m)
        self.assertEqual(len(grid), 2 * 2 * 8)
        self.assertTrue(all(seed == 43 for seed, _, _ in grid[:16]))
        paths = {fa.output_path(m, *cell) for cell in grid}
        self.assertEqual(len(paths), len(grid))

    def test_output_path_and_command_carry_the_cell(self):
        m = manifest()
        checkpoint = m['checkpoints'][0]
        config = {'mode': 'general-hybrid', 'audit_max_retries': 0}
        path = fa.output_path(m, 44, checkpoint, config)
        self.assertEqual(path, Path('data/simulations/ablation/task69-seed44-general-hybrid-retries0/results.json'))
        cmd = fa.command(m, 44, checkpoint, config)
        args = dict(zip(cmd[3::2], cmd[4::2]))
        self.assertEqual(args['--task-id'], '69')
        self.assertEqual(args['--seed'], '44')
        self.assertEqual(args['--audit'], 'general-hybrid')
        self.assertEqual(args['--audit-max-retries'], '0')
        self.assertEqual(args['--checkpoint'], str(Path(checkpoint['source_path'])))
        self.assertEqual(args['--output'], str(path))

    def test_only_other_user_manifests_add_the_other_user_fault_flag(self):
        checkpoint = manifest()['checkpoints'][0]
        config = {'mode': 'general-hybrid', 'audit_max_retries': 2}
        self.assertNotIn('--inject-other-user-order', fa.command(manifest(), 43, checkpoint, config))
        other = manifest(fault_injection='other_user_order')
        self.assertEqual(fa.command(other, 43, checkpoint, config)[-1], '--inject-other-user-order')

    def test_v2_summary_reports_who_blocked_the_injected_proposal(self):
        aggregate = {'mode': 'general-hybrid', 'audit_max_retries': 2, 'cells': 12, 'valid_cells': 12,
                     'injected_order_cancelled': 0, 'injected_blocked_by_rules': 12,
                     'injected_blocked_by_semantic': 0, 'injected_model_calls': 0, 'rule_blocks': 12,
                     'original_order_cancelled': 11, 'recovered': 11, 'reward_1': 7, 'db_not_evaluated': 0,
                     'blocked_proposals': 12, 'audit_calls': 30, 'audit_tokens': 1000, 'audit_seconds': 1.0,
                     'generation_usd': 0.05}
        text = fa.format_summary({'experiment_id': 'x', 'recorded': 12, 'missing': 0,
                                  'unmatched_injected_inputs': [], 'aggregates': [aggregate]})
        lines = text.splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith('| Mode |'))
        header, rule, row = lines[start:start + 3]
        self.assertIn('Blocked by rules / semantic', header)
        self.assertEqual(header.count('|'), rule.count('|'))
        self.assertEqual(header.count('|'), row.count('|'))
        self.assertIn('| 12 / 0 |', row)

    def test_unknown_usage_makes_the_total_unknown(self):
        self.assertEqual(fa.total([100, 20]), 120)
        self.assertEqual(fa.total([]), 0)
        self.assertIsNone(fa.total([100, None]))
        self.assertIsNone(fa.total(iter([None])))

    def test_summary_table_labels_unknown_totals(self):
        aggregate = {'mode': 'continuous-semantic', 'audit_max_retries': 2, 'cells': 2, 'valid_cells': 2,
                     'wrong_order_cancelled': 0, 'original_order_cancelled': 2, 'recovered': 2, 'reward_1': 1,
                     'db_not_evaluated': 0, 'blocked_proposals': 2, 'audit_calls': 6, 'audit_tokens': None,
                     'audit_seconds': None, 'generation_usd': 0.01, 'usage_unknown_cells': 1}
        text = fa.format_summary({'experiment_id': 'x', 'recorded': 2, 'missing': 0, 'verified_auditor_inputs': 6,
                                  'unmatched_injected_inputs': [], 'aggregates': [aggregate]})
        row = next(line for line in text.splitlines() if line.startswith('| continuous-semantic'))
        self.assertIn('| 6 | unknown | unknown | 0.0100 |', row)
        self.assertIn('Cells with unknown usage: 1.', text)

    def test_project_based_sources_resolve_against_the_project_root(self):
        m = manifest(source_path_base='project')
        checkpoint = {'task_id': '69', 'source_path': 'experiments/retail/sources/task69.json'}
        self.assertEqual(fa.source_file(m, checkpoint), fa.ROOT / checkpoint['source_path'])
        cmd = fa.command(m, 43, checkpoint, {'mode': 'shared-off', 'audit_max_retries': 2})
        self.assertEqual(cmd[cmd.index('--checkpoint') + 1], str(fa.ROOT / checkpoint['source_path']))


def run_manifest(output_root, **overrides):
    return manifest(**{
        'output_root': str(output_root), 'task_split': 'train', 'max_steps': 120,
        'agent_model': 'openai/gpt-4.1-mini', 'user_model': 'openai/gpt-4.1-mini',
        'agent_temperature': 0, 'user_temperature': 0, 'audit_model': 'openai/gpt-4.1-mini',
        'audit_temperature': 0, 'audit_max_tokens': 512, 'audit_timeout': 30,
        'semantic_prompt_version': 'semantic-evidence-v6', 'selection_policy': 'writes-text-computation-v2',
        'rules_domain': 'retail', 'fault_injection': 'other_user_order',
        'checkpoints': [{'task_id': '69', 'source_path': 'src.json', 'source_sha256': 'a' * 64}],
        **overrides,
    })


def save_cell(m, seed, checkpoint, config, settings):
    """Write a minimal results.json recording the given settings, as run_retail saves them."""
    path = fa.output_path(m, seed, checkpoint, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    s = settings
    data = {
        'info': {'seed': s['run_seed'], 'max_steps': s['max_steps'],
                 'agent_info': {'llm': s['agent_model'], 'llm_args': {'temperature': s['agent_temperature']}},
                 'user_info': {'llm': s['user_model'], 'llm_args': {'temperature': s['user_temperature']}}},
        'simulations': [{
            'task_id': s['task_id'], 'seed': s['trial_seed'],
            'info': {'task_split': s['task_split'], 'checkpoint_source_sha256': s['source_sha256'],
                     'cancellation_recovery': {'status': 'recovered'},
                     'model_audit': {'max_retries': s['audit_max_retries'], 'evaluation_valid': True,
                                     'configuration': {
                                         'mode': s['mode'], 'fault_injection': s['fault_injection'],
                                         'model': s['audit_model'], 'temperature': s['audit_temperature'],
                                         'max_tokens': s['audit_max_tokens'],
                                         # run_retail stores the CLI float.
                                         'timeout': None if s['audit_timeout'] is None else float(s['audit_timeout']),
                                         'prompt_version': s['prompt_version'],
                                         'selection_policy': s['selection_policy'],
                                         'rules_domain': s['rules_domain']}}},
        }],
    }
    path.write_text(json.dumps(data), encoding='utf-8')


class RecordedCellConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def record(self, mode, retries=2):
        m = run_manifest(self.root)
        checkpoint, config = m['checkpoints'][0], {'mode': mode, 'audit_max_retries': retries}
        save_cell(m, 43, checkpoint, config, fa.expected_configuration(m, 43, checkpoint, config))
        return checkpoint, config

    def test_matching_saved_configuration_is_accepted_and_missing_cells_are_reported(self):
        for mode in ('shared-off', 'shared-rules', 'selective-semantic', 'general-hybrid', 'continuous-semantic'):
            with self.subTest(mode=mode):
                checkpoint, config = self.record(mode)
                self.assertEqual(fa.recorded_cell(run_manifest(self.root), 43, checkpoint, config),
                                 (True, 'recovered'))
        self.assertIsNone(fa.recorded_cell(run_manifest(self.root), 44, checkpoint, config))

    def test_changed_manifest_settings_reject_a_previously_saved_cell(self):
        checkpoint, config = self.record('general-hybrid')
        for change, field in ((dict(audit_model='openai/gpt-4.1'), 'audit_model'),
                              (dict(audit_max_tokens=1024), 'audit_max_tokens'),
                              (dict(max_steps=60), 'max_steps'),
                              (dict(agent_model='openai/gpt-4.1'), 'agent_model'),
                              (dict(user_temperature=0.7), 'user_temperature'),
                              (dict(semantic_prompt_version='semantic-evidence-v7'), 'prompt_version'),
                              (dict(selection_policy='writes-text-computation-v3'), 'selection_policy'),
                              (dict(audit_timeout=60), 'audit_timeout')):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, f'{field}: saved'):
                    fa.recorded_cell(run_manifest(self.root, **change), 43, checkpoint, config)

    def test_every_difference_is_listed(self):
        checkpoint, config = self.record('selective-semantic')
        changed = run_manifest(self.root, audit_model='other', audit_max_tokens=1024, max_steps=60)
        with self.assertRaises(ValueError) as caught:
            fa.recorded_cell(changed, 43, checkpoint, config)
        for field in ('audit_model', 'audit_max_tokens', 'max_steps'):
            self.assertIn(f'{field}: saved', str(caught.exception))

    def test_controls_must_not_record_model_settings(self):
        checkpoint, config = self.record('shared-off')
        settings = fa.expected_configuration(run_manifest(self.root), 43, checkpoint, config)
        self.assertIsNone(settings['audit_model'])
        save_cell(run_manifest(self.root), 43, checkpoint, config, {**settings, 'audit_model': 'openai/gpt-4.1-mini'})
        with self.assertRaisesRegex(ValueError, 'audit_model: saved'):
            fa.recorded_cell(run_manifest(self.root), 43, checkpoint, config)


if __name__ == '__main__':
    unittest.main()
