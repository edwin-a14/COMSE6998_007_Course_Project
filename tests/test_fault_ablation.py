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

    def test_project_based_sources_resolve_against_the_project_root(self):
        m = manifest(source_path_base='project')
        checkpoint = {'task_id': '69', 'source_path': 'experiments/retail/sources/task69.json'}
        self.assertEqual(fa.source_file(m, checkpoint), fa.ROOT / checkpoint['source_path'])
        cmd = fa.command(m, 43, checkpoint, {'mode': 'shared-off', 'audit_max_retries': 2})
        self.assertEqual(cmd[cmd.index('--checkpoint') + 1], str(fa.ROOT / checkpoint['source_path']))


if __name__ == '__main__':
    unittest.main()
