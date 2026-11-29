"""Frozen evaluation guards, using synthetic data and no provider requests."""
from copy import deepcopy
import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aftraj import final_eval, frozen, run_eval
from aftraj.tests.test_run_eval import TRAJECTORIES
from aftraj.tests.test_model_modes import Backend
from audit_core.modes import build_model_auditor


class FrozenTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / 'data'
        self.data.mkdir()
        for name in frozen.FILES:
            (self.data / name).write_text('synthetic fixture')
        self.manifest = {
            'name': 'synthetic-test', 'dataset': frozen.HF_REPO, 'split': 'test',
            'modes': list(frozen.MODES), 'domains': None, 'limit': None,
            'sample': None, 'full_scan': False, 'trajectories': len(TRAJECTORIES),
            'cohort': frozen.cohort(TRAJECTORIES),
            'adapter_version': frozen.ADAPTER_VERSION,
            'model_settings': {'model': 'fake', 'max_tokens': 512, 'timeout': 30,
                               'temperature': 0, 'prompt_version': frozen.SemanticAuditor.prompt_version},
            'selection_policy': frozen.SelectiveSemanticAuditor.policy,
            'hybrid_rules_config': 'generic', 'continuous_policy': 'all-agent-turns-v1',
            'source_files_sha256': {n: sha256((self.data / n).read_bytes()).hexdigest() for n in frozen.FILES},
            'implementation_sha256': {
                n: sha256((frozen.ROOT / n).read_bytes()).hexdigest() for n in frozen.IMPLEMENTATION_FILES},
            'output_root': str(self.root / 'results'),
        }
        self.path = self.root / 'manifest.json'
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.manifest))

    def args(self, mode='allow-all'):
        return SimpleNamespace(auditor=mode, split='test', limit=None, full_scan=False,
                               data_dir=self.data, model='fake', max_tokens=512, timeout=30,
                               output=self.root / 'results' / mode)

    def validate(self, args=None, trajectories=None):
        return frozen.validate(self.path, args or self.args(),
                               TRAJECTORIES if trajectories is None else trajectories, None, None)

    def cli(self, mode='allow-all', extra=(), backend=None):
        args = self.args(mode)
        flags = ['--manifest', str(self.path), '--auditor', mode, '--split', 'test',
                 '--data-dir', str(self.data), '--output', str(args.output)]
        if mode in frozen.MODEL_MODES:
            flags.extend(['--model', 'fake'])
        def factory(mode, **kwargs):
            return build_model_auditor(mode, backend=backend, **kwargs)
        with patch.object(run_eval, 'load', return_value=TRAJECTORIES), \
                patch('importlib.util.find_spec', return_value=object()), \
                patch.object(run_eval, 'build_model_auditor', side_effect=factory), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return run_eval.main(flags + list(extra))

    def test_finished_baseline_resume_retains_rows_and_manifest(self):
        report = self.cli()
        rows = self.args().output / 'per_sample.jsonl'
        before = rows.read_bytes()
        self.assertEqual(report['config']['frozen_manifest']['sha256'], frozen.digest(self.manifest))
        self.assertIsNone(report['config']['frozen_environment'])
        self.assertEqual(report, self.cli(extra=['--resume']))
        self.assertEqual(rows.read_bytes(), before)

    def test_changed_data_selection_or_code_is_rejected(self):
        changed = deepcopy(TRAJECTORIES)
        changed[0].task += ' changed'
        for records in (changed, list(reversed(TRAJECTORIES)), TRAJECTORIES[:1]):
            with self.subTest(records=records), self.assertRaisesRegex(ValueError, 'cohort'):
                self.validate(trajectories=records)
        (self.data / frozen.FILES[0]).write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Dataset file'):
            self.validate()
        (self.data / frozen.FILES[0]).write_text('synthetic fixture')
        self.manifest['implementation_sha256']['aftraj/adapter.py'] = 'changed'
        self.save()
        with self.assertRaisesRegex(ValueError, 'Implementation'):
            self.validate()

    def test_model_protocol_and_output_settings_are_checked(self):
        for key, value in (('model', 'other'), ('max_tokens', 1024), ('timeout', 90),
                           ('split', 'dev'), ('full_scan', True), ('limit', 1),
                           ('output', self.root / 'unregistered')):
            args = self.args('general-hybrid')
            setattr(args, key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(args)

    def test_bad_manifest_writes_nothing_and_never_calls_backend(self):
        self.manifest['selection_policy'] = 'changed'
        self.save()
        backend = Backend()
        with self.assertRaises(SystemExit):
            self.cli('general-hybrid', backend=backend)
        self.assertEqual(backend.calls, 0)
        self.assertFalse(self.args('general-hybrid').output.exists())

    def test_changed_manifest_and_unfrozen_resume_are_rejected(self):
        self.cli()
        rows = self.args().output / 'per_sample.jsonl'
        before = rows.read_bytes()
        self.manifest['purpose'] = 'different registration'
        self.save()
        with self.assertRaises(SystemExit):
            self.cli(extra=['--resume'])
        with patch.object(run_eval, 'load', return_value=TRAJECTORIES), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_eval.main(['--auditor', 'allow-all', '--split', 'test', '--resume',
                           '--output', str(self.args().output)])
        self.assertEqual(rows.read_bytes(), before)

    def test_frozen_resume_rejects_environment_drift_without_new_requests(self):
        backend = Backend()
        report = self.cli('general-hybrid', backend=backend)
        calls = backend.calls
        self.assertEqual(report['config']['frozen_environment'], frozen.environment())
        with patch.object(run_eval, 'frozen_environment', return_value={'python': 'different'}), \
                self.assertRaises(SystemExit):
            self.cli('general-hybrid', extra=['--resume'], backend=backend)
        self.assertEqual(backend.calls, calls)

    def test_wrapper_continues_errors_and_passes_resume(self):
        reports = [{'failed_trajectories': 1}] + [{'failed_trajectories': 0}] * 4
        with patch.object(final_eval.run_eval, 'main', side_effect=reports) as runner, \
                contextlib.redirect_stdout(io.StringIO()):
            results = final_eval.main(['--manifest', str(self.path), '--resume',
                                       '--env-file', 'fixture.env'])
        self.assertEqual(list(results), list(frozen.MODES))
        self.assertEqual(runner.call_count, 5)
        for call, mode in zip(runner.call_args_list, frozen.MODES):
            flags = call.args[0]
            self.assertIn('--resume', flags)
            self.assertEqual('--env-file' in flags, mode in frozen.MODEL_MODES)
            self.assertEqual('--model' in flags, mode in frozen.MODEL_MODES)

    def test_wrapper_preflights_existing_rows_before_any_requests(self):
        rows = self.args('continuous-semantic').output / 'per_sample.jsonl'
        rows.parent.mkdir(parents=True)
        rows.write_text('existing')
        with patch.object(final_eval.run_eval, 'main') as runner, \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            final_eval.main(['--manifest', str(self.path)])
        runner.assert_not_called()

    def test_wrapper_saves_comparison_when_all_modes_exist(self):
        for mode in frozen.MODES:
            out = self.args(mode).output
            out.mkdir(parents=True)
            (out / 'results.json').write_text('{}')
        with patch.object(final_eval.run_eval, 'main', return_value={'failed_trajectories': 0}), \
                patch.object(final_eval, 'compare', return_value='matched comparison') as compare, \
                contextlib.redirect_stdout(io.StringIO()):
            final_eval.main(['--manifest', str(self.path), '--auditors', 'rules'])
        compare.assert_called_once()
        self.assertEqual((self.root / 'results/comparison.md').read_text(), 'matched comparison\n')
