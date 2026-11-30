"""Pacing, bounded attempts, interruption accounting and global pause; no API."""
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aftraj import frozen, recover_eval as recovery, run_eval
from aftraj.tests.test_run_eval import TRAJECTORIES
from aftraj.tests.test_model_modes import Backend
from audit_core import AllowAllAuditor


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ledger = self.root / 'attempts.jsonl'
        rows = [run_eval.evaluate(AllowAllAuditor(), t) for t in TRAJECTORIES]
        self.source = {}
        self.manifest = {'name': 'fixture-recovery', 'environment': frozen.environment(),
                         'source_manifest_sha256': 'fixture', 'eligible_conv_ids': {},
                         'source_manifest': str(self.root / 'original.json'),
                         'output_root': str(self.root / 'recovery')}
        self.original = {'model_settings': {'model': 'fake', 'max_tokens': 512, 'timeout': 30}}
        (self.root / 'original.json').write_text(json.dumps(self.original))
        for mode in frozen.MODES:
            config = {'auditor': mode, 'trajectories': 2, 'model_config': None,
                      'frozen_manifest': {'sha256': 'fixture', 'cohort_sha256': 'fixture'}}
            current = deepcopy(rows)
            if mode in recovery.MODEL_MODES:
                current[0].update(status='error', pred_step=None, steps=[{'error': 'backend_error'}])
                current[1].update(status='error', pred_step=None, steps=[{'error': 'incomplete_response'}])
            self.source[mode] = (config, current)
            self.manifest['eligible_conv_ids'][mode] = [r['conv_id'] for r in current if recovery.eligible(r)]
        self.path = self.root / 'manifest.json'
        self.path.write_text(json.dumps(self.manifest))

    def cli(self, backend=None, *extra):
        with patch.object(recovery, 'read_sources', return_value=self.source), \
                patch.object(recovery, 'validate'), \
                patch.object(recovery, 'load', return_value=TRAJECTORIES), \
                patch.object(recovery, 'LiteLLMBackend', return_value=backend), \
                patch.object(recovery.PacedBackend, 'complete', lambda obj, request: obj.backend.complete(request)), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return recovery.main(['--manifest', str(self.path), *extra])

    def test_pacing_is_between_requests_including_failed_requests(self):
        delays = []
        backend = Backend(error=TimeoutError())
        paced = recovery.PacedBackend(backend, clock=iter([10, 11, 16]).__next__, sleep=delays.append)
        with self.assertRaises(TimeoutError):
            paced.complete(None)
        self.assertEqual(paced.error['category'], 'timeout')
        backend.error = None
        paced.complete(None)
        self.assertEqual(delays, [4])
        self.assertIsNone(paced.error)
        self.assertEqual(backend.calls, 2)

    def test_completed_and_truncated_rows_are_not_eligible(self):
        for mode, (_, rows) in self.source.items():
            self.assertFalse(recovery.eligible(rows[1]))
            self.assertEqual(recovery.eligible(rows[0]), mode in recovery.MODEL_MODES)

    def test_ledger_never_retries_reserved_or_interrupted_attempts(self):
        recovery.append(self.ledger, {'event': 'config', 'manifest_sha256': frozen.digest(self.manifest)})
        start = {'event': 'start', 'mode': 'general-hybrid', 'conv_id': TRAJECTORIES[0].conv_id}
        recovery.append(self.ledger, start)
        with self.ledger.open('ab') as handle:
            handle.write(b'{"event":"result"')
        starts, results = recovery.read_ledger(self.ledger, self.manifest, True)
        self.assertEqual(len(starts), 1)
        self.assertFalse(results)
        progress = recovery.snapshot(self.root, self.manifest, self.source, TRAJECTORIES, starts, results)
        self.assertEqual(progress['interrupted_attempts_with_unknown_usage'], 1)
        report = json.loads((self.root / 'general-hybrid/results.json').read_text())
        self.assertIsNone(report['usage']['model_calls'])
        self.assertTrue(report['audit_calls_is_lower_bound'])

    def test_mismatched_ledger_does_not_mutate_partial_tail(self):
        self.ledger.write_bytes(b'{"event":"config","manifest_sha256":"other"}\n{partial')
        before = self.ledger.read_bytes()
        with self.assertRaisesRegex(ValueError, 'settings differ'):
            recovery.read_ledger(self.ledger, self.manifest, True)
        self.assertEqual(self.ledger.read_bytes(), before)

    def test_snapshot_reuses_rows_and_counts_original_plus_additional_usage(self):
        key = ('general-hybrid', TRAJECTORIES[0].conv_id)
        self.source['general-hybrid'][1][0]['usage'].update(model_calls=2, input_tokens=None)
        result = run_eval.evaluate(AllowAllAuditor(), TRAJECTORIES[0])
        result['usage']['model_calls'] = 4
        progress = recovery.snapshot(self.root, self.manifest, self.source, TRAJECTORIES,
                                     {key: {}}, {key: result})
        self.assertEqual(progress['pending_backend_trajectories'], 2)
        report = json.loads((self.root / 'general-hybrid/results.json').read_text())
        self.assertEqual(report['usage']['model_calls'], 6)
        self.assertIsNone(report['usage']['input_tokens'])
        self.assertEqual(report['failed_trajectories'], 1)  # truncation retained
        saved = [json.loads(l) for l in (self.root / 'allow-all/per_sample.jsonl').read_text().splitlines()][1:]
        self.assertEqual(saved, self.source['allow-all'][1])

    def test_prepare_makes_no_requests_and_does_not_publish_comparison(self):
        backend = Backend()
        result = self.cli(backend, '--prepare')
        self.assertEqual(result['pending_backend_trajectories'], 3)
        self.assertEqual(backend.calls, 0)
        self.assertFalse((self.root / 'recovery/comparison.md').exists())

    def test_live_only_audits_backend_failures_and_resume_makes_no_more_calls(self):
        backend = Backend()
        self.cli(backend, '--prepare')
        with patch.object(recovery, 'compare', return_value='matched recovery'):
            result = self.cli(backend, '--live', '--resume')
            self.cli(backend, '--live', '--resume')
        self.assertEqual(result['pending_backend_trajectories'], 0)
        self.assertEqual(backend.calls, 3)
        self.assertEqual(result['failed_trajectories_by_mode']['general-hybrid'], 1)

    def test_backend_error_pauses_all_modes_and_failed_attempt_is_terminal(self):
        # Exercise real paced transport, with no wait needed before first call.
        backend = Backend(error=TimeoutError())
        self.cli(backend, '--prepare')
        with patch.object(recovery, 'read_sources', return_value=self.source), \
                patch.object(recovery, 'validate'), \
                patch.object(recovery, 'load', return_value=TRAJECTORIES), \
                patch.object(recovery, 'LiteLLMBackend', return_value=backend), \
                contextlib.redirect_stdout(io.StringIO()):
            result = recovery.main(['--manifest', str(self.path), '--live', '--resume'])
        self.assertTrue(result['paused'])
        self.assertEqual(backend.calls, 1)
        self.assertEqual(result['pending_backend_trajectories'], 2)
        starts, results = recovery.read_ledger(self.root / 'recovery/attempts.jsonl', self.manifest, True)
        self.assertEqual(len(starts), 1)
        self.assertEqual(next(iter(results.values()))['status'], 'error')

    def test_environment_drift_stops_before_new_ledger_or_requests(self):
        backend = Backend()
        with patch.object(frozen, 'environment', return_value={'different': True}), self.assertRaises(SystemExit):
            self.cli(backend, '--live')
        self.assertEqual(backend.calls, 0)
        self.assertFalse((self.root / 'recovery/attempts.jsonl').exists())
