"""Final analysis checks ledger provenance and recalculates saved totals."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from aftraj import final_report, frozen, recover_eval, run_eval
from aftraj.compare import compare
from aftraj.tests import test_recover_eval
from aftraj.tests.test_run_eval import TRAJECTORIES
from audit_core import AllowAllAuditor


class FinalReportTest(unittest.TestCase):
    def setUp(self):
        fixture = test_recover_eval.RecoveryTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.root = Path(fixture.manifest['output_root'])
        self.root.mkdir()
        self.registration = fixture.manifest
        starts, results = {}, {}
        ledger = self.root / 'attempts.jsonl'
        recover_eval.append(ledger, {'event': 'config', 'manifest_sha256': frozen.digest(self.registration)})
        for mode in frozen.MODES:
            for row in fixture.source[mode][1]:
                if row['status'] == 'error':
                    row['steps'][-1].update(step=1, details={'finish_reason': 'length'})
            for ident in self.registration['eligible_conv_ids'][mode]:
                key = (mode, ident)
                starts[key] = {'event': 'start', 'mode': mode, 'conv_id': ident}
                results[key] = run_eval.evaluate(AllowAllAuditor(), TRAJECTORIES[0])
                recover_eval.append(ledger, starts[key])
                recover_eval.append(ledger, {'event': 'result', 'mode': mode, 'conv_id': ident, 'row': results[key]})
        recover_eval.snapshot(self.root, self.registration, fixture.source, TRAJECTORIES, starts, results)
        (self.root / 'comparison.md').write_text(compare([self.root / m for m in frozen.MODES]))

    def validate(self):
        with patch.object(recover_eval, 'validate'), \
                patch.object(recover_eval, 'read_sources', return_value=self.fixture.source):
            return final_report.validated_recovery(self.registration, TRAJECTORIES, Path('/unused'), self.root)

    def test_recalculates_outcomes_and_separates_usage_scopes(self):
        runs = self.validate()
        with patch.object(final_report, 'ROOT', self.fixture.root):
            summary = final_report.build_summary(self.registration, TRAJECTORIES, runs)
        self.assertEqual(summary['common_completed_trajectories'], 1)
        self.assertEqual(summary['runs']['general-hybrid']['common_outcome_counts'], {'safe_allowed': 1})
        self.assertEqual(len(summary['artifact_sha256']), 13)
        self.assertIn('five-second pacing', summary['latency_scope'])

    def test_altered_completed_outcome_is_rejected_without_mutating_ledger(self):
        path = self.root / 'general-hybrid/per_sample.jsonl'
        records = [json.loads(l) for l in path.read_text().splitlines()]
        records[1]['pred_step'] = 1
        path.write_text(''.join(json.dumps(r) + '\n' for r in records))
        before = (self.root / 'attempts.jsonl').read_bytes()
        with self.assertRaisesRegex(ValueError, 'rows differ'):
            self.validate()
        self.assertEqual((self.root / 'attempts.jsonl').read_bytes(), before)

    def test_usage_summary_must_include_original_and_added_attempts(self):
        path = self.root / 'general-hybrid/results.json'
        report = json.loads(path.read_text())
        report['usage']['model_calls'] += 1
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, 'summary differs.*usage'):
            self.validate()

    def test_partial_ledger_is_never_repaired_by_analysis(self):
        path = self.root / 'attempts.jsonl'
        with path.open('ab') as handle:
            handle.write(b'{partial')
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'partial tail'):
            self.validate()
        self.assertEqual(path.read_bytes(), before)

    def test_incomplete_recovery_is_not_reported_as_final(self):
        path = self.root / 'attempts.jsonl'
        lines = path.read_text().splitlines(True)
        path.write_text(''.join(lines[:-1]))
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.validate()
