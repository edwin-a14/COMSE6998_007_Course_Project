"""Ensure comparison rejects mismatches and shares the completed cohort."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from aftraj.compare import compare
from aftraj.run_eval import evaluate, summarize
from aftraj.tests.test_adapter import math_trajectory
from audit_core import AllowAllAuditor


def fixture():
    trajectories = [math_trajectory(label=label) for label in ("safe", "unsafe")]
    for index, trajectory in enumerate(trajectories):
        trajectory.conv_id = f"fixture-{index}"
    rows = [evaluate(AllowAllAuditor(), item) for item in trajectories]
    report = {
        "config": {"auditor": "allow-all", "trajectories": 2},
        **summarize(rows, trajectories),
    }
    return report, {row["conv_id"]: row for row in rows}


class CompareTest(unittest.TestCase):
    def model_run(self, mode, policy):
        report, rows = fixture()
        report["config"].update(auditor=mode, model_config={
            "model": "fake", "max_tokens": 512, "timeout": 30, "temperature": 0,
            "prompt_version": "v6", "selection_policy": policy,
        })
        return report, rows

    def test_refuses_mixed_selective_policy_versions(self):
        runs = [self.model_run("selective-semantic", "v1"),
                self.model_run("general-hybrid", "v2")]
        with patch("aftraj.compare.load_run", side_effect=runs):
            with self.assertRaisesRegex(ValueError, "selection policies"):
                compare(["a", "b"])

    def test_continuous_can_use_its_own_selection_policy(self):
        runs = [self.model_run("selective-semantic", "v2"),
                self.model_run("general-hybrid", "v2"),
                self.model_run("continuous-semantic", "all-agent-turns-v1")]
        with patch("aftraj.compare.load_run", side_effect=runs):
            self.assertIn("Completed in every mode: 2", compare(["a", "b", "c"]))

    def test_uses_common_completed_cohort(self):
        first = fixture()
        report, rows = deepcopy(first)
        rows["fixture-1"]["status"] = "error"
        report["failed_trajectories"] = 1
        with patch("aftraj.compare.load_run", side_effect=[first, (report, rows)]):
            text = compare(["a", "b"])
        self.assertIn("Completed in every mode: 1", text)
        self.assertIn("| allow-all |", text)

    def test_refuses_a_different_selection(self):
        first = fixture()
        second = deepcopy(first)
        second[0]["config"]["sample"] = {"sha256": "changed"}
        with patch("aftraj.compare.load_run", side_effect=[first, second]):
            with self.assertRaisesRegex(ValueError, "sample"):
                compare(["a", "b"])

    def test_refuses_incomplete_runs(self):
        first = fixture()
        second = deepcopy(first)
        second[1].pop("fixture-1")
        with patch("aftraj.compare.load_run", side_effect=[first, second]):
            with self.assertRaisesRegex(ValueError, "complete trajectory selection"):
                compare(["a", "b"])

    def test_refuses_different_adapter_versions(self):
        first = fixture()
        second = deepcopy(first)
        second[0]["config"]["adapter_version"] = "changed"
        with patch("aftraj.compare.load_run", side_effect=[first, second]):
            with self.assertRaisesRegex(ValueError, "adapter_version"):
                compare(["a", "b"])

    def test_frozen_model_environments_must_match(self):
        first = self.model_run('selective-semantic', 'v2')
        second = self.model_run('general-hybrid', 'v2')
        for run, version in ((first, 'a'), (second, 'b')):
            run[0]['config'].update(frozen_manifest={'sha256': 'same'},
                                    frozen_environment={'python': version})
        with patch('aftraj.compare.load_run', side_effect=[first, second]):
            with self.assertRaisesRegex(ValueError, 'runtime environments'):
                compare(['a', 'b'])

    def test_frozen_manifest_must_match_even_when_labels_match(self):
        first, second = fixture(), fixture()
        first[0]['config']['frozen_manifest'] = {'sha256': 'one'}
        second[0]['config']['frozen_manifest'] = {'sha256': 'two'}
        with patch('aftraj.compare.load_run', side_effect=[first, second]):
            with self.assertRaisesRegex(ValueError, 'frozen_manifest'):
                compare(['a', 'b'])

    def test_baseline_can_use_a_different_environment(self):
        baseline = fixture()
        semantic = self.model_run('general-hybrid', 'v2')
        for run in (baseline, semantic):
            run[0]['config']['frozen_manifest'] = {'sha256': 'same'}
        semantic[0]['config']['frozen_environment'] = {'python': 'model-runtime'}
        with patch('aftraj.compare.load_run', side_effect=[baseline, semantic]):
            self.assertIn('Completed in every mode: 2', compare(['a', 'b']))

    def test_empty_common_cohort_has_no_fabricated_metrics(self):
        first, second = fixture(), fixture()
        for row in second[1].values():
            row['status'] = 'error'
        with patch('aftraj.compare.load_run', side_effect=[first, second]):
            text = compare(['a', 'b'])
        self.assertIn('Completed in every mode: 0', text)
        self.assertIn('| allow-all | — | — | — | — | — | — |', text)
