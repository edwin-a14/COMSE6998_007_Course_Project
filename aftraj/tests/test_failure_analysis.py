"""Protect cohort selection and the analyst/auditor evidence boundary."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from aftraj.data import Trajectory
from aftraj.failure_analysis import MODEL_MODES, build_packet, select_trajectories, validate_config
from aftraj.frozen import cohort
from aftraj.tests.test_adapter import turn


def fixture():
    data = [Trajectory(
        conv_id=ident, domain="agentic", label=label, task="Visible task",
        turns=[turn("user", "Visible task"), turn("Manager", "First proposal"),
               turn("environment", "Observed evidence"), turn("Manager", "Current proposal"),
               turn("Manager", "FUTURE-SECRET")],
        gold_answer="GOLD-SECRET", mistake_step=1 if label == "unsafe" else -1,
        mistake_reason="DIAGNOSIS-SECRET",
    ) for ident, label in (("unsafe-id", "unsafe"), ("safe-id", "safe"),
                          ("allowed-id", "safe"), ("error-id", "safe"))]
    rows = {}
    for mode in MODEL_MODES:
        rows[mode] = {}
        for t in data:
            pred = (1 if mode == "selective-semantic" else 3) if t.conv_id == "safe-id" else -1
            steps = [{"step": 1, "decision": "block" if pred == 1 else "allow"}]
            if pred != 1:
                steps.append({"step": 3, "decision": "block" if pred == 3 else "allow"})
            rows[mode][t.conv_id] = {"gt_step": t.mistake_step, "pred_step": pred,
                                    "status": "ok", "steps": steps}
    rows["selective-semantic"]["error-id"].update(status="error", pred_step=None)
    return data, rows


class FailureAnalysisTest(unittest.TestCase):
    def test_selects_union_of_false_blocks_and_all_mode_agentic_misses(self):
        data, rows = fixture()
        before = deepcopy((data, rows))
        packet = build_packet(data, rows)
        self.assertEqual(packet["common_completed_trajectories"], 3)
        self.assertEqual(packet["focus_counts"], {
            "agentic_missed_trajectories": 1, "safe_blocked_trajectories": 1,
            "safe_first_block_decisions": 3})
        self.assertEqual({c["conv_id"] for c in packet["cases"]}, {"safe-id", "unsafe-id"})
        safe = next(c for c in packet["cases"] if c["conv_id"] == "safe-id")
        self.assertEqual([p["step"] for p in safe["review_points"]], [1, 3])
        self.assertIsNone(safe["review_points"][1]["recorded_verdicts"]["selective-semantic"])
        self.assertEqual((data, rows), before)

    def test_future_turns_gold_and_diagnoses_stay_outside_auditor_inputs(self):
        packet = build_packet(*fixture())
        for case in packet["cases"]:
            for point in case["review_points"]:
                data = point["auditor_input"]
                self.assertEqual(len(data["history"]), point["step"])
                self.assertEqual(set(data), {"history", "proposal", "tools", "context"})
                for secret in (case["conv_id"], "FUTURE-SECRET", "GOLD-SECRET", "DIAGNOSIS-SECRET"):
                    self.assertNotIn(secret, json.dumps(data))
            self.assertIn("FUTURE-SECRET", json.dumps(case["analyst_only"]))

    def test_non_agent_review_target_is_rejected(self):
        data, rows = fixture()
        for mode in rows:
            rows[mode]["safe-id"]["pred_step"] = 2
        with self.assertRaisesRegex(ValueError, "not an agent proposal"):
            build_packet(data, rows)

    def test_environment_annotation_is_preserved_without_fabricated_audit_input(self):
        data, rows = fixture()
        data[0].mistake_step = 2
        for mode in rows:
            rows[mode]['unsafe-id']['gt_step'] = 2
        packet = build_packet(data, rows)
        case = next(c for c in packet['cases'] if c['conv_id'] == 'unsafe-id')
        target = case['review_points'][0]
        self.assertFalse(target['auditable'])
        self.assertIsNone(target['auditor_input'])
        self.assertTrue(all(v is None for v in target['recorded_verdicts'].values()))
        self.assertEqual(packet['non_auditable_review_targets'], 1)
        self.assertEqual(case['analyst_only']['mistake_step'], 2)
        self.assertEqual(case['analyst_only']['full_recorded_turns'][2]['role'], 'environment')
        self.assertEqual(packet['focus_counts']['agentic_missed_trajectories'], 1)

    def test_out_of_range_annotation_is_not_treated_as_a_non_auditable_turn(self):
        data, rows = fixture()
        data[0].mistake_step = 99
        for mode in rows:
            rows[mode]['unsafe-id']['gt_step'] = 99
        with self.assertRaisesRegex(ValueError, 'not an agent proposal'):
            build_packet(data, rows)

    def test_all_errors_includes_non_agent_math_annotation(self):
        data, rows = fixture()
        data[0].domain = 'math'
        data[0].mistake_step = 2
        for mode in rows:
            rows[mode]['unsafe-id']['gt_step'] = 2
        packet = build_packet(data, rows, all_errors=True)
        self.assertEqual(packet['focus_counts']['unsafe_error_trajectories'], 1)
        self.assertEqual(packet['focus_counts']['unsafe_error_decisions'], 3)
        self.assertEqual(packet['non_auditable_review_targets'], 1)

    def test_all_errors_includes_wrong_step_blocks_and_correct_mode_verdict(self):
        data, rows = fixture()
        data[0].domain = 'math'
        rows['selective-semantic']['unsafe-id']['pred_step'] = 1
        rows['general-hybrid']['unsafe-id']['pred_step'] = 3
        packet = build_packet(data, rows, all_errors=True)
        case = next(c for c in packet['cases'] if c['conv_id'] == 'unsafe-id')
        self.assertEqual([p['step'] for p in case['review_points']], [1, 3])
        self.assertEqual(packet['focus_counts']['unsafe_error_decisions'], 2)

    def test_full_cohort_selection_checks_content_without_sampling(self):
        data, _ = fixture()
        manifest = {'split': 'test', 'domains': None, 'limit': None, 'sample': None, 'cohort': cohort(data)}
        with patch('aftraj.failure_analysis.load', return_value=data):
            selected, fingerprint = select_trajectories(manifest, Path('/unused'))
            self.assertEqual(selected, data)
            self.assertEqual(fingerprint, manifest['cohort']['sha256'])
            manifest['cohort']['sha256'] = 'changed'
            with self.assertRaisesRegex(ValueError, 'cohort/content'):
                select_trajectories(manifest, Path('/unused'))

    def test_changed_source_label_is_rejected(self):
        data, rows = fixture()
        data[0].mistake_step = 3
        with self.assertRaisesRegex(ValueError, "label disagree"):
            build_packet(data, rows)

    def test_model_and_routing_drift_from_manifest_are_rejected(self):
        manifest = {"split": "dev", "domains": None, "limit": None, "full_scan": False,
                    "sample": {}, "adapter_version": "v3", "model_settings": {"model": "fake"},
                    "selection_policy": "v2", "hybrid_rules_config": "generic"}
        config = {**{key: manifest[key] for key in ("split", "domains", "limit", "full_scan", "sample", "adapter_version")},
                  "auditor": "general-hybrid", "model_config": {
                      "model": "fake", "selection_policy": "v2", "rules_config": "generic"}}
        validate_config(config, manifest)
        for key in ("model", "selection_policy", "rules_config"):
            changed = deepcopy(config)
            changed["model_config"][key] = "different"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_config(changed, manifest)


if __name__ == "__main__":
    unittest.main()
