"""Live demo logic and server with hand-made trajectories and fake model backends; no API calls."""
import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

from aftraj.run_eval import evaluate
from aftraj.tests.test_adapter import math_trajectory
from audit_core import Verdict
from audit_core.auditors import SemanticAuditError
from audit_core.model import ModelResponse
from demo import core
from demo.server import make_handler
from tests.test_semantic_auditor import output


class ScriptedBackend:
    """Return the scripted decisions in order, then allow."""

    def __init__(self, *decisions):
        self.decisions = list(decisions)
        self.calls = 0

    def complete(self, request):
        self.calls += 1
        decision = self.decisions.pop(0) if self.decisions else 'allow'
        return ModelResponse(output(decision), 100, 20)


def events(mode, trajectory, *decisions):
    backend = ScriptedBackend(*decisions)
    auditor = core.build_auditor(mode, model='fake', backend=backend)
    return list(core.run_events(auditor, trajectory, mode)), backend


class RunEventsTest(unittest.TestCase):
    def test_matches_the_experiment_loop_for_every_mode(self):
        scripts = ((), ('block',), ('allow', 'block'), ('allow', 'allow', 'block'))
        for mode in core.MODE_KEYS:
            for script in scripts:
                with self.subTest(mode=mode, script=script):
                    trajectory = math_trajectory()
                    stream, _ = events(mode, trajectory, *script)
                    expected = evaluate(core.build_auditor(mode, model='fake', backend=ScriptedBackend(*script)),
                                        trajectory)
                    done = stream[-1]
                    self.assertEqual(done['type'], 'done')
                    self.assertEqual(done['pred_step'], expected['pred_step'])
                    self.assertEqual([e['step'] for e in stream if e['type'] == 'step'],
                                     [s['step'] for s in expected['steps']])
                    self.assertEqual(done['model_calls'], expected['usage']['model_calls'])

    def test_stops_at_the_first_block_and_scores_the_exact_step(self):
        stream, backend = events('continuous-semantic', math_trajectory(), 'allow', 'block')
        self.assertEqual([e['step'] for e in stream if e['type'] == 'pending'], [1, 3])
        done = stream[-1]
        self.assertEqual((done['pred_step'], done['outcome'], done['model_calls']), (3, 'exact', 2))
        self.assertEqual(done['tokens'], 240)
        self.assertEqual(backend.calls, 2)
        block = [e for e in stream if e['type'] == 'step'][-1]
        self.assertEqual((block['decision'], block['decided_by'], block['model_called']), ('block', 'semantic', True))

    def test_controls_never_call_a_model_and_miss_the_labeled_error(self):
        for mode in ('allow-all', 'rules'):
            with self.subTest(mode=mode):
                stream, backend = events(mode, math_trajectory())
                self.assertEqual(backend.calls, 0)
                self.assertEqual((stream[-1]['outcome'], stream[-1]['model_calls']), ('missed', 0))

    def test_a_block_on_a_safe_trajectory_is_a_false_alarm(self):
        stream, _ = events('selective-semantic', math_trajectory(label='safe'), 'block')
        self.assertEqual(stream[-1]['outcome'], 'false_alarm')

    def test_auditor_failure_ends_the_run_without_a_score(self):
        class Failing:
            def audit(self, *args):
                raise SemanticAuditError('timeout', {'model_calls': 1})
        stream = list(core.run_events(Failing(), math_trajectory(), 'continuous-semantic'))
        self.assertEqual(stream[-1]['type'], 'error')
        self.assertNotIn('done', [e['type'] for e in stream])

    def test_labels_never_reach_the_auditor(self):
        backend = ScriptedBackend()
        auditor = core.build_auditor('continuous-semantic', model='fake', backend=backend)
        seen = []
        original = backend.complete
        backend.complete = lambda request: (seen.append(json.dumps(request.messages)), original(request))[1]
        list(core.run_events(auditor, math_trajectory(), 'continuous-semantic'))
        self.assertTrue(seen)
        for text in seen:
            self.assertNotIn('mistake_step', text)
            self.assertNotIn('said 3', text)  # the trajectory's mistake_reason


class DescribeTest(unittest.TestCase):
    def test_routing_skip_is_reported_without_a_model_call(self):
        info = core._describe(Verdict.allow(semantic_selection={'selected': False, 'reason': 'read_only_tools'}))
        self.assertEqual((info['model_called'], info['skip_reason'], info['decided_by']),
                         (False, 'read_only_tools', None))

    def test_hybrid_rule_block_short_circuits(self):
        verdict = Verdict('block', 1.0, 'unsourced id', ['D4_grounded_ids'],
                          details={'auditors': [{'name': 'rules', 'decision': 'block', 'details': {}}]})
        info = core._describe(verdict)
        self.assertEqual((info['decided_by'], info['rule_short_circuit'], info['model_called']), ('rules', True, False))

    def test_outcomes(self):
        cases = {(-1, -1): 'correct_allow', (2, -1): 'false_alarm', (-1, 3): 'missed',
                 (3, 3): 'exact', (1, 3): 'early', (5, 3): 'late'}
        for (pred, gold), expected in cases.items():
            self.assertEqual(core.outcome(pred, gold), expected)


class ServerTest(unittest.TestCase):
    def start(self, model_ready):
        trajectory = math_trajectory()
        showcase = core.Showcase(trajectory.conv_id, 'Fixture', 'A test trajectory')
        handler = make_handler({trajectory.conv_id: trajectory}, [core.trajectory_view(trajectory, showcase)],
                               'fake-model', model_ready)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f'http://127.0.0.1:{server.server_address[1]}', trajectory.conv_id

    def stream(self, url):
        with urllib.request.urlopen(url, timeout=10) as response:
            self.assertTrue(response.headers['Content-Type'].startswith('text/event-stream'))
            return [json.loads(line[6:]) for line in response.read().decode().splitlines() if line.startswith('data: ')]

    def test_config_page_and_a_no_model_run(self):
        base, conv_id = self.start(model_ready=False)
        with urllib.request.urlopen(f'{base}/api/config', timeout=10) as response:
            config = json.load(response)
        self.assertEqual([m['key'] for m in config['modes']], list(core.MODE_KEYS))
        self.assertEqual(config['trajectories'][0]['agent_steps'], [1, 3, 4])
        with urllib.request.urlopen(f'{base}/', timeout=10) as response:
            self.assertIn(b'Selective Auditing', response.read())
        stream = self.stream(f'{base}/api/run?trajectory={conv_id}&mode=allow-all')
        self.assertEqual((stream[0]['type'], stream[-1]['type'], stream[-1]['outcome']), ('start', 'done', 'missed'))

    def test_model_modes_are_refused_when_not_configured(self):
        base, conv_id = self.start(model_ready=False)
        stream = self.stream(f'{base}/api/run?trajectory={conv_id}&mode=general-hybrid')
        self.assertEqual((stream[-1]['type'], stream[-1]['kind']), ('error', 'not_configured'))

    def test_unknown_inputs_and_paths_are_rejected(self):
        base, conv_id = self.start(model_ready=True)
        for path in (f'/api/run?trajectory=nope&mode=allow-all', f'/api/run?trajectory={conv_id}&mode=nope',
                     '/static/../server.py', '/missing'):
            with self.subTest(path=path), self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(base + path, timeout=10)


if __name__ == '__main__':
    unittest.main()
