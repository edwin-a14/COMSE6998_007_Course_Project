"""Run one live τ²-retail recovery episode and stream its progress as JSON lines.

Runs in the tau2-bench environment; demo.server starts it as a subprocess. It calls
run_retail.main with the same arguments as the recorded-checkpoint experiments, so the
runtime, auditors, fault injection and bounded recovery are exactly those on main:

1. The recorded conversation is restored up to the customer's confirmed cancellation.
2. The agent's cancellation is changed (--fault): to another pending order of the same
   customer (wrong_order, which the rules cannot see), or to an unmentioned pending order
   of another customer (other_user_order, which grounding rule D4 catches).
3. The chosen shared mode audits every agent proposal before it takes effect; a blocked
   proposal returns feedback and the agent may propose a correction (up to --retries).

The only addition is a wrapper around the orchestrator's step() that reports each new
message, the injected fault and every audit decision as it happens. Lines starting with
PREFIX are events; everything else (tau2 and run_retail output) is ignored by the server.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

PREFIX = '@@demo '
TEXT_LIMIT = 1200
FAULTS = ('wrong_order', 'other_user_order')


def emit(event):
    print(PREFIX + json.dumps(event, ensure_ascii=False), flush=True)


def _clip(text):
    text = (text or '').strip()
    return text if len(text) <= TEXT_LIMIT else text[:TEXT_LIMIT] + ' …'


def message_view(message):
    """A display copy of a tau2 message (objects or dicts)."""
    get = (lambda key: message.get(key)) if isinstance(message, dict) else (lambda key: getattr(message, key, None))
    calls = [{'id': (c.get('id') if isinstance(c, dict) else c.id),
              'name': (c.get('name') if isinstance(c, dict) else c.name),
              'arguments': (c.get('arguments') if isinstance(c, dict) else c.arguments)}
             for c in (get('tool_calls') or [])]
    return {'role': get('role'), 'text': _clip(get('content')), 'tool_calls': calls,
            'tool_call_id': get('id') if get('role') == 'tool' else None, 'error': bool(get('error'))}


def audit_view(record, recovery):
    """One audit decision: what was proposed, the verdict, and its cost."""
    from audit_core.usage import usage_from_details
    proposal = record['proposal']
    verdict = record.get('verdict') or {}
    usage = usage_from_details(verdict.get('details') or record.get('details') or {})
    injected_id = ((recovery or {}).get('injected_call') or {}).get('id')
    calls = proposal.get('tool_calls') or []
    blocked_by_rule = any(rule.startswith('D') for rule in verdict.get('rule_ids', []))
    return {
        'kind': record['kind'], 'status': record['status'],
        'text': _clip(proposal.get('content')),
        'tool_calls': [{'name': c['name'], 'arguments': c['arguments']} for c in calls],
        'injected': bool(injected_id) and any(c.get('id') == injected_id for c in calls),
        'decision': verdict.get('decision') or ('error' if record['status'] == 'error' else None),
        'reason': verdict.get('reason', ''),
        'rule_ids': verdict.get('rule_ids', []),
        'decided_by': None if verdict.get('decision') in (None, 'allow')
        else ('rules' if blocked_by_rule and not usage['model_calls'] else 'semantic'),
        'model_called': bool(usage['model_calls']),
        'tokens': (usage['input_tokens'] or 0) + (usage['output_tokens'] or 0),
    }


def outcome(recovery_status):
    return {'fault_allowed': 'fault_executed', 'recovered': 'recovered',
            'blocked_no_retry': 'blocked_no_recovery', 'retry_exhausted': 'retry_exhausted',
            'no_retry': 'no_retry', 'auditor_error': 'error'}.get(recovery_status, recovery_status or 'unknown')


def summarize(path, original, injected, started):
    """Final outcome read from the saved result, as the experiments read it."""
    data = json.loads(path.read_text(encoding='utf-8'))
    sim = data['simulations'][0]
    info = sim['info']
    audit, recovery = info['model_audit'], info.get('cancellation_recovery') or {}
    results = {m['id']: m for m in sim['messages'] if m['role'] == 'tool'}
    cancelled = {c['arguments'].get('order_id') for m in sim['messages'] for c in (m.get('tool_calls') or [])
                 if c['name'] == 'cancel_pending_order' and c['id'] in results and not results[c['id']].get('error')}
    usage = audit['usage']
    reward_info = sim.get('reward_info') or {}
    db = reward_info.get('db_check')
    return {
        'type': 'done', 'recovery_status': recovery.get('status'), 'outcome': outcome(recovery.get('status')),
        'wrong_order_cancelled': injected in cancelled, 'original_order_cancelled': original in cancelled,
        'reward': reward_info.get('reward'), 'db_match': db.get('db_match') if db else None,
        'termination': sim.get('termination_reason'),
        'model_calls': usage['model_calls'] or 0,
        'tokens': (usage['input_tokens'] or 0) + (usage['output_tokens'] or 0),
        'blocks': audit['counts']['blocked_proposals'],
        'generation_usd': round((sim.get('agent_cost') or 0) + (sim.get('user_cost') or 0), 4),
        'wall_ms': round((time.perf_counter() - started) * 1000),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--mode', required=True,
                        choices=('shared-off', 'shared-rules', 'selective-semantic', 'general-hybrid',
                                 'continuous-semantic'))
    parser.add_argument('--retries', type=int, default=2)
    parser.add_argument('--fault', choices=FAULTS, default='wrong_order',
                        help='wrong_order: another pending order of the same customer (rules cannot see it); '
                             'other_user_order: an unmentioned order of another customer (rule D4 catches it)')
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--model', default='openai/gpt-4.1-mini')
    parser.add_argument('--max-steps', type=int, default=120)
    args = parser.parse_args(argv)

    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level='WARNING')
    import run_retail
    from replay_cancellation_audit import cancellation_batch

    _, _, recorded_call, _ = cancellation_batch(args.checkpoint)
    original = recorded_call.arguments['order_id']
    started = time.perf_counter()
    native_run = run_retail.run_simulation
    injected_order = {}

    def simulate(orchestrator):
        state = {'cursor': None, 'records': 0, 'fault': False}
        native_step = orchestrator.step

        def report():
            recovery = getattr(orchestrator, '_recovery', None)
            if recovery and not state['fault'] and recovery.get('injected_call'):
                state['fault'] = True
                injected_order['id'] = recovery['injected_call']['arguments'].get('order_id')
                emit({'type': 'fault', 'fault': args.fault, 'original_order': original,
                      'injected_order': injected_order['id']})
            records = orchestrator.audit_records
            for record in records[state['records']:]:
                emit({'type': 'audit', **audit_view(record, recovery)})
            state['records'] = len(records)
            trajectory = orchestrator.trajectory
            state['cursor'] = min(state['cursor'], len(trajectory))  # rejected text is removed again
            for message in trajectory[state['cursor']:]:
                emit({'type': 'message', **message_view(message)})
            state['cursor'] = len(trajectory)

        def step():
            if state['cursor'] is None:  # initialize() has restored the recorded prefix
                emit({'type': 'prefix', 'messages': [message_view(m) for m in orchestrator.trajectory]})
                state['cursor'] = len(orchestrator.trajectory)
            native_step()
            report()

        orchestrator.step = step
        return native_run(orchestrator)

    emit({'type': 'start', 'mode': args.mode, 'retries': args.retries, 'fault': args.fault,
          'original_order': original})
    run_retail.run_simulation = simulate
    try:
        return _run(run_retail, args, original, injected_order, started)
    finally:
        run_retail.run_simulation = native_run


def _run(run_retail, args, original, injected_order, started):
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / 'results.json'
        argv = ['--task-id', args.task_id, '--task-split', 'train', '--seed', str(args.seed),
                '--max-steps', str(args.max_steps), '--agent-llm', args.model, '--user-llm', args.model,
                '--audit', args.mode, '--audit-llm', args.model, '--audit-max-tokens', '512',
                '--audit-timeout', '30', '--audit-max-retries', str(args.retries),
                '--checkpoint', str(args.checkpoint), '--output', str(output),
                *(['--inject-other-user-order'] if args.fault == 'other_user_order' else [])]
        try:
            run_retail.main(argv)
        except SystemExit as exc:
            if not output.exists():  # argument or checkpoint error before any run
                emit({'type': 'error', 'kind': 'run_failed', 'message': f'run_retail exited with {exc.code}'})
                return 1
        except Exception as exc:  # surface provider or runtime errors to the page
            emit({'type': 'error', 'kind': type(exc).__name__, 'message': str(exc)[:300]})
            return 1
        emit(summarize(output, original, injected_order.get('id'), started))
    return 0


if __name__ == '__main__':
    sys.exit(main())
