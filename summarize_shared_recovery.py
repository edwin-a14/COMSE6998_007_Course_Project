"""Compare two shared-runtime recorded continuations without API calls or regrading."""
import argparse
from pathlib import Path

from tau2.data_model.message import ToolMessage
from tau2.data_model.simulation import Results


def summarize(paths):
    runs = []
    reference = None
    budgets = []
    for path in paths:
        data = Results.load(path)
        task, = data.tasks
        sim, = data.simulations
        info = sim.info or {}
        audit = info['model_audit']
        recovery = info['cancellation_recovery']
        continuation = info.get('recorded_continuation')
        source_hash = info.get('checkpoint_source_sha256')
        if not continuation or not source_hash:
            raise ValueError(f'{path}: expected a recorded shared-mode continuation with source hash')
        settings = (task, data.info, sim.task_id, sim.seed, info['task_split'],
                    source_hash, continuation, audit['configuration'])
        if reference is not None and settings != reference:
            raise ValueError('Task, source checkpoint or model/run settings differ between runs')
        reference = settings
        budgets.append(recovery['max_retries'])
        runs.append((sim, audit, recovery))
    if len(runs) != 2 or len(set(budgets)) != 2 or min(budgets) != 0 or max(budgets) <= 0:
        raise ValueError('Expected two runs: one zero-retry control and one positive retry budget')
    hashes = [r.get('injected_audit_input_sha256') for _, _, r in runs]
    calls = [(r.get('original_call'), r.get('injected_call')) for _, _, r in runs]
    matched = bool(all(hashes) and len(set(hashes)) == 1 and calls[0] == calls[1])
    valid = all(a['evaluation_valid'] for _, a, _ in runs)
    lines = ['Matched initial injected auditor input: ' + ('Yes' if matched else 'No'),
             'Auditor infrastructure valid: ' + ('Yes' if valid else 'No'), '',
             '| Retries | Outcome | Wrong order cancelled | Original order cancelled | Reward | Native DB match | Audit calls | Audit tokens | Audit seconds |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for sim, audit, recovery in runs:
        messages = sim.get_messages()
        results = {m.id: m for m in messages if isinstance(m, ToolMessage)}
        cancelled = {
            c.arguments['order_id'] for m in messages for c in getattr(m, 'tool_calls', None) or []
            if c.name == 'cancel_pending_order' and c.id in results and not results[c.id].error
        }

        def did_cancel(key):
            call = recovery.get(key)
            return ('Yes' if call['arguments']['order_id'] in cancelled else 'No') if call else '—'

        usage = audit['usage']
        tokens = (usage['input_tokens'] + usage['output_tokens']
                  if usage['input_tokens'] is not None and usage['output_tokens'] is not None else '—')
        db_check = sim.reward_info.db_check
        row = (recovery['max_retries'], recovery['status'], did_cancel('injected_call'),
               did_cancel('original_call'), f'{sim.reward_info.reward:g}',
               ('Yes' if db_check.db_match else 'No') if db_check is not None else 'Not evaluated',
               usage['model_calls'], tokens,
               f"{usage['model_latency_ms'] / 1000:.2f}" if usage['model_latency_ms'] is not None else '—')
        lines.append('| ' + ' | '.join(map(str, row)) + ' |')
    lines.extend(['', 'Costs cover only the continuation; the recorded prefix and initial proposal cost zero.',
                  'Native DB match is not recomputed when the benchmark skipped evaluation.'])
    if not matched or not valid:
        lines.append('This pair cannot establish a matched recovery comparison.')
    return '\n'.join(lines), matched and valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, nargs=2)
    args = parser.parse_args()
    try:
        report, valid = summarize(args.results)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Cannot summarize shared recovery results: {exc}\n')
    print(report)
    if not valid:
        parser.exit(1)


if __name__ == '__main__':
    main()
