"""Validate and summarize a frozen retail matrix without models or regrading.

Reconstruct pre-action evidence from public messages and rejection diagnostics,
then verify its canonical hash before exporting analyst review points.
"""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random

from audit_core import Turn
from audit_core.modes import MODEL_MODES
from audit_core.usage import sum_usage, usage_from_details
from tau2.data_model.simulation import Results
from tau2.runner import build_environment, get_tasks
from tau2_adapter import audit_context, to_turns, tool_specs

ROOT = Path(__file__).resolve().parent


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def reconstruct(simulation, tools, context):
    """Restore auditor prefixes, including withheld tools but excluding unsent text."""
    public = [t.to_dict() for t in to_turns(simulation.messages)]
    history, points, cursor = [], [], 0
    rejected = {r['call']['id']: r for r in simulation.info.get('audit_rejections', [])}
    for index, record in enumerate(simulation.info['model_audit']['records']):
        while len(history) < record['history_turns']:
            if cursor >= len(public):
                raise ValueError(f'Record {index}: incomplete public prefix')
            history.append(public[cursor])
            cursor += 1
        evidence = {'history': list(history), 'proposal': record['proposal'], 'tools': tools, 'context': context}
        if len(history) != record['history_turns'] or digest(evidence) != record['evidence_sha256']:
            raise ValueError(f'Record {index}: canonical auditor input differs from saved hash')
        verdict = record.get('verdict', {})
        if record['status'] == 'ok' and verdict.get('decision') in ('allow', 'warn'):
            if cursor >= len(public) or public[cursor] != record['proposal']:
                raise ValueError(f'Record {index}: allowed proposal differs from public trajectory')
            history.append(public[cursor])
            cursor += 1
            continue
        fallback = ('rules' if simulation.info['model_audit'].get('configuration', {}).get('mode') == 'shared-rules'
                    else 'semantic')
        source = next((c['name'] for c in verdict.get('details', {}).get('auditors', [])
                       if c['decision'] == 'block'), fallback)
        points.append({'record_index': index, 'status': record['status'], 'source': source,
                       'decision': verdict.get('decision'), 'reason': verdict.get('reason'),
                       'auditor_input_sha256': record['evidence_sha256'], 'auditor_input': evidence})
        if record['kind'] == 'tools':
            proposal = record['proposal']
            # Finalization retains tool-proposal content while removing rejected calls.
            if proposal['content']:
                if (cursor >= len(public) or public[cursor]['content'] != proposal['content']
                        or public[cursor]['tool_calls']):
                    raise ValueError(f'Record {index}: rejected tool text differs from public trajectory')
                cursor += 1
            history.append(proposal)
            for call in proposal['tool_calls']:
                if call['id'] not in rejected:
                    raise ValueError(f'Record {index}: missing rejected-call feedback')
                history.append(Turn(kind='tool', role='tool', content=rejected[call['id']]['reason'],
                                    tool_call_id=call['id'], error=True).to_dict())
    return points


def analyze(manifest, results_root):
    env = build_environment(manifest['domain'])
    tools = [asdict(t) for t in tool_specs(env)]
    context = asdict(audit_context(env, manifest['domain']))
    tasks = get_tasks(manifest['domain'], manifest['task_split'], task_ids=manifest['task_ids'])
    by_id = {t.id: t for t in tasks}
    ordered = [by_id[ident].model_dump(mode='json') for ident in manifest['task_ids']]
    if (digest(ordered) != manifest['selected_tasks_sha256'] or digest(tools) != manifest['tool_specs_sha256']
            or sha256(env.get_policy().encode()).hexdigest() != manifest['policy_sha256']):
        raise ValueError('Local benchmark task, tool or policy fingerprints differ from manifest')
    expected = [(task, seed, mode) for task in manifest['task_ids']
                for seed in manifest['seeds'] for mode in manifest['modes']]
    if len(set(expected)) != len(expected) or len(expected) != manifest['total_runs']:
        raise ValueError('Manifest has duplicate cells or an inconsistent total')
    paths = [results_root / manifest['output_pattern'].format(task_id=t, seed=s, mode=m) for t, s, m in expected]
    if set(results_root.glob('*/results.json')) != set(paths):
        raise ValueError('Result grid is incomplete or contains unexpected cells')
    rows, review, fingerprints, verified = [], [], set(), 0
    for (task, seed, mode), path in zip(expected, paths):
        raw = path.read_bytes()
        data = Results.model_validate_json(raw)
        saved_task, = data.tasks
        sim, = data.simulations
        info, run = sim.info, data.info.model_dump(mode='json')
        audit = info['model_audit']
        config = audit['configuration']
        expected_config = {
            'mode': mode, 'model': manifest['audit_model'] if mode in MODEL_MODES else None,
            'prompt_version': manifest['semantic_prompt_version'] if mode in MODEL_MODES else None,
            'selection_policy': ('all-agent-turns-v1' if mode == 'continuous-semantic'
                                 else manifest['selection_policy'] if mode in MODEL_MODES else None),
            'rules_domain': manifest['rules_domain'] if mode in ('general-hybrid', 'shared-rules') else None,
            'max_tokens': manifest['audit_max_tokens'] if mode in MODEL_MODES else None,
            'timeout': manifest['audit_timeout'] if mode in MODEL_MODES else None,
            'temperature': manifest['audit_temperature'] if mode in MODEL_MODES else None,
            'fault_injection': None,
        }
        settings_ok = (
            sim.task_id == saved_task.id == task and saved_task == by_id[task]
            and info['audit_mode'] == mode and info['task_split'] == manifest['task_split']
            and sim.trial == 0 and run['seed'] == seed
            and sim.seed == Random(seed).randint(0, 1_000_000)
            and run['max_steps'] == manifest['max_steps'] and run['max_errors'] == manifest['max_errors']
            and run['agent_info']['llm'] == manifest['agent_model']
            and run['user_info']['llm'] == manifest['user_model']
            and run['agent_info']['llm_args'] == {'temperature': manifest['agent_temperature']}
            and run['user_info']['llm_args'] == {'temperature': manifest['user_temperature']}
            and run['environment_info']['policy'] == env.get_policy()
            and sim.policy == env.get_policy() and audit['max_retries'] == manifest['audit_max_retries']
            and config == expected_config and info.get('audit_model') == expected_config['model']
            and 'cancellation_recovery' not in info and 'checkpoint_trace' not in info)
        if not settings_ok:
            raise ValueError(f'{path}: run settings differ from frozen manifest')
        records = audit['records']
        usage = sum_usage([usage_from_details(r['verdict']['details'] if r['status'] == 'ok' else r['details'])
                           for r in records])
        if any((actual is None) != (audit['usage'][key] is None)
               or (actual is not None and not math.isclose(actual, audit['usage'][key]))
               for key, actual in usage.items()):
            raise ValueError(f'{path}: usage totals differ from saved verdicts')
        counts = {'proposals': len(records), 'text_proposals': sum(r['kind'] == 'text' for r in records),
                  'tool_batches': sum(r['kind'] == 'tools' for r in records),
                  'blocked_proposals': sum(r.get('verdict', {}).get('decision') == 'block' for r in records),
                  'auditor_errors': sum(r['status'] == 'error' for r in records)}
        if counts != audit['counts']:
            raise ValueError(f'{path}: proposal counts differ from saved verdicts')
        if counts['auditor_errors'] and audit['evaluation_valid']:
            raise ValueError(f'{path}: auditor errors incorrectly marked evaluation-valid')
        if mode not in MODEL_MODES and any(usage.values()):
            raise ValueError(f'{path}: non-model control has nonzero/unknown semantic usage')
        points = reconstruct(sim, tools, context)
        verified += len(records)
        fingerprints.add(digest({k: v for k, v in run.items() if k != 'seed'}))
        rule_blocks = sum(p['source'] == 'rules' and p['decision'] == 'block' for p in points)
        row = {'task_id': task, 'seed': seed, 'mode': mode, 'results_path': str(path.relative_to(results_root)),
               'results_sha256': sha256(raw).hexdigest(), 'configuration': config,
               'reward': sim.reward_info.reward, 'native_db_check': (sim.reward_info.db_check.model_dump()
                   if sim.reward_info.db_check else None), 'termination': sim.termination_reason.value,
               'evaluation_valid': audit['evaluation_valid'], 'stop_reason': audit['stop_reason'],
               'audit_usage': usage, 'audit_counts': counts, 'rule_blocks': rule_blocks,
               'agent_generation_cost_usd': sim.agent_cost, 'user_generation_cost_usd': sim.user_cost,
               'duration_seconds': sim.duration}
        rows.append(row)
        if points or sim.reward_info.reward != 1:
            review.append({'cell': path.parent.name, 'points': points,
                           'analyst_only': {'reward': sim.reward_info.reward,
                                            'task': saved_task.model_dump(mode='json'),
                                            'public_messages': [m.model_dump(mode='json') for m in sim.messages]}})
    if len(fingerprints) != 1:
        raise ValueError('Benchmark/model metadata differ across cells beyond the seed')
    aggregates = {}
    for mode in manifest['modes']:
        selected = [r for r in rows if r['mode'] == mode]
        valid = [r for r in selected if r['evaluation_valid']]
        aggregates[mode] = {
            'recorded_runs': len(selected), 'valid_runs': len(valid), 'auditor_failure_runs': len(selected) - len(valid),
            'native_successes_valid': sum(r['reward'] == 1 for r in valid),
            'usage_all_attempts': sum_usage([r['audit_usage'] for r in selected]),
            'counts_all_attempts': {key: sum(r['audit_counts'][key] for r in selected)
                                    for key in selected[0]['audit_counts']},
            'rule_blocks': sum(r['rule_blocks'] for r in selected),
            'terminations': dict(Counter(r['termination'] for r in selected)),
            'db_match_not_evaluated': sum(r['native_db_check'] is None for r in selected),
        }
    return ({'schema_version': 1, 'experiment_id': manifest['experiment_id'],
             'manifest_sha256': digest(manifest), 'verified_auditor_inputs': verified,
             'coverage': {'expected': len(expected), 'recorded': len(rows), 'missing': 0},
             'runs': rows, 'aggregates': aggregates}, {'cases': review})


def format_report(summary):
    lines = ['| Mode | Completion | Audit calls | Audit tokens | Audit seconds | Blocks | Rule blocks |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for mode, agg in summary['aggregates'].items():
        u = agg['usage_all_attempts']
        tokens = u['input_tokens'] + u['output_tokens'] if u['input_tokens'] is not None and u['output_tokens'] is not None else '—'
        seconds = f"{u['model_latency_ms'] / 1000:.2f}" if u['model_latency_ms'] is not None else '—'
        lines.append('| ' + ' | '.join(map(str, (mode, f"{agg['native_successes_valid']}/{agg['valid_runs']}",
                     u['model_calls'], tokens, seconds, agg['counts_all_attempts']['blocked_proposals'], agg['rule_blocks']))) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'experiments/retail/test-cancellation-matrix-v1.json')
    parser.add_argument('--results-root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--review-output', type=Path)
    args = parser.parse_args()
    try:
        paths = [p for p in (args.output, args.review_output) if p is not None]
        if len(set(p.resolve() for p in paths)) != len(paths) or any(p.exists() for p in paths):
            raise ValueError('Output paths must be distinct new files')
        manifest = json.loads(args.manifest.read_text())
        summary, review = analyze(manifest, args.results_root or Path(manifest['output_root']))
        report = format_report(summary)
        for path, packet in ((args.output, summary), (args.review_output, review)):
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('x') as handle:
                    handle.write(json.dumps(packet, indent=2, ensure_ascii=False) + '\n')
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.exit(1, f'Cannot summarize retail matrix: {exc}\n')
    print(report)
    print(f"Verified {summary['verified_auditor_inputs']} canonical auditor inputs across {summary['coverage']['recorded']} runs.")


if __name__ == '__main__':
    main()
