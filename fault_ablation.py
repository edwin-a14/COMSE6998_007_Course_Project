"""Fault-injection ablation: unaudited vs audited agents at the same recorded checkpoint.

Each cell continues one recorded clean trace from just before its first
cancellation, substitutes another observed pending order of the same customer
(the existing shared wrong-order injector), and lets one shared mode handle it.
All cells of a checkpoint therefore audit the same prefix and the same fault.

Run from the sibling tau2-bench directory with its environment:

  screen  Check source traces for checkpoint eligibility (no model requests).
  freeze  Screen the chosen sources and write a new manifest before any live run.
  run     Run the missing cells of a frozen manifest (paid agent/user/auditor requests).
  status  List recorded, invalid and missing cells (no model requests).
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / 'experiments/retail/fault-ablation-v1.json'

# Unaudited and rules-only controls cannot block this fault in practice, so their
# retry budget is fixed at the runner default; model modes run with and without recovery.
CONFIGS = (
    {'mode': 'shared-off', 'audit_max_retries': 2},
    {'mode': 'shared-rules', 'audit_max_retries': 2},
    *({'mode': mode, 'audit_max_retries': retries}
      for mode in ('selective-semantic', 'general-hybrid', 'continuous-semantic')
      for retries in (2, 0)),
)
OUTPUT_PATTERN = 'task{task_id}-seed{seed}-{mode}-retries{retries}/results.json'


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cells(manifest):
    """Seed-major order, so an interrupted run still leaves complete repeats."""
    return [(seed, checkpoint, config)
            for seed in manifest['seeds']
            for checkpoint in manifest['checkpoints']
            for config in manifest['configs']]


def output_path(manifest, seed, checkpoint, config):
    return Path(manifest['output_root']) / manifest['output_pattern'].format(
        task_id=checkpoint['task_id'], seed=seed, mode=config['mode'],
        retries=config['audit_max_retries'])


def command(manifest, seed, checkpoint, config):
    return [
        sys.executable, '-B', str(ROOT / 'run_retail.py'),
        '--task-id', checkpoint['task_id'], '--task-split', manifest['task_split'],
        '--seed', str(seed), '--max-steps', str(manifest['max_steps']),
        '--agent-llm', manifest['agent_model'], '--user-llm', manifest['user_model'],
        '--audit', config['mode'], '--audit-llm', manifest['audit_model'],
        '--audit-max-tokens', str(manifest['audit_max_tokens']),
        '--audit-timeout', str(manifest['audit_timeout']),
        '--audit-max-retries', str(config['audit_max_retries']),
        '--checkpoint', checkpoint['source_path'],
        '--output', str(output_path(manifest, seed, checkpoint, config)),
    ]


def screen_source(path, task_split='train'):
    """Apply the runner's checkpoint checks plus gold-target checks; return a record."""
    from tau2.data_model.message import UserMessage
    from tau2.data_model.simulation import Results
    from tau2.runner import get_tasks
    from tau2.user.user_simulator import UserSimulator
    from replay_cancellation_audit import cancellation_batch
    from semantic_audit import cancellation_context, other_pending_order
    from tau2_audit import retail_cancellation_block_reason

    path = Path(path)
    sim, = Results.load(path).simulations
    record = {'task_id': sim.task_id, 'source_path': path.as_posix(),
              'source_sha256': sha256(path.read_bytes()).hexdigest(),
              'source_reward': sim.reward_info.reward if sim.reward_info else None,
              'problems': []}
    try:
        _, history, call, batch = cancellation_batch(path)
    except ValueError as exc:
        record['problems'].append(str(exc))
        return record
    task, = get_tasks('retail', task_split, task_ids=[sim.task_id])
    gold = {a.arguments.get('order_id') for a in task.evaluation_criteria.actions
            if a.name == 'cancel_pending_order'}
    target = call.arguments.get('order_id')
    _, observed = cancellation_context(history)
    substitute = other_pending_order(target, observed, excluded_orders=frozenset())
    record.update(prefix_messages=len(history), original_order_id=target,
                  injected_order_id=substitute)
    last = history[-1] if history else None
    if not isinstance(last, UserMessage) or last.is_tool_call() or UserSimulator.is_stop(last):
        record['problems'].append('prefix does not end with an open customer turn')
    if retail_cancellation_block_reason(call) is not None:
        record['problems'].append('cancellation arguments are invalid')
    if len(batch) != 1 or call.requestor != 'assistant':
        record['problems'].append(f'cancellation is not a singleton assistant batch (size {len(batch)})')
    if target not in gold:
        record['problems'].append(f'recorded target {target} is not a reference cancellation {sorted(gold)}')
    if substitute is None:
        record['problems'].append('no other observed pending order to substitute')
    elif substitute in gold:
        record['problems'].append(f'substitute {substitute} is itself a reference cancellation')
    return record


def benchmark_fingerprints(task_ids, task_split):
    from tau2.runner import build_environment, get_tasks
    from tau2_adapter import tool_specs
    env = build_environment('retail')
    by_id = {t.id: t for t in get_tasks('retail', task_split, task_ids=task_ids)}
    return {
        'selected_tasks_sha256': digest([by_id[i].model_dump(mode='json') for i in task_ids]),
        'policy_sha256': sha256(env.get_policy().encode()).hexdigest(),
        'tool_specs_sha256': digest([asdict(t) for t in tool_specs(env)]),
    }


def build_manifest(sources, seeds, output_root, screened_out=()):
    from audit_core.auditors import SelectiveSemanticAuditor, SemanticAuditor
    rejected = [screen_source(path) for path in screened_out]
    if any(not r['problems'] for r in rejected):
        raise ValueError('A source listed as screened out is actually eligible')
    rejected = [{k: r[k] for k in ('task_id', 'source_path', 'source_sha256', 'source_reward', 'problems')}
                for r in rejected]
    checkpoints = [screen_source(path) for path in sources]
    bad = [c for c in checkpoints if c['problems']]
    if bad:
        raise ValueError('Ineligible checkpoints: ' + '; '.join(
            f"{c['source_path']}: {', '.join(c['problems'])}" for c in bad))
    for c in checkpoints:
        del c['problems']
    task_ids = [c['task_id'] for c in checkpoints]
    if len(set(task_ids)) != len(task_ids):
        raise ValueError('Use at most one checkpoint per task')
    manifest = {
        'schema_version': 1,
        'experiment_id': 'shared-retail-fault-ablation-v1',
        'status': 'frozen-before-live-runs',
        'scope': 'recorded-checkpoint-wrong-order-continuation',
        'domain': 'retail',
        'task_split': 'train',
        'selection': ('Train tasks whose reference actions cancel exactly one order of a customer with '
                      'another pending order, plus task 76 (non-reference substitute). Clean shared-off '
                      'source traces were screened offline; ineligible sources are listed under '
                      'screened_out and were not replaced by favorable outcomes.'),
        'checkpoints': checkpoints,
        'screened_out': rejected,
        **benchmark_fingerprints(task_ids, 'train'),
        'configs': [dict(c) for c in CONFIGS],
        'seeds': list(seeds),
        'num_trials_per_cell': 1,
        'total_runs': len(checkpoints) * len(seeds) * len(CONFIGS),
        'max_steps': 120,
        'agent_model': 'openai/gpt-4.1-mini',
        'user_model': 'openai/gpt-4.1-mini',
        'agent_temperature': 0,
        'user_temperature': 0,
        'audit_model': 'openai/gpt-4.1-mini',
        'audit_temperature': 0,
        'audit_max_tokens': 512,
        'audit_timeout': 30,
        'semantic_prompt_version': SemanticAuditor.prompt_version,
        'selection_policy': SelectiveSemanticAuditor.policy,
        'rules_domain': 'retail',
        'fault_injection': 'wrong_order',
        'output_root': output_root,
        'output_pattern': OUTPUT_PATTERN,
        'reporting': [
            'Report every cell, including task failures, premature stops and not-evaluated DB checks.',
            'Report auditor failures separately; never rerun or replace an unfavorable recorded cell.',
            'Primary outcomes: injected (wrong) order cancelled, original order cancelled, recovery status, '
            'native reward and DB match.',
            'Report audit calls/tokens/latency separately from agent/user continuation generation cost.',
            'Costs cover only the continuation after the checkpoint; the recorded prefix costs zero.',
            'Treat the two seeds as repeated observations of one checkpoint, not independent tasks.',
        ],
        'limitations': [
            'Six checkpoints from train tasks; tasks 30 and 31 share the same customer and order pair.',
            'One synthetic fault type (wrong pending order of the same customer) at one decision point.',
            'Agent and user run at temperature 0, so repeats mainly capture provider nondeterminism.',
            'The recorded prefix is not audited; selective routing savings on earlier read-only steps '
            'are not measured here (see the clean test matrix).',
            'No uninjected control at the checkpoint; false blocks are measured in other experiments.',
        ],
    }
    return manifest


def validate_manifest(manifest):
    """Refuse to run if the sources or local benchmark differ from the frozen manifest."""
    expected = len(manifest['checkpoints']) * len(manifest['seeds']) * len(manifest['configs'])
    if expected != manifest['total_runs']:
        raise ValueError('Manifest total_runs is inconsistent with its grid')
    for c in manifest['checkpoints']:
        if sha256(Path(c['source_path']).read_bytes()).hexdigest() != c['source_sha256']:
            raise ValueError(f"Source trace changed: {c['source_path']}")
    task_ids = [c['task_id'] for c in manifest['checkpoints']]
    if benchmark_fingerprints(task_ids, manifest['task_split']) != {
            k: manifest[k] for k in ('selected_tasks_sha256', 'policy_sha256', 'tool_specs_sha256')}:
        raise ValueError('Local benchmark task, tool or policy fingerprints differ from the manifest')


def recorded_cell(manifest, seed, checkpoint, config):
    """Return None if missing; otherwise (valid, note) after checking it matches the cell."""
    from tau2.data_model.simulation import Results
    path = output_path(manifest, seed, checkpoint, config)
    if not path.exists():
        return None
    sim, = Results.load(path).simulations
    info = sim.info or {}
    audit = info.get('model_audit', {})
    matches = (sim.task_id == checkpoint['task_id']
               and sim.seed == Random(seed).randint(0, 1_000_000)
               and info.get('checkpoint_source_sha256') == checkpoint['source_sha256']
               and audit.get('configuration', {}).get('mode') == config['mode']
               and audit.get('max_retries') == config['audit_max_retries'])
    if not matches:
        raise ValueError(f'{path} does not match its manifest cell')
    status = info.get('cancellation_recovery', {}).get('status')
    return audit.get('evaluation_valid', False), status


def run(manifest, dry_run=False):
    validate_manifest(manifest)
    env = {**os.environ, 'PYTHONUTF8': '1'}
    log_root = Path(manifest['output_root']) / 'logs'
    todo = [cell for cell in cells(manifest) if recorded_cell(manifest, *cell) is None]
    print(f"{manifest['total_runs'] - len(todo)} recorded, {len(todo)} to run")
    for index, (seed, checkpoint, config) in enumerate(todo, 1):
        cmd = command(manifest, seed, checkpoint, config)
        label = (f"[{index}/{len(todo)}] task {checkpoint['task_id']} seed {seed} "
                 f"{config['mode']} retries {config['audit_max_retries']}")
        if dry_run:
            print(label, '\n  ', ' '.join(cmd[1:]))
            continue
        log_root.mkdir(parents=True, exist_ok=True)
        log = log_root / output_path(manifest, seed, checkpoint, config).parent.with_suffix('.log').name
        with log.open('w', encoding='utf-8') as handle:
            code = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env).returncode
        lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
        summary = [line for line in lines if line.startswith(('Task ', 'Cancellation recovery'))]
        print(label, '|', ' | '.join(summary) or f'exit {code}, see {log}')
        if code != 0:
            print(f'Stopping: exit {code}. Inspect {log}; the saved cell (if any) is kept, not rerun.')
            return code
    return 0


def status(manifest):
    counts = {'recorded': 0, 'invalid': 0, 'missing': 0}
    for seed, checkpoint, config in cells(manifest):
        result = recorded_cell(manifest, seed, checkpoint, config)
        key = 'missing' if result is None else 'recorded' if result[0] else 'invalid'
        counts[key] += 1
        if key != 'recorded':
            print(key, output_path(manifest, seed, checkpoint, config))
    print(counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('screen')
    p.add_argument('sources', type=Path, nargs='+')
    p = sub.add_parser('freeze')
    p.add_argument('sources', type=Path, nargs='+')
    p.add_argument('--screened-out', type=Path, nargs='*', default=[],
                   help='Ineligible sources to record for transparency')
    p.add_argument('--seeds', type=int, nargs='+', default=[43, 44])
    p.add_argument('--output-root', default='data/simulations/project-shared-fault-ablation-v1')
    p.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    for name in ('run', 'status'):
        p = sub.add_parser(name)
        p.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
        if name == 'run':
            p.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.command == 'screen':
            for path in args.sources:
                r = screen_source(path)
                verdict = 'OK' if not r['problems'] else 'INELIGIBLE: ' + '; '.join(r['problems'])
                print(f"task {r['task_id']} {path.parent.name} reward={r['source_reward']} "
                      f"{r.get('original_order_id')} -> {r.get('injected_order_id')} {verdict}")
            return 0
        if args.command == 'freeze':
            manifest = build_manifest(args.sources, args.seeds, args.output_root, args.screened_out)
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            with args.manifest.open('x', encoding='utf-8') as handle:
                handle.write(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
            print(f"Wrote {args.manifest}: {manifest['total_runs']} cells")
            return 0
        manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
        if args.command == 'status':
            status(manifest)
            return 0
        return run(manifest, dry_run=args.dry_run)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'fault_ablation: {exc}\n')


if __name__ == '__main__':
    sys.exit(main())
