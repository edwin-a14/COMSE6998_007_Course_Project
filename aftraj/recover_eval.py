"""Bounded, paced recovery of backend failures from a preserved frozen run.

Completed rows and non-backend errors are never reaudited. Each eligible
trajectory gets at most one additional execution, reserved durably before
requests. Any new backend failure pauses the whole experiment. No SDK retries.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

from aftraj import frozen, run_eval
from aftraj.check_provider import provider_error
from aftraj.compare import compare
from aftraj.data import DEFAULT_DATA_DIR, load
from audit_core.model import LiteLLMBackend
from audit_core.modes import MODEL_MODES, build_model_auditor
from audit_core.usage import sum_usage

ROOT = frozen.ROOT
IMPLEMENTATION_FILES = ('aftraj/recover_eval.py', 'aftraj/check_provider.py',
                        'aftraj/requirements-final-recovery.txt')
POLICY = {'retry_error': 'backend_error', 'max_additional_trajectory_attempts': 1,
          'seconds_after_request': 5, 'pause_on_any_backend_error': True,
          'automatic_provider_retries': 0, 'retry_truncated_responses': False}


def eligible(row):
    return (row['status'] == 'error' and bool(row['steps'])
            and row['steps'][-1].get('error') == 'backend_error')


class PacedBackend:
    def __init__(self, backend, *, clock=time.monotonic, sleep=time.sleep):
        self.backend, self.clock, self.sleep = backend, clock, sleep
        self.finished = None
        self.error = None

    def complete(self, request):
        if self.finished is not None:
            remaining = POLICY['seconds_after_request'] - (self.clock() - self.finished)
            if remaining > 0:
                self.sleep(remaining)
        self.error = None
        try:
            return self.backend.complete(request)
        except Exception as exc:
            self.error = provider_error(exc)
            raise
        finally:
            self.finished = self.clock()


def validate(manifest, source, trajectories, data_dir):
    """Read-only preflight: original core, cohort, raw files, recovery code."""
    source_path = ROOT / manifest['source_manifest']
    original = json.loads(source_path.read_text())
    if frozen.digest(original) != manifest['source_manifest_sha256']:
        raise ValueError('Original manifest differs')
    args = SimpleNamespace(auditor='allow-all', split='test', limit=None, full_scan=False,
                           data_dir=data_dir, output=ROOT / original['output_root'] / 'allow-all')
    frozen.validate(source_path, args, trajectories, None, None)
    if manifest['policy'] != POLICY:
        raise ValueError('Recovery policy differs')
    if set(manifest['implementation_sha256']) != set(IMPLEMENTATION_FILES):
        raise ValueError('Recovery implementation file list differs')
    for name, expected in manifest['implementation_sha256'].items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Recovery implementation differs: {name}')
    status_path = ROOT / manifest['source_attempt_status']
    if sha256(status_path.read_bytes()).hexdigest() != manifest['source_attempt_status_sha256']:
        raise ValueError('Original attempt status differs')
    status = json.loads(status_path.read_text())
    if status['frozen_manifest_sha256'] != manifest['source_manifest_sha256']:
        raise ValueError('Original attempt refers to a different experiment')
    if (ROOT / manifest['output_root']).resolve() == (ROOT / original['output_root']).resolve():
        raise ValueError('Recovery outputs must be separate from the original attempt')
    for mode in frozen.MODES:
        for name, expected in status['runs'][mode]['raw_files'].items():
            if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Original output differs: {name}')
        config, rows = source[mode]
        if (config['frozen_manifest']['sha256'] != manifest['source_manifest_sha256']
                or [r['conv_id'] for r in rows] != original['cohort']['conv_ids']):
            raise ValueError(f'Original selection differs: {mode}')
        if [r['conv_id'] for r in rows if eligible(r)] != manifest['eligible_conv_ids'][mode]:
            raise ValueError(f'Eligible backend failures differ: {mode}')
        if mode in MODEL_MODES and config['frozen_environment'] != manifest['environment']:
            raise ValueError(f'Original model environments differ: {mode}')
    return original


def read_sources(original):
    result = {}
    for mode in frozen.MODES:
        path = ROOT / original['output_root'] / mode / 'per_sample.jsonl'
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if records[0].get('_record_type') != 'config':
            raise ValueError(f'Original config is missing: {mode}')
        result[mode] = (records[0], records[1:])
    return result


def append(path, record):
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def read_ledger(path, manifest, resume):
    if not path.exists():
        return {}, {}
    if not resume:
        raise ValueError('Recovery ledger exists; pass --resume to preserve it')
    data = path.read_bytes()
    complete = data[:data.rfind(b'\n') + 1]
    records = [json.loads(line) for line in complete.decode().splitlines() if line.strip()]
    if not records or records[0] != {'event': 'config', 'manifest_sha256': frozen.digest(manifest)}:
        raise ValueError('Recovery ledger settings differ or config is incomplete')
    starts, results = {}, {}
    for record in records[1:]:
        key = (record['mode'], record['conv_id'])
        if record['conv_id'] not in manifest['eligible_conv_ids'].get(record['mode'], []):
            raise ValueError('Ledger contains an ineligible trajectory')
        if record['event'] == 'start' and key not in starts:
            starts[key] = record
        elif record['event'] == 'result' and key in starts and key not in results:
            if record['row']['conv_id'] != record['conv_id']:
                raise ValueError('Ledger result ID differs')
            results[key] = record['row']
        else:
            raise ValueError('Duplicate or out-of-order recovery ledger record')
    # A start is durable before calls; a truncated result leaves the attempt
    # reserved and indeterminate, never eligible for an unbounded replay.
    if complete != data:
        with path.open('r+b') as handle:
            handle.truncate(len(complete))
    return starts, results


def snapshot(root, manifest, source, trajectories, starts, results):
    """Effective quality rows plus costs of both original and added attempts."""
    pending, interrupted = 0, 0
    failures = {}
    for mode in frozen.MODES:
        config, original_rows = source[mode]
        effective, added = [], []
        mode_pending = 0
        for original in original_rows:
            key = (mode, original['conv_id'])
            row = deepcopy(original)
            if key in results:
                row = results[key]
                added.append(row['usage'])
            elif key in starts:
                interrupted += 1
                row.update(status='error', pred_step=None, num_audits=0,
                           steps=[{'error': 'interrupted_recovery_attempt'}],
                           usage={key: None for key in sum_usage([])})
                added.append(row['usage'])
            elif eligible(original):
                mode_pending += 1
            effective.append(row)
        pending += mode_pending
        config = {k: v for k, v in config.items() if k != '_record_type'}
        config.update(frozen_manifest={'name': manifest['name'], 'sha256': frozen.digest(manifest),
                                      'cohort_sha256': config['frozen_manifest']['cohort_sha256']},
                      recovery_policy=POLICY, source_manifest_sha256=manifest['source_manifest_sha256'])
        summary = {'config': config, **run_eval.summarize(effective, trajectories)}
        summary['usage'] = sum_usage([r['usage'] for r in original_rows] + added)
        summary['audit_calls'] = sum(r['num_audits'] for r in original_rows) + sum(
            r['num_audits'] for (m, _), r in results.items() if m == mode)
        summary['recovery'] = {'pending': mode_pending,
                               'attempts_reserved': sum(m == mode for m, _ in starts),
                               'original_completed_reused': sum(r['status'] == 'ok' for r in original_rows),
                               'usage_scope': 'all original attempts plus all additional attempts'}
        mode_interrupted = sum(1 for key in starts if key[0] == mode and key not in results)
        summary['recovery']['interrupted_attempts_with_unknown_usage'] = mode_interrupted
        summary['audit_calls_is_lower_bound'] = bool(mode_interrupted)
        failures[mode] = summary['failed_trajectories']
        out = root / mode
        out.mkdir(parents=True, exist_ok=True)
        # These are derived snapshots; the append-only ledger is authoritative.
        records = [{'_record_type': 'config', **config}, *effective]
        (out / 'per_sample.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
        (out / 'results.json').write_text(json.dumps(summary, indent=2) + '\n')
    progress = {'pending_backend_trajectories': pending, 'attempts_reserved': len(starts),
                'interrupted_attempts_with_unknown_usage': interrupted,
                'failed_trajectories_by_mode': failures}
    (root / 'progress.json').write_text(json.dumps(progress, indent=2) + '\n')
    return progress


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'experiments/aftraj/test-full332-recovery-v1.json')
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--env-file', type=Path)
    parser.add_argument('--resume', action='store_true')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true', help='Validate/import source rows without model calls')
    action.add_argument('--live', action='store_true', help='Execute registered backend-failure recovery attempts')
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text())
        original = json.loads((ROOT / manifest['source_manifest']).read_text())
        source = read_sources(original)
        trajectories = load(args.data_dir, 'test')
        validate(manifest, source, trajectories, args.data_dir)
        if args.live and frozen.environment() != manifest['environment']:
            raise ValueError('Runtime differs from original model environment; use requirements-final-recovery.txt and Python 3.12.13')
        if args.live and args.env_file is not None:
            if not args.env_file.is_file():
                raise ValueError('--env-file must name an existing local file')
            from dotenv import load_dotenv
            load_dotenv(args.env_file, override=False)
        root = ROOT / manifest['output_root']
        ledger = root / 'attempts.jsonl'
        starts, results = read_ledger(ledger, manifest, args.resume)
        root.mkdir(parents=True, exist_ok=True)
        if not ledger.exists():
            append(ledger, {'event': 'config', 'manifest_sha256': frozen.digest(manifest)})
        paused = False
        try:
            if args.live:
                backend = PacedBackend(LiteLLMBackend())
                by_id = {t.conv_id: t for t in trajectories}
                settings = original['model_settings']
                for mode in frozen.MODES:
                    targets = [c for c in manifest['eligible_conv_ids'][mode] if (mode, c) not in starts]
                    if not targets:
                        continue
                    auditor = build_model_auditor(mode, backend=backend, model=settings['model'],
                                                  max_tokens=settings['max_tokens'], timeout=settings['timeout'])
                    for conv_id in targets:
                        key = (mode, conv_id)
                        record = {'event': 'start', 'mode': mode, 'conv_id': conv_id}
                        append(ledger, record)
                        starts[key] = record
                        backend.error = None
                        row = run_eval.evaluate(auditor, by_id[conv_id])
                        row['recovery_backend_error'] = backend.error
                        append(ledger, {'event': 'result', 'mode': mode, 'conv_id': conv_id, 'row': row})
                        results[key] = row
                        print(f"{mode} {conv_id}: {row['status']}", flush=True)
                        if backend.error is not None:
                            print('Paused on backend failure: ' + json.dumps(backend.error), flush=True)
                            paused = True
                            break
                    if paused:
                        break
        finally:
            progress = snapshot(root, manifest, source, trajectories, starts, results)
            print('Recovery progress: ' + json.dumps(progress), flush=True)
        if args.live and not progress['pending_backend_trajectories']:
            text = compare([root / mode for mode in frozen.MODES])
            text = ('Infrastructure recovery: original completed rows reused; one additional attempt per backend-failed trajectory.\n'
                    'Usage includes original and additional attempts; this is not an independent rerun.\n\n' + text)
            (root / 'comparison.md').write_text(text + '\n')
            print(text)
        return {'paused': paused, 'prepared': args.prepare, **progress}
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Cannot recover frozen AFTraj evaluation: {exc}\n')


if __name__ == '__main__':
    outcome = main()
    failed = any(outcome['failed_trajectories_by_mode'].values())
    raise SystemExit(0 if outcome['prepared'] else int(outcome['paused'] or failed))
