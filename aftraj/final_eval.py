"""Run the frozen AFTraj test comparison; no automatic retries of saved errors.

Select --auditors allow-all rules for free deterministic baselines. The default
runs all five modes and makes live model requests for the three semantic modes.
"""
import argparse
import json
from pathlib import Path

from aftraj import run_eval
from aftraj.compare import compare
from aftraj.data import DEFAULT_DATA_DIR
from aftraj.frozen import ROOT, MODES
from audit_core.modes import MODEL_MODES


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'experiments/aftraj/test-full332-v1.json')
    parser.add_argument('--auditors', nargs='+', choices=MODES, default=list(MODES))
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--env-file', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if len(set(args.auditors)) != len(args.auditors):
        parser.error('Each auditor may be selected only once')
    try:
        manifest = json.loads(args.manifest.read_text())
        if tuple(manifest['modes']) != MODES:
            raise ValueError('Manifest modes differ from final evaluation protocol')
        root = ROOT / manifest['output_root']
        # Check every requested mode before starting any evaluation.
        for mode in args.auditors:
            if (root / mode / 'per_sample.jsonl').exists() and not args.resume:
                raise ValueError(f'{mode} already has saved rows; use --resume to retain and skip them')
        summaries = {}
        for mode in args.auditors:
            flags = ['--auditor', mode, '--manifest', str(args.manifest), '--split', manifest['split'],
                     '--data-dir', str(args.data_dir), '--output', str(root / mode)]
            if args.resume:
                flags.append('--resume')
            if mode in MODEL_MODES:
                settings = manifest['model_settings']
                flags.extend(['--model', settings['model'], '--max-tokens', str(settings['max_tokens']),
                              '--timeout', str(settings['timeout'])])
                if args.env_file is not None:
                    flags.extend(['--env-file', str(args.env_file)])
            summaries[mode] = run_eval.main(flags)
            # main returns after saving all trajectory statuses. Keep errors and
            # their usage; continue other modes instead of rerunning bad rows.
            if summaries[mode]['failed_trajectories']:
                print(f"{mode}: retained {summaries[mode]['failed_trajectories']} failed trajectories; continuing other modes.")
        if all((root / mode / 'results.json').is_file() for mode in manifest['modes']):
            comparison = compare([root / mode for mode in manifest['modes']])
            (root / 'comparison.md').write_text(comparison + '\n', encoding='utf-8')
            print(comparison)
            print(f"Comparison saved to {root / 'comparison.md'}")
        else:
            print('Partial experiment: comparison will be available when all five modes have saved complete selections.')
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Cannot run frozen AFTraj evaluation: {exc}\n')
    return summaries


if __name__ == '__main__':
    completed = main()
    raise SystemExit(1 if any(report['failed_trajectories'] for report in completed.values()) else 0)
