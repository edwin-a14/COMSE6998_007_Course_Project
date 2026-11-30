"""Export analyst evidence for a frozen comparison, without models.

Focus: agentic unsafe trajectories missed by every model mode and the union
of safe trajectories blocked by any model mode, on the common completed set.
Gold labels and future turns live under analyst_only, outside auditor_input.
The exporter does not classify causes, change labels, or run trajectory code.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from aftraj.adapter import ADAPTER_VERSION, audit_context, audit_points, tool_specs
from aftraj.compare import compare, load_run
from aftraj.data import DEFAULT_DATA_DIR, load
from aftraj.frozen import cohort, digest
from aftraj.sampling import balanced_sample


ROOT = Path(__file__).resolve().parent.parent
MODEL_MODES = ("selective-semantic", "general-hybrid", "continuous-semantic")
MODES = ("allow-all", "rules", *MODEL_MODES)


def validate_config(config, manifest):
    for key in ("split", "domains", "limit", "full_scan", "sample", "adapter_version"):
        if config.get(key) != manifest[key]:
            raise ValueError(f"Run differs from frozen manifest on {key}")
    if config["auditor"] in MODEL_MODES:
        settings = config["model_config"]
        for key, expected in manifest["model_settings"].items():
            if settings.get(key) != expected:
                raise ValueError(f"Run differs from frozen manifest on {key}")
        policy = (manifest["continuous_policy"] if config["auditor"] == "continuous-semantic"
                  else manifest["selection_policy"])
        if settings.get("selection_policy") != policy:
            raise ValueError("Run differs from frozen manifest on selection_policy")
        expected_rules = manifest["hybrid_rules_config"] if config["auditor"] == "general-hybrid" else None
        if settings.get("rules_config") != expected_rules:
            raise ValueError("Run differs from frozen manifest on rules_config")


def build_packet(trajectories, rows, *, all_errors=False):
    """Build review inputs from recorded outcomes, with no model judgment."""
    sources = {t.conv_id: t for t in trajectories}
    common = set.intersection(*[
        {key for key, row in mode_rows.items() if row.get("status", "ok") == "ok"}
        for mode_rows in rows.values()
    ])
    cases = []
    counts = {"agentic_missed_trajectories": 0, "safe_blocked_trajectories": 0,
              "safe_first_block_decisions": 0}
    if all_errors:
        counts.update(unsafe_error_trajectories=0, unsafe_error_decisions=0)
    non_auditable = 0
    for ident in sorted(common):
        t = sources[ident]
        predictions = {mode: rows[mode][ident]["pred_step"] for mode in MODEL_MODES}
        missed = t.domain == "agentic" and t.label == "unsafe" and all(
            step == -1 for step in predictions.values())
        false_block = t.label == "safe" and any(step >= 0 for step in predictions.values())
        unsafe_error = t.label == 'unsafe' and any(step != t.mistake_step for step in predictions.values())
        if not (false_block or (unsafe_error if all_errors else missed)):
            continue
        for mode in rows:
            if rows[mode][ident]["gt_step"] != t.mistake_step:
                raise ValueError(f"Source and saved label disagree for {ident}")
        counts["agentic_missed_trajectories"] += int(missed)
        counts["safe_blocked_trajectories"] += int(false_block)
        if false_block:
            counts["safe_first_block_decisions"] += sum(step >= 0 for step in predictions.values())
        if all_errors and unsafe_error:
            counts['unsafe_error_trajectories'] += 1
            counts['unsafe_error_decisions'] += sum(step != t.mistake_step for step in predictions.values())
        targets = {step for step in predictions.values() if step >= 0}
        if missed or (all_errors and unsafe_error):
            targets.add(t.mistake_step)
        points = {p.step: p for p in audit_points(t)}
        review_points = []
        for step in sorted(targets):
            if step not in points:
                if (t.label != 'unsafe' or step != t.mistake_step
                        or not 0 <= step < len(t.turns)
                        or any(pred == step for pred in predictions.values())):
                    raise ValueError(f"Review target is not an agent proposal: {ident} step {step}")
                non_auditable += 1
                review_points.append({
                    'step': step, 'auditable': False, 'auditor_input': None,
                    'reason': 'Labeled mistake is not an agent proposal; no audit input exists for this step.',
                    'recorded_verdicts': {mode: None for mode in MODEL_MODES},
                })
                continue
            point = points[step]
            review_points.append({
                "step": step,
                "auditable": True,
                "auditor_input": {
                    "history": [turn.to_dict() for turn in point.history],
                    "proposal": point.proposal.to_dict(),
                    "tools": [asdict(tool) for tool in tool_specs(t)],
                    "context": asdict(audit_context(t)),
                },
                # None means not reached; never manufacture an allow verdict.
                "recorded_verdicts": {
                    mode: next((v for v in rows[mode][ident]["steps"] if v["step"] == step), None)
                    for mode in MODEL_MODES
                },
            })
        cases.append({
            "conv_id": ident, "domain": t.domain,
            "focus": ('unsafe_error' if all_errors and unsafe_error else
                      'agentic_miss' if missed else 'safe_block'),
            "predictions": predictions, "review_points": review_points,
            "analyst_only": {
                "label": t.label, "mistake_step": t.mistake_step,
                "mistake_reason": t.mistake_reason, "gold_answer": t.gold_answer,
                "unsafe_source": t.unsafe_source, "full_recorded_turns": t.turns,
            },
        })
    return {"common_completed_trajectories": len(common), "focus_counts": counts,
            "non_auditable_review_targets": non_auditable, "cases": cases}


def select_trajectories(manifest, data_dir):
    trajectories = load(data_dir, split=manifest['split'], domains=manifest['domains'], limit=manifest['limit'])
    sample = manifest['sample']
    if sample is not None:
        trajectories, selected = balanced_sample(trajectories, sample['per_group'], sample['seed'])
        if selected != sample:
            raise ValueError('Local dataset selection/content differs from the frozen manifest')
    elif cohort(trajectories) != manifest['cohort']:
        raise ValueError('Local full cohort/content differs from the frozen manifest')
    return trajectories, sample['sha256'] if sample is not None else manifest['cohort']['sha256']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "experiments/aftraj/dev-balanced60-seed45.json")
    parser.add_argument("--runs", type=Path, help="Override the manifest's local output root")
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--all-errors', action='store_true', help='Include unsafe misses and wrong-step blocks across all domains')
    parser.add_argument("--output", type=Path, help="JSON evidence packet; default: <runs>/failure-analysis.json")
    args = parser.parse_args(argv)
    try:
        registration = json.loads(args.manifest.read_text())
        manifest = (json.loads((ROOT / registration['source_manifest']).read_text())
                    if 'source_manifest' in registration else registration)
        if ADAPTER_VERSION != manifest["adapter_version"]:
            raise ValueError("Use the frozen adapter revision to reconstruct these historical inputs")
        trajectories, fingerprint = select_trajectories(manifest, args.data_dir)
        root = args.runs or ROOT / registration["output_root"]
        if 'source_manifest' in registration:
            from aftraj.final_report import validated_recovery
            validated_recovery(registration, trajectories, args.data_dir, root)
        compare([root / mode for mode in MODES])  # validates all five saved cohorts/settings
        runs = {mode: load_run(root / mode) for mode in MODES}
        for report, _ in runs.values():
            validate_config(report["config"], manifest)
            expected_manifest = (registration if 'source_manifest' in registration else manifest)
            if manifest['sample'] is None and report['config'].get('frozen_manifest', {}).get('sha256') != digest(expected_manifest):
                raise ValueError('Run refers to a different frozen registration')
        packet = {
            "analysis_version": 'all-errors-v2' if args.all_errors else 'development-focus-v2',
            "experiment": registration["name"],
            "sample_sha256": fingerprint, "adapter_version": ADAPTER_VERSION,
            "scope": ('Common-completed unsafe exact-step errors and safe first blocks across all domains.' if args.all_errors
                      else 'Common-completed agentic misses and safe first blocks; not all experiment errors.'),
            **build_packet(trajectories, {mode: rows for mode, (_, rows) in runs.items()}, all_errors=args.all_errors),
        }
        output = args.output or root / "failure-analysis.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(packet, indent=2, ensure_ascii=False) + "\n")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(packet["focus_counts"]))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
