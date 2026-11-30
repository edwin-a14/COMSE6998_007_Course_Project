"""Validate a preregistered full-test cohort before writing or auditing."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform

from aftraj.adapter import ADAPTER_VERSION
from aftraj.data import FILES, HF_REPO
from audit_core.auditors import SemanticAuditor, SelectiveSemanticAuditor
from audit_core.modes import MODEL_MODES

ROOT = Path(__file__).resolve().parent.parent
MODES = ('allow-all', 'rules', 'selective-semantic', 'general-hybrid', 'continuous-semantic')
IMPLEMENTATION_FILES = (
    'aftraj/__init__.py', 'aftraj/adapter.py', 'aftraj/data.py', 'aftraj/metrics.py', 'aftraj/sampling.py',
    'aftraj/run_eval.py', 'aftraj/compare.py', 'aftraj/frozen.py', 'aftraj/final_eval.py',
    'audit_core/__init__.py', 'audit_core/interface.py', 'audit_core/composite.py', 'audit_core/modes.py',
    'audit_core/model.py', 'audit_core/usage.py', 'audit_core/auditors/__init__.py',
    'audit_core/auditors/rules.py', 'audit_core/auditors/selective.py', 'audit_core/auditors/semantic.py',
    'aftraj/requirements-model.txt', 'aftraj/requirements.txt',
)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cohort(trajectories):
    return {'conv_ids': [t.conv_id for t in trajectories],
            'counts': dict(sorted(Counter(f'{t.domain}/{t.label}' for t in trajectories).items())),
            'sha256': digest([asdict(t) for t in trajectories])}


def environment():
    packages = {}
    for name in ('pandas', 'pyarrow', 'litellm', 'openai', 'python-dotenv'):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {'python': platform.python_version(), 'packages': packages}


def validate(path, args, trajectories, domains, sample):
    manifest = json.loads(path.read_text())
    if (manifest['dataset'] != HF_REPO or manifest['split'] != 'test'
            or tuple(manifest['modes']) != MODES or manifest['domains'] is not None
            or manifest['limit'] is not None or manifest['sample'] is not None or manifest['full_scan']
            or manifest['model_settings']['temperature'] != 0
            or manifest['hybrid_rules_config'] != 'generic'
            or manifest['continuous_policy'] != 'all-agent-turns-v1'):
        raise ValueError('Frozen evaluation requires the registered dataset, test split and five modes')
    if (args.auditor not in manifest['modes'] or args.split != manifest['split']
            or domains != manifest['domains'] or args.limit != manifest['limit']
            or args.full_scan != manifest['full_scan'] or sample != manifest['sample']):
        raise ValueError('Selection or protocol differs from frozen manifest')
    if (cohort(trajectories) != manifest['cohort'] or len(trajectories) != manifest['trajectories']
            or len({t.conv_id for t in trajectories}) != len(trajectories)):
        raise ValueError('Trajectory IDs, labels, order or content differ from frozen cohort')
    if (ADAPTER_VERSION != manifest['adapter_version']
            or SemanticAuditor.prompt_version != manifest['model_settings']['prompt_version']
            or SelectiveSemanticAuditor.policy != manifest['selection_policy']):
        raise ValueError('Adapter, prompt or selector version differs from frozen manifest')
    if set(manifest['source_files_sha256']) != set(FILES):
        raise ValueError('Frozen dataset file list differs')
    for name, expected in manifest['source_files_sha256'].items():
        if sha256((args.data_dir / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Dataset file differs from frozen source: {name}')
    if set(manifest['implementation_sha256']) != set(IMPLEMENTATION_FILES):
        raise ValueError('Frozen implementation file list differs')
    for name, expected in manifest['implementation_sha256'].items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Implementation differs from frozen source: {name}')
    if args.auditor in MODEL_MODES:
        settings = manifest['model_settings']
        if args.model != settings['model'] or args.max_tokens != settings['max_tokens'] or args.timeout != settings['timeout']:
            raise ValueError('Model settings differ from frozen manifest')
    expected_output = ROOT / manifest['output_root'] / args.auditor
    if args.output is None or args.output.resolve() != expected_output.resolve():
        raise ValueError('Output must be the manifest root followed by the auditor name')
    return {'name': manifest['name'], 'sha256': digest(manifest), 'cohort_sha256': manifest['cohort']['sha256']}
