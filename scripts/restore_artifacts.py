"""Verify and restore the bundled evaluation outputs without network or model calls.

Matching files are reused. A conflicting existing file stops restoration before
any file is written. Archive entries are restricted to the two result roots.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / 'artifacts'


def destination(name: str, project: Path, tau2: Path) -> Path:
    parts = PurePosixPath(name).parts
    if '\\' in name or '..' in parts or len(parts) < 3:
        raise ValueError(f'Invalid artifact path: {name}')
    if parts[0] == 'aftraj':
        base = project / 'results' / 'aftraj'
    elif parts[0] == 'retail':
        base = tau2 / 'data' / 'simulations'
    else:
        raise ValueError(f'Unknown artifact group: {name}')
    target = base.joinpath(*parts[1:])
    # Resolve existing symlinks too; an artifact must remain inside its result root.
    if not target.resolve().is_relative_to(base.resolve()):
        raise ValueError(f'Artifact path leaves its result root: {name}')
    return target


def restore(index: dict, archive: Path, project: Path, tau2: Path,
            verify_only: bool = False) -> tuple[int, int]:
    if sha256(archive.read_bytes()).hexdigest() != index['archive_sha256']:
        raise ValueError('Archive checksum differs; restore the original bundled ZIP')
    entries = index['files']
    pending = []
    reused = 0
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)) or set(names) != set(entries):
            raise ValueError('Archive members differ from the artifact index')
        for name, expected in entries.items():
            target = destination(name, project, tau2)
            data = bundle.read(name)
            if len(data) != expected['bytes'] or sha256(data).hexdigest() != expected['sha256']:
                raise ValueError(f'Artifact checksum differs: {name}')
            if target.exists():
                if not target.is_file() or sha256(target.read_bytes()).hexdigest() != expected['sha256']:
                    raise ValueError(f'Existing file differs; move it aside before restoring: {target}')
                reused += 1
            else:
                pending.append((target, data))
        if not verify_only:
            for target, data in pending:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as handle:
                    handle.write(data)
    return len(pending), reused


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tau2-dir', type=Path, default=ROOT.parent / 'tau2-bench')
    parser.add_argument('--verify-only', action='store_true', help='Check bundle and existing files without writing')
    args = parser.parse_args(argv)
    try:
        index = json.loads((ARTIFACTS / 'evaluation-v1-index.json').read_text())
        archive = ARTIFACTS / index['archive']
        if archive.parent.resolve() != ARTIFACTS.resolve():
            raise ValueError('Archive must be inside artifacts/')
        missing, reused = restore(index, archive, ROOT, args.tau2_dir, args.verify_only)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        parser.exit(1, f'Cannot restore artifacts: {exc}\n')
    action = 'would restore' if args.verify_only else 'restored'
    print(f'Verified {len(index["files"])} files; {action} {missing}, reused {reused}. No model requests.')


if __name__ == '__main__':
    main()
