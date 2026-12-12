"""The artifact installer verifies evidence before writing into result directories."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from scripts.restore_artifacts import restore


class RestoreArtifactsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project, self.tau2 = self.root / 'project', self.root / 'tau2'
        self.archive = self.root / 'bundle.zip'

    def bundle(self, files):
        with ZipFile(self.archive, 'w') as bundle:
            for name, data in files.items():
                bundle.writestr(name, data)
        return {'archive_sha256': sha256(self.archive.read_bytes()).hexdigest(),
                'files': {name: {'sha256': sha256(data).hexdigest(), 'bytes': len(data)}
                          for name, data in files.items()}}

    def test_restore_both_roots_and_reuse_exact_files(self):
        index = self.bundle({'aftraj/run/results.json': b'{}\n', 'retail/run/results.json': b'[]\n'})
        self.assertEqual(restore(index, self.archive, self.project, self.tau2), (2, 0))
        self.assertEqual((self.tau2 / 'data/simulations/run/results.json').read_bytes(), b'[]\n')
        self.assertEqual(restore(index, self.archive, self.project, self.tau2), (0, 2))

    def test_verify_only_does_not_write(self):
        index = self.bundle({'aftraj/run/results.json': b'{}'})
        self.assertEqual(restore(index, self.archive, self.project, self.tau2, True), (1, 0))
        self.assertFalse(self.project.exists())

    def test_conflict_prevents_all_writes(self):
        index = self.bundle({'aftraj/new/results.json': b'{}', 'retail/run/results.json': b'{}'})
        existing = self.tau2 / 'data/simulations/run/results.json'
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Existing file differs'):
            restore(index, self.archive, self.project, self.tau2)
        self.assertFalse(self.project.exists())
        self.assertEqual(existing.read_bytes(), b'changed')

    def test_corruption_or_wrong_index_is_rejected(self):
        index = self.bundle({'aftraj/run/results.json': b'{}'})
        bad_index = json.loads(json.dumps(index))
        bad_index['files']['aftraj/run/results.json']['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Artifact checksum differs'):
            restore(bad_index, self.archive, self.project, self.tau2)
        self.archive.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'Archive checksum differs'):
            restore(index, self.archive, self.project, self.tau2)
        self.assertFalse(self.project.exists())

    def test_path_traversal_and_symlink_escape_are_rejected(self):
        index = self.bundle({'aftraj/../../escape.json': b'{}'})
        with self.assertRaisesRegex(ValueError, 'Invalid artifact path'):
            restore(index, self.archive, self.project, self.tau2)
        base = self.project / 'results/aftraj'
        base.mkdir(parents=True)
        (base / 'run').symlink_to(self.root, target_is_directory=True)
        index = self.bundle({'aftraj/run/escape.json': b'{}'})
        with self.assertRaisesRegex(ValueError, 'leaves its result root'):
            restore(index, self.archive, self.project, self.tau2)
        self.assertFalse((self.root / 'escape.json').exists())
