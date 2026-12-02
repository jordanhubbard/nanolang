"""I refuse changed original inputs and preserve my admission-only CLI."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import prepare_original_map_pair as preparation

ROOT = Path(__file__).resolve().parents[1]


class OriginalMapPairPreparation(unittest.TestCase):
    def test_changed_compressed_original_chunk_refuses(self):
        original = preparation.git
        changed = []

        def corrupt(repo, *args, **kwargs):
            raw = original(repo, *args, **kwargs)
            if args[0] == 'show' and raw.startswith(b'\x1f\x8b'):
                changed.append(args[-1])
                return raw[:-1] + bytes([raw[-1] ^ 1])
            return raw

        with patch.object(preparation, 'git', side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, 'compressed chunk changed'):
                preparation.reconstruct(ROOT)
        self.assertTrue(changed)

    @unittest.skipUnless(sys.platform.startswith('linux'),
                         'I inspect Linux hosted-worker memory admission here.')
    def test_admission_only_does_not_require_prepared_product(self):
        with tempfile.TemporaryDirectory(prefix='nano-map-admission-') as temporary:
            output = Path(temporary) / 'admission'
            env = dict(os.environ, RUNNER_TEMP=temporary)
            result = subprocess.run(
                [sys.executable, ROOT / 'scripts/qualify_original_map_pair.py',
                 '--admission-only', '--admission-label', 'cli-regression',
                 '--output', output], env=env, capture_output=True, timeout=60)
            # I allow an actual pressure refusal; I require the admission probe
            # to run before any prepared product exists or executes.
            self.assertIn(result.returncode, (0, 1), result.stderr.decode())
            report = json.loads((output / 'admission-cli-regression.json').read_text())
            self.assertEqual(len(report['disks']), 4)
            self.assertIn('MemAvailable', report['memory'])
            self.assertNotIn(b'the following arguments are required: --prepared', result.stderr)


if __name__ == '__main__':
    unittest.main()
