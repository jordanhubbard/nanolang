"""I check descendant cleanup through my strict example shell gate."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


FAKE_COMPILER = '''#!/usr/bin/env python3
import fcntl
from pathlib import Path
import signal
import subprocess
import sys
import time

state = Path(__file__).resolve().parents[1]
if sys.argv[1] == 'backend':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open(sys.argv[2], 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (state / 'backend-ready').touch()
        time.sleep(6)
        (state / 'backend-finished').touch()
    sys.exit(0)

lock_path = Path(sys.argv[3]).parent / 'backend.lock'
if sys.argv[1] == 'examples/graphics/sdl_game_of_life.nano':
    backend = subprocess.Popen([sys.executable, __file__, 'backend', str(lock_path)])
    sys.exit(backend.wait())

if sys.argv[1] == 'examples/audio/sdl_nanoamp.nano':
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('I started the next fixture with the previous backend still holding its lock.')
    (state / 'next-fixture-passed').touch()
'''


class ExampleCompilerTimeout(unittest.TestCase):
    def test_gate_terminates_backend_before_next_fixture(self):
        with tempfile.TemporaryDirectory(prefix='nano-strict-example-') as directory:
            root = Path(directory)
            tests = root / 'tests'
            tests.mkdir()
            (root / 'examples').mkdir()
            gate = tests / 'test_examples_regressions.sh'
            for name in (gate.name, 'run_example_compiler.py', 'native_process.py'):
                shutil.copyfile(Path(__file__).with_name(name), tests / name)
            compiler = root / 'bin' / 'nanoc_c'
            compiler.parent.mkdir()
            compiler.write_text(FAKE_COMPILER)
            compiler.chmod(0o755)

            result = subprocess.run(['bash', str(gate)], capture_output=True, text=True,
                                    env={**os.environ, 'EXAMPLE_REGRESSION_TIMEOUT': '2'},
                                    timeout=15)

            output = result.stdout + result.stderr
            self.assertTrue((root / 'backend-ready').exists(), output)
            self.assertTrue((root / 'next-fixture-passed').exists(), output)
            self.assertFalse((root / 'backend-finished').exists(), output)
            self.assertEqual(result.returncode, 1, output)
            self.assertIn('sdl_game_of_life.nano (exit 142)', output)
            self.assertIn('compilation exceeded 2s', output)
            self.assertIn('1 example regression(s) failed', output)


if __name__ == '__main__':
    unittest.main()
