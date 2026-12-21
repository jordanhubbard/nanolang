#!/usr/bin/env python3
"""I replay the Stage 1 recipe and retain the compiler guard refusal."""
import os
from pathlib import Path
import subprocess
import sys

root = Path.cwd()
sys.path.insert(0, str(root / "scripts"))
from bootstrap_nanoisa import Bootstrap, digest

start = "a2cd35590bb7703a37d8d68c0ad29fdc87907bc2"
terminal = "9c8ce6c81cd867ba40c1dc982d182f5a4ba9dcd3"
permitted_paths = {
    "CHANGELOG.md", "docs/ROADMAP.md",
    "tests/fixtures/native-regex/README.md",
    "tests/fixtures/native-regex/test_split2-806668bb3.nvm",
    "tests/test_native_regex_host_abi.py",
}


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def instrument_guard(guard):
    source = guard.read_text()
    anchor = "                                      'inputs': inputs, 'options':"
    assert source.count(anchor) == 1
    helper = r"""
from hashlib import file_digest

def rejected_input_identity(value, admitted):
    path = Path(value).resolve()
    result = {'argument': value, 'resolved': str(path), 'admitted': admitted}
    try:
        if path.is_file():
            with path.open('rb') as handle:
                result['sha256'] = file_digest(handle, 'sha256').hexdigest()
    except OSError as error:
        result['read_error'] = str(error)
    return result

"""
    source = source.replace('def main(config):', helper + 'def main(config):', 1)
    guard.write_text(source.replace(anchor, """                                      'argv': sys.argv,
                                      'compiler': config['compiler'],
                                      'cwd': os.getcwd(),
                                      'input_identities': [
                                          rejected_input_identity(value, host_input(value))
                                          for value in inputs],
""" + anchor, 1))


class PhaseReplay(Bootstrap):
    def run(self, label, argv, env=None):
        if label == "seed":
            instrument_guard(self.work / "guard-native-compiler")
        if label != "stage1":
            return super().run(label, argv, env)
        assert git("rev-parse", "HEAD") == start
        assert set(git("diff", "--name-only", start, terminal).splitlines()) == permitted_paths
        self.check_inputs()
        self.check_artifacts(["nanoc_seed.nvm"])
        subprocess.run(["git", "switch", "--detach", terminal], check=True)
        self.check_inputs()
        print(f"I reach test-only {git('rev-parse', 'HEAD')} with my guarded inputs unchanged.",
              flush=True)
        try:
            super().run(label, ["stdbuf", "-oL", *argv, "--verbose"], env)
        finally:
            self.check_inputs()
            self.check_artifacts(["nanoc_seed.nvm"])
            guard_count = sum(len(self.manifest[key]) for key in ("sources", "tools", "hosts")) + 1
            print(f"I verified {guard_count} unchanged source, tool, host and seed entries.",
                  flush=True)


if __name__ == "__main__":
    assert sys.argv[1:] == ["stage1", "--timeout", "1800"], sys.argv
    assert not os.environ.get("NANO_SHADOW_TIMEOUT_SECONDS") or os.environ["NANO_SHADOW_TIMEOUT_SECONDS"] == "30"
    replay = PhaseReplay(root, 1800, 30)
    try:
        replay.stage1()
    except subprocess.TimeoutExpired as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
