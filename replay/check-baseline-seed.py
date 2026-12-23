import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from scripts.bootstrap_nanoisa import Bootstrap, digest, source_inputs

root = Path.cwd()
manifest_path = next((root / "obj/bootstrap-nanoisa").glob("run-*/manifest.json"))
manifest = json.loads(manifest_path.read_text())
bootstrap = Bootstrap(root, 1800)
seed = root / "bin/nanoc_seed.nvm"

def verify_inputs():
    assert source_inputs(root) == manifest["sources"]
    assert bootstrap.tool_inputs() == manifest["tools"]
    assert {path: digest(path) for path in manifest["hosts"]} == manifest["hosts"]
    assert digest(seed) == manifest["artifacts"][seed.name]
    count = sum(map(len, (manifest[key] for key in ("sources", "tools", "hosts")))) + 1
    assert count == 1337
    print(f"I verify {count} source, tool, host and seed identities.", flush=True)

verify_inputs()
subprocess.run([root / "bin/nano_vm", "--verify-only", seed], check=True)
os.environ["NANO_REQUIRE_PURE_PRODUCER"] = "1"
from tests import test_native_regex_host_abi
test_native_regex_host_abi.STAGE1 = seed
suite = unittest.defaultTestLoader.loadTestsFromTestCase(test_native_regex_host_abi.PureRegexHostAbi)
assert suite.countTestCases() == 7
result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
verify_inputs()
raise SystemExit(not result.wasSuccessful())
