from pathlib import Path
import subprocess
import sys
import unittest
from tests import test_shadow_late_completion as late

flags = ["-O3"] if sys.argv[1] == "o3" else [
    "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
    "-fno-omit-frame-pointer",
]

def build(directory, source, name):
    binary = Path(directory) / name
    subprocess.run(["cc", "-std=c99", "-D_POSIX_C_SOURCE=200809L", "-Wall",
                    "-Wextra", "-Werror", "-Isrc", *flags, "-x", "c", "-",
                    "-o", binary], input=source, text=True, check=True, timeout=60)
    return binary

late.build = build
suite = unittest.TestSuite(late.LateShadowCompletion(name) for name in (
    "test_helper_outcomes", "test_runtime_header_rejects_late_reap"))
sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
