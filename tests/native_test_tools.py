"""I select the native tools for the nvm2c fixtures."""

import os
from pathlib import Path

BIN = Path(os.environ.get("NANOLANG_TEST_BIN_DIR", Path(__file__).resolve().parents[1] / "bin"))
