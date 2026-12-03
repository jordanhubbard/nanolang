"""I observe the exact failed private Value-copy seed with my frozen sampler."""
import hashlib
from pathlib import Path

import ci_current_emitter_cpu as original
import ci_darwin_emitter_cpu as cpu
import ci_selfhosted_compound_audit as guard

PINS = {
    'ci_current_emitter_cpu.py': '16d9ce82fb716a60c736e33a7c239ee947d010289db6b3bf702a0fbd0240768a',
    'ci_darwin_emitter_cpu.py': '439e59026346a6f5df75f0f90320960c7bda50833414d4bb062dc6429dbb07b5',
    'ci_selfhosted_compound_audit.py': '889be5cbbe7fcbdfd05a40dac7076f6f88413f5c253c3f5e205d41972391259b',
}

def main():
    for module in [original,cpu,guard]:
        path = Path(module.__file__)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == PINS[path.name]
    original.PRODUCT = '08e38a2a83a6981ababd0f587c5d19676a07e0c6'
    original.RUN = 47171708592
    original.JOB = 144486543324
    original.ARTIFACT = 15761473180
    original.ZIP_BYTES = 73685057
    original.ZIP_SHA = '05d2f7c7cfc613bf2714421f4ac2f23aed50a14dafaccdfea17e1d83caa72880'
    original.main()

if __name__ == '__main__':
    main()
