"""I observe the exact failed combined seed with my frozen sampler."""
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
    original.PRODUCT = '6da08eace402a19ebac72a3ea5d5fe3260b1d6a4'
    original.RUN = 47270684471
    original.JOB = 144832280349
    original.ARTIFACT = 15812373275
    original.ZIP_BYTES = 73698936
    original.ZIP_SHA = 'c4f30c07fc3bc93658d0d14c5bb5441529e602137e8b9dc89cd07f620427fc09'
    original.main()

if __name__ == '__main__':
    main()
