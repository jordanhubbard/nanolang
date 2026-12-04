"""I observe the exact failed parser token-read seed with my frozen sampler."""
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
    original.PRODUCT = '0f6dd5c800aae08255eb2723ff558d79ebb0ed82'
    original.RUN = 47286700403
    original.JOB = 144884986932
    original.ARTIFACT = 15820490186
    original.ZIP_BYTES = 73707837
    original.ZIP_SHA = '493e7b7d01a5b6c85155cf87f98a810ca317c56956853ec1e9ae53d25d7e7564'
    original.main()

if __name__ == '__main__':
    main()
