"""I observe the exact failed receiver seed with my frozen sampler."""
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
    original.PRODUCT = '4712ae8e2e70f7f2b877f33cc417695f2e342f97'
    original.RUN = 47238331254
    original.JOB = 144723078375
    original.ARTIFACT = 15791961309
    original.ZIP_BYTES = 73694814
    original.ZIP_SHA = '9eb27f27c13a3cf968229ee780fc286a81527d3946793c14b3bd62ef2db26622'
    original.main()

if __name__ == '__main__':
    main()
