"""I record the actual producer inputs, refusals and executions for issue 1179."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.bootstrap_nanoisa import Bootstrap, source_inputs

OUT = ROOT / '.test_output' / 'nominal-array'
SEED = OUT / 'seed.nvm'
RUN = subprocess.run


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_seed():
    tools = {str(path.relative_to(ROOT)): digest(path) for path in (
        ROOT / 'bin/nano_virt', ROOT / 'bin/nano_vm', ROOT / 'bin/nanoc_c'
    )}
    sources = source_inputs(ROOT)
    env = {**os.environ, 'NANO_SHADOW_TIMEOUT_SECONDS': '30'}
    command = [ROOT / 'bin/nano_virt', 'src_nano/nanoc_v06.nano',
               '--emit-nvm', '--strip-debug', '-o', SEED]
    started = time.monotonic()
    result = RUN(command, cwd=ROOT, env=env, timeout=1800)
    receipt = {'argv': list(map(str, command)), 'sources': sources, 'tools': tools,
               'elapsed_seconds': time.monotonic() - started,
               'exit': result.returncode, 'deadline': 1800, 'shadow_deadline': 30}
    if result.returncode == 0:
        verify = RUN([ROOT / 'bin/nano_vm', '--verify-only', SEED], cwd=ROOT, timeout=30)
        receipt.update(seed_sha256=digest(SEED), verify_exit=verify.returncode)
        if verify.returncode == 0:
            receipt['host_closure'] = Bootstrap(ROOT, 1800, 30).imports(SEED)
    (OUT / 'seed.json').write_text(json.dumps(receipt, indent=2) + '\n')
    if sources != source_inputs(ROOT) or any(digest(ROOT / n) != h for n, h in tools.items()):
        raise SystemExit('My producer inputs changed during seed generation.')
    return receipt['exit'] or receipt.get('verify_exit', 1)


def capture(command, *args, **kwargs):
    argv = list(map(str, command))
    started = time.monotonic()
    result = RUN(command, *args, **kwargs)
    name = Path(argv[0]).name
    if name not in ('nanoc_c', 'nano_virt', 'nano_vm') and not Path(argv[0]).is_absolute():
        return result
    if not Path(argv[0]).is_absolute():
        return result
    capture.count += 1
    case = OUT / 'cases' / str(capture.count)
    case.mkdir(parents=True)
    details = {'argv': argv, 'exit': result.returncode,
               'elapsed_seconds': time.monotonic() - started, 'timeout': kwargs.get('timeout')}
    if '-o' in argv:
        output = Path(argv[argv.index('-o') + 1])
        source = next((Path(value) for value in argv[1:] if value.endswith('.nano')), None)
        if source is not None and source.is_file():
            for file in source.parent.glob('*.nano'):
                shutil.copyfile(file, case / file.name)
        if output.is_file():
            details['output_sha256'] = digest(output)
            if name != 'nanoc_c' or result.returncode:
                shutil.copyfile(output, case / 'output')
    (case / 'result.json').write_text(json.dumps(details, indent=2) + '\n')
    for stream in ('stdout', 'stderr'):
        value = getattr(result, stream)
        if isinstance(value, str):
            (case / stream).write_text(value)
        elif isinstance(value, bytes):
            (case / stream).write_bytes(value)
    return result


capture.count = 0


def matrix():
    if not SEED.is_file():
        raise SystemExit('I require my freshly verified self-hosted producer.')
    os.environ['NANO_NOMINAL_ARRAY_SELFHOST'] = str(SEED)
    wrapper = OUT / 'selfhost-producer'
    producer = shlex.join([str(ROOT / 'bin/nano_vm'), str(SEED), '--'])
    wrapper.write_text(f'#!/bin/sh\nexec {producer} "$@" --emit-nvm\n')
    wrapper.chmod(0o755)
    os.environ['NANOLANG_SOURCE_COMPILER'] = str(wrapper)
    subprocess.run = capture
    suites = unittest.defaultTestLoader.loadTestsFromNames([
        'tests.test_nominal_record_array_contracts',
        'tests.test_conditional_return',
        'tests.test_cseed_record_array_literals',
        'tests.test_native_record_names',
        'tests.test_parameter_nominal_metadata',
        'tests.test_reduce_nominal_values',
        'tests.test_empty_record_array_fields',
        'tests.test_concrete_union_array_contracts',
        'tests.test_record_array_projection',
        'tests.test_affine_ordinary_records',
        'tests.test_direct_call_record_identity',
    ])
    result = unittest.TextTestRunner(verbosity=2).run(suites)
    print(f'I retained {capture.count} commands.')
    return int(not result.wasSuccessful())


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    raise SystemExit({'seed': build_seed, 'matrix': matrix}[sys.argv[1]]())
