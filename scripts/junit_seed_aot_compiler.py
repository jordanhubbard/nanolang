#!/usr/bin/env python3
"""I adapt my original corpus compiler call to the existing native publisher."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ci_qualification_storage import archive_success


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def native_format(path):
    with Path(path).open('rb') as stream:
        header = stream.read(32)
    if header[:6] == b'\x7fELF\x02\x01' and len(header) >= 20:
        machine = struct.unpack('<H', header[18:20])[0]
        if machine in (62, 183):
            return {'format': 'ELF64', 'architecture': {62: 'x86_64', 183: 'arm64'}[machine]}
    if header[:4] == b'\xcf\xfa\xed\xfe' and len(header) >= 8:
        machine = struct.unpack('<I', header[4:8])[0]
        if machine in (0x01000007, 0x0100000c):
            return {'format': 'Mach-O64', 'architecture': {0x01000007: 'x86_64', 0x0100000c: 'arm64'}[machine]}
    raise ValueError('I require an actual supported native image, not bytecode or a wrapper script.')


class CompileInterrupted(Exception):
    def __init__(self, signum):
        self.signum = signum
        super().__init__('I stopped the owned compilation process group after signal ' + str(signum))


def stop_group(process):
    if process is not None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)


def prepare_driver(root, module, observations):
    """I build and verify the publisher driver before starting any corpus case."""
    root, module, observations = Path(root).resolve(), Path(module).absolute(), Path(observations)
    observations.mkdir(parents=True, exist_ok=False)
    if module.exists() or module.is_symlink():
        raise FileExistsError('I refuse an existing publisher driver: ' + str(module))
    module.parent.mkdir(parents=True, exist_ok=True)
    commands = [
        [root/'bin/nano_virt', HERE.parent/'tests/junit_seed_aot_driver.nano', '--emit-nvm', '-o', module],
        [root/'bin/nano_vm', '--verify-only', module],
    ]
    rows = []
    for index, command in enumerate(commands):
        with (observations/f'{index}.stdout').open('wb') as out, (observations/f'{index}.stderr').open('wb') as err:
            process = subprocess.Popen(list(map(str, command)), cwd=root, stdout=out, stderr=err,
                                       start_new_session=True)
            try:
                status = process.wait(timeout=600 if index == 0 else 60)
            except BaseException:
                stop_group(process)
                raise
        rows.append({'argv': list(map(str, command)), 'exit_code': status})
        save(observations/'preparation.json', {'qualification': False, 'commands': rows})
        if status:
            raise RuntimeError('I could not prepare my existing production native publisher.')
    if not module.is_file() or not module.stat().st_size:
        raise RuntimeError('I require the actual verified publisher module.')
    save(observations/'preparation.json', {'qualification': False, 'commands': rows,
         'module_sha256': digest(module), 'driver_source_sha256': digest(HERE.parent/'tests/junit_seed_aot_driver.nano')})


def compile_source(root, source, output, driver, observations):
    """I preserve the runner's timer and publish only after every phase succeeds."""
    root, source = Path(root).resolve(), Path(source).resolve(strict=True)
    output, driver = Path(output).absolute(), Path(driver).resolve(strict=True)
    output = output.parent.resolve()/output.name
    owned = (root/'.test_output').resolve()
    if not output.is_relative_to(owned) or output.is_dir() or output.is_symlink():
        raise ValueError('I require a runner-owned regular output below .test_output.')
    if not source.is_relative_to(root/'tests') or source.suffix != '.nano':
        raise ValueError('I require an original corpus source below tests/.')
    observations = Path(observations).resolve()
    observations.mkdir(parents=True, exist_ok=True)
    case = Path(tempfile.mkdtemp(prefix=output.name+'-', dir=observations))
    stage = Path(tempfile.mkdtemp(prefix='.junit-seed-aot-', dir=output.parent))
    module, program = stage/'program.nvm', stage/'program'
    shutil.copyfile(source, stage/'source.nano')
    guarded = [source, driver, root/'bin/nano_virt', root/'bin/nano_vm',
               root/'bin/nvm2c', root/'bin/nano_aot_runtime.o']
    before = {str(path): digest(path) for path in guarded}
    record = {'qualification': False, 'source': str(source), 'output': str(output),
              'staging': str(stage), 'before': before, 'commands': [], 'published': False,
              'terminal': False, 'budget_seconds': 120,
              'selected_environment': {n: os.environ.get(n) for n in
                  ['NANO_CC', 'CC', 'NANO_CFLAGS', 'NANO_LDFLAGS', 'LDFLAGS']}}
    current = None
    handlers = {n: signal.getsignal(n) for n in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT)}
    inherited = signal.getitimer(signal.ITIMER_REAL)
    record['inherited_timer_seconds'] = inherited[0]
    own_timer = inherited[0] == 0
    start = time.monotonic()

    def interrupted(signum, frame):
        raise CompileInterrupted(signum)

    for signum in handlers:
        signal.signal(signum, interrupted)
    if own_timer:
        signal.setitimer(signal.ITIMER_REAL, 120)
    save(case/'result.json', record)
    status = 1
    try:
        commands = [
            ('producer', [root/'bin/nano_virt', source, '--emit-nvm', '-o', module]),
            ('verify', [root/'bin/nano_vm', '--verify-only', module]),
            ('publisher', [root/'bin/nano_vm', driver, '--', module, program, root]),
        ]
        for label, command in commands:
            row = {'phase': label, 'argv': list(map(str, command))}
            record['commands'].append(row)
            save(case/'result.json', record)
            with (case/(label+'.stdout')).open('wb') as out, (case/(label+'.stderr')).open('wb') as err:
                mask = signal.pthread_sigmask(signal.SIG_BLOCK, handlers)
                try:
                    current = subprocess.Popen(row['argv'], cwd=root, stdout=out, stderr=err,
                        start_new_session=True,
                        preexec_fn=lambda: signal.pthread_sigmask(signal.SIG_SETMASK, mask))
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, mask)
                row['pid'] = current.pid
                save(case/'result.json', record)
                row['exit_code'] = current.wait()
                stop_group(current)
                current = None
            if row['exit_code']:
                status = row['exit_code'] if row['exit_code'] > 0 else 128-row['exit_code']
                break
        else:
            record['native_image'] = native_format(program)
            record['program_sha256'] = digest(program)
            record['module_sha256'] = digest(module)
            after = {str(path): digest(path) for path in guarded}
            record['after'] = after
            if after != before:
                raise RuntimeError('I refuse changed source, publisher or product tools.')
            record['archive_sha256'] = archive_success(stage, case/'products.tar.gz', remove=False)
            os.replace(program, output)
            record['published'] = True
            shutil.rmtree(stage)
            status = 0
    except CompileInterrupted as error:
        record['interrupted_signal'] = error.signum
        status = 128+error.signum
    except BaseException as error:
        record['exception'] = repr(error)
        status = 1
    finally:
        stop_group(current)
        if own_timer:
            signal.setitimer(signal.ITIMER_REAL, 0)
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        record.update(terminal=True, exit_code=status, elapsed_seconds=time.monotonic()-start)
        save(case/'result.json', record)
    if status:
        print('I could not publish the C-produced native corpus product; evidence: '+str(case), file=sys.stderr)
        for path in sorted(case.glob('*.stderr')):
            sys.stderr.buffer.write(path.read_bytes())
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(os.environ.get('NANOLANG_AOT_PRODUCT_ROOT', HERE.parent))
    driver = Path(os.environ['NANOLANG_AOT_DRIVER'])
    observations = Path(os.environ['NANOLANG_AOT_OBSERVATIONS'])
    try:
        return compile_source(root, args.source, args.output, driver, observations)
    except (OSError, ValueError) as error:
        print('I refuse this corpus invocation: '+str(error), file=sys.stderr)
        return 1

if __name__ == '__main__':
    sys.exit(main())
