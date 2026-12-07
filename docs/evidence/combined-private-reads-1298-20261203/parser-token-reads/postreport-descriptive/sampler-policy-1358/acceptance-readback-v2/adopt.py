"""I adopt only my accepted exact entry and restore its predecessor on smoke failure."""
import hashlib
import json
import os
import resource
from pathlib import Path
import signal
import subprocess
import sys
import time
import types

D = Path(__file__).resolve().parent
R = Path.cwd()
B = D.parent.parent
K = 'sampler1358-metadata-v2-complete'


def need(value, message):
    if not value:
        raise RuntimeError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2, 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (150, 152))
    def terminated(signum, frame):
        raise KeyboardInterrupt('I retain cancellation during guarded adoption.')
    signal.signal(signal.SIGTERM, terminated)
    invocation = json.loads((B / (K + '-invocation.json')).read_bytes())
    review_raw = (B / (K + '-review.json')).read_bytes()
    review = json.loads(review_raw)['structured_output']
    need(invocation['kind'] == K and invocation['exit_code'] == 0 and not invocation['timed_out'] and
         invocation['sources_unchanged'] is True and
         invocation['source_before_sha256'] == invocation['source_after_sha256'] and
         invocation['tools'] == ['Read', 'Glob', 'Grep'] and invocation['restricted'] is True and
         invocation['mcp_servers'] == [] and invocation['nested_agents_allowed'] is False and
         invocation['source_edits_allowed'] is False and review['verdict'] == 'approve' and
         review['scope'] == 'sampler policy complete metadata and selection controls' and
         sha(review_raw) == invocation['review_sha256'] and
         sha((B / (K + '-prompt.txt')).read_bytes()) == invocation['prompt_sha256'],
         'I require actual COMPLETE approval before loading my adoption gate.')
    gate_path = D / 'adoption_gate.py'
    need(sha(gate_path.read_bytes()) == invocation['source_before_sha256'][str(gate_path.relative_to(R))],
         'I load only my exact reviewed independent results gate.')
    gate = types.ModuleType('_sampler1358_adoption_gate')
    gate.__file__ = str(gate_path)
    exec(compile(gate_path.read_bytes(), str(gate_path), 'exec', dont_inherit=True,
                 optimize=sys.flags.optimize), gate.__dict__)
    plan, results, metadata = gate.require_results(R, D, entry_after=False)
    config = json.loads((D.parent / 'api-import-acceptance/inputs.json').read_bytes())
    interpreter = config['interpreters']['3.12.3']
    need(sys.executable == interpreter['executable'] and sys.version == interpreter['sys_version'] and
         gate.digest(sys.executable) == interpreter['executable_sha256'] and
         sys.flags.isolated == sys.flags.no_site == sys.flags.no_user_site == sys.flags.ignore_environment ==
         sys.flags.dont_write_bytecode == sys.flags.safe_path == 1 and sys.flags.optimize == 0,
         'I retain my exact isolated normal adoption interpreter.')
    volume = Path('/vol1')
    output = Path(metadata['report_path']).parent / 'adoption'
    admissions = []

    def admit(parent, kind, metadata_path=False):
        need(os.path.ismount(volume) and volume == volume.resolve(strict=True),
             'I require my actual canonical work volume before allocation.')
        a, b = os.statvfs(volume).f_favail, os.statvfs(parent).f_favail
        need(a > 1000 and b > 1000 and (metadata_path or parent.stat().st_dev == volume.stat().st_dev),
             'I retain strict actual-volume and allocation-parent inode admissions.')
        admissions.append(dict(kind=kind,volume_free_inodes=a,parent_free_inodes=b,
                               monotonic_ns=time.monotonic_ns()))

    record = dict(complete=False,adopted=False,rolled_back=False,retries=0,admissions=admissions,
                  metadata_report_sha256=metadata['report_sha256'],
                  results_invocation_sha256=gate.digest(B / (gate.RESULTS + '-invocation.json')),workers=[])
    admit(D, 'exclusive adoption reservation', True)
    with (D / 'adoption-reservation.json').open('x') as stream:
        json.dump(dict(output=str(output),results_invocation_sha256=record['results_invocation_sha256'],
                       metadata_report_sha256=metadata['report_sha256'],retry_allowed=False),stream,indent=2)
    admit(output.parent, 'adoption output')
    output.mkdir(mode=0o700)
    entry = B / 'selected_epoch.py'
    changed = False

    def replace(raw, expected_current, phase):
        need(gate.digest(entry) == expected_current and entry == entry.resolve(strict=True) and
             entry.stat().st_nlink == 1, 'I replace only the exact current external entry.')
        temp = entry.with_name('.selected_epoch.1358-' + phase + '.tmp')
        admit(entry.parent, 'atomic entry ' + phase, True)
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, entry.stat().st_mode & 0o777)
        try:
            with os.fdopen(fd, 'wb') as stream:
                need(stream.write(raw) == len(raw), 'I require a complete exact entry image.')
                stream.flush()
                os.fsync(stream.fileno())
            need(sha(temp.read_bytes()) == sha(raw), 'I verify the complete temporary entry bytes.')
            os.replace(temp, entry)
            directory = os.open(entry.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            need(gate.digest(entry) == sha(raw), 'I verify the actual atomically installed entry hash.')
        finally:
            if temp.exists():
                temp.unlink()

    def save():
        admit(output, 'adoption progress receipt')
        raw = (json.dumps(record,sort_keys=True,indent=2) + '\n').encode()
        need(len(raw) <= 1024**2, 'I retain my adoption receipt byte cap.')
        (output / 'result.json').write_bytes(raw)

    try:
        # I set this before rename so every possible partial adoption enters rollback.
        changed = True
        replace((D / 'selected_epoch.pending.py.txt').read_bytes(),plan['current_external_sha256'],'adopt')
        record['adopted'] = True
        for mode in config['modes']:
            admit(output, 'smoke directory ' + mode['name'])
            directory = output / mode['name']
            directory.mkdir(mode=0o700)
            argv = ['/usr/bin/env','-i','PATH=/usr/bin:/bin','LANG=C.UTF-8','LC_ALL=C.UTF-8',
                    'TMPDIR=/vol1/nanolang/tmp','/usr/bin/timeout','--signal=TERM','--kill-after=2s','30s',
                    mode['executable'],'-I','-S','-B','-P'] + (['-O'] if mode['optimized'] else []) + [
                    str(D / 'entry-smoke.py'),mode['name']]
            row = dict(mode=mode['name'],argv=argv,cwd=str(R))
            record['workers'].append(row)
            admit(directory, 'smoke stdout')
            stdout = (directory / 'stdout.json').open('xb')
            admit(directory, 'smoke stderr')
            stderr = (directory / 'stderr.txt').open('xb')
            start = time.monotonic()
            with stdout, stderr:
                child = subprocess.Popen(argv,cwd=R,stdout=stdout,stderr=stderr,start_new_session=True)
                row['pid'] = child.pid
                try:
                    row['exit_code'] = child.wait(timeout=34)
                except BaseException:
                    try:
                        os.killpg(child.pid,signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
                    row['supervisor_failed'] = True
                    row['exit_code'] = child.returncode
                    raise
            row.update(seconds=time.monotonic()-start,
                       stdout_sha256=gate.digest(directory / 'stdout.json'),
                       stderr_sha256=gate.digest(directory / 'stderr.txt'))
            need(row['exit_code'] == 0 and (directory / 'stderr.txt').read_bytes() == b'',
                 'I require each exact bounded external-entry smoke to succeed.')
            row['receipt'] = json.loads((directory / 'stdout.json').read_bytes())
            need(row['receipt']['complete'] is True and row['receipt']['mode'] == mode['name'] and
                 len(row['receipt']['startup']) == 2,
                 'I retain both actual safe-prefix startup actions in every mode.')
            save()
        record['complete'] = True
        record['entry_sha256'] = gate.digest(entry)
        record['native_execution'] = False
        record['independent_full_reader_checked'] = False
        save()
    except BaseException as error:
        record['failure'] = dict(type=type(error).__name__,message=str(error)[:2048])
        if changed:
            try:
                current = gate.digest(entry)
                if current == plan['pending_external_sha256']:
                    replace((D / 'selected_epoch.before.py.txt').read_bytes(),current,'rollback')
                need(gate.digest(entry) == plan['current_external_sha256'],
                     'I verify the exact predecessor after a failed adoption.')
                record.update(adopted=False,rolled_back=True)
            except BaseException as secondary:
                record['rollback_error'] = dict(type=type(secondary).__name__,message=str(secondary)[:2048])
                save()
                raise secondary from error
        save()
        raise
    print(json.dumps(dict(complete=True,adopted=True,modes=4,startup_children=8,
                          entry_sha256=record['entry_sha256'],result=str(output / 'result.json'))),flush=True)


if __name__ == '__main__':
    main()
