"""I observe one owned Darwin shadow child; I change no product limits."""
from pathlib import Path
import hashlib
import json
import os
import re
import queue
import threading
import selectors
import shlex
import signal
import subprocess
import time


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def observer_source(root, sample_window_ms=None):
    source = (root / 'scripts/ci_darwin_shadow_lifecycle.c').read_text()
    # I retain the existing identity, kqueue and controls. Only this private
    # observer's duration and polling interval differ from the existing helper.
    assert source.count('limit > 30000') == 1
    assert source.count('struct timespec timeout = {0, 1000000L};') == 1
    source = source.replace('limit > 30000', 'limit > 60000').replace(
        'struct timespec timeout = {0, 1000000L};',
        'struct timespec timeout = {0, 10000000L};')
    if sample_window_ms is not None:
        assert type(sample_window_ms) is int and 0 < sample_window_ms <= 60000
        statement = 'if (snapshot(output, pid, parent, &identity) < 0) { result = 2; break; }'
        assert source.count(statement) == 1
        source = source.replace(statement,
            'if (now_ns() - start < UINT64_C(' + str(sample_window_ms * 1000000) + ') &&\n'
            '            snapshot(output, pid, parent, &identity) < 0) { result = 2; break; }')
        # I establish this control's blocked-child precondition before its timer.
        before = '    int observed = observe(child, getpid(), blocked ? 100 : 1000, output, trigger[0]);'
        assert source.count(before) == 1
        source = source.replace(before,
            '    uint64_t clocks[2] = {0};\n'
            '    bool marked = blocked ? transfer(marker[0], clocks, sizeof clocks, false) : false;\n' + before)
        after = '    uint64_t clocks[2] = {0};\n    bool marked = transfer(marker[0], clocks, sizeof clocks, false);'
        assert source.count(after) == 1
        source = source.replace(after, '    if (!blocked) marked = transfer(marker[0], clocks, sizeof clocks, false);')
    return source


def prepare(root, directory, sample_window_ms=None):
    source = observer_source(root, sample_window_ms)
    (directory / 'cpu-observer.c').write_text(source)
    argv = shlex.split(os.environ.get('CC', 'cc')) + [
        '-O2', '-Wall', '-Wextra', '-Werror', str(directory / 'cpu-observer.c'),
        '-o', str(directory / 'cpu-observer')]
    result = subprocess.run(argv, capture_output=True, timeout=30)
    (directory / 'cpu-build.stdout').write_bytes(result.stdout)
    (directory / 'cpu-build.stderr').write_bytes(result.stderr)
    save(directory / 'cpu-build.json', dict(argv=argv, returncode=result.returncode))
    result.check_returncode()
    controls = {}
    for kind in ['success', 'late', 'blocked']:
        run = subprocess.run([str(directory / 'cpu-observer'), '--control', kind,
                              str(directory / ('cpu-control-' + kind + '.jsonl'))],
                             capture_output=True, timeout=5)
        controls[kind] = dict(returncode=run.returncode, stdout=run.stdout.decode(),
                              stderr=run.stderr.decode())
        save(directory / 'cpu-controls.json', controls)
        run.check_returncode()
    save(directory / 'cpu-observer-identity.json', {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [directory / 'cpu-observer.c', directory / 'cpu-observer']})


def identity(pid, parent, executable):
    result = subprocess.run(['/bin/ps', '-p', str(pid), '-o', 'ppid=,comm='],
                            capture_output=True, text=True, timeout=2, check=True)
    fields = result.stdout.strip().split(None, 1)
    if len(fields) != 2 or int(fields[0]) != parent or fields[1] != str(executable):
        raise RuntimeError('I refuse a different shadow-child identity: ' + result.stdout)
    return result.stdout


def communicate_observed(process, root, directory, timeout=300, body_only=False, sample_seconds=8, cleanup_only=False):
    """I drain both original pipes, preserving bytes, while observing phases."""
    if type(sample_seconds) is not int or not 1 <= sample_seconds <= 8:
        raise ValueError('I require an observer stack window from one to eight seconds.')
    if body_only and cleanup_only:
        raise ValueError('I require one observation mode.')
    sample_phases = (['report-returned'] if cleanup_only else
                     ['dispatch-start'] if body_only else ['dispatch-start', 'report-returned'])
    begin = time.monotonic()
    buffers = {process.stdout: bytearray(), process.stderr: bytearray()}
    incoming = queue.Queue()
    stop = threading.Event()
    def pump():
        # I keep draining while the controller verifies identities or starts a
        # sampler. Nonblocking I/O also bounds cleanup if an escaped descendant
        # retains a pipe after the owned command has been stopped.
        selector = selectors.DefaultSelector()
        try:
            for stream in buffers:
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, selectors.EVENT_READ)
            while selector.get_map() and not stop.is_set():
                for key, _ in selector.select(.05):
                    try:
                        chunk = os.read(key.fileobj.fileno(), 65536)
                    except BlockingIOError:
                        continue
                    incoming.put((key.fileobj, chunk))
                    if not chunk:
                        selector.unregister(key.fileobj)
        except BaseException as error:
            incoming.put((None,error))
        finally:
            selector.close()
    drainer = threading.Thread(target=pump, daemon=True)
    drainer.start()
    open_pipes = len(buffers)
    observations = []
    workers = []
    handles = []
    child_pid = None
    terminal_seen = {}
    decoder = json.JSONDecoder()
    offset = 0
    error = None

    def launch_sample(phase, event):
        nonlocal child_pid
        if event['pid'] <= 1 or not event['clock_ok']:
            raise RuntimeError('I refuse an invalid shadow phase.')
        if child_pid is None:
            child_pid = event['pid']
        if event['pid'] != child_pid:
            raise RuntimeError('I refuse a changed shadow child.')
        found = identity(child_pid, process.pid, root / 'bin/nanoc_c')
        if not workers:
            out = (directory / 'cpu-helper.stdout').open('wb')
            err = (directory / 'cpu-helper.stderr').open('wb')
            handles.extend([out, err])
            argv = [str(directory / 'cpu-observer'), str(child_pid),
                    str(process.pid), '60000', str(directory / 'cpu.jsonl')]
            helper = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=out,
                                      stderr=err, start_new_session=True)
            workers.append((helper, 'cpu', time.monotonic(), argv))
            helper.stdin.write(b'g'); helper.stdin.close()
            # The existing helper flushes its identity snapshot and armed event
            # together. I require that receipt before asking Apple to attach.
            deadline = time.monotonic() + 2
            while True:
                log = directory / 'cpu.jsonl'
                raw = log.read_text() if log.exists() else ''
                rows = [json.loads(line) for line in raw.split('\n')[:-1]]
                if any(row.get('event') == 'armed' for row in rows):
                    sample = next(row for row in rows if row['event'] == 'sample')
                    if (sample['usage_result'] != 0 or sample['bsd_result'] <= 0 or
                        sample['parent'] != process.pid or not sample['start_absolute']):
                        raise RuntimeError('I refuse an unverified CPU target.')
                    break
                if helper.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('I have no armed CPU identity receipt.')
                time.sleep(.01)
        out = (directory / (phase + '.sample.stdout')).open('wb')
        err = (directory / (phase + '.sample.stderr')).open('wb')
        handles.extend([out, err])
        argv = ['/usr/bin/sample', str(child_pid), str(sample_seconds), '10', '-file',
                str(directory / (phase + '.sample.txt'))]
        started = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        sampler = subprocess.Popen(argv, stdout=out, stderr=err, start_new_session=True)
        workers.append((sampler, phase, time.monotonic(), argv))
        observations.append(dict(phase=phase, event=event, child_identity=found,
                                 sampler_pid=sampler.pid, argv=argv,
                                 before_launch_ns=started, after_launch_ns=time.clock_gettime_ns(time.CLOCK_MONOTONIC)))
        save(directory / 'cpu-sampling.json', observations)

    try:
        while open_pipes:
            remaining = timeout - (time.monotonic() - begin)
            if remaining <= 0:
                raise subprocess.TimeoutExpired(process.args, timeout)
            try:
                stream, chunk = incoming.get(timeout=min(.05, remaining))
            except queue.Empty:
                stream = chunk = None
            if stream is None and isinstance(chunk, BaseException):
                raise chunk
            if stream is not None:
                if not chunk:
                    open_pipes -= 1
                else:
                    buffers[stream].extend(chunk)
                    if stream is process.stderr:
                        text = buffers[stream].decode('utf-8', errors='replace')
                        while True:
                            position = text.find('{"event":"cseed-shadow-phase"', offset)
                            if position < 0:
                                break
                            try:
                                row, size = decoder.raw_decode(text[position:])
                            except json.JSONDecodeError:
                                break
                            offset = position + size
                            if row['phase'] in sample_phases:
                                launch_sample(row['phase'], row)
            for worker, kind, started, argv in workers:
                if worker.poll() is not None and worker.pid not in terminal_seen:
                    terminal_seen[worker.pid] = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                if kind != 'cpu' and worker.poll() is None and time.monotonic()-started > 60:
                    # A stuck sampler invalidates observation, not the product.
                    # I stop only this Popen-owned sampler and keep draining.
                    worker.kill()
        process.wait(timeout=max(.001, timeout-(time.monotonic()-begin)))
    except BaseException as caught:
        error = caught
        if process.poll() is None:
            # I own this session, as in the original diagnostic. I never signal
            # a PID discovered through phase text or ps.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=10)
        deadline = time.monotonic()+5
        while open_pipes and time.monotonic() < deadline:
            try:
                stream, chunk = incoming.get(timeout=.05)
            except queue.Empty:
                continue
            if stream is None:
                continue
            if chunk:
                buffers[stream].extend(chunk)
            else:
                open_pipes -= 1
    finally:
        stop.set(); drainer.join(timeout=1)
        if drainer.is_alive():
            error = RuntimeError('I could not stop my pipe observer.')
        results = []
        for worker, kind, started, argv in workers:
            timed_out = False
            try:
                result = worker.wait(timeout=5 if kind == 'cpu' else 30)
            except subprocess.TimeoutExpired:
                timed_out = True
                worker.kill()
                result = worker.wait(timeout=5)
            results.append(dict(kind=kind, pid=worker.pid, argv=argv,
                                returncode=result, forced_stop=timed_out,
                                terminal_seen_ns=terminal_seen.get(worker.pid, time.clock_gettime_ns(time.CLOCK_MONOTONIC))))
        for handle in handles:
            handle.close()
        (directory / 'command.stdout.raw').write_bytes(bytes(buffers[process.stdout]))
        (directory / 'command.stderr.raw').write_bytes(bytes(buffers[process.stderr]))
        stdout = bytes(buffers[process.stdout]).decode('utf-8', errors='replace')
        stderr = bytes(buffers[process.stderr]).decode('utf-8', errors='replace')
        (directory / 'command.stdout').write_text(stdout)
        (directory / 'command.stderr').write_text(stderr)
        save(directory / 'cpu-workers.json', results)
        save(directory / 'cpu-observation-status.json', dict(
            error=None if error is None else repr(error), qualification=False,
            original_release_gate_passed=False,
            context='I sample a fresh worker/cache/SDK with the exact retained failed seed. Sampling perturbs timing; CPU snapshots are bracketed, not atomic.'))
    if error is not None:
        raise error
    if [row['phase'] for row in observations] != sample_phases:
        raise RuntimeError('I require the selected actual sampling windows.')
    if any(row['returncode'] != 0 or row['forced_stop'] for row in results):
        raise RuntimeError('I require terminal successful observer processes.')
    try:
        if cleanup_only:
            validate_body(directory, process.pid, child_pid, cleanup=True)
        else:
            (validate_body if body_only else validate)(directory, process.pid, child_pid)
    except BaseException as caught:
        save(directory/'cpu-validation.json',dict(passed=False,error=repr(caught)))
        raise
    save(directory/'cpu-validation.json',dict(passed=True))
    return stdout, stderr


def cpu_identity_records(directory, parent, child):
    rows = [json.loads(line) for line in (directory / 'cpu.jsonl').read_text().splitlines()]
    samples = [row for row in rows if row['event'] == 'sample']
    if len(samples) < 10 or rows[-1].get('event') != 'end' or rows[-1]['result'] != 0:
        raise RuntimeError('I require complete CPU observations through child exit.')
    clocks = [r for r in rows if r['event'] == 'clock']
    if len(clocks) != 1 or clocks[0]['numer'] <= 0 or clocks[0]['denom'] <= 0:
        raise RuntimeError('I require the actual host Mach timebase.')
    numer, denom = clocks[0]['numer'], clocks[0]['denom']
    exit_positions = [i for i, r in enumerate(rows) if r['event'] == 'process-event']
    if (len(exit_positions) != 1 or rows[exit_positions[0]]['ident'] != child or
            rows[exit_positions[0]]['filter'] != -5 or
            not rows[exit_positions[0]]['fflags'] & 0x80000000 or
            rows[exit_positions[0]]['flags'] & 0x4000):
        raise RuntimeError('I require one retained process exit event.')
    usable = []
    for index, row in enumerate(rows):
        if row['event'] != 'sample':
            continue
        # The existing collector can retain one failed read after NOTE_EXIT.
        # I preserve it, exclude its counters, and require the complete preceding
        # successful identity sequence rather than treating zeroes as CPU time.
        if row['usage_result'] or row['bsd_result'] <= 0:
            if index < exit_positions[0]:
                raise RuntimeError('I refuse failed CPU identity reads before child exit.')
            continue
        if row['pid'] != child or row['parent'] != parent or row['before_ns'] > row['after_ns']:
            raise RuntimeError('I refuse different CPU ownership or reversed brackets.')
        usable.append(row)
    stable = {(r['start_absolute'], r['birth_seconds'], r['birth_microseconds']) for r in usable}
    if len(stable) != 1 or not next(iter(stable))[0]:
        raise RuntimeError('I refuse a changed process birth identity.')
    if len(usable) < 10 or any(b['user_time'] < a['user_time'] or b['system_time'] < a['system_time']
                               or b['before_ns'] < a['after_ns'] for a, b in zip(usable, usable[1:])):
        raise RuntimeError('I refuse invalid cumulative CPU counters.')
    return samples, usable, numer, denom


def validate(directory, parent, child):
    samples, usable, numer, denom = cpu_identity_records(directory, parent, child)
    # Retain parsed phases independently of the driver's original eight-frame
    # acceptance assertions, which still run after this observer returns.
    text = (directory / 'command.stderr').read_text()
    decoder = json.JSONDecoder(); phases = {}; offset = 0
    while True:
        position = text.find('{"event":"cseed-shadow-phase"', offset)
        if position < 0:
            break
        row, length = decoder.raw_decode(text[position:]); offset = position+length
        phases[row['phase']] = row
    ns = lambda r: r['monotonic_seconds']*10**9+r['monotonic_nanoseconds']
    readings = []
    for start, end in [('dispatch-start', 'report-start'), ('report-returned', 'dispatch-returned')]:
        a, b = phases[start], phases[end]
        if any(r['pid'] != child or not r['clock_ok'] for r in [a,b]):
            raise RuntimeError('I refuse different phase ownership or failed clocks.')
        inside = [r for r in usable if r['before_ns'] >= ns(a) and r['after_ns'] <= ns(b)]
        if len(inside) < 2:
            raise RuntimeError('I require CPU readings inside both intervals.')
        first, last = inside[0], inside[-1]
        readings.append(dict(start=start, end=end, first=first, last=last,
            phase_wall_seconds=(ns(b)-ns(a))/1e9,
            observed_wall_seconds=(last['before_ns']-first['after_ns'])/1e9,
            observed_user_ticks=last['user_time']-first['user_time'],
            observed_system_ticks=last['system_time']-first['system_time'],
            observed_user_seconds=((last['user_time']-first['user_time'])*numer//denom)/1e9,
            observed_system_seconds=((last['system_time']-first['system_time'])*numer//denom)/1e9,
            omitted_start_bracket_ns=first['before_ns']-ns(a),
            omitted_end_bracket_ns=ns(b)-last['after_ns']))
    observations = json.loads((directory/'cpu-sampling.json').read_text())
    workers = json.loads((directory/'cpu-workers.json').read_text())
    for row, end in zip(observations, ['report-start', 'dispatch-returned']):
        sample = (directory/(row['phase']+'.sample.txt')).read_text()
        if not re.search(r'(?m)^Process:\s+nanoc_c \['+str(child)+r'\]', sample):
            raise RuntimeError('I require the actual shadow child in Apple sample headers.')
        if 'Call graph:' not in sample or not re.search(r'(?m)^\s+\d+\s', sample.partition('Call graph:')[2]):
            raise RuntimeError('I require actual Apple call graph samples.')
        worker = next(w for w in workers if w['pid'] == row['sampler_pid'])
        if (row['before_launch_ns'] < ns(phases[row['phase']]) or
                worker['terminal_seen_ns'] >= ns(phases[end])):
            raise RuntimeError('I refuse a stack window crossing my phase boundary.')
    save(directory/'cpu-readback.json', dict(parent_pid=parent, child_pid=child,
        samples=len(samples), usable_samples=len(usable), intervals=readings,
        mach_timebase=dict(numer=numer,denom=denom), descendants_cpu_included=False,
        qualification=False, original_release_gate_passed=False,
        limits='I report counter deltas for interior bracketed observations, not complete phase CPU. Apple sampling perturbs timing.'))


def validate_body(directory, parent, child, cleanup=False):
    """I validate one interior phase observation, including a failed product."""
    samples, usable, numer, denom = cpu_identity_records(directory, parent, child)
    text = (directory / 'command.stderr').read_text()
    decoder = json.JSONDecoder(); phases = {}; offset = 0
    while True:
        position = text.find('{"event":"cseed-shadow-phase"', offset)
        if position < 0:
            break
        row, size = decoder.raw_decode(text[position:]); offset = position + size
        if row['phase'] in phases:
            raise RuntimeError('I refuse duplicate phase events.')
        phases[row['phase']] = row
    phase = 'report-returned' if cleanup else 'dispatch-start'
    end_phase = 'dispatch-returned' if cleanup else 'report-start'
    start = phases[phase]; supervisor = phases['supervisor-status']
    end = phases.get(end_phase, supervisor)
    if (start['pid'] != child or not start['clock_ok'] or
            supervisor['pid'] != parent or supervisor['child_pid'] != child or
            not supervisor['reaped'] or supervisor['deadline_seconds'] != 10 or
            not supervisor['parent_start_clock_ok'] or supervisor['clock_failure'] or
            not end['clock_ok'] or (end is not supervisor and end['pid'] != child)):
        raise RuntimeError('I refuse invalid original-limit phase ownership.')
    ns = lambda r: r['monotonic_seconds']*10**9+r['monotonic_nanoseconds']
    if ns(end) <= ns(start):
        raise RuntimeError('I refuse reversed phase boundaries.')
    inside = [r for r in usable if r['before_ns'] >= ns(start) and r['after_ns'] <= ns(end)]
    if len(inside) < 2:
        raise RuntimeError('I require interior body CPU readings.')
    observations = json.loads((directory/'cpu-sampling.json').read_text())
    workers = json.loads((directory/'cpu-workers.json').read_text())
    if len(observations) != 1 or observations[0]['phase'] != phase:
        raise RuntimeError('I require exactly one selected-phase stack observation.')
    row = observations[0]
    sample = (directory/(phase+'.sample.txt')).read_text()
    if (not re.search(r'(?m)^Process:\s+nanoc_c \['+str(child)+r'\]', sample) or
            'Call graph:' not in sample or
            not re.search(r'(?m)^\s+\d+\s', sample.partition('Call graph:')[2])):
        raise RuntimeError('I require the actual child and Apple call graph.')
    worker = next(w for w in workers if w['pid'] == row['sampler_pid'])
    if (row['before_launch_ns'] < ns(start) or worker['terminal_seen_ns'] >= ns(end) or
            any(w['returncode'] != 0 or w['forced_stop'] for w in workers)):
        raise RuntimeError('I refuse incomplete or phase-crossing stack windows.')
    first,last = inside[0],inside[-1]
    save(directory/'cpu-readback.json',dict(parent_pid=parent,child_pid=child,
        samples=len(samples),usable_samples=len(usable),first=first,last=last,
        end_phase=end['phase'],phase_wall_seconds=(ns(end)-ns(start))/1e9,
        observed_wall_seconds=(last['before_ns']-first['after_ns'])/1e9,
        observed_user_seconds=((last['user_time']-first['user_time'])*numer//denom)/1e9,
        observed_system_seconds=((last['system_time']-first['system_time'])*numer//denom)/1e9,
        mach_timebase=dict(numer=numer,denom=denom),descendants_cpu_included=False,
        qualification=False,original_release_gate_passed=False,
        limits=('I observe only interior post-report counters and one perturbed stack window. If no dispatch-returned exists, supervisor exit bounds incomplete shutdown and includes the kill/reap tail. I infer no complete cleanup cost or paired speedup.' if cleanup else
                'I observe only interior dispatch counters and one perturbed stack window. If no report-start exists, supervisor exit bounds an incomplete body and includes the kill/reap tail. I infer no cleanup cost or paired speedup.')))
