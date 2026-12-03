"""I observe a verified live prefix after my shadow report, without extending its deadline."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import time
import traceback

import ci_current_emitter_cpu as original
import ci_darwin_emitter_cpu as cpu
import ci_selfhosted_compound_audit as guard

PRODUCT = '08e38a2a83a6981ababd0f587c5d19676a07e0c6'
PINS = {'ci_current_emitter_cpu.py': '16d9ce82fb716a60c736e33a7c239ee947d010289db6b3bf702a0fbd0240768a',
        'ci_darwin_emitter_cpu.py': '439e59026346a6f5df75f0f90320960c7bda50833414d4bb062dc6429dbb07b5',
        'ci_selfhosted_compound_audit.py': '889be5cbbe7fcbdfd05a40dac7076f6f88413f5c253c3f5e205d41972391259b'}
ACK = 'Sampling completed, processing symbols'


def short_sample_control(out):
    target = subprocess.Popen(['/bin/sleep', '8'], start_new_session=True)
    observer = None
    row = dict(target_pid=target.pid, qualification=False, passed=False)
    try:
        with (out/'short-control.stdout').open('wb') as stdout, (out/'short-control.stderr').open('wb') as stderr:
            started = time.monotonic()
            row['launch_ns'] = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            observer = subprocess.Popen(['/usr/bin/sample', str(target.pid), '8', '10', '-file', str(out/'short-control.sample.txt')],
                                        stdout=stdout, stderr=stderr, start_new_session=True)
            row['observer_pid'] = observer.pid
            sent = False
            while time.monotonic()-started < 6:
                if not sent and time.monotonic()-started >= .5:
                    observer.send_signal(signal.SIGINT)
                    row['interrupt_ns'] = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                    sent = True
                if ACK in (out/'short-control.stderr').read_text():
                    row['ack_seen_ns'] = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                    row['target_alive_at_ack'] = target.poll() is None
                    break
                if observer.poll() is not None:
                    break
                time.sleep(.01)
            observer.wait(timeout=10)
        text = (out/'short-control.sample.txt').read_text()
        row.update(exit_code=observer.returncode, elapsed_seconds=time.monotonic()-started)
        if not row.get('target_alive_at_ack') or 'ack_seen_ns' not in row or 'interrupt_ns' not in row:
            row['refusal'] = 'I require a capture acknowledgement while my owned control target is alive.'
            raise RuntimeError(row['refusal'])
        assert row['ack_seen_ns'] >= row['interrupt_ns']
        assert row['ack_seen_ns']-row['launch_ns'] < 850000000
        assert observer.returncode == 0 and '[Interrupted]' in (out/'short-control.stderr').read_text()
        assert re.search(r'^Process:\s+sleep \['+str(target.pid)+r'\]', text, re.M)
        assert 'Call graph:' in text and re.search(r'(?m)^\s+\d+\s', text.partition('Call graph:')[2])
        row['passed'] = True
    finally:
        for process in [observer, target]:
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
        guard.save(out/'short-control.json', row)
    return row


def validate_prefix(directory, parent, child):
    if not json.loads((directory/'short-control.json').read_text())['passed']:
        raise RuntimeError('I require my actual short-sampler control.')
    samples, usable, numer, denom = cpu.cpu_identity_records(directory, parent, child)
    phases = {}
    decoder = json.JSONDecoder()
    text = (directory/'command.stderr').read_text()
    offset = 0
    while True:
        position = text.find('{"event":"cseed-shadow-phase"', offset)
        if position < 0:
            break
        row, used = decoder.raw_decode(text[position:])
        offset = position+used
        if row['phase'] in phases:
            raise RuntimeError('I refuse duplicate shadow phase events.')
        phases[row['phase']] = row
    start, status = phases['report-returned'], phases['supervisor-status']
    ns = lambda row: row['monotonic_seconds']*10**9+row['monotonic_nanoseconds']
    if not start['clock_ok'] or start['pid'] != child or not status['clock_ok'] or status['child_pid'] != child or status['pid'] != parent:
        raise RuntimeError('I require my actual report child and working phase clocks.')
    if not status['reaped'] or status['clock_failure'] or status['wait_result'] != child:
        raise RuntimeError('I require a reaped child and no supervisor clock failure.')
    if status['deadline_seconds'] != 10 or not status['parent_start_clock_ok']:
        raise RuntimeError('I retain the original ten-second deadline clock.')
    deadline = status['parent_start_seconds']*10**9+status['parent_start_nanoseconds']+10**10
    end = min(deadline, ns(status))
    if 'dispatch-returned' in phases:
        phase = phases['dispatch-returned']
        if phase['pid'] != child or not phase['clock_ok']:
            raise RuntimeError('I refuse a different cleanup completion identity.')
        end = min(end, ns(phase))
    observations = json.loads((directory/'cpu-sampling.json').read_text())
    receipts = json.loads((directory/'sampler-capture.json').read_text())
    workers = json.loads((directory/'cpu-workers.json').read_text())
    if len(observations) != 1 or observations[0]['phase'] != 'report-returned':
        raise RuntimeError('I require exactly one post-report stack observation.')
    observation = observations[0]
    if observation['event'] != start or set(receipts) != {str(observation['sampler_pid'])}:
        raise RuntimeError('I require one capture receipt for the recorded report event.')
    receipt = receipts[str(observation['sampler_pid'])]
    launched, interrupted, acknowledged = observation['before_launch_ns'], receipt['interrupt_ns'], receipt['ack_seen_ns']
    if not ns(start) <= launched <= interrupted <= acknowledged < end:
        raise RuntimeError('I refuse a capture outside my live post-report prefix.')
    inside = [row for row in usable if row['before_ns'] >= ns(start) and row['after_ns'] < end]
    pre_ack = [row for row in inside if row['after_ns'] <= acknowledged]
    post_ack = [row for row in inside if row['before_ns'] >= acknowledged]
    if len(pre_ack) < 10 or len(post_ack) < 10 or inside[0]['after_ns'] > launched or inside[-1]['before_ns'] < acknowledged:
        raise RuntimeError('I require live same-birth CPU brackets before and after capture acknowledgement.')
    worker = next(row for row in workers if row['pid'] == observation['sampler_pid'])
    if worker['returncode'] != 0 or worker['forced_stop']:
        raise RuntimeError('I require successful symbol processing after my controlled observer interrupt.')
    stderr = (directory/'report-returned.sample.stderr').read_text()
    text = (directory/'report-returned.sample.txt').read_text()
    if ACK not in stderr or '[Interrupted]' not in stderr:
        raise RuntimeError('I require the retained capture acknowledgement and interrupt receipt.')
    if not re.search(r'^Process:\s+nanoc_c \['+str(child)+r'\]', text, re.M):
        raise RuntimeError('I refuse a different stack target.')
    if 'Call graph:' not in text or not re.search(r'(?m)^\s+\d+\s', text.partition('Call graph:')[2]):
        raise RuntimeError('I require actual post-report call graph samples.')
    first, last = inside[0], inside[-1]
    guard.save(directory/'cpu-readback.json', dict(parent_pid=parent, child_pid=child,
        samples=len(samples), usable_samples=len(usable), interior_samples=len(inside), pre_ack_samples=len(pre_ack), post_ack_samples=len(post_ack),
        first=first, last=last, report_returned_ns=ns(start), deadline_ns=deadline, prefix_end_ns=end,
        stack_launch_ns=launched, observer_interrupt_ns=interrupted, capture_acknowledged_ns=acknowledged,
        requested_interrupt_seconds=.5, observed_interrupt_lag_ns=interrupted-launched-500000000,
        observed_ack_since_launch_ns=acknowledged-launched, requested_queue_poll_seconds=.05,
        acknowledgement_is_parent_observation=True,
        symbol_processing_terminal_ns=worker['terminal_seen_ns'],
        observed_wall_seconds=(last['before_ns']-first['after_ns'])/1e9,
        observed_user_seconds=(last['user_time']-first['user_time'])*numer/denom/1e9,
        observed_system_seconds=(last['system_time']-first['system_time'])*numer/denom/1e9,
        mach_timebase=dict(numer=numer,denom=denom), qualification=False, original_release_gate_passed=False,
        limits='I observe one live post-report prefix. Capture acknowledgement precedes later symbol processing; CPU and stack windows differ. I infer no complete cleanup duration or paired speedup.'))


def main():
    root = Path.cwd().resolve()
    assert os.environ['RUNNER_ENVIRONMENT'] == 'github-hosted'
    assert (platform.system(), platform.machine()) == ('Darwin','arm64')
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip() == PRODUCT
    out = root/'.test_output/current-emitter-cpu'
    out.mkdir(parents=True,exist_ok=True)
    for module in [original,cpu,guard]:
        path = Path(module.__file__)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == PINS[path.name]
    selected = {name:Path(name) for name in ['/usr/bin/sample','/bin/sleep']}
    tool_hashes = {name:guard.sha(path.read_bytes()) for name,path in selected.items()}
    guard.save(out/'cleanup-tools-before.json',tool_hashes)
    (out/'cleanup-tools').mkdir()
    for name,path in selected.items():
        (out/'cleanup-tools'/path.name).write_bytes(path.read_bytes())
    result = dict(terminal=False,passed=False,qualification=False,release_accepted=False)
    try:
        short_sample_control(out)
        helper = Path(cpu.__file__).read_text()
        replacements = [("'dispatch-start'", "'report-returned'"),
            ('    terminal_seen = {}', '    terminal_seen = {}\n    capture_receipts = {}'),
            ("                if kind != 'cpu' and worker.poll() is None and time.monotonic()-started > 60:",
             """                if kind != 'cpu':
                    receipt = capture_receipts.setdefault(str(worker.pid), {})
                    if worker.poll() is None and time.monotonic()-started >= .5 and 'interrupt_ns' not in receipt:
                        worker.send_signal(signal.SIGINT)
                        receipt['interrupt_ns'] = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                        save(directory/'sampler-capture.json', capture_receipts)
                    if 'ack_seen_ns' not in receipt and 'Sampling completed, processing symbols' in (directory/(kind+'.sample.stderr')).read_text():
                        receipt['ack_seen_ns'] = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                        save(directory/'sampler-capture.json', capture_receipts)
                if kind != 'cpu' and worker.poll() is None and time.monotonic()-started > 60:""")]
        counts=[]
        for before,after in replacements:
            count=helper.count(before)
            assert count>0
            if before != "'dispatch-start'": assert count==1
            counts.append(count)
            helper=helper.replace(before,after)
        (out/'applied-cleanup-helper.py').write_text(helper)
        exec(compile(helper,str(Path(cpu.__file__)),'exec'),cpu.__dict__)
        cpu.validate_body=validate_prefix
        controller=Path(original.__file__).read_text()
        for before,after in [('sample_window_ms=9000','sample_window_ms=900'),
                             ('cpu_sample_window_milliseconds=9000','cpu_sample_window_milliseconds=900, cleanup_prefix_observation=True')]:
            assert controller.count(before)==1
            controller=controller.replace(before,after)
        (out/'applied-cleanup-controller.py').write_text(controller)
        guard.save(out/'cleanup-transform.json',dict(helper_sha256=guard.sha(helper.encode()),
            controller_sha256=guard.sha(controller.encode()),helper_replacements=replacements,replacement_counts=counts,
            requested_observer_interrupt_seconds=.5,cpu_snapshot_window_milliseconds=900,product_deadline_seconds=10))
        scope={'__name__':'private_cleanup_controller','__file__':original.__file__}
        exec(compile(controller,original.__file__,'exec'),scope)
        scope.update(PRODUCT=PRODUCT,RUN=47171708592,JOB=144486543324,ARTIFACT=15761473180,
                     ZIP_BYTES=73685057,ZIP_SHA='05d2f7c7cfc613bf2714421f4ac2f23aed50a14dafaccdfea17e1d83caa72880')
        scope['main']()
        result['passed']=True
    except BaseException as error:
        result.update(error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        after={name:guard.sha(path.read_bytes()) for name,path in selected.items()}
        guard.save(out/'cleanup-tools-after.json',after)
        result.update(terminal=True,tools_match=tool_hashes==after)
        result['passed']=result['passed'] and result['tools_match']
        guard.save(out/'cleanup-wrapper-result.json',result)
        guard.save(out/'cleanup-manifest.json',{str(path.relative_to(out)):dict(size=path.stat().st_size,sha256=guard.sha(path.read_bytes()))
            for path in out.rglob('*') if path.is_file() and path.name!='cleanup-manifest.json'})
    assert result['passed']


if __name__ == '__main__':
    main()
