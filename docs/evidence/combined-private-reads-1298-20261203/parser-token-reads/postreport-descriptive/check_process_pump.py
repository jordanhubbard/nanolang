"""I exercise real pipe I/O with simulated Popen owners; no product runs."""
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import errno
import threading

base=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('owned_pipe_pump',base/'process_pump.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
results=[]


def equal(left,right):
    if left!=right:raise RuntimeError(repr(left)+' != '+repr(right))


def check(name,fn,error=None):
    try:fn()
    except (ValueError,RuntimeError) as exc:
        if error is None or error not in str(exc):raise
    else:
        if error is not None:raise RuntimeError(name+': missing refusal')
    results.append({'name':name,'passed':True})


class SimulatedPopen:
    sequence=20000
    instances={}
    def __init__(self,argv,**options):
        SimulatedPopen.sequence+=1
        self.pid=SimulatedPopen.sequence;self.options=options;self.returncode=None;self.exit_status=None;self.killed=False;self.poll_calls=0
        SimulatedPopen.instances[self.pid]=self
        self.writers={};self.stdin=io.BytesIO() if options['stdin']==p.subprocess.PIPE else None
        for channel in ('stdout','stderr'):
            read,write=os.pipe();setattr(self,channel,os.fdopen(read,'rb',buffering=0));self.writers[channel]=write
    def poll(self):
        self.poll_calls+=1
        self.returncode=self.exit_status
        return self.returncode
    def write(self,channel,body):os.write(self.writers[channel],body)
    def eof(self,channel):os.close(self.writers.pop(channel))
    def finish(self,status=0):
        self.exit_status=status
        for channel in list(self.writers):self.eof(channel)
    def kill(self):self.killed=True;self.finish(-9 if self.exit_status is None else self.exit_status)


def main():
    original=p.subprocess.Popen
    original_signals=(p.get_process_group,p.signal_group,p.signal_pid)
    p.subprocess.Popen=SimulatedPopen
    p.get_process_group=lambda pid:pid
    p.signal_group=lambda pid,sig:SimulatedPopen.instances[pid].kill()
    p.signal_pid=lambda pid,sig:SimulatedPopen.instances[pid].kill()
    try:
        with tempfile.TemporaryDirectory(prefix='owned-pump-data-') as root:
            pump=p.Pump(Path(root)/'outputs');seen=[];finished=[]
            row=pump.spawn('main',['not-executed'],cwd=root,env={},callbacks={'stdout':seen.append},
                           end_callbacks={'stdout':lambda:finished.append('stdout')})
            process=row['process']
            process.write('stdout',b'first\xff\n');process.write('stderr',b'diagnostic\n')
            pump.tick(0)
            check('both real pipes drained in one fair iteration',lambda:equal(
                (bytes(row['buffers']['stdout']),bytes(row['buffers']['stderr'])),(b'first\xff\n',b'diagnostic\n')))
            check('callback gets exact raw bytes',lambda:equal(seen,[b'first\xff\n']))
            check('stdin inheritance stays default for original command',lambda:equal(process.options['stdin'],None))
            check('recorded actual spawn kwargs use owned session and close_fds',lambda:equal(
                (process.options['start_new_session'],process.options['close_fds']),(True,True)))
            check('live simulated owner is not done',lambda:equal(pump.done('main'),False))
            check('bounded wait expires without forced termination',lambda:equal(pump.wait_until('main',p.now_ns()),False))
            check('timeout does not implicitly signal',lambda:equal(row['forced_actions'],[]))
            check('close refuses live owner',pump.close,'abandon an owned process')
            process.eof('stdout');process.eof('stderr')
            for _ in range(3):pump.tick(0)
            check('EOF alone is not a terminal process',lambda:equal(pump.done('main'),False))
            process.exit_status=0;pump.tick(0)
            check('terminal plus both EOF completes owner',lambda:equal(pump.done('main'),True))
            check('finalizer runs once at actual EOF',lambda:equal(finished,['stdout']))
            check('retained stream bytes match complete input',lambda:equal(
                (Path(root)/'outputs/main.stdout').read_bytes(),b'first\xff\n'))
            check('reaped owner cannot be signaled',lambda:equal(pump.kill_owned('main','not sent'),False))
            check('no forced action recorded after already reaped owner',lambda:equal(row['forced_actions'],[]))
            check('unsafe label refuses',lambda:pump.spawn('../bad',['x'],cwd=root,env={}), 'unsafe or repeated')
            check('duplicate label refuses',lambda:pump.spawn('main',['x'],cwd=root,env={}), 'unsafe or repeated')
            check('shell string refuses',lambda:pump.spawn('shell','echo x',cwd=root,env={}), 'explicit nonempty argv')
            check('long poll refuses',lambda:pump.tick(0.003),'beyond two milliseconds')
            check('NaN poll refuses',lambda:pump.tick(float('nan')),'beyond two milliseconds')
            def broken(_):raise ValueError('parser rejected bytes')
            bad_end=[]
            bad=pump.spawn('bad-parser',['not-executed'],cwd=root,env={},callbacks={'stdout':broken},
                           end_callbacks={'stdout':lambda:bad_end.append('finished')})
            bad['process'].write('stdout',b'bad\n');pump.tick(0)
            bad['process'].write('stdout',b'still drained\n');bad['process'].finish()
            equal(pump.wait_until('bad-parser',p.now_ns()+100_000_000),True)
            check('parser failure retained and callback disabled',lambda:equal(len(bad['callback_errors']),1))
            check('pipes keep draining after parser refusal',lambda:equal(bytes(bad['buffers']['stdout']),b'bad\nstill drained\n'))
            check('EOF finalizer remains available after feed callback error',lambda:equal(bad_end,['finished']))
            forced=pump.spawn('forced',['not-executed'],cwd=root,env={},stdin_pipe=True)
            pump.kill_owned('forced','owned sampler timeout')
            equal(pump.wait_until('forced',p.now_ns()+100_000_000),True)
            check('forced action stays explicit',lambda:equal(
                (forced['process'].killed,forced['forced_actions'][0]['call_completed']),(True,True)))
            check('tick stamps monotonic and explicit',lambda:equal(pump.ticks,sorted(pump.ticks)))
            manifest=pump.close(allow_incomplete=True)
            check('owned stdin is closed at completion',lambda:equal(forced['process'].stdin.closed,True))
            check('manifest never grants acceptance',lambda:equal((manifest['acceptance'],manifest['descriptive_only']),(False,True)))
            check('manifest includes return codes and retained byte counts',lambda:equal(
                (manifest['processes'][0]['returncode'],manifest['processes'][0]['channels']['stdout']['total_bytes']),
                (0,len(b'first\xff\n'))))
            # A dead leader with an inherited writer is deliberately not polled.
            leak=p.Pump(Path(root)/'leak');lr=leak.spawn('leader',['not-executed'],cwd=root,env={})
            lp=lr['process'];lp.exit_status=0;leak.tick(0)
            check('leader with inherited open pipes remains unreaped',lambda:equal((lp.poll_calls,lp.returncode),(0,None)))
            leak.kill_owned('leader','owned leaked group',process_group=True)
            equal(leak.wait_until('leader',p.now_ns()+100_000_000),True)
            check('group seam can close leaked writers without PID reuse',lambda:equal(
                (lp.killed,lr['returncode'],lr['forced_actions'][0]['group']),(True,0,True)))
            leak.close()
            # All group syscalls below remain simulated; no real PID is signaled.
            default_group,default_signal=p.get_process_group,p.signal_group
            for case in ('lookup-esrch','signal-esrch','signal-eperm','changed-group','unowned-session','no-decision'):
                branch=p.Pump(Path(root)/case)
                br=branch.spawn('owner',['not-executed'],cwd=root,env={},start_new_session=case!='unowned-session')
                bp=br['process'];bp.exit_status=0
                def absent_lookup(pid):raise ProcessLookupError(errno.ESRCH,'simulated missing lookup')
                def absent_group(pid,sig):raise ProcessLookupError(errno.ESRCH,'simulated absent group')
                def denied_group(pid,sig):raise PermissionError(errno.EPERM,'simulated denied group')
                try:
                    if case=='lookup-esrch':
                        p.get_process_group=absent_lookup
                        branch.kill_owned('owner','reserved leader test',process_group=True)
                        check('lookup ESRCH uses reserved original group',lambda:equal(
                            (br['forced_actions'][0]['reserved_leader_lookup_absent'],br['cleanup_decided'],bp.killed),(True,True,True)))
                    elif case=='signal-esrch':
                        p.signal_group=absent_group
                        branch.kill_owned('owner','absent group test',process_group=True)
                        check('group ESRCH records explicit absent-group decision',lambda:equal(
                            (br['forced_actions'][0]['reserved_group_absent'],br['cleanup_decided'],bp.killed),(True,True,False)))
                    elif case=='signal-eperm':
                        p.signal_group=denied_group
                        try:branch.kill_owned('owner','denied group test',process_group=True)
                        except PermissionError as error:equal(error.errno,errno.EPERM)
                        else:raise RuntimeError('missing signal failure')
                        branch.tick(0)
                        check('failed signal neither decides cleanup nor reaps leader',lambda:equal(
                            (br['cleanup_decided'],bp.poll_calls,br['forced_actions'][0]['call_completed']),(False,0,False)))
                        check('failed signal forbids capture abandonment',lambda:branch.abandon_capture('owner','denied'),'explicit group-cleanup decision')
                    elif case=='changed-group':
                        p.get_process_group=lambda pid:pid+1
                        check('changed group refuses signal',lambda:branch.kill_owned('owner','changed',process_group=True),'changed owned process group')
                        check('changed group leaves leader owned and unreaped',lambda:equal((br['cleanup_decided'],bp.poll_calls,bp.killed),(False,0,False)))
                    elif case=='unowned-session':
                        check('unowned session refuses group signal',lambda:branch.kill_owned('owner','unowned',process_group=True),'unowned process group')
                        check('unowned session leaves cleanup undecided',lambda:equal((br['cleanup_decided'],bp.killed),(False,False)))
                    else:
                        check('abandonment requires prior group decision',lambda:branch.abandon_capture('owner','none'),'explicit group-cleanup decision')
                        check('refused abandonment leaves both pipes open',lambda:equal(
                            [state['end'] for state in br['channels'].values()],[None,None]))
                finally:p.get_process_group,p.signal_group=default_group,default_signal
                # I finish simulated writers without claiming any native cleanup.
                bp.finish();equal(branch.wait_until('owner',p.now_ns()+100_000_000),True)
                branch.close()
            for failure in ('set-stdout','set-stderr','register-stdout','register-stderr','keyboard','registered-keyboard'):
                current=p.Pump(Path(root)/failure);actual_set=p.set_nonblocking;actual_register=current.selector.register
                seen_set=[];seen_register=[]
                def fail_set(fd,value):
                    seen_set.append(fd)
                    target=1 if failure in ('set-stdout','keyboard') else 2
                    if failure.startswith('set') and len(seen_set)==target:raise OSError(errno.EIO,'set failure')
                    if failure=='keyboard':raise KeyboardInterrupt('post-Popen injection')
                    return actual_set(fd,value)
                def fail_register(fileobj,events,data):
                    seen_register.append(data[1])
                    if failure=='register-'+data[1]:raise OSError(errno.EIO,'register failure')
                    value=actual_register(fileobj,events,data)
                    if failure=='registered-keyboard':raise KeyboardInterrupt('after selector registration')
                    return value
                p.set_nonblocking=fail_set;current.selector.register=fail_register
                try:
                    try:current.spawn('owned',['not-executed'],cwd=root,env={})
                    except p.SpawnSetupError as error:row=error.row
                    else:raise RuntimeError('missing setup refusal')
                finally:p.set_nonblocking=actual_set;current.selector.register=actual_register
                check('setup failure remains owned '+failure,lambda:equal(
                    (current.children['owned'] is row,row['process'].killed,row['setup_error'] is not None),(True,False,True)))
                check('setup failure reserves label '+failure,lambda:current.spawn('owned',['x'],cwd=root,env={}), 'unsafe or repeated')
                current.kill_owned('owned','explicit setup cleanup',process_group=True)
                current.abandon_capture('owned','failed setup')
                equal(current.wait_until('owned',p.now_ns()+100_000_000),True)
                check('failed setup never clean capture '+failure,lambda:equal(current.capture_complete('owned'),False))
                current.close(allow_incomplete=True)
                check('failed setup outputs close '+failure,lambda:equal(all(o.closed for o in row['outputs'].values()),True))
            launch=p.Pump(Path(root)/'launch-failure')
            p.subprocess.Popen=lambda *a,**k:(_ for _ in ()).throw(OSError(errno.ENOENT,'launch failure'))
            try:
                try:launch.spawn('missing',['not-executed'],cwd=root,env={})
                except p.SpawnSetupError as error:launch_row=error.row
                else:raise RuntimeError('launch failure not retained')
            finally:p.subprocess.Popen=SimulatedPopen
            check('failed launch has reserved row and closed outputs',lambda:equal(
                (launch_row['process'],all(o.closed for o in launch_row['outputs'].values())),(None,True)))
            check('failed launch label cannot be retried',lambda:launch.spawn('missing',['x'],cwd=root,env={}), 'unsafe or repeated')
            launch.close(allow_incomplete=True)
            failed=p.Pump(Path(root)/'failed-read');fr=failed.spawn('io',['not-executed'],cwd=root,env={})
            fr['process'].write('stdout',b'will fail');fr['process'].write('stderr',b'other stream')
            actual_read=p.read_pipe;bad_fd=fr['process'].stdout.fileno()
            def failing_read(fd,count):
                if fd==bad_fd:raise OSError(errno.EIO,'read failure')
                return actual_read(fd,count)
            p.read_pipe=failing_read
            try:failed.tick(0)
            finally:p.read_pipe=actual_read
            check('read error does not stop other stream',lambda:equal(bytes(fr['buffers']['stderr']),b'other stream'))
            check('failed read is not a fake EOF',lambda:equal(
                (fr['channels']['stdout']['end'],fr['stdout_eof_ns']),('read_failed',None)))
            failed.kill_owned('io','read failure cleanup',process_group=True);failed.abandon_capture('io','failed read')
            equal(failed.wait_until('io',p.now_ns()+100_000_000),True)
            check('clean close refuses failed I/O',failed.close,'incomplete or erroneous capture')
            failed.close(allow_incomplete=True)
            short=p.Pump(Path(root)/'short-write',memory_limit=4);sr=short.spawn('out',['not-executed'],cwd=root,env={})
            actual_output=sr['outputs']['stdout']
            class ShortWriter:
                def write(self,body):return actual_output.write(body[:3])
                def fileno(self):return actual_output.fileno()
                @property
                def closed(self):return actual_output.closed
                def close(self):return actual_output.close()
            sr['outputs']['stdout']=ShortWriter();sr['process'].write('stdout',b'abcdef');short.tick(0)
            sr['process'].write('stdout',b'later');sr['process'].finish();equal(short.wait_until('out',p.now_ns()+100_000_000),True)
            check('retention failure freezes contiguous disk prefix',lambda:equal((Path(root)/'short-write/out.stdout').read_bytes(),b'abc'))
            check('retained and total byte counts expose gap',lambda:equal(
                (sr['channels']['stdout']['retained_bytes'],sr['channels']['stdout']['total_bytes']),(3,11)))
            check('memory prefix is bounded and disclosed',lambda:equal(
                (bytes(sr['buffers']['stdout']),sr['channels']['stdout']['memory_truncated']),(b'abcd',True)))
            short.close(allow_incomplete=True)
            closing=p.Pump(Path(root)/'close-error');cr=closing.spawn('out',['not-executed'],cwd=root,env={})
            close_output=cr['outputs']['stdout']
            class CloseFailsOnce:
                failed=False
                def write(self,body):return close_output.write(body)
                def fileno(self):return close_output.fileno()
                @property
                def closed(self):return close_output.closed
                def close(self):
                    if not self.failed:self.failed=True;raise OSError(errno.EIO,'close/flush failure')
                    return close_output.close()
            cr['outputs']['stdout']=CloseFailsOnce();cr['process'].write('stdout',b'full prefix');cr['process'].finish()
            equal(closing.wait_until('out',p.now_ns()+100_000_000),True)
            check('close/flush failure invalidates retained capture',lambda:equal(
                (cr['channels']['stdout']['retention_valid'],len(cr['io_errors'])),(False,1)))
            closing.close(allow_incomplete=True)
            check('final close can release failed output handle',lambda:equal(close_output.closed,True))
            fair=p.Pump(Path(root)/'fair');rr=fair.spawn('two',['not-executed'],cwd=root,env={});rp=rr['process']
            for channel in ('stdout','stderr'):rp.write(channel,b'initial')
            errors=[]
            def writer(channel):
                try:
                    left=b'x'*131072
                    while left:
                        n=os.write(rp.writers[channel],left);left=left[n:]
                except OSError as error:errors.append(repr(error))
            threads=[threading.Thread(target=writer,args=(channel,),daemon=True) for channel in ('stdout','stderr')]
            for thread in threads:thread.start()
            fair.tick(0)
            check('both busy pipes progress in first fair iteration',lambda:equal(
                all(rr['channels'][ch]['total_bytes']>0 for ch in ('stdout','stderr')),True))
            deadline=p.now_ns()+1_000_000_000
            while any(t.is_alive() for t in threads) and p.now_ns()<deadline:fair.tick(.001)
            for thread in threads:thread.join(timeout=.01)
            if errors or any(t.is_alive() for t in threads):raise RuntimeError('pipe writer control did not complete')
            rp.finish();equal(fair.wait_until('two',p.now_ns()+100_000_000),True)
            check('both streams retain more than 64KiB without starvation',lambda:equal(
                [rr['channels'][ch]['total_bytes'] for ch in ('stdout','stderr')],[131079,131079]))
            fair.close()
    finally:
        p.subprocess.Popen=original
        p.get_process_group,p.signal_group,p.signal_pid=original_signals
    print(json.dumps({'kind':'owned_pump_pipe_controls','passed':len(results),
        'real_pipe_IO_exercised':True,'Popen_owners_simulated':True,'native_product_execution':False,
        'controls':results},indent=2))


if __name__=='__main__':main()
