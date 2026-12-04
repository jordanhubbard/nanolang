"""I simulate cancellation and Popen owners with real pipes; no PID is signaled."""
import copy
import importlib.util
import json
from pathlib import Path
import signal
import tempfile

base=Path(__file__).resolve().parent


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


o=load('controller_owner_controls',base/'controller_owner.py')
helpers=load('simulated_pipe_owners',base/'check_process_pump.py')
Sim=helpers.SimulatedPopen
results=[]


def equal(a,b):
    if a!=b:raise RuntimeError(repr(a)+' != '+repr(b))


def check(name,fn,error=None,error_type=RuntimeError):
    try:fn()
    except BaseException as exc:
        if error is None or type(exc) is not error_type or error not in str(exc):raise
    else:
        if error is not None:raise RuntimeError(name+': missing refusal')
    results.append(dict(name=name,passed=True))


def main():
    cap=o.io.capture
    original=(cap.subprocess.Popen,cap.get_process_group,cap.signal_group,cap.signal_pid)
    previous={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP)}
    cap.subprocess.Popen=Sim
    cap.get_process_group=lambda pid:pid
    calls=[]
    def group(pid,sig):
        calls.append((pid,sig));Sim.instances[pid].kill()
    cap.signal_group=group
    cap.signal_pid=lambda *args:(_ for _ in ()).throw(RuntimeError('unexpected individual PID signal seam'))
    try:
        with tempfile.TemporaryDirectory(prefix='standalone-owner-data-') as directory:
            root=Path(directory)
            owner=o.OwnedPump(root/'normal')
            row=owner.spawn('one',['unexecuted'],cwd=root,env={});row['process'].finish()
            equal(owner.wait_until('one',cap.now_ns()+1_000_000_000),True)
            manifest=owner.close(manifest_path=root/'normal-manifest.json')
            check('normal owner captures then restores signal dispositions',lambda:equal(
                {s:signal.getsignal(s) for s in previous},previous))
            check('normal owner remains unqualified native data',lambda:equal(
                (manifest['acceptance'],manifest['controller_owner']['interrupted'],
                 manifest['controller_owner']['native_ownership_controls_not_checked']),(False,False,True)))
            check('normal owner file manifest matches actual returned data',lambda:equal(json.loads((root/'normal-manifest.json').read_text()),manifest))
            check('published JSON is bound to its exact storage hash',lambda:equal(
                (owner.final_manifest_storage['published'],owner.final_manifest_storage['sha256']),
                (True,o.hashlib.sha256((root/'normal-manifest.json').read_bytes()).hexdigest())))
            for label,fn in [('spawn',lambda:owner.spawn('new',['x'],cwd=root,env={})),
                             ('tick',lambda:owner.tick(0)),('wait',lambda:owner.wait_until('one',cap.now_ns())),
                             ('signal',lambda:owner.kill_owned('one','none')),
                             ('abandon',lambda:owner.abandon_capture('one','none')),('close',owner.close)]:
                check('closed owner refuses '+label,fn,'after owner finalization')
            manifest['controller_owner']['signal_count']=999
            check('final manifest is defensively copied',lambda:equal(owner.final_manifest['controller_owner']['signal_count'],0))
            owner=o.OwnedPump(root/'interrupted-launch')
            def interrupted_launch(*args,**kwargs):
                process=Sim(*args,**kwargs)
                owner._receive(signal.SIGINT,None)
                return process
            cap.subprocess.Popen=interrupted_launch
            check('simulated cancellation waits until Popen ownership is stored',
                  lambda:owner.spawn('owned',['unexecuted'],cwd=root,env={}),
                  'retain owned capture after controller interruption',o.ControllerInterrupted)
            cap.subprocess.Popen=Sim
            row=owner.children['owned']
            check('interrupted launched owner retains both registered pipes',lambda:equal(
                (row['pid'] in Sim.instances,all(v['registered'] for v in row['channels'].values())),(True,True)))
            check('interruption does not implicitly signal or reap',lambda:equal(
                (row['process'].killed,row['process'].poll_calls,row['forced_actions']),(False,0,[])))
            check('interrupted owner refuses another launch',lambda:owner.spawn('new',['unexecuted'],cwd=root,env={}),
                  'retain owned capture after controller interruption',o.ControllerInterrupted)
            check('interrupted owner refuses ordinary tick',lambda:owner.tick(0),
                  'retain owned capture after controller interruption',o.ControllerInterrupted)
            check('finalization refuses a still-live owner',owner.close,'owned live process or pipe')
            check('failed drain deadline does not kill',lambda:equal(owner.drain_until(cap.now_ns()),False))
            check('failed drain retains zero forced actions',lambda:equal(row['forced_actions'],[]))
            check('explicit mocked group cleanup completes',lambda:equal(owner.cleanup_owned('owned','test-only explicit cleanup',cap.now_ns()+1_000_000_000),True))
            manifest=owner.close(allow_incomplete=True)
            check('forced interrupted capture remains explicit',lambda:equal(
                (manifest['controller_owner']['interrupted'],len(manifest['processes'][0]['forced_actions']),manifest['acceptance']),(True,1,False)))
            check('all signal calls used the simulated group seam',lambda:equal(calls,[(row['pid'],signal.SIGKILL)]))
            owner=o.OwnedPump(root/'natural-after-interrupt')
            row=owner.spawn('natural',['unexecuted'],cwd=root,env={})
            owner._receive(signal.SIGTERM,None);row['process'].finish()
            equal(owner.drain_until(cap.now_ns()+1_000_000_000),True)
            check('natural drain after interruption sends no signal',lambda:equal(row['forced_actions'],[]))
            check('normal finalization propagates interruption after capture',owner.close,
                  'retain owned capture after controller interruption',o.ControllerInterrupted)
            check('interrupted final manifest survives raised exception',lambda:equal(
                owner.final_manifest['controller_owner']['first_signal'],signal.SIGTERM))
            check('interrupted finalization restores original handlers',lambda:equal(
                {s:signal.getsignal(s) for s in previous},previous))
            owner=o.OwnedPump(root/'cleanup-mode')
            with owner.failure_drain():
                check('cleanup scope cannot launch children',lambda:owner.spawn('never',['x'],cwd=root,env={}),
                      'new launch during failed-capture cleanup')
            owner.close()
            owner=o.OwnedPump(root/'callback-error')
            def rejected(chunk):raise ValueError('modeled callback refusal')
            row=owner.spawn('bad',['unexecuted'],cwd=root,env={},callbacks={'stdout':rejected})
            row['process'].write('stdout',b'bad');row['process'].finish()
            equal(owner.wait_until('bad',cap.now_ns()+1_000_000_000),True)
            check('incomplete close retains manifest then raises',owner.close,
                  'incomplete or erroneous capture',cap.CaptureIncompleteError)
            check('failed close still exposes its final manifest',lambda:equal(
                len(owner.final_manifest['processes'][0]['callback_errors']),1))
            owner=o.OwnedPump(root/'changed-handler')
            signal.signal(signal.SIGTERM,signal.SIG_DFL)
            check('foreign cancellation-handler changes stop capture',lambda:owner.tick(0),'changed controller cancellation handlers')
            check('foreign handler change prevents clean close',owner.close,
                  'incomplete or erroneous capture',cap.CaptureIncompleteError)
            check('foreign handler change is retained',lambda:equal(
                len(owner.final_manifest['controller_owner']['handler_restoration_errors']),1))
            signal.signal(signal.SIGTERM,signal.SIG_IGN)
            try:check('ignored incoming termination refuses construction',lambda:o.OwnedPump(root/'bad-incoming'),
                      'non-default standalone cancellation dispositions')
            finally:signal.signal(signal.SIGTERM,previous[signal.SIGTERM])
            old=signal.getsignal(signal.SIGUSR1);signal.signal(signal.SIGUSR1,lambda a,b:None)
            try:check('foreign Python handler refuses construction',lambda:o.OwnedPump(root/'foreign-handler'),
                      'foreign or ignored signal dispositions')
            finally:signal.signal(signal.SIGUSR1,old)
            check('invalid Pump setup restores handlers',lambda:o.OwnedPump(root/'bad-memory',memory_limit=0),
                  'positive in-memory prefix limit',ValueError)
            check('failed constructor restores all cancellation handlers',lambda:equal(
                {s:signal.getsignal(s) for s in previous},previous))
            owner=o.OwnedPump(root/'thread-policy');active=o.threading.active_count;o.threading.active_count=lambda:2
            try:check('threaded launch refuses before any Popen',lambda:owner.spawn('never',['x'],cwd=root,env={}),
                      'Python worker threads during owned launch')
            finally:o.threading.active_count=active
            check('thread policy leaves no owner record',lambda:equal(owner.children,{}));owner.close()
            for mode in ('hash','stat'):
                owner=o.OwnedPump(root/('close-'+mode))
                row=owner.spawn('file',['unexecuted'],cwd=root,env={});row['process'].write('stdout',b'retained');row['process'].finish()
                equal(owner.wait_until('file',cap.now_ns()+1_000_000_000),True)
                saved_digest=cap.hashlib.file_digest;saved_stat=Path.stat;target=owner.directory/'file.stdout'
                def failed_digest(*a,**k):raise OSError('modeled hash failure')
                def failed_stat(path,*a,**k):
                    if path==target:raise OSError('modeled stat failure')
                    return saved_stat(path,*a,**k)
                if mode=='hash':cap.hashlib.file_digest=failed_digest
                else:Path.stat=failed_stat
                try:check('close '+mode+' failure preserves forensics',owner.close,'modeled '+mode+' failure',OSError)
                finally:cap.hashlib.file_digest=saved_digest;Path.stat=saved_stat
                forensic=owner.final_manifest
                check(mode+' failure retains ownership and raw-file prefix',lambda:equal(
                    (forensic['kind'],forensic['processes'][0]['pid'],forensic['processes'][0]['files']['stdout']['prefix_bytes']),
                    ('owned_process_capture_forensic_only',row['pid'],len(b'retained'))))
                if mode=='stat':check('forensic per-file stat error is explicit',lambda:equal(
                    forensic['processes'][0]['files']['stdout']['errors'][0]['operation'],'stat'))
                check(mode+' close failure restores cancellation handlers',lambda:equal(
                    {s:signal.getsignal(s) for s in previous},previous))
            owner=o.OwnedPump(root/'failed-cleanup');row=owner.spawn('stuck',['unexecuted'],cwd=root,env={})
            saved_group=cap.signal_group;cap.signal_group=lambda *args:None
            try:equal(owner.cleanup_owned('stuck','modeled incomplete cleanup',cap.now_ns()+1_000_000),False)
            finally:cap.signal_group=saved_group
            check('failed cleanup cannot finalize live ownership',owner.close,'owned live process or pipe')
            check('unfinished cleanup has forensic state without losing owner',lambda:equal(
                (owner.final_manifest['kind'],owner.final_manifest['processes'][0]['returncode']),
                ('owned_process_capture_forensic_only',None)))
            explicit=owner.capture_forensics('I retain an unfinished cleanup.',manifest_path=root/'live-forensics.json')
            check('live forensic publication never grants capture acceptance',lambda:equal(
                (explicit['terminal_capture_not_proved'],explicit['acceptance']),(True,False)))
            row['process'].finish(-9);equal(owner.drain_until(cap.now_ns()+1_000_000_000),True)
            owner.close(allow_incomplete=True)
            check('failed cleanup history survives eventual terminal capture',lambda:equal(len(owner.forensic_history),2))
            owner=o.OwnedPump(root/'existing-manifest');existing=root/'existing.json';existing.write_bytes(b'previous manifest')
            check('existing manifest publication refuses overwrite',lambda:owner.close(manifest_path=existing),'File exists',FileExistsError)
            check('existing manifest bytes are preserved',lambda:equal(existing.read_bytes(),b'previous manifest'))
            check('failed publication retains exact intended data and hash',lambda:equal(
                (owner.final_manifest['kind'],owner.final_manifest_storage['published'],
                 bool(owner.final_manifest_storage['sha256']),bool(owner.final_manifest_storage['error'])),
                ('owned_process_capture_only',False,True,True)))
            check('failed publication leaves no partial temporary file',lambda:equal(list(root.glob('.owned-capture-*')),[]))
            owner=o.OwnedPump(root/'bad-serialization');saved_dumps=o.json.dumps
            def bad_dumps(*a,**k):raise ValueError('modeled serialization failure')
            o.json.dumps=bad_dumps
            try:check('serialization fails before destination creation',lambda:owner.close(manifest_path=root/'never-created.json'),
                      'modeled serialization failure',ValueError)
            finally:o.json.dumps=saved_dumps
            check('serialization failure creates no output file',lambda:equal((root/'never-created.json').exists(),False))
            check('serialization failure retains in-memory final manifest',lambda:equal(owner.final_manifest['acceptance'],False))
            signal.signal(signal.SIGUSR2,signal.SIG_IGN)
            try:check('unrelated ignored signal refuses constructor',lambda:o.OwnedPump(root/'ignored-user-signal'),
                      'foreign or ignored signal dispositions')
            finally:signal.signal(signal.SIGUSR2,signal.SIG_DFL)
            mask=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGUSR2})
            try:check('unrelated blocked signal refuses constructor',lambda:o.OwnedPump(root/'blocked-user-signal'),
                      'blocked standalone control signals')
            finally:signal.pthread_sigmask(signal.SIG_SETMASK,mask)
            owner=o.OwnedPump(root/'changed-child-policy');signal.signal(signal.SIGCHLD,signal.SIG_IGN)
            try:
                check('changed SIGCHLD refuses spawn',lambda:owner.spawn('never',['x'],cwd=root,env={}),
                      'changed standalone child reaping')
                check('changed SIGCHLD refuses tick',lambda:owner.tick(0),'changed standalone child reaping')
            finally:signal.signal(signal.SIGCHLD,signal.SIG_DFL)
            owner.close()
            owner=o.OwnedPump(root/'owner-validation');current=o.threading.current_thread;o.threading.current_thread=lambda:object()
            try:check('non-main-thread operation refuses',lambda:owner.tick(0),'main-thread owner operations')
            finally:o.threading.current_thread=current
            check('bool drain deadline refuses',lambda:owner.drain_until(True),'monotonic drain deadline',ValueError)
            check('bool cleanup deadline refuses',lambda:owner.cleanup_owned('never','none',False),'monotonic cleanup deadline',ValueError)
            check('non-bool incomplete policy refuses',lambda:owner.close(allow_incomplete=1),'explicit incomplete-capture policy',ValueError)
            owner.close()
            saved_init=cap.Pump.__init__
            def interrupted_init(self,*a,**k):
                self._receive(signal.SIGINT,None)
                raise OSError('modeled constructor failure')
            cap.Pump.__init__=interrupted_init
            try:
                try:o.OwnedPump(root/'failed-constructor')
                except OSError as error:constructor_evidence=error.controller_owner_failure
                else:raise RuntimeError('missing failed constructor')
            finally:cap.Pump.__init__=saved_init
            check('constructor failure retains deferred signal evidence',lambda:equal(
                (constructor_evidence['interrupted'],constructor_evidence['first_signal']),(True,signal.SIGINT)))
            owner=o.OwnedPump(root/'repeated-signals');owner._receive(signal.SIGINT,None);stamp=owner._pending_stamp
            owner._receive(signal.SIGTERM,None);owner._pending_count=2**31-1;owner._receive(signal.SIGHUP,None)
            manifest=owner.close(allow_incomplete=True)
            check('repeated cancellation preserves first signal and saturates count',lambda:equal(
                (manifest['controller_owner']['first_signal'],manifest['controller_owner']['first_signal_monotonic_ns'],
                 manifest['controller_owner']['signal_count']),(signal.SIGINT,stamp,2**31-1)))
            owner=o.OwnedPump(root/'during-cleanup')
            with owner.failure_drain():owner._receive(signal.SIGHUP,None);owner.tick(0)
            check('signal during cleanup propagates after final capture',owner.close,
                  'retain owned capture after controller interruption',o.ControllerInterrupted)
            owner=o.OwnedPump(root/'restore-failure');setter=o.signal.signal
            def failed_restore(number,handler):
                if number==signal.SIGTERM and handler==signal.SIG_DFL:raise OSError('modeled restore failure')
                return setter(number,handler)
            o.signal.signal=failed_restore
            try:check('handler restoration failure refuses clean capture',owner.close,
                      'incomplete or erroneous capture',cap.CaptureIncompleteError)
            finally:o.signal.signal=setter;setter(signal.SIGTERM,previous[signal.SIGTERM])
            check('handler restoration error remains in final manifest',lambda:equal(
                len(owner.final_manifest['controller_owner']['handler_restoration_errors']),1))
            owner=o.OwnedPump(root/'clock-failure');clock=cap.now_ns
            cap.now_ns=lambda:(_ for _ in ()).throw(OSError('modeled signal-clock failure'))
            try:owner._receive(signal.SIGHUP,None)
            finally:cap.now_ns=clock
            manifest=owner.close(allow_incomplete=True)
            check('handler never raises its clock failure into launch',lambda:equal(
                (manifest['controller_owner']['interrupted'],manifest['controller_owner']['signal_clock_failure'],
                 manifest['controller_owner']['first_signal_monotonic_ns']),(True,True,None)))
    finally:
        cap.subprocess.Popen,cap.get_process_group,cap.signal_group,cap.signal_pid=original
        for number,handler in previous.items():signal.signal(number,handler)
    print(json.dumps(dict(kind='standalone_owner_source_pipe_controls',passed=len(results),
        Popen_owners_simulated=True,cancellation_handlers_invoked_directly_not_by_OS_signal=True,
        all_PID_signal_seams_mocked=True,native_execution=False,controls=results),indent=2))


if __name__=='__main__':main()
