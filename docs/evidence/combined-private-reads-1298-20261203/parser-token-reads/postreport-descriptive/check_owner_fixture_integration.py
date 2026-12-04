"""I compose the real owner/adapter through thread-free modeled pipe events."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import signal
import tempfile

base=Path(__file__).resolve().parent


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


o=load('integrated_standalone_owner',base/'controller_owner.py')
io=o.io;cap=io.capture
helpers=load('threadfree_simulated_owner',base/'check_process_pump.py')
Sim=helpers.SimulatedPopen
results=[]


def equal(a,b):
    if a!=b:raise RuntimeError(repr(a)+' != '+repr(b))


def check(name,fn,error=None,error_type=io.protocol.Refusal):
    try:fn()
    except BaseException as exc:
        if error is None or type(exc) is not error_type or error not in str(exc):raise
    else:
        if error is not None:raise RuntimeError(name+': missing refusal')
    results.append(dict(name=name,passed=True))


class ThreadFreeProcess(Sim):
    def __init__(self,argv,**kwargs):
        super().__init__(argv,**kwargs)
        Sim.sequence+=10  # I reserve a distinct modeled child's PID.
        self.commands=[];self.input=None
        if kwargs['stdin']==cap.subprocess.PIPE:
            self.stdin.close();self.input,fd=os.pipe();self.stdin=os.fdopen(fd,'wb',buffering=0)
            self.emit(dict(event='owned-ready',parent=self.pid,controller=os.getpid(),child=self.pid+1,
                           kind='live',nonfatal_fixture=False))
        else:
            self.write('stdout',b'{"native":"unvalidated model"}\n');self.finish(2)
    def emit(self,row):self.write('stdout',json.dumps(row,separators=(',',':')).encode()+b'\n')
    def command(self,command):
        self.commands.append(command);before=cap.now_ns()
        if command=='q':
            self.emit(dict(event='owned-finished',valid=True,forced_cleanup=False,reaped=True,wait_status=0))
            self.finish();return
        if command=='x':
            start=cap.now_ns()
            self.emit(dict(event='owned-exit-note',clock='CLOCK_MONOTONIC',before_ns=start,
                after_ns=max(start+1,cap.now_ns()),last_no_event_ns=before,event_pid=self.pid+1,
                event_filter=-5,child=self.pid+1,count=1,flags=0x8010,fflags=0x80000000,valid=True))
        self.emit(dict(event='owned-command',command=command,valid=True,reaped=command=='r',wait_status=0,
                       clock='CLOCK_MONOTONIC',before_ns=before,after_ns=max(before+1,cap.now_ns())))
    def finish(self,status=0):
        super().finish(status)
        if self.input is not None:os.close(self.input);self.input=None


def main():
    original=(cap.subprocess.Popen,cap.get_process_group,cap.signal_group,cap.signal_pid,io.write_pipe)
    cap.subprocess.Popen=ThreadFreeProcess
    cap.get_process_group=lambda pid:pid
    cap.signal_group=lambda pid,sig:Sim.instances[pid].kill()
    cap.signal_pid=lambda *args:(_ for _ in ()).throw(RuntimeError('unexpected individual PID seam'))
    def write_command(fd,body):
        process=next(p for p in Sim.instances.values() if isinstance(p,ThreadFreeProcess) and
                     p.stdin is not None and not p.stdin.closed and p.stdin.fileno()==fd)
        count=os.write(fd,body);received=os.read(process.input,count)
        equal(received,body);process.command(received.decode());return count
    io.write_pipe=write_command
    try:
        with tempfile.TemporaryDirectory(prefix='owner-fixture-threadfree-') as directory:
            root=Path(directory).resolve();exe=root/'owned_fixture';exe.write_bytes(b'unexecuted fixture')
            query=root/'query_identity';query.write_bytes(b'unexecuted query')
            owner=o.OwnedPump(root/'happy')
            fixture=io.OwnedFixture(owner,'fixture',exe,kind='live',cwd=root,env={})
            fixture.ready(cap.now_ns()+1_000_000_000)
            raw,context=fixture.query('query',query,cap.now_ns()+1_000_000_000)
            check('query and target modeled PIDs are all distinct',lambda:equal(
                len({os.getpid(),context['parent_pid'],context['child_pid'],context['helper_pid']}),4))
            for command in 'ghxrq':fixture.command(command,cap.now_ns()+1_000_000_000)
            manifest=owner.close()
            bound=fixture.bind_capture(manifest)
            check('actual OwnedPump final manifest binds fixture protocol',lambda:equal(
                (bound['owner_manifest_checked'],bound['stdout_custody_checked'],manifest['acceptance']),(True,True,False)))
            qr=next(row for row in manifest['processes'] if row['label']=='query')
            check('owner binds query read digest to final file custody',lambda:equal(
                (qr['query_packet']['bytes'],qr['query_packet']['sha256']),
                (qr['files']['stdout']['bytes'],qr['files']['stdout']['sha256'])))
            forged=copy.deepcopy(manifest);forged['processes'][0]['files']['stdout']['sha256']='0'*64
            check('forged owner manifest refuses before custody credit',lambda:fixture.bind_capture(forged),'forged owner capture manifest')
            check('thread-free integration launches no Python worker threads',lambda:equal(o.threading.active_count(),1))
            owner=o.OwnedPump(root/'query-tamper')
            fixture=io.OwnedFixture(owner,'fixture',exe,kind='live',cwd=root,env={});fixture.ready(cap.now_ns()+1_000_000_000)
            fixture.query('query',query,cap.now_ns()+1_000_000_000)
            target=owner.directory/'query.stdout';body=target.read_bytes();target.write_bytes(b'X'+body[1:])
            for command in 'gxrq':fixture.command(command,cap.now_ns()+1_000_000_000)
            check('query-file alteration after collection prevents clean owner finalization',owner.close,
                  'incomplete or erroneous capture',cap.CaptureIncompleteError)
            qr=next(row for row in owner.final_manifest['processes'] if row['label']=='query')
            check('changed query bytes remain explicit in final failure data',lambda:equal(
                (qr['capture_complete'],qr['io_errors'][-1]['operation']),(False,'query-custody')))
            owner=o.OwnedPump(root/'interrupted-manifest')
            fixture=io.OwnedFixture(owner,'fixture',exe,kind='live',cwd=root,env={});fixture.ready(cap.now_ns()+1_000_000_000)
            for command in 'gxrq':fixture.command(command,cap.now_ns()+1_000_000_000)
            owner._receive(signal.SIGTERM,None);manifest=owner.close(allow_incomplete=True)
            check('honest interrupted owner manifest cannot bind fixture custody',lambda:fixture.bind_capture(manifest),
                  'interrupted or failed owner custody')
            for stage in ('fixture-spawn','stream-setup','ready-tick','command-write','query-spawn','query-tick'):
                owner=o.OwnedPump(root/stage)
                cap.subprocess.Popen=ThreadFreeProcess
                saved_stream=io.protocol.FixtureStream;saved_select=owner.selector.select
                if stage in ('fixture-spawn','query-spawn'):
                    def interrupted_spawn(argv,**kwargs):
                        process=ThreadFreeProcess(argv,**kwargs)
                        if (stage=='fixture-spawn') == (kwargs['stdin']==cap.subprocess.PIPE):owner._receive(signal.SIGINT,None)
                        return process
                    cap.subprocess.Popen=interrupted_spawn
                if stage=='stream-setup':
                    def interrupted_stream(*a,**k):
                        owner._receive(signal.SIGINT,None);owner._pending('fixture')
                    io.protocol.FixtureStream=interrupted_stream
                if stage in ('fixture-spawn','stream-setup'):
                    check(stage+' interruption preserves constructor ownership',
                        lambda:io.OwnedFixture(owner,'fixture',exe,kind='live',cwd=root,env={}),
                        'retain owned capture after controller interruption',o.ControllerInterrupted)
                    check(stage+' has no uninitialized callbacks',lambda:equal(
                        (owner.children['fixture']['callbacks'],owner.children['fixture']['end_callbacks']),({},{})))
                else:
                    fixture=io.OwnedFixture(owner,'fixture',exe,kind='live',cwd=root,env={})
                    if stage=='ready-tick':
                        def interrupted_select(timeout):
                            result=saved_select(timeout);owner._receive(signal.SIGINT,None);return result
                        owner.selector.select=interrupted_select
                        check('ready propagates interruption after an actual drain',lambda:fixture.ready(cap.now_ns()+1_000_000_000),
                              'retain owned capture after controller interruption',o.ControllerInterrupted)
                        owner.selector.select=saved_select
                    else:
                        fixture.ready(cap.now_ns()+1_000_000_000)
                        if stage=='command-write':
                            def interrupted_write(fd,body):
                                count=write_command(fd,body);owner._receive(signal.SIGINT,None);return count
                            io.write_pipe=interrupted_write
                            check('command propagates interruption after actual write',lambda:fixture.command('g',cap.now_ns()+1_000_000_000),
                                  'retain owned capture after controller interruption',o.ControllerInterrupted)
                            io.write_pipe=write_command
                        else:
                            if stage=='query-tick':
                                def interrupted_query_select(timeout):
                                    result=saved_select(timeout);owner._receive(signal.SIGINT,None);return result
                                owner.selector.select=interrupted_query_select
                            check('query launch or drain interruption retains helper and fixture',lambda:fixture.query('query',query,cap.now_ns()+1_000_000_000),
                                  'retain owned capture after controller interruption',o.ControllerInterrupted)
                            check('query interruption keeps both owner rows',lambda:equal(set(owner.children),{'fixture','query'}))
                owner.selector.select=saved_select
                io.protocol.FixtureStream=saved_stream;cap.subprocess.Popen=ThreadFreeProcess
                for label in owner.children:equal(owner.cleanup_owned(label,'modeled interrupted control',cap.now_ns()+1_000_000_000),True)
                manifest=owner.close(allow_incomplete=True)
                check(stage+' interrupted owner remains explicit and unqualified',lambda:equal(
                    (manifest['controller_owner']['interrupted'],manifest['acceptance']),(True,False)))
                check(stage+' explicit cleanup leaves all simulated processes reaped',lambda:equal(
                    all(row['returncode'] is not None for row in manifest['processes']),True))
    finally:
        cap.subprocess.Popen,cap.get_process_group,cap.signal_group,cap.signal_pid,io.write_pipe=original
    print(json.dumps(dict(kind='threadfree_owner_fixture_query_integration_controls',passed=len(results),
        real_pipe_IO=True,extra_Python_threads=False,all_Popen_processes_and_PID_signal_seams_simulated=True,
        cancellation_handlers_invoked_directly=True,native_execution=False,controls=results),indent=2))


if __name__=='__main__':main()
