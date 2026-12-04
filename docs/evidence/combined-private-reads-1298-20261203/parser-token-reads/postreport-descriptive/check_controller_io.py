"""I use real pipes and a Python fixture model; I launch no native process."""
import errno
import importlib.util
import json
import os
from pathlib import Path
import select
import tempfile
import threading

base=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('owned_controller_io',base/'controller_io.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
results=[]


def equal(a,b):
    if a!=b:raise RuntimeError(repr(a)+' != '+repr(b))


def check(name,fn,error=None):
    try:fn()
    except ValueError as exc:
        if error is None or error not in str(exc):raise
    else:
        if error is not None:raise RuntimeError(name+': missing refusal')
    results.append(dict(name=name,passed=True))


class ModelProcess:
    sequence=200000
    instances=[]
    def __init__(self,argv,**options):
        ModelProcess.sequence+=100
        self.pid=ModelProcess.sequence;self.returncode=self.exit_status=None
        self.commands=[];self.writers={};self.stdin=None;self.thread=None
        self.errors=[];self.stop=threading.Event();self.mode=options['env'].get('MODEL_CASE','normal')
        ModelProcess.instances.append(self)
        for channel in ('stdout','stderr'):
            rd,wr=os.pipe();setattr(self,channel,os.fdopen(rd,'rb',buffering=0));self.writers[channel]=wr
        if options['stdin']==c.capture.subprocess.PIPE:
            self.input,wr=os.pipe();self.stdin=os.fdopen(wr,'wb',buffering=0)
            self.thread=threading.Thread(target=self.drive,daemon=True);self.thread.start()
        else:
            self.emit_raw(b'{"native":"not validated"}\n')
            self.exit_status=2;self.close_writers()
    def emit_raw(self,body):
        while body:
            count=os.write(self.writers['stdout'],body);body=body[count:]
    def emit(self,row):self.emit_raw(json.dumps(row,separators=(',',':')).encode()+b'\n')
    def close_writers(self):
        for channel in list(self.writers):os.close(self.writers.pop(channel))
    def drive(self):
        try:
            self.emit(dict(event='owned-ready',parent=self.pid,controller=os.getpid(),child=self.pid+1,
                           kind='live',nonfatal_fixture=False))
            if self.mode=='stderr':os.write(self.writers['stderr'],b'model failure\n')
            while not self.stop.is_set():
                if not select.select([self.input],[],[],.001)[0]:continue
                raw=os.read(self.input,1)
                if not raw:break
                command=raw.decode('ascii');self.commands.append(command);before=c.capture.now_ns()
                if command=='q':
                    self.emit(dict(event='owned-finished',valid=True,forced_cleanup=False,reaped=True,wait_status=0))
                    self.exit_status=0;break
                if command=='x':
                    n=c.capture.now_ns()
                    self.emit(dict(event='owned-exit-note',clock='CLOCK_MONOTONIC',before_ns=n,
                        after_ns=max(n+1,c.capture.now_ns()),last_no_event_ns=before,event_pid=self.pid+1,
                        event_filter=-5,child=self.pid+1,count=1,flags=0x8010,fflags=0x80000000,valid=True))
                self.emit(dict(event='owned-command',command='z' if self.mode=='foreign-ack' else command,
                    valid=True,reaped=command=='r',wait_status=0,clock='CLOCK_MONOTONIC',before_ns=before,
                    after_ns=max(before+1,c.capture.now_ns())))
        except BaseException as error:self.errors.append(repr(error))
        finally:
            if self.exit_status is None:self.exit_status=2
            self.close_writers();os.close(self.input)
    def poll(self):
        self.returncode=self.exit_status
        return self.returncode
    def stop_model(self):
        self.stop.set()
        if self.thread is not None:self.thread.join(timeout=1)
        if self.thread is not None and self.thread.is_alive():raise RuntimeError('model thread did not stop')


def main():
    original=(c.capture.subprocess.Popen,c.capture.get_process_group,c.capture.signal_group,c.capture.signal_pid)
    c.capture.subprocess.Popen=ModelProcess
    def forbidden(*args):raise RuntimeError('I forbid real or simulated PID signaling in these controls.')
    c.capture.get_process_group=c.capture.signal_group=c.capture.signal_pid=forbidden
    try:
        with tempfile.TemporaryDirectory(prefix='owned-controller-pipe-') as directory:
            root=Path(directory).resolve();exe=root/'owned_fixture';exe.write_bytes(b'unexecuted model path')
            query=root/'query_identity';query.write_bytes(b'unexecuted query path')
            pump=c.capture.Pump(root/'happy')
            session=c.OwnedFixture(pump,'fixture',exe,kind='live',cwd=root,env={})
            ready=session.ready(c.capture.now_ns()+1_000_000_000)
            check('ready derives parent from independent simulated Popen',lambda:equal(
                (ready['parent'],ready['controller'],ready['child']),(session.row['pid'],os.getpid(),session.row['pid']+1)))
            original_write=c.write_pipe;calls=[]
            def would_block_once(fd,body):
                calls.append(body)
                if len(calls)==1:raise BlockingIOError(errno.EAGAIN,'simulated one-time backpressure')
                return original_write(fd,body)
            c.write_pipe=would_block_once
            try:g=session.command('g',c.capture.now_ns()+1_000_000_000)
            finally:c.write_pipe=original_write
            check('write backpressure continues pumping before one successful write',lambda:equal(calls,[b'g',b'g']))
            check('handshake acknowledgment binds actual write',lambda:equal(g['command'],'g'))
            for command in 'hxr':session.command(command,c.capture.now_ns()+1_000_000_000)
            final=session.command('q',c.capture.now_ns()+1_000_000_000)
            check('integrated protocol reaches full EOF and actual simulated exit0',lambda:equal(
                (session.closed,pump.capture_complete('fixture'),session.row['returncode']),(True,True,0)))
            check('model receives exactly one successful byte per command',lambda:equal(session.row['process'].commands,list('ghxrq')))
            check('integrated transcript remains data only',lambda:equal(
                (final['native_run_not_checked'],final['descriptive_raw_report_valid']),(True,False)))
            check('session refuses use after clean quit',lambda:session.command('h',c.capture.now_ns()+1000),'failed or closed')
            pump.close()
            for mode in ('early-quit','short-write','stderr','foreign-ack','expired'):
                pump=c.capture.Pump(root/mode)
                session=c.OwnedFixture(pump,'fixture',exe,kind='live',cwd=root,
                    env={'MODEL_CASE':mode if mode in ('stderr','foreign-ack') else 'normal'})
                if mode=='stderr':
                    # I wait for actual modeled stderr delivery, independent of
                    # whether ready bytes win the first selector iteration.
                    deadline=c.capture.now_ns()+1_000_000_000
                    while session.row['channels']['stderr']['total_bytes']==0 and c.capture.now_ns()<deadline:pump.tick(.001)
                    check('unexpected fixture stderr refuses',lambda:session.ready(deadline),'unexpected owned fixture stderr')
                elif mode=='expired':
                    check('expired ready refuses even if data is available',lambda:session.ready(c.capture.now_ns()-1),'expired owned operation')
                else:
                    session.ready(c.capture.now_ns()+1_000_000_000)
                    if mode=='early-quit':
                        check('invalid quit refuses before actual pipe write',lambda:session.command('q',c.capture.now_ns()+1_000_000_000),'outside my owned fixture state')
                        check('invalid quit sends no byte',lambda:equal(session.row['process'].commands,[]))
                    elif mode=='short-write':
                        c.write_pipe=lambda fd,body:0
                        try:check('short command write refuses',lambda:session.command('g',c.capture.now_ns()+1_000_000_000),'incomplete owned command write')
                        finally:c.write_pipe=original_write
                        check('failed command makes session sticky',lambda:session.ready(c.capture.now_ns()+1_000_000_000),'failed or closed')
                    else:
                        check('protocol callback failure prevents command success',lambda:session.command('g',c.capture.now_ns()+1_000_000_000),'erroneous or forcibly cleaned')
                        check('protocol refusal remains captured',lambda:equal(bool(session.row['callback_errors']),True))
                session.row['process'].stop_model()
                equal(pump.wait_until('fixture',c.capture.now_ns()+1_000_000_000),True)
                pump.close(allow_incomplete=True)
            pump=c.capture.Pump(root/'query')
            packet,context=c.collect_query(pump,'query',query,parent_pid=200,child_pid=300,
                executable=exe,cwd=root,env={},deadline_ns=c.capture.now_ns()+1_000_000_000)
            check('query collector retains bytes without treating them as identity',lambda:equal(packet,b'{"native":"not validated"}\n'))
            check('query collector independently binds helper PID and exit2',lambda:equal(
                (context['helper_pid'],context['controller_pid'],context['helper_returncode']),
                (pump.children['query']['pid'],os.getpid(),2)))
            check('query collection bracket is complete and positive',lambda:equal(context['outer_start_ns']<context['outer_end_ns'],True))
            count=len(ModelProcess.instances)
            check('expired query cannot spawn',lambda:c.collect_query(pump,'late',query,parent_pid=200,child_pid=300,
                executable=exe,cwd=root,env={},deadline_ns=c.capture.now_ns()-1),'late native query launch')
            check('expired query leaves no new owner',lambda:equal(len(ModelProcess.instances),count))
            pump.close()
            check('all modeled threads finish without errors',lambda:equal(
                [process.errors for process in ModelProcess.instances],[[] for _ in ModelProcess.instances]))
    finally:
        for process in ModelProcess.instances:process.stop_model()
        c.capture.subprocess.Popen,c.capture.get_process_group,c.capture.signal_group,c.capture.signal_pid=original
    print(json.dumps(dict(kind='controller_fixture_real_pipe_model_controls',passed=len(results),
        real_pipe_IO=True,Popen_owners_and_fixture_native_events_simulated=True,
        native_execution=False,PID_signaling=False,controls=results),indent=2))


if __name__=='__main__':main()
