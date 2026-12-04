"""I use real pipes and a Python fixture model; I launch no native process."""
import errno
import copy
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


def check(name,fn,error=None,error_type=c.protocol.Refusal):
    try:fn()
    except BaseException as exc:
        if error is None or type(exc) is not error_type or error not in str(exc):raise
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
        self.kind=argv[1] if options['stdin']==c.capture.subprocess.PIPE else None
        self.alarm_at=None;self.noted=False
        ModelProcess.instances.append(self)
        for channel in ('stdout','stderr'):
            rd,wr=os.pipe();setattr(self,channel,os.fdopen(rd,'rb',buffering=0));self.writers[channel]=wr
        if options['stdin']==c.capture.subprocess.PIPE:
            self.input,wr=os.pipe();self.stdin=os.fdopen(wr,'wb',buffering=0)
            self.thread=threading.Thread(target=self.drive,daemon=True);self.thread.start()
        else:
            self.thread=threading.Thread(target=self.query_drive,daemon=True);self.thread.start()

    def query_drive(self):
        try:
            if self.mode=='query-hang':
                self.stop.wait(1)
            else:
                if self.mode=='query-stderr':os.write(self.writers['stderr'],b'query model stderr\n')
                self.emit_raw(b'x'*(c.identity.MAX_QUERY_BYTES+1) if self.mode=='query-oversized' else b'{"native":"not validated"}\n')
            self.exit_status=1 if self.mode=='query-bad-exit' else 2
        except BaseException as error:self.errors.append(repr(error))
        finally:self.close_writers()

    def exit_note(self):
        n=c.capture.now_ns()
        self.emit(dict(event='owned-exit-note',clock='CLOCK_MONOTONIC',before_ns=n,
            after_ns=max(n+1,c.capture.now_ns()),last_no_event_ns=n,event_pid=self.pid+1,
            event_filter=-5,child=self.pid+1,count=1,flags=0x8010,fflags=0x80000000,valid=True))
        self.noted=True

    def wait_alarm(self):
        if self.alarm_at is None:raise RuntimeError('missing modeled timer')
        while c.capture.now_ns()<self.alarm_at and not self.stop.is_set():self.stop.wait(.001)
    def emit_raw(self,body):
        while body:
            count=os.write(self.writers['stdout'],body);body=body[count:]
    def emit(self,row):self.emit_raw(json.dumps(row,separators=(',',':')).encode()+b'\n')
    def close_writers(self):
        for channel in list(self.writers):os.close(self.writers.pop(channel))
    def drive(self):
        try:
            self.emit(dict(event='owned-ready',parent=self.pid,controller=os.getpid(),child=self.pid+1,
                           kind=self.kind,nonfatal_fixture=self.kind=='nonfatal'))
            if self.mode=='stderr':os.write(self.writers['stderr'],b'model failure\n')
            while not self.stop.is_set():
                if not select.select([self.input],[],[],.001)[0]:continue
                raw=os.read(self.input,1)
                if not raw:break
                command=raw.decode('ascii');self.commands.append(command);before=c.capture.now_ns()
                if self.mode=='no-ack':continue
                if self.mode=='early-eof':break
                if command=='q':
                    self.emit(dict(event='owned-finished',valid=True,forced_cleanup=False,reaped=True,
                                   wait_status=14 if self.kind=='alarm' else 0))
                    if self.mode=='q-hang':
                        self.stop.wait(1)
                    self.exit_status={'nonzero-q':1,'signal-q':-9}.get(self.mode,0);break
                if command=='z':self.alarm_at=c.capture.now_ns()+100_000_000
                if command=='a':self.wait_alarm()
                if command=='x':
                    self.exit_note()
                if command=='e':
                    self.wait_alarm();self.exit_note()
                    if self.mode=='e-preceding':before=c.capture.now_ns()
                self.emit(dict(event='owned-command',command='z' if self.mode=='foreign-ack' else command,
                    valid=True,reaped=command=='r',wait_status=14 if command=='r' and self.kind=='alarm' else 0,
                    clock='CLOCK_MONOTONIC',before_ns=before,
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
            manifest=pump.close()
            bound=session.bind_capture(manifest)
            check('actual final Pump file custody binds protocol stdout',lambda:equal(
                (bound['stdout_custody_checked'],bound['full_artifact_readback_not_checked']),(True,True)))
            for key,value,message in [('pid',999,'foreign fixture capture custody'),
                                      ('returncode',-9,'foreign fixture capture custody'),
                                      ('forced_actions',[{}],'foreign fixture capture custody')]:
                bad=copy.deepcopy(manifest);bad['processes'][0][key]=value
                check('manifest refuses changed '+key,lambda bad=bad:session.bind_capture(bad),message)
            bad=copy.deepcopy(manifest);bad['processes'][0]['files']['stdout']['sha256']='0'*64
            check('manifest refuses foreign stdout digest',lambda:session.bind_capture(bad),'differing from retained stdout custody')
            bad=copy.deepcopy(manifest);bad['processes']*=2
            check('manifest refuses duplicate fixture label',lambda:session.bind_capture(bad),'ambiguous fixture capture manifest')
            check('session refuses use after clean quit',lambda:session.command('h',c.capture.now_ns()+1000),'failed or closed')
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
            for kind,mode,commands in [('alarm','e-preceding','gzerq'),('alarm','normal','gzerq'),
                                       ('nonfatal','normal','gzahxrq')]:
                pump=c.capture.Pump(root/(kind+'-'+mode))
                session=c.OwnedFixture(pump,'fixture',exe,kind=kind,cwd=root,env={'MODEL_CASE':mode})
                session.ready(c.capture.now_ns()+1_000_000_000)
                for command in commands:session.command(command,c.capture.now_ns()+1_000_000_000)
                custody=session.bind_capture(pump.close())
                check(kind+' '+mode+' integrated protocol and custody',lambda:equal(custody['stdout_custody_checked'],True))
                if mode=='e-preceding':
                    ew=next(w for w in session.stream.writes if w['command']=='e')
                    ea=next(r['row'] for r in session.stream.rows if r['row'].get('command')=='e')
                    check('modeled alarm is after owner e write and before native e bracket',lambda:equal(
                        ew['before_ns']<session.stream.note['before_ns']<session.stream.note['after_ns']<=ea['before_ns'],True))
            for mode in ('partial-line','EPIPE','early-eof','nonzero-q','signal-q','no-ack','q-hang','forced-action','io-error'):
                pump=c.capture.Pump(root/('failure-'+mode))
                session=c.OwnedFixture(pump,'fixture',exe,kind='live',cwd=root,env={'MODEL_CASE':mode})
                session.ready(c.capture.now_ns()+1_000_000_000)
                if mode=='partial-line':
                    session.row['process'].emit_raw(b'{')
                    check('partial stdout refuses before owner write',lambda:session.command('g',c.capture.now_ns()+1_000_000_000),'incomplete stdout line')
                    check('partial stdout sends no command',lambda:equal(session.row['process'].commands,[]))
                elif mode=='EPIPE':
                    def broken_pipe(fd,body):raise BrokenPipeError(errno.EPIPE,'modeled closed fixture stdin')
                    c.write_pipe=broken_pipe
                    try:check('stdin EPIPE invalidates session',lambda:session.command('g',c.capture.now_ns()+1_000_000_000),'modeled closed fixture stdin',BrokenPipeError)
                    finally:c.write_pipe=original_write
                elif mode in ('forced-action','io-error'):
                    session.row['forced_actions' if mode=='forced-action' else 'io_errors'].append({'simulated':True})
                    check(mode+' prevents use',lambda:session.command('g',c.capture.now_ns()+1_000_000_000),'erroneous or forcibly cleaned owned capture')
                elif mode in ('early-eof','no-ack'):
                    check(mode+' refuses command',lambda:session.command('g',c.capture.now_ns()+50_000_000),
                          'erroneous or forcibly cleaned owned capture' if mode=='early-eof' else 'expired owned operation')
                else:
                    for command in 'gxr':session.command(command,c.capture.now_ns()+1_000_000_000)
                    check(mode+' refuses completed session',lambda:session.command('q',c.capture.now_ns()+50_000_000),
                          'expired owned operation' if mode=='q-hang' else 'unclean owned fixture finish')
                check(mode+' remains a failed session',lambda:equal(session.failed,True))
                session.row['process'].stop_model()
                equal(pump.wait_until('fixture',c.capture.now_ns()+1_000_000_000),True)
                pump.close(allow_incomplete=True)
            pump=c.capture.Pump(root/'file-tamper')
            session=c.OwnedFixture(pump,'fixture',exe,kind='live',cwd=root,env={})
            session.ready(c.capture.now_ns()+1_000_000_000)
            for command in 'gxrq':session.command(command,c.capture.now_ns()+1_000_000_000)
            path=pump.directory/'fixture.stdout';body=path.read_bytes();path.write_bytes(b'X'+body[1:])
            manifest=pump.close()
            check('real retained-file alteration cannot bind protocol custody',lambda:session.bind_capture(manifest),'differing from retained stdout custody')
            pump=c.capture.Pump(root/'derived-query')
            session=c.OwnedFixture(pump,'fixture',exe,kind='live',cwd=root,env={})
            session.ready(c.capture.now_ns()+1_000_000_000)
            raw,context=session.query('query',query,c.capture.now_ns()+1_000_000_000)
            check('session query derives target ownership and executable',lambda:equal(
                (context['parent_pid'],context['child_pid'],context['executable']),
                (session.row['pid'],session.stream.ready['child'],str(exe))))
            check('session query exit2 remains unvalidated state',lambda:equal(
                (raw,context['helper_returncode']),(b'{"native":"not validated"}\n',2)))
            for command in 'gxrq':session.command(command,c.capture.now_ns()+1_000_000_000)
            session.bind_capture(pump.close())
            pump=c.capture.Pump(root/'watched-query')
            session=c.OwnedFixture(pump,'fixture',exe,kind='live',cwd=root,env={'MODEL_CASE':'query-hang'})
            session.ready(c.capture.now_ns()+1_000_000_000)
            os.write(session.row['process'].writers['stderr'],b'fixture changed during query\n')
            check('session query automatically watches fixture stderr',lambda:session.query('query',query,c.capture.now_ns()+1_000_000_000),'unexpected owned fixture stderr')
            for process in ModelProcess.instances:process.stop_model()
            for label in pump.children:equal(pump.wait_until(label,c.capture.now_ns()+1_000_000_000),True)
            pump.close(allow_incomplete=True)
            for mode,message in [('query-stderr','unexpected owned fixture stderr'),
                                 ('query-bad-exit','incomplete or failed native query collection'),
                                 ('query-oversized','oversized native identity packet'),
                                 ('query-hang','expired owned operation')]:
                pump=c.capture.Pump(root/mode)
                check(mode+' refuses raw query collection',lambda:c.collect_query(pump,'query',query,parent_pid=200,child_pid=300,
                    executable=exe,cwd=root,env={'MODEL_CASE':mode},deadline_ns=c.capture.now_ns()+50_000_000),message)
                for process in ModelProcess.instances:process.stop_model()
                equal(pump.wait_until('query',c.capture.now_ns()+1_000_000_000),True)
                pump.close(allow_incomplete=True)
            pump=c.capture.Pump(root/'query-shortened');saved_open=Path.open;shortened=[]
            def shortened_query_open(path,*args,**kwargs):
                if path==pump.directory/'query.stdout' and args and args[0]=='rb' and not shortened:
                    with saved_open(path,'rb') as stream:body=stream.read()
                    with saved_open(path,'wb') as stream:stream.write(body[:-1])
                    shortened.append(True)
                return saved_open(path,*args,**kwargs)
            Path.open=shortened_query_open
            try:check('shortened retained query refuses before context publication',lambda:c.collect_query(pump,'query',query,
                parent_pid=200,child_pid=300,executable=exe,cwd=root,env={},deadline_ns=c.capture.now_ns()+1_000_000_000),
                'truncated raw query retention')
            finally:Path.open=saved_open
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
