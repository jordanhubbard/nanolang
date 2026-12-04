"""I exercise the held-writer body/public refusal with real pipes and native models."""
import copy
import errno
import importlib.util
import json
import os
from pathlib import Path
import signal
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

n=load('held_body_source','native_controller.py')
w=load('held_body_pipes','check_watched_pump.py')
g=load('held_body_packets','check_identity.py')
r=load('held_body_image','check_macho_image.py')
results=[]


def record(name,left,right):
    if left!=right:raise RuntimeError((name,left,right))
    results.append(dict(name=name,passed=True))


def absent(process):
    for key in ('first_bsd','second_bsd'):
        process[key].update(result=0,errno=3,pid=0,ppid=0,status=0,start_seconds=0,start_microseconds=0)
    process['usage']=dict(result=-1,errno=3,start_absolute=0,exit_absolute=0)
    process['path']=dict(result=0,errno=3,capacity=4096,nul_terminated=True,bytes_hex='')


def zombie(process):
    for key in ('first_bsd','second_bsd'):process[key]['status']=5
    process['usage']['exit_absolute']=99


def run_case(states=('absent',),failure=None):
    old=w.p;w.p=n.capture
    try:
        with w.model(pump_type=n.owner.OwnedPump) as m:
            root=Path(m.root);helper=root/'query_identity';helper.write_bytes(b'unexecuted query')
            executable=root/'owned_held_writer';executable.write_bytes(bytes(r.fixture()));executable.chmod(0o700)
            state=dict(parent=None,processes={},queries=[],exited=False,cleaned=False,absence_index=0,group_actions=[],finish_active=False,
                finish_cleanup=[],closes=0,kill_poll_calls=None,prepared=[])
            class Process(w.legacy.SimulatedPopen):
                def __init__(self,argv,**kwargs):
                    super().__init__(argv,**kwargs);self.argv=list(argv);self.input=None
                    state['processes'][self.pid]=self
                    if Path(argv[0]).name=='owned_held_writer':
                        state['parent']=self;self.writer=self.pid+1;w.legacy.SimulatedPopen.sequence+=10
                        self.stdin.close();self.input,fd=os.pipe();self.stdin=os.fdopen(fd,'wb',buffering=0)
                        self.emit(dict(event='held-ready',clock='CLOCK_MONOTONIC',at_ns=m.clock.now(),parent=self.pid,
                            controller=os.getpid(),writer=self.writer,pgid=self.pid,writer_pgid=self.pid))
                    elif Path(argv[0]).name=='query_identity':
                        parent,child=map(int,argv[1:]);start=m.clock.value+100
                        with patch.object(g,'EXE',os.fsencode(executable)):
                            packet=dict(kind='raw_darwin_parent_child_identity',clock='CLOCK_MONOTONIC',helper_pid=self.pid,
                                helper_ppid=os.getpid(),before_ok=True,after_ok=True,before_ns=start,after_ns=start+40,
                                state_constants=dict(SRUN=2,SSLEEP=3,SZOMB=5,SSTOP=4),parent=g.process(parent,os.getpid(),start+10),
                                child=g.process(child,1 if state['exited'] else parent,start+20))
                        code=0
                        if state['exited']:zombie(packet['parent'])
                        if state['cleaned']:
                            absent(packet['parent']);code=2
                            choice=states[min(state['absence_index'],len(states)-1)];state['absence_index']+=1
                            if failure=='absence-live':choice='live'
                            if choice=='absent':absent(packet['child'])
                            elif choice=='writer_zombie':zombie(packet['child'])
                            if failure=='absence-transition':
                                zombie(packet['child']);packet['child']['second_bsd'].update(result=0,errno=3,pid=0,ppid=0,status=0,start_seconds=0,start_microseconds=0)
                        if state['exited'] and not state['cleaned']:
                            if failure=='parent-live':
                                for key in ('first_bsd','second_bsd'):packet['parent'][key]['status']=2
                            if failure=='not-adopted':
                                for key in ('first_bsd','second_bsd'):packet['child'][key]['ppid']=parent
                            if failure=='generation':packet['child']['usage']['start_absolute']+=1
                        raw=json.dumps(packet,separators=(',',':')).encode()+b'\n';state['queries'].append((self.pid,raw))
                        if state['cleaned'] and failure=='absence-stderr':self.write('stderr',b'I model unexpected absence stderr.\n')
                        if state['cleaned'] and failure=='absence-rc-zero':code=0
                        if state['cleaned'] and failure=='absence-rc-three':code=3
                        if state['cleaned'] and failure=='slot-overrun':m.clock.value+=101_000_000
                        self.write('stdout',raw);self.finish(code)
                    else:raise RuntimeError('I attempted an unmodeled native command.')
                def emit(self,row):
                    if failure=='malformed-protocol' and row['event']=='held-ready':self.write('stdout',b'{invalid}\n');return
                    raw=json.dumps(row,separators=(',',':')).encode()+b'\n';self.write('stdout',raw)
                    if failure=='duplicate-protocol' and row['event']=='held-parent-exit':self.write('stdout',raw)
                def command(self,command):
                    before=m.clock.now()
                    after=m.clock.now()
                    if failure=='equal-exit-clock' and command=='x':after=before
                    self.emit(dict(event='held-started' if command=='g' else 'held-parent-exit',clock='CLOCK_MONOTONIC',
                        before_ns=before,after_ns=after))
                    if command=='x':
                        state['exited']=True;state['exit_clock']=m.clock.value;self.exit_status=0
                        os.close(self.input);self.input=None
                        if failure!='no-notice':
                            if failure=='foreign-notice':m.queue.events=[SimpleNamespace(ident=self.pid+999,filter=-5,flags=0x8011,fflags=0x80000000,data=0,udata=0)]
                            else:w.emit(m,m.pump.children['held-parent'])
                def kill(self):
                    if Path(self.argv[0]).name=='owned_held_writer':
                        state['kill_poll_calls']=self.poll_calls;state['cleaned']=True
                        if failure in ('held-cleanup','held-cleanup-cancel'):
                            if failure.endswith('cancel'):m.pump._receive(signal.SIGTERM,None)
                            return
                        if failure=='wrong-reap':self.exit_status=-9
                    super().kill()
                def finish(self,status=0):
                    super().finish(status)
                    if self.input is not None:os.close(self.input);self.input=None
            original_tick=m.pump.tick;selector=m.pump.selector.select;original_read=n.capture.read_pipe
            original_finish=n.product.finish_owned;original_close=m.pump.close;original_kill=m.pump.kill_owned
            original_cleanup=m.pump.cleanup_owned;original_abandon=m.pump.abandon_capture
            original_control=m.queue.control;original_collect=n.io.collect_query_after_refusal;original_feed=n.held_writer.HeldStream.feed
            def feed(stream,chunk,received):
                result=original_feed(stream,chunk,received)
                if stream.exiting is not None:state['exit_received_ns']=stream.rows[2]['received_ns']
                return result
            def control(changes,maxevents,timeout):
                if failure=='late-notice' and changes is None and m.queue.events and not state.get('late_notice'):
                    state['late_notice']=True;m.clock.value+=1_100_000_000
                return original_control(changes,maxevents,timeout)
            def collect_after(*args,**kwargs):
                if failure=='late-slot':m.clock.value+=101_000_000
                return original_collect(*args,**kwargs)
            def tick(timeout=.002):
                m.clock.value+=20_000_000 if failure=='coverage-gap' else 1_000_000
                if failure=='early-eof' and state['exited'] and not state.get('early_eof') and m.clock.value>=state['exit_clock']+50_000_000:
                    state['early_eof']=True;state['parent'].finish()
                if failure=='insufficient-slot-time' and state['cleaned'] and not state.get('delayed_cleanup'):
                    state['delayed_cleanup']=True;m.clock.value+=4_650_000_000
                try:return original_tick(timeout)
                except n.capture.ExitCaptureRefusal:
                    row=m.pump.children.get('held-parent')
                    if row is not None and not state['finish_active']:
                        if failure=='extra-refusal':row['exit_refusals'].append(dict(message=n.held_writer.POLL_REFUSAL,monotonic_ns=m.clock.now()))
                        if failure=='reordered-refusals':row['exit_refusals'].reverse()
                    raise
            def write_command(fd,body):
                process=next(p for p in state['processes'].values() if p.stdin is not None and not p.stdin.closed and p.stdin.fileno()==fd)
                count=os.write(fd,body);record('exact held command-pipe bytes',os.read(process.input,count),body);process.command(body.decode());return count
            def group(pid):
                parent=state['parent']
                if parent is not None and pid==parent.writer:return parent.pid+77 if failure=='wrong-group' else parent.pid
                if failure=='kill-group-changed' and state['exited'] and parent is not None and pid==parent.pid and not state['finish_active']:return pid+77
                if failure=='leader-absent' and state['exited'] and parent is not None and pid==parent.pid:
                    raise ProcessLookupError(errno.ESRCH,'modeled dead leader lookup')
                return pid
            def signal_group(pid,number):
                state['group_actions'].append((pid,number))
                if failure=='signal-permission' and not state['finish_active']:raise PermissionError(errno.EPERM,'I model denied group signaling.')
                if failure=='absent-group' and not state['finish_active']:raise ProcessLookupError(errno.ESRCH,'modeled absent group')
                state['processes'][pid].kill()
            def read_pipe(fd,size):
                parent=state['parent']
                channel='stdout' if failure=='stdout-read-failed' else 'stderr'
                stream=None if parent is None else getattr(parent,channel)
                if failure in ('read-failed','stdout-read-failed') and state['cleaned'] and stream is not None and not stream.closed and fd==stream.fileno():
                    raise OSError(errno.EIO,'I model failed held '+channel+' reading.')
                return original_read(fd,size)
            def make(directory,**kwargs):m.pump.directory.rename(directory);m.pump.directory=Path(directory);return m.pump
            def close(*args,**kwargs):state['closes']+=1;return original_close(*args,**kwargs)
            def kill(*args,**kwargs):
                if state['finish_active']:state['finish_cleanup'].append('kill')
                if failure=='kill-false' and not state['finish_active']:return False
                return original_kill(*args,**kwargs)
            def cleanup(*args,**kwargs):
                if state['finish_active']:state['finish_cleanup'].append('cleanup')
                return original_cleanup(*args,**kwargs)
            def abandon(*args,**kwargs):
                if state['finish_active']:state['finish_cleanup'].append('abandon')
                return original_abandon(*args,**kwargs)
            def finish(pump,parent,packet):
                state['finish_active']=True
                if failure=='status-file':
                    path=pump.directory/'held-parent.stdout';raw=path.read_bytes();path.write_bytes(b'X'+raw[1:])
                if failure=='dirty-query':
                    path=pump.directory/'held-pre.stdout';raw=path.read_bytes();path.write_bytes(b'X'+raw[1:])
                notice=pump.children['held-parent']['exit_notice']
                if failure=='registration-outcome':notice.registration['outcome']='failed'
                if failure=='registration-cloexec':notice.registration['queue_cloexec']=False
                if failure=='registration-clock':notice.registration['after_ns']=m.clock.now()+10*n.NS
                if failure=='registration-initial-poll':notice.registration['initial_poll']['events'].append(dict(ident=1))
                if failure=='pending-close':pump._receive(signal.SIGTERM,None)
                try:return original_finish(pump,parent,packet)
                finally:state['finish_active']=False
            def unchanged(context):state['prepared'].append(True);return dict(modeled_context=True)
            context=dict(source=SimpleNamespace(root=root),toolchain=SimpleNamespace(environment={}),helpers={
                'query_identity':dict(path=str(helper)),'owned_held_writer':dict(path=str(executable))})
            error=None;value=None
            try:
                with patch.object(n.capture.subprocess,'Popen',Process),patch.object(n.owner,'OwnedPump',make),\
                     patch.object(n,'prepared_unchanged',unchanged),patch.multiple(m.pump,tick=tick,close=close,kill_owned=kill,cleanup_owned=cleanup,abandon_capture=abandon),\
                     patch.object(m.pump.selector,'select',lambda timeout:selector(0)),patch.object(n.io,'write_pipe',write_command),\
                     patch.object(n.held_writer.HeldStream,'feed',feed),patch.object(m.queue,'control',control),patch.object(n.io,'collect_query_after_refusal',collect_after),\
                     patch.object(n.capture,'read_pipe',read_pipe),patch.object(n.capture,'get_process_group',group),patch.object(n.capture,'signal_group',signal_group),\
                     patch.object(n.product,'finish_owned',finish):
                    try:value=n.held_writer_control(context,root/'control')
                    except BaseException as caught:error=caught
            finally:
                m.finalized=m.pump._owner_closed
                for p in state['processes'].values():
                    for channel in list(p.writers):p.eof(channel)
            record('held owner closes '+str(failure),m.pump._owner_closed,True)
            if failure and failure!='leader-absent':
                if error is None:raise RuntimeError('I lost held failure '+failure)
                reasons={'no-notice':'expired held protocol operation','foreign-notice':'watched capture','early-eof':'early held EOF',
                    'parent-live':'unproved detached full-BSD zombie','not-adopted':'wrong adopted writer first BSD parent chain',
                    'generation':'changed adopted writer generation','wrong-group':'unresolved owned processes','wrong-reap':'failed held parent capture/reap',
                    'coverage-gap':'watched capture','absence-live':'unresolved owned processes','absence-transition':'unresolved owned processes',
                    'absent-group':'unresolved owned processes','held-cleanup':'unresolved owned processes','held-cleanup-cancel':'unresolved owned processes',
                    'status-file':'changed held final pipe custody','dirty-query':'dirty held query capture','pending-close':'retain owned capture after controller interruption',
                    'signal-permission':'unresolved owned processes','kill-group-changed':'unresolved owned processes',
                    'kill-false':'unresolved owned processes','read-failed':'unresolved owned processes','equal-exit-clock':'watched capture',
                    'registration-outcome':'unqualified held exit registration','registration-cloexec':'unqualified held exit registration',
                    'registration-clock':'late or reversed held exit registration','registration-initial-poll':'unqualified held exit registration',
                    'extra-refusal':'different held public-tick refusal','reordered-refusals':'different held public-tick refusal',
                    'late-slot':'late native query launch','slot-overrun':'expired owned operation','insufficient-slot-time':'missing time for a required held absence slot',
                    'absence-stderr':'unexpected owned fixture stderr','absence-rc-zero':'unresolved owned processes','absence-rc-three':'incomplete or failed native query collection',
                    'malformed-protocol':'watched capture','duplicate-protocol':'watched capture','late-notice':'watched capture',
                    'stdout-read-failed':'unresolved owned processes'}
                if reasons[failure] not in str(error):raise RuntimeError((failure,str(error)))
                record('intended held failure '+failure,True,True)
                record('held failure retains actual manifest',error.native_control_manifest==m.pump.final_manifest,True)
                if failure in ('wrong-group','absence-live','absence-transition','absent-group','held-cleanup','held-cleanup-cancel','signal-permission','kill-group-changed','kill-false','read-failed','stdout-read-failed','absence-rc-zero'):
                    record('held unresolved state is strongly fatal',isinstance(error,n.owner.UnclosedOwnership),True)
                    record('held fatal retains owner and final manifest',error.owner is m.pump and error.manifest==m.pump.final_manifest,True)
                    record('multiple forensic forced actions require strong fatal ownership',len(m.pump.children['held-parent']['forced_actions'])<=1 or isinstance(error,n.owner.UnclosedOwnership),True)
                if failure in ('signal-permission','kill-group-changed'):
                    record('group failure stays fatal after forensic cleanup closes owner',m.pump._owner_closed and isinstance(error,n.HeldWriterUnresolved),True)
                    record('failed group action and later cleanup remain visible',len(m.pump.children['held-parent']['forced_actions']),2)
                    if failure=='signal-permission':record('original signal errno survives fatal priority',error.primary.errno,errno.EPERM)
                    else:record('original changed-group cause survives fatal priority',str(error.primary),'I refuse a changed owned process group.')
                if failure=='equal-exit-clock':
                    record('equal native bracket retains protocol failure',bool(m.pump.children['held-parent']['callback_errors']),True)
                    record('equal native bracket emits no guard',value,None)
                if failure in ('read-failed','stdout-read-failed'):
                    channel='stdout' if failure=='stdout-read-failed' else 'stderr'
                    record('actual '+channel+' read failure retained',m.pump.children['held-parent']['channels'][channel]['end'],'read_failed')
                new_cases={'extra-refusal','reordered-refusals','late-slot','slot-overrun','insufficient-slot-time','absence-stderr','absence-rc-zero','absence-rc-three',
                    'malformed-protocol','duplicate-protocol','late-notice','stdout-read-failed'}
                if failure in new_cases:
                    fatal=failure in ('stdout-read-failed','absence-rc-zero')
                    record('exact strong versus ordinary held refusal '+failure,isinstance(error,n.owner.UnclosedOwnership),fatal)
                    record('refused held path emits no authoritative guard '+failure,value,None)
                    if failure in ('extra-refusal','reordered-refusals'):
                        messages=[item['message'] for item in m.pump.children['held-parent']['exit_refusals']]
                        record('actual extra/reordered public tick evidence remains',messages[2]==n.held_writer.POLL_REFUSAL if failure=='extra-refusal' else messages[:2]==[n.held_writer.TICK_REFUSAL,n.held_writer.DEADLINE_REFUSAL],True)
                    if failure=='late-notice':
                        row=m.pump.children['held-parent'];notice=row['exit_notice'].notice_ns
                        record('actual late queue notice retained',notice is not None and state['late_notice'] and notice>state['exit_received_ns']+n.NS,True)
                    if failure=='late-slot':record('late slot refuses before helper launch',state['absence_index'],0)
                    if failure=='absence-rc-zero':record('fatal retains exact raw rc mismatch',str(error.primary),'I refuse inconsistent detached helper returncode')
                    if failure=='insufficient-slot-time':record('no third absence launched without slot time',state['absence_index'],2)
                return
            if error is not None:raise error
            data=value['data'];guard=data['guard'];manifest=m.pump.final_manifest
            record('actual public tick produces exact two refusal entries',[e['message'] for e in guard['pre_cleanup']['exit_refusals']],
                [n.held_writer.DEADLINE_REFUSAL,n.held_writer.TICK_REFUSAL])
            record('no ordinary Popen poll before group cleanup',state['kill_poll_calls'],0)
            record('single reserved group action',state['group_actions'],[(state['parent'].pid,n.capture.signal.SIGKILL)])
            record('controlled parent reaps exit0 after forced group cleanup',guard['returncode'],0)
            record('held expected lifecycle and refusal bind',data['lifecycle']['held_refusal_and_lifecycle_bound'],True)
            record('native notice is retained independently',guard['exit_notice_ns']<guard['refusal_ns']<guard['reap_observation_ns'],True)
            record('fixed observed drain deadline',guard['drain_deadline_ns'],guard['exit_notice_ns']+2*n.NS)
            record('all retained bytes/protocol/queries bind',data['final_custody']['retained_protocol_and_queries_checked'],True)
            record('finish_owned closes once',state['closes'],1)
            record('finish_owned sends no extra expected cleanup',state['finish_cleanup'],[])
            record('expected absence attempt count',len(guard['absence_attempts']),min(len(states),3))
            record('named zombie outcome never relabeled complete',guard['classification'],
                'held_writer_guard_complete' if states[-1]=='absent' else 'held_writer_guard_inconclusive_zombie')
            record('all non-held queries have no exit refusals',all(r['exit_observation']['exit_refusals']==[] for r in manifest['processes'] if r['label']!='held-parent'),True)
            record('exact guard schema',set(guard),n.held_writer.FIELDS)
            record('reserved leader lookup fallback explicit',guard['cleanup_action'].get('reserved_leader_lookup_absent',False),failure=='leader-absent')
            record('prepared context checked before/after',len(state['prepared']),2)
            for key in ('descriptive_raw_report_valid','kill_causation_established','kernel_delivery_bound_established',*n.product.phase.FALSE_CLAIMS):
                record('false claim '+key,value[key],False)
            return copy.deepcopy(guard),copy.deepcopy(data),copy.deepcopy(manifest),copy.deepcopy(state['queries'])
    finally:w.p=old


def main():
    for states in [('absent',),('writer_zombie','absent'),('writer_zombie','writer_zombie','absent'),('writer_zombie',)*3]:run_case(states)
    run_case(failure='leader-absent')
    for failure in ('no-notice','foreign-notice','early-eof','parent-live','not-adopted','generation','wrong-group','wrong-reap','coverage-gap',
                    'absence-live','absence-transition','absent-group','held-cleanup','held-cleanup-cancel','status-file','dirty-query','pending-close','signal-permission','kill-group-changed','kill-false','read-failed','equal-exit-clock','registration-outcome','registration-cloexec','registration-clock','registration-initial-poll'):
        run_case(failure=failure)
    for failure in ('extra-refusal','reordered-refusals','late-slot','slot-overrun','absence-stderr','absence-rc-zero','absence-rc-three',
                    'malformed-protocol','duplicate-protocol','late-notice','stdout-read-failed'):
        run_case(failure=failure)
    run_case(states=('writer_zombie',)*3,failure='insufficient-slot-time')
    print(json.dumps(dict(kind='held_writer_public_tick_body_pipe_models',count=len(results),controls=results,
        all_Popen_packets_queues_signals_modeled=True,real_pipe_IO=True,prepared_context_stubbed=True,native_execution=False,
        native_controls_qualified=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
