"""I exercise sampler-only cleanup over real pipes and modeled native processes."""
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

n=load('forced_control_source','native_controller.py')
w=load('forced_control_pipes','check_watched_pump.py')
g=load('forced_control_packets','check_identity.py')
r=load('forced_control_image','check_macho_image.py')
i=load('forced_control_protocol','check_owner_fixture_integration.py')
results=[]


def record(name,left,right):
    if left!=right:raise RuntimeError((name,left,right))
    results.append(dict(name=name,passed=True))


def run_case(report_kind='absent',failure=None):
    old=w.p;w.p=n.capture;oldcap=i.cap;i.cap=n.capture
    try:
        with w.model(pump_type=n.owner.OwnedPump) as m:
            root=Path(m.root);helper=root/'query_identity';helper.write_bytes(b'unexecuted query')
            executable=root/'owned_fixture';executable.write_bytes(bytes(r.fixture()));executable.chmod(0o700)
            state=dict(processes={},queries=[],fixture=None,sample=None,finish_active=False,finish_cleanup=[],close_calls=0)
            fixture_objects=[];prepared=[]
            class Process(w.legacy.SimulatedPopen):
                def __init__(self,argv,**kwargs):
                    if failure=='sample-spawn' and argv[0]=='/usr/bin/sample':raise OSError('I model sampler Popen failure.')
                    super().__init__(argv,**kwargs);self.argv=list(argv);self.commands=[];self.input=None
                    state['processes'][self.pid]=self
                    if Path(argv[0]).name=='owned_fixture':
                        state['fixture']=self;self.child=self.pid+1;w.legacy.SimulatedPopen.sequence+=10
                        self.stdin.close();self.input,fd=os.pipe();self.stdin=os.fdopen(fd,'wb',buffering=0)
                        self.emit(dict(event='owned-ready',parent=self.pid,controller=os.getpid(),child=self.child,kind='live',nonfatal_fixture=False))
                    elif Path(argv[0]).name=='query_identity':
                        parent,child=map(int,argv[1:]);start=m.clock.value+100
                        with patch.object(g,'EXE',os.fsencode(executable)):
                            packet=dict(kind='raw_darwin_parent_child_identity',clock='CLOCK_MONOTONIC',helper_pid=self.pid,
                                helper_ppid=os.getpid(),before_ok=True,after_ok=True,before_ns=start,after_ns=start+40,
                                state_constants=dict(SRUN=2,SSLEEP=3,SZOMB=5,SSTOP=4),parent=g.process(parent,os.getpid(),start+10),
                                child=g.process(child,parent,start+20))
                        post=len(state['queries'])==2
                        if post and failure=='stopped':
                            for key in ('first_bsd','second_bsd'):packet['child'][key]['status']=4
                        if post and failure=='orphan':
                            for key in ('first_bsd','second_bsd'):packet['child'][key]['ppid']=1
                        if post and failure=='generation':packet['child']['usage']['start_absolute']+=1
                        raw=json.dumps(packet,separators=(',',':')).encode()+b'\n';state['queries'].append((self.pid,raw))
                        self.write('stdout',raw);self.finish()
                        if failure=='cancel' and len(state['queries'])==2:
                            state['cancel_model_sample_status']=state['sample'].exit_status;state['cancel_model_writers']=set(state['sample'].writers)
                            m.pump._receive(signal.SIGTERM,None)
                    elif argv[0]=='/usr/bin/sample':
                        state['sample']=self;state['sample_spawn']=m.clock.value
                        first=n.product.status.expected_stderr(self.argv).splitlines(keepends=True)[0]
                        state['first']=first
                        if failure not in ('late-header','missing-header'):self.write('stderr',b'unknown\n' if failure=='header' else (b''.join(n.product.status.expected_stderr(self.argv).splitlines(keepends=True)[:2]) if failure=='second-line' else first))
                        path=Path(argv[-1])
                        if report_kind=='empty':path.write_bytes(b'')
                        if report_kind=='partial':path.write_bytes(b'partial forced report\n')
                    else:raise RuntimeError('I attempted an unmodeled command.')
                def emit(self,row):self.write('stdout',json.dumps(row,separators=(',',':')).encode()+b'\n')
                def command(self,command):
                    if failure=='stale-report' and command=='g':(root/'control/sample.txt').write_bytes(b'stale before spawn')
                    if failure=='heartbeat' and command=='h':raise RuntimeError('modeled child heartbeat failure')
                    i.ThreadFreeProcess.command(self,command)
                    if command=='q':w.emit(m,m.pump.children['fixture'])
                def finish(self,status=0):
                    if self.argv[0]=='/usr/bin/sample' and status==-9:
                        if failure in ('held-writer','held-writer-cancel') or failure is not None and failure.startswith('postkill-primary'):
                            self.exit_status=-9;return
                        if failure=='wrong-kill':status=-15
                        if failure=='late-bytes':self.write('stderr',b'unknown late bytes\n')
                    super().finish(status)
                    if self.input is not None:os.close(self.input);self.input=None
            original_tick=m.pump.tick;selector=m.pump.selector.select
            original_finish=n.product.finish_owned;original_fixture=n.io.OwnedFixture;original_restore=m.pump._restore
            original_close=m.pump.close;original_kill=m.pump.kill_owned;original_cleanup=m.pump.cleanup_owned;original_abandon=m.pump.abandon_capture
            original_read=n.capture.read_pipe
            def read_pipe(fd,size):
                sample=state['sample']
                if failure=='sampler-read-failed' and sample is not None and sample.exit_status==-9 and not sample.stdout.closed and fd==sample.stdout.fileno():
                    raise OSError(errno.EIO,'I model forced sampler read failure.')
                return original_read(fd,size)
            original_argv=n._sampler_report_argv;original_record=n.forced_sampler.record_from_row
            def make_record(*args,**kwargs):
                value=original_record(*args,**kwargs)
                if 'record' not in state:state['record']=value
                return value
            def report_argv(row,report,output,target):
                views={'final-manifest-argv':'manifest','final-cache-argv':'cache','final-record-argv':'record'}
                if failure in views and state.get('final_stage'):
                    expected={'manifest':next(r for r in state['finished_manifest']['processes'] if r['label']=='sample'),
                        'cache':m.pump.children['sample'],'record':state['record']}[views[failure]]
                    if row is expected:
                        state['argv_fault_applied']=True;previous=row['argv'];row['argv']=list(previous);row['argv'][-1]=str(root/'wrong-guard-report')
                        try:return original_argv(row,report,output,target)
                        finally:row['argv']=previous
                return original_argv(row,report,output,target)
            original_start=n.product.start_sample
            def start_sample(*args,**kwargs):
                value=original_start(*args,**kwargs)
                if failure=='launch-argv':value[0]['argv'][-1]=str(root/'other-report')
                if failure=='launch-target':value[0]['argv'][1]='1'
                launch_fields={'launch-executable':(0,'/usr/bin/other-sample'),'launch-duration':(2,'2'),
                    'launch-interval':(3,'11'),'launch-option':(4,'-other-file')}
                if failure in launch_fields:
                    index,replacement=launch_fields[failure]
                    record('launch fault targets actual stored row '+failure,value[0] is m.pump.children['sample'],True)
                    state['launch_argv_before']=list(value[0]['argv'])
                    value[0]['argv'][index]=replacement
                    state['launch_argv_after']=list(value[0]['argv']);state['launch_argv_index']=index
                return value
            original_report=n.files.ForcedReportFile.after_negative_sampler
            original_report_close=n.files.ForcedReportFile.close;original_register=m.pump.selector.register
            def register(file,events,data):
                if failure=='setup-after-store' and data==('sample','stdout'):raise OSError('I model post-Popen selector failure.')
                value=original_register(file,events,data)
                if failure=='cancel-after-store' and data==('sample','stderr'):m.pump._receive(signal.SIGTERM,None)
                return value
            def report_close(report):
                original_report_close(report)
                if failure=='postkill-primary-report-close':raise OSError('I model secondary report close failure. '+('x'*10000))
            def tick(timeout=.002):
                m.clock.value+=20_000_000 if failure=='coverage-gap' else 1_000_000
                sample=state['sample']
                if sample is not None and not state['finish_active'] and not state.get('primary_injected'):
                    if (failure in ('primary-undrained','malformed-row') and sample.exit_status is None and m.clock.value-state['sample_spawn']>=20_000_000) or (
                        failure is not None and failure.startswith('postkill-primary') and sample.exit_status==-9):
                        state['primary_injected']=True
                        if failure=='malformed-row':del m.pump.children['sample']['channels']['stdout']['first_read_zero_ns']
                        raise RuntimeError('I model an early unresolved sampler primary.')
                if sample is not None and sample.exit_status is None:
                    age=m.clock.value-state['sample_spawn']
                    if failure=='early' and age>=40_000_000:sample.finish()
                    if failure=='late-header' and age>=120_000_000 and not state.get('header_sent'):
                        state['header_sent']=True;sample.write('stderr',state['first'])
                    if failure=='eof-before-kill' and age>=40_000_000 and sample.writers:sample.eof('stdout')
                return original_tick(timeout)
            def write_command(fd,body):
                process=next(p for p in state['processes'].values() if p.stdin is not None and not p.stdin.closed and p.stdin.fileno()==fd)
                count=os.write(fd,body);record('exact modeled forced fixture command write',os.read(process.input,count),body)
                process.command(body.decode());return count
            def make(directory,**kwargs):m.pump.directory.rename(directory);m.pump.directory=Path(directory);return m.pump
            def fixture(*args,**kwargs):
                value=original_fixture(*args,**kwargs);fixture_objects.append(value);return value
            def close(*args,**kwargs):state['close_calls']+=1;return original_close(*args,**kwargs)
            def kill(*args,**kwargs):
                if state['finish_active']:state['finish_cleanup'].append('kill')
                if failure=='kill-false' and not state['finish_active'] and args[0]=='sample':return False
                return original_kill(*args,**kwargs)
            def cleanup(*args,**kwargs):
                if state['finish_active']:state['finish_cleanup'].append('cleanup')
                return original_cleanup(*args,**kwargs)
            def abandon(*args,**kwargs):
                if state['finish_active']:state['finish_cleanup'].append('abandon')
                return original_abandon(*args,**kwargs)
            def finish(pump,parent,packet):
                state['finish_active']=True
                if failure=='postkill-primary-finish-base':raise KeyboardInterrupt('I model a failing finish before close.')
                if failure=='dirty-helper':
                    path=pump.directory/'forced-post.stdout';raw=path.read_bytes();path.write_bytes(b'X'+raw[1:])
                if failure=='status-file':
                    path=pump.directory/'sample.stderr';raw=path.read_bytes();path.write_bytes(b'X'+raw[1:])
                if failure=='extra-file':(root/'control/unexpected').write_bytes(b'extra')
                if failure=='extra-capture':(pump.directory/'unexpected').write_bytes(b'extra capture')
                if failure=='argv-report':pump.children['sample']['argv'][-1]=str(root/'other-report')
                if failure=='replaced-report':
                    path=root/'control/sample.txt';raw=path.read_bytes();path.rename(root/'old-report');path.write_bytes(raw)
                if failure in ('pending-close','held-writer-cancel','postkill-primary-cancel'):pump._receive(signal.SIGTERM,None)
                if failure=='default-close':return pump.close(manifest_path=Path(packet['manifest_path']))
                try:value=original_finish(pump,parent,packet)
                finally:state['finish_active']=False
                state['finished_manifest']=value;state['final_stage']=True
                if failure=='late-pending':pump._receive(signal.SIGTERM,None)
                return value
            def report_after(report):
                mode=original_report(report)
                if failure=='late-report':report.path.write_bytes(b'late')
                return mode
            def restore():return original_restore()+(['modeled restoration error'] if failure=='restore-error' else [])
            def unchanged(context):
                prepared.append(True)
                if failure=='final-context' and len(prepared)==2:raise RuntimeError('I model forced final-context failure.')
                return dict(modeled_context=True)
            context=dict(source=SimpleNamespace(root=root),toolchain=SimpleNamespace(environment={}),helpers={
                'query_identity':dict(path=str(helper)),'owned_fixture':dict(path=str(executable))})
            error=None;value=None
            try:
                with patch.object(n.capture.subprocess,'Popen',Process),patch.object(n.owner,'OwnedPump',make),\
                     patch.object(n.io,'OwnedFixture',fixture),patch.object(n,'prepared_unchanged',unchanged),\
                     patch.multiple(m.pump,tick=tick,close=close,kill_owned=kill,cleanup_owned=cleanup,abandon_capture=abandon,_restore=restore),patch.object(m.pump.selector,'select',lambda timeout:selector(0)),\
                     patch.object(n,'_sampler_report_argv',report_argv),patch.object(n.forced_sampler,'record_from_row',make_record),\
                     patch.object(n.capture,'read_pipe',read_pipe),patch.object(n.io,'write_pipe',write_command),patch.object(n.product,'start_sample',start_sample),patch.object(n.product,'finish_owned',finish),\
                     patch.object(m.pump.selector,'register',register),patch.object(n.files.ForcedReportFile,'close',report_close),patch.object(n.files.ForcedReportFile,'after_negative_sampler',report_after):
                    try:value=n.forced_fixture_control(context,root/'control')
                    except BaseException as caught:error=caught
            finally:
                m.finalized=m.pump._owner_closed
                for process in state['processes'].values():
                    for channel in list(process.writers):process.eof(channel)
            record('forced owner closes '+str(failure),m.pump._owner_closed,failure!='postkill-primary-finish-base')
            if failure:
                if error is None:raise RuntimeError('I lost forced failure '+failure)
                reasons={'kill-false':'missing forced sampler kill action','header':'unknown forced sampler startup prefix','late-header':'late forced sampler startup line',
                    'missing-header':'late forced sampler startup line','early':'early terminal forced-control sampler',
                    'stopped':'zombie, stopped or non-live','orphan':'wrong child first BSD parent chain','generation':'changed child generation',
                    'heartbeat':'modeled child heartbeat failure','wrong-kill':'SIGKILL returncode','late-bytes':'unknown final forced sampler bytes',
                    'eof-before-kill':'terminal or EOF sampler before forced cleanup','coverage-gap':'watched capture',
                    'held-writer':'unresolved owned processes','held-writer-cancel':'unresolved owned processes',
                    'cancel':'retain owned capture after controller interruption','pending-close':'retain owned capture after controller interruption',
                    'late-pending':'retain owned capture after controller interruption','restore-error':'interrupted or failed owner custody',
                    'dirty-helper':'dirty non-sampler forced-control capture','status-file':'changed finalized negative sampler stream custody',
                    'default-close':'incomplete or erroneous capture','late-report':'stale or pre-existing sample report',
                    'replaced-report':'replaced forced report identity','extra-file':'unexpected forced-control output entries',
                    'stale-report':'stale or pre-existing sample report','extra-capture':'unexpected forced-control capture entries',
                    'second-line':'unknown forced sampler startup prefix','argv-report':'forced sampler report argument',
                    'final-context':'I model forced final-context failure.',
                    'primary-undrained':'I model an early unresolved sampler primary.',
                    'postkill-primary':'I model an early unresolved sampler primary.','postkill-primary-cancel':'I model an early unresolved sampler primary.',
                    'postkill-primary-report-close':'I model an early unresolved sampler primary.','postkill-primary-finish-base':'I model an early unresolved sampler primary.',
                    'sample-spawn':'retain ownership after child setup failed: sample','setup-after-store':'retain ownership after child setup failed: sample',
                    'cancel-after-store':'retain owned capture after controller interruption','launch-argv':'forced sampler report argument','sampler-read-failed':'capture',
                    'launch-target':'forced sampler report argument or target','final-manifest-argv':'forced sampler report argument or target',
                    'final-cache-argv':'forced sampler report argument or target','final-record-argv':'forced sampler report argument or target',
                    'malformed-row':'I model an early unresolved sampler primary.',
                    **{name:'forced sampler report argument or target' for name in ('launch-executable','launch-duration','launch-interval','launch-option')}}
                if reasons[failure] not in str(error):raise RuntimeError((failure,str(error)))
                record('intended forced failure '+failure,True,True)
                record('failed forced control emits no authoritative result '+failure,value,None)
                record('forced failure retains actual manifest',error.native_control_manifest==m.pump.final_manifest,True)
                record('forced failure retains cleanup paths',set(('manifest_path','forensic_path'))<=error.native_control_cleanup.keys(),True)
                if failure.startswith('held-writer'):
                    record('missing EOF remains strongly fatal',isinstance(error,n.owner.UnclosedOwnership),True)
                    record('missing EOF retains actual owner',error.owner is m.pump,True)
                    record('missing EOF retains final forensic manifest',error.manifest==m.pump.final_manifest,True)
                if failure in ('pending-close','late-pending'):record('forced interruption exact type',type(error),n.owner.ControllerInterrupted)
                if failure=='cancel':
                    record('forced active-sampler cancel exact fatal type',type(error),n.ForcedSamplerUnresolved)
                    record('independent model sampler is active at cancel',state['cancel_model_sample_status'],None)
                    record('independent model writers are held at cancel',state['cancel_model_writers'],{'stdout','stderr'})
                    record('original cancellation exact primary type',type(error.primary),n.owner.ControllerInterrupted)
                    record('original cancellation signum',error.primary.signum,signal.SIGTERM)
                    record('fatal cancellation retains owner and final manifest',error.owner is m.pump and error.manifest==m.pump.final_manifest,True)
                if failure in ('primary-undrained','malformed-row') or failure.startswith('postkill-primary'):
                    record('earlier primary remains strongly fatal after cleanup',isinstance(error,n.owner.UnclosedOwnership),True)
                    record('earlier primary retains actual owner',error.owner is m.pump,True)
                    record('earlier primary retains original cause',str(error.primary),'I model an early unresolved sampler primary.')
                    record('earlier primary retains final manifest',error.manifest==m.pump.final_manifest,True)
                    record('earlier fatal refuses authoritative result',value,None)
                    if failure=='postkill-primary-finish-base':
                        record('unclosed fatal subtype survives finish BaseException',type(error),n.ForcedSamplerUnresolved)
                        record('finish BaseException retained as secondary','KeyboardInterrupt' in str(error.secondary_control_errors),True)
                    elif failure.startswith('postkill'):
                        record('early postkill failure retains abandoned capture',any(ch['end']=='capture_abandoned' for ch in m.pump.children['sample']['channels'].values()),True)
                if failure=='postkill-primary-report-close':
                    record('report-close cannot demote fatal subtype',type(error),n.ForcedSamplerUnresolved)
                    record('secondary report failure bounded',all(len(text)<=4096 for text in error.secondary_control_errors),True)
                    record('secondary long error has truncation marker',any(text.endswith('[truncated]') for text in error.secondary_control_errors),True)
                if failure=='postkill-primary-cancel':record('fatal retains late pending signal',error.pending_control_signal,signal.SIGTERM)
                if failure=='sample-spawn':
                    record('failed Popen keeps exact setup-error type',type(error),n.capture.SpawnSetupError)
                    record('failed Popen keeps original cause',str(error.__cause__),'I model sampler Popen failure.')
                    record('failed Popen creates no process',m.pump.children['sample']['process'],None)
                if failure in ('setup-after-store','cancel-after-store'):
                    record('post-store failure exact fatal type',type(error),n.ForcedSamplerUnresolved)
                    record('post-store failure retains pid',error.sampler_at_failure['pid'],state['sample'].pid)
                    record('post-store snapshot has stored process',error.sampler_at_failure['process_stored'],True)
                    if failure=='setup-after-store':
                        record('setup cause remains exact',type(error.primary),n.capture.SpawnSetupError)
                        record('setup nested original cause',str(error.primary.__cause__),'I model post-Popen selector failure.')
                    else:
                        record('post-store cancellation retains exact primary type',type(error.primary),n.owner.ControllerInterrupted)
                        record('post-store cancellation retains signum',error.primary.signum,signal.SIGTERM)
                if failure=='malformed-row':
                    record('malformed classifier keeps exact strong subtype',type(error),n.ForcedSamplerUnresolved)
                    record('classification error retained exactly',type(error.sampler_classification_error),KeyError)
                    record('classification failure cannot skip cleanup',all(r['terminal_ns'] is not None for r in m.pump.children.values()),True)
                if failure in ('final-manifest-argv','final-cache-argv','final-record-argv'):
                    record('single retained argv view fault injected',state.get('argv_fault_applied'),True)
                    record('final argv view mismatch exact refusal',type(error),n.admission.AdmissionRefusal)
                if failure=='launch-target':record('launch target mismatch exact fatal',type(error),n.ForcedSamplerUnresolved)
                if failure in ('launch-executable','launch-duration','launch-interval','launch-option'):
                    record('launch fixed argument mismatch exact fatal '+failure,type(error),n.ForcedSamplerUnresolved)
                    record('launch fixed argument exact primary type '+failure,type(error.primary),n.admission.AdmissionRefusal)
                    record('launch fixed argument exact primary reason '+failure,str(error.primary),'I refuse a mismatched forced sampler report argument or target.')
                    record('exactly one retained argv field changed '+failure,
                        [index for index,(before,after) in enumerate(zip(state['launch_argv_before'],state['launch_argv_after'])) if before!=after],
                        [state['launch_argv_index']])
                    record('actual modeled spawn argv remains fixed '+failure,state['sample'].argv,state['launch_argv_before'])
                    record('exactly one real modeled sampler spawn '+failure,
                        sum(proc.argv[0]=='/usr/bin/sample' for proc in state['processes'].values()),1)
                    record('fatal snapshot retains real stored process '+failure,error.sampler_at_failure['process_stored'],True)
                    record('fatal snapshot retains real pid '+failure,error.sampler_at_failure['pid'],state['sample'].pid)
                    record('fatal snapshot retains exact mutated argv '+failure,error.sampler_at_failure['argv'],state['launch_argv_after'])
                if failure=='sampler-read-failed':
                    record('failed sampler read has exact capture-error primary type',type(error.primary),n.forced_sampler.status.StatusRefusal)
                    record('failed sampler read has specific capture reason','forced sampler capture errors' in str(error.primary),True)
                    record('failed sampler read is exact strong type',type(error),n.ForcedSamplerUnresolved)
                    record('actual failed sampler stdout retained',m.pump.children['sample']['channels']['stdout']['end'],'read_failed')
                    record('actual read error cause retained','I model forced sampler read failure.' in str(m.pump.children['sample']['io_errors']),True)
                if failure=='launch-argv':record('launch argv mismatch is exact fatal type',type(error),n.ForcedSamplerUnresolved)
                if failure=='argv-report':record('final argv mismatch is exact ordinary refusal',type(error),n.admission.AdmissionRefusal)
                if failure=='stale-report':record('preexisting report prevents sampler launch',state['sample'],None)
                return
            if error is not None:raise error
            data=value['data'];forced=data['forced_sampler'];manifest=m.pump.final_manifest
            record('forced cleanup proves subsequent identity/progress data',data['lifecycle']['generation_and_progress_bound'],True)
            record('only one sampler SIGKILL action',[(row['label'],len(row['forced_actions'])) for row in manifest['processes'] if row['forced_actions']],[('sample',1)])
            record('sampler exact forced returncode',forced['returncode'],-9)
            record('strict forced refusal is exact',forced['strict_refusal_text'],n.forced_sampler.REFUSAL)
            record('finish_owned closes exactly once',state['close_calls'],1)
            record('finish_owned sends no cleanup action on expected path',state['finish_cleanup'],[])
            record('original target command sequence',state['fixture'].commands,list('ghxrq'))
            record('all three live query packets remain bound',all(next(row for row in manifest['processes'] if row['pid']==pid)['files']['stdout']['sha256']==n.sha(raw)
                for pid,raw in state['queries']),True)
            record('fixture binds canonical owner custody',data['fixture_custody']['owner_manifest_checked'],True)
            record('sampler independently binds retained bytes',data['sampler_custody']['retained_sampler_bytes_checked'],True)
            record('report mode bound',data['report_mode'],'absent-after-sampler' if report_kind=='absent' else 'present')
            record('report remains forensic',data['report_custody']['descriptive_raw_report_valid'],False)
            record('prepared context compared twice',len(prepared),2)
            record('exact forced record schema',set(forced),n.forced_sampler.FIELDS)
            record('no attach/suspension claim',value['attach_or_suspension_established'],False)
            record('no physical kill causation claim',value['kill_causation_established'],False)
            for key in ('descriptive_raw_report_valid',*n.product.phase.FALSE_CLAIMS):record('false claim '+key,value[key],False)
            sample=m.pump.children['sample'];keys=('spawn_start_ns','spawn_returned_ns','terminal_ns','setup_error','io_errors','callback_errors',
                'exit_refusals','owned_session','cleanup_decided','forced_cleanup','reap_after_finalizers','returncode','label','pid','argv','forced_actions','channels','buffers')
            row={key:copy.deepcopy(sample[key]) for key in keys}
            f=fixture_objects[0]
            life=dict(pre_packet=json.loads(state['queries'][0][1]),pre_context=data['pre_context'],mid_packet=json.loads(state['queries'][1][1]),
                mid_context=data['mid_context'],post_packet=json.loads(state['queries'][2][1]),post_context=data['post_context'],ready=data['ready'],
                rows=copy.deepcopy(f.stream.rows),writes=copy.deepcopy(f.stream.writes),finished=copy.deepcopy(f.stream.finished),fixture_returncode=f.row['returncode'],
                sampler=copy.deepcopy(forced),spawn_returned_ns=sample['spawn_returned_ns'],fixture_terminal_ns=f.row['terminal_ns'])
            return row,copy.deepcopy(forced),life,copy.deepcopy(manifest)
    finally:w.p=old;i.cap=oldcap


def main():
    for report in ('absent','empty','partial'):run_case(report)
    for failure in ('kill-false','header','late-header','missing-header','early','stopped','orphan','generation','heartbeat','wrong-kill','late-bytes',
        'eof-before-kill','coverage-gap','held-writer','held-writer-cancel','cancel','pending-close','late-pending','restore-error','dirty-helper',
        'status-file','default-close','late-report','extra-file'):
        run_case(failure=failure)
    run_case('partial',failure='replaced-report')
    for failure in ('stale-report','extra-capture','second-line','argv-report','final-context','primary-undrained','postkill-primary','postkill-primary-cancel','postkill-primary-report-close','postkill-primary-finish-base','sample-spawn','setup-after-store','cancel-after-store','launch-argv','sampler-read-failed','launch-target','final-manifest-argv','final-cache-argv','final-record-argv','malformed-row'):
        run_case(failure=failure)
    for failure in ('launch-executable','launch-duration','launch-interval','launch-option'):run_case(failure=failure)
    print(json.dumps(dict(kind='native_forced_sampler_body_pipe_models' ,count=len(results),controls=results,
        real_pipe_IO=True,all_Popen_packets_queues_signals_timers_modeled=True,prepared_context_stubbed=True,native_execution=False,
        single_endpoint_argv_view_faults_injected_during_guard=True,native_controls_qualified=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
