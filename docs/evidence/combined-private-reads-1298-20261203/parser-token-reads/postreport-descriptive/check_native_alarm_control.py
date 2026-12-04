"""I model the full alarm control over real pipes; I run no native process."""
import copy
import importlib.util
import json
import os
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

n=load('alarm_control_source','native_controller.py')
w=load('alarm_control_pipes','check_watched_pump.py')
g=load('alarm_control_packets','check_identity.py')
r=load('alarm_control_image','check_macho_image.py')
results=[]


def record(name,actual,expected):
    if actual!=expected:raise RuntimeError((name,actual,expected))
    results.append(dict(name=name,passed=True))


def run_case(mode='nonzero',failure=None):
    old=w.p;w.p=n.capture
    try:
        with w.model(pump_type=n.owner.OwnedPump) as m:
            root=Path(m.root);helper=root/'query_identity';helper.write_bytes(b'unexecuted query')
            executable=root/'owned_fixture';executable.write_bytes(bytes(r.fixture()));executable.chmod(0o700)
            state=dict(fixture=None,sample=None,child_state='live',arm_at=None,note=False,processes={},queries=[])
            prepared=[];fixture_stream={}
            class Process(w.legacy.SimulatedPopen):
                def __init__(self,argv,**kwargs):
                    if failure=='sample-spawn' and argv[0]=='/usr/bin/sample':raise OSError('modeled sampler spawn failure')
                    super().__init__(argv,**kwargs);self.commands=[];self.input=None;self.argv=list(argv)
                    state['processes'][self.pid]=self
                    if Path(argv[0]).name=='owned_fixture':
                        state['fixture']=self;self.child=self.pid+1;w.legacy.SimulatedPopen.sequence+=10
                        self.stdin.close();self.input,write=os.pipe();self.stdin=os.fdopen(write,'wb',buffering=0)
                        self.emit(dict(event='owned-ready',parent=self.pid,controller=os.getpid(),child=self.child,kind='alarm',nonfatal_fixture=False))
                    elif Path(argv[0]).name=='query_identity':
                        parent,child=map(int,argv[1:]);start=m.clock.value+100
                        with patch.object(g,'EXE',os.fsencode(executable)):
                            packet=dict(kind='raw_darwin_parent_child_identity',clock='CLOCK_MONOTONIC',helper_pid=self.pid,
                                helper_ppid=os.getpid(),before_ok=True,after_ok=True,before_ns=start,after_ns=start+40,
                                state_constants=dict(SRUN=2,SSLEEP=3,SZOMB=5,SSTOP=4),
                                parent=g.process(parent,os.getpid(),start+10),child=g.process(child,parent,start+20))
                        code=0;child_state=state['child_state']
                        if failure=='post-stopped' and child_state=='zombie':child_state='stopped'
                        if failure=='post-absent' and child_state=='zombie':child_state='absent'
                        if child_state in ('zombie','stopped'):
                            for key in ('first_bsd','second_bsd'):packet['child'][key]['status']=5 if child_state=='zombie' else 4
                            packet['child']['usage']['exit_absolute']=99
                        if child_state=='absent':
                            code=2
                            for key in ('first_bsd','second_bsd'):
                                packet['child'][key].update(result=0,errno=3,pid=0,ppid=0,status=0,start_seconds=0,start_microseconds=0)
                            packet['child']['usage']=dict(result=-1,errno=3,start_absolute=0,exit_absolute=0)
                            packet['child']['path']=dict(result=0,errno=3,capacity=4096,nul_terminated=True,bytes_hex='')
                        if failure=='mid-generation' and len(state['queries'])==1:packet['child']['usage']['start_absolute']+=1
                        raw=json.dumps(packet,separators=(',',':')).encode()+b'\n';state['queries'].append((self.pid,raw))
                        self.write('stdout',raw);self.finish(code)
                        if failure=='cancel' and len(state['queries'])==2:
                            state['cancel_model_sample_status']=state['sample'].exit_status;state['cancel_model_writers']=set(state['sample'].writers)
                            m.pump._receive(signal.SIGTERM,None)
                    elif argv[0]=='/usr/bin/sample':
                        state['sample']=self;state['report_path']=Path(argv[-1])
                        state['sample_end']=m.clock.value+(50_000_000 if failure=='early-sample' else n.NS)
                    else:raise RuntimeError('I attempted an unmodeled native command.')
                def emit(self,row):self.write('stdout',json.dumps(row,separators=(',',':')).encode()+b'\n')
                def command(self,command):
                    self.commands.append(command);before=n.capture.now_ns()
                    if command=='g' and failure=='stale-report':(root/'control/sample.txt').write_bytes(b'stale')
                    if command=='z':state['arm_at']=before
                    if command=='r':state['child_state']='absent'
                    if command=='q':
                        self.emit(dict(event='owned-finished',valid=True,forced_cleanup=False,reaped=True,wait_status=14))
                        self.finish();w.emit(m,m.pump.children['fixture']);return
                    self.emit(dict(event='owned-command',command=command,valid=True,reaped=command=='r',
                        wait_status=(9 if failure=='wait-status' else 14) if command=='r' else 0,
                        clock='CLOCK_MONOTONIC',before_ns=before,after_ns=max(before+1,n.capture.now_ns())))
                def finish(self,status=0):
                    super().finish(status)
                    if self.input is not None:os.close(self.input);self.input=None
            original_fixture=n.io.OwnedFixture
            def owned_fixture(*args,**kwargs):
                value=original_fixture(*args,**kwargs);fixture_stream['object']=value;return value
            original_finish=n.product.finish_owned;original_report=n.files.NegativeReportFile.after_negative_sampler
            def finish(pump,parent,cleanup):
                if failure=='status-file':
                    path=pump.directory/'sample.stderr';raw=path.read_bytes();path.write_bytes(b'X'+raw[1:])
                if failure=='replaced-report':
                    path=root/'control/sample.txt';raw=path.read_bytes();path.rename(root/'old-report');path.write_bytes(raw)
                value=original_finish(pump,parent,cleanup)
                if failure=='late-cancel':pump._receive(signal.SIGTERM,None)
                return value
            def report_after(report):
                mode=original_report(report)
                if failure=='late-report':report.path.write_bytes(b'late report')
                return mode
            original_tick=m.pump.tick;selector=m.pump.selector.select
            def tick(timeout=.002):
                m.clock.value+=1_000_000
                sample=state['sample']
                if failure=='primary-undrained' and sample is not None and sample.exit_status is None and not state.get('injected'):
                    state['injected']=True;state['independent_primary_status']=sample.exit_status
                    raise RuntimeError('I model an early alarm sampler primary.')
                arm=state['arm_at'];delay=1_200_000_000 if failure=='late-note' else (50_000_000 if failure=='early-note' else 100_000_000)
                if arm is not None and not state['note'] and m.clock.value>=arm+delay:
                    state['note']=True;state['child_state']='zombie';parent=state['fixture'];before=m.clock.now();after=m.clock.now()
                    parent.emit(dict(event='owned-exit-note',clock='CLOCK_MONOTONIC',before_ns=before,after_ns=after,
                        last_no_event_ns=before-1000,event_pid=parent.child,event_filter=-5,child=parent.child,count=1,
                        flags=0x8010,fflags=0x80000000,valid=True))
                sample=state['sample']
                if sample is not None and sample.exit_status is None and failure!='late-sample' and m.clock.value>=state['sample_end']:
                    if failure=='overflow':
                        if not state.get('overflow_started'):
                            state['overflow_started']=True;sample.write('stderr',b'x'*8192)
                        else:sample.write('stderr',b'x');sample.finish(1)
                    elif mode=='strict':
                        state['report_path'].write_bytes(b'unaccepted negative report\n')
                        sample.write('stderr',n.product.status.expected_stderr(sample.argv));sample.finish()
                    else:sample.write('stderr',b'modeled target died during sampling\n');sample.finish(-15 if failure=='signalled' else 1)
                return original_tick(timeout)
            def write_command(fd,body):
                proc=next(p for p in state['processes'].values() if p.stdin is not None and not p.stdin.closed and p.stdin.fileno()==fd)
                count=os.write(fd,body);record('exact modeled alarm-command pipe write',os.read(proc.input,count),body)
                proc.command(body.decode());return count
            def make(directory,**kwargs):m.pump.directory.rename(directory);m.pump.directory=Path(directory);return m.pump
            def unchanged(context):
                prepared.append(True)
                if failure=='final-context' and len(prepared)==2:raise RuntimeError('modeled final context failure')
                return dict(modeled_context=True)
            context=dict(source=SimpleNamespace(root=root),toolchain=SimpleNamespace(environment={}),helpers={
                'query_identity':dict(path=str(helper)),'owned_fixture':dict(path=str(executable))})
            value=None;error=None
            try:
                with patch.object(n.capture.subprocess,'Popen',Process),patch.object(n.owner,'OwnedPump',make),\
                     patch.object(n.io,'OwnedFixture',owned_fixture),\
                     patch.object(n.product,'finish_owned',finish),patch.object(n.files.NegativeReportFile,'after_negative_sampler',report_after),\
                     patch.object(n,'prepared_unchanged',unchanged),patch.object(m.pump,'tick',tick),\
                     patch.object(m.pump.selector,'select',lambda timeout:selector(0)),patch.object(n.io,'write_pipe',write_command):
                    try:value=n.alarm_fixture_control(context,root/'control')
                    except BaseException as caught:error=caught
            finally:m.finalized=m.pump._owner_closed
            record('alarm owner closes '+str(failure),m.pump._owner_closed,True)
            record('all modeled alarm processes are reaped',all(row['process'] is None or row['terminal_ns'] is not None for row in m.pump.children.values()),True)
            if failure:
                if error is None:raise RuntimeError('I lost alarm failure '+failure)
                reasons={'mid-generation':'changed child generation','early-sample':'exit note outside the negative sampler bracket',
                    'wait-status':'watched capture','post-stopped':'full-BSD zombie',
                    'post-absent':'full-BSD zombie','early-note':'watched capture',
                    'late-note':'exit note outside the negative sampler bracket','late-sample':'expired owned operation','final-context':'modeled final context failure',
                    'status-file':'changed finalized negative sampler stream custody','stale-report':'stale or pre-existing sample report',
                    'late-report':'stale or pre-existing sample report','replaced-report':'replaced sample-report identity',
                    'signalled':'invalid negative sampler natural returncode','overflow':'capture',
                    'cancel':'retain owned capture after controller interruption','sample-spawn':'retain ownership after child setup failed: sample','primary-undrained':'I model an early alarm sampler primary.',
                    'late-cancel':'retain owned capture after controller interruption'}
                if reasons[failure] not in str(error):raise RuntimeError((failure,str(error)))
                record('intended alarm failure '+failure,True,True)
                record('failed alarm control emits no result '+failure,value,None)
                if failure in ('wait-status','early-note'):
                    callbacks=next(row for row in m.pump.final_manifest['processes'] if row['label']=='fixture')['callback_errors']
                    reason='foreign or unsuccessful fixture reap' if failure=='wait-status' else 'impossibly early default alarm exit'
                    record('protocol cause retained '+failure,reason in str(callbacks),True)
                if failure=='overflow':
                    state=m.pump.children['sample']['channels']['stderr']
                    record('exact overflow total and retained prefix',(state['total_bytes'],state['retained_bytes']),(8193,8192))
                if failure=='overflow':
                    record('overflow has exact capture-health primary type',type(error.primary),n.io.identity.Refusal)
                    record('overflow has exact capture-health reason',str(error.primary),'I refuse erroneous or forcibly cleaned owned capture')
                    record('overflow retains actual byte-cap violation',m.pump.children['sample']['channels']['stderr']['limit_exceeded'],True)
                    record('overflow retains actual8193bytes',m.pump.children['sample']['channels']['stderr']['total_bytes'],8193)
                if failure=='sample-spawn':
                    record('alarm failed Popen stays exact setup error',type(error),n.capture.SpawnSetupError)
                    record('alarm failed Popen retains original cause',str(error.__cause__),'modeled sampler spawn failure')
                    record('alarm failed Popen stores no process',m.pump.children['sample']['process'],None)
                if failure=='primary-undrained':
                    record('alarm earlier primary is exact strong subtype',type(error),n.AlarmSamplerUnresolved)
                    record('independent alarm sampler active at primary',state['independent_primary_status'],None)
                    record('alarm earlier primary retained',str(error.primary),'I model an early alarm sampler primary.')
                    record('alarm earlier primary retains owner',error.owner is m.pump,True)
                    record('alarm earlier primary retains final manifest',error.manifest==m.pump.final_manifest,True)
                if failure=='late-cancel':
                    record('alarm late cancellation exact old type',type(error),n.owner.ControllerInterrupted)
                    record('alarm late cancellation follows resolved sampler',state['sample'].exit_status,1)
                if failure=='cancel':
                    record('alarm active-sampler cancellation exact fatal type',type(error),n.AlarmSamplerUnresolved)
                    record('independent alarm sampler active at cancel',state['cancel_model_sample_status'],None)
                    record('independent alarm sampler writers held',state['cancel_model_writers'],{'stdout','stderr'})
                    record('alarm original cancellation primary exact type',type(error.primary),n.owner.ControllerInterrupted)
                    record('alarm original cancellation signum',error.primary.signum,signal.SIGTERM)
                    record('alarm fatal retains owner and final manifest',error.owner is m.pump and error.manifest==m.pump.final_manifest,True)
                if failure=='sample-spawn':record('sampler setup retains original cause',str(error.__cause__),'modeled sampler spawn failure')
                record('alarm failure retains actual manifest',error.native_control_manifest==m.pump.final_manifest,True)
                record('alarm failure retains cleanup paths',set(('manifest_path','forensic_path'))<=error.native_control_cleanup.keys(),True)
                record('alarm failure grants no result',value,None);return
            if error is not None:raise error
            data=value['data'];negative=data['negative_sampler']
            record('new alarm binder executes',data['lifecycle']['generation_and_order_bound'],True)
            record('default alarm death lies inside attempted-command bracket',data['lifecycle']['death_bound']['death_inside_outer_sample_bracket'],True)
            record('exact SIGALRM owner wait status',data['reap']['wait_status'],14)
            record('post-query proves full zombie',data['lifecycle']['zombie']['state'],'zombie')
            record('post-reap query proves absence',data['lifecycle']['absent']['state'],'absent')
            record('strict status retains its exact result',negative['strict_attempt']['accepted'],mode=='strict')
            record('distinct negative status schema',set(negative),n.death_sampler.FIELDS)
            record('strict validator rejects negative record kind',negative['kind'],'death_control_sampler_v1')
            try:n.product.status.validate(negative)
            except n.product.status.StatusRefusal:record('negative kind is never positive status',True,True)
            else:raise RuntimeError('I accepted a negative sampler kind as positive.')
            record('report mode remains separate',data['report_mode'],'present' if mode=='strict' else 'absent-after-sampler')
            report_data=data['report_custody']
            record('negative report custody reverified',report_data['report']['reverified_after_owner_finalization'] if mode=='strict' else
                report_data['absence_rechecked_after_finalization'],True)
            record('raw query bodies match final retained custody',all(next(row for row in m.pump.final_manifest['processes'] if row['pid']==pid)
                ['files']['stdout']['sha256']==n.sha(raw) for pid,raw in state['queries']),True)
            record('negative sampler metadata and retained bytes bind finalized owner',data['sampler_custody'],
                dict(finalized_sampler_metadata_checked=True,retained_sampler_bytes_checked=True,full_artifact_readback_not_checked=True))
            retained=next(row for row in m.pump.final_manifest['processes'] if row['label']=='sample')
            record('both negative sampler pipe hashes bind finalized owner',all(retained['files'][name]['sha256']==pipe['sha256'] and
                retained['files'][name]['bytes']==pipe['total_bytes']==pipe['retained_bytes'] for name,pipe in negative['pipes'].items()),True)
            record('all four native queries occur',len(state['queries']),4)
            record('fixture protocol binds published actual owner',data['fixture_custody']['owner_manifest_checked'],True)
            record('root-parent coverage is armed',data['independent_parent_exit']['exit_coverage_start_ns'] is not None,True)
            record('every natural row is unforced',all(not row['forced_actions'] for row in m.pump.final_manifest['processes']),True)
            record('exact executable inventory',set(Path(p.argv[0]).name for p in state['processes'].values()),{'owned_fixture','query_identity','sample'})
            record('prepared context checked before and after',len(prepared),2)
            for key in ('descriptive_raw_report_valid',*n.product.phase.FALSE_CLAIMS):record('false claim '+key,value[key],False)
            sample=m.pump.children['sample']
            row={key:copy.deepcopy(sample[key]) for key in ('spawn_start_ns','spawn_returned_ns','terminal_ns','setup_error','io_errors',
                'callback_errors','exit_refusals','reap_after_finalizers','cleanup_decided','forced_cleanup','forced_actions','returncode',
                'argv','pid','label','channels','buffers')}
            fixture_stream['finished']=fixture_stream['object'].stream.finished
            fixture_stream['quit_before_ns']=fixture_stream['object'].stream.writes[-1]['before_ns']
            lifecycle_inputs=dict(pre_packet=json.loads(state['queries'][0][1]),pre_context=data['pre_context'],
                mid_packet=json.loads(state['queries'][1][1]),mid_context=data['mid_context'],
                zombie_packet=json.loads(state['queries'][2][1]),zombie_context=data['zombie_context'],
                absent_packet=json.loads(state['queries'][3][1]),absent_context=data['absent_context'],ready=data['ready'],
                arm=data['arm'],note=data['note'],reap=data['reap'],finished=fixture_stream['finished'],
                fixture_returncode=m.pump.children['fixture']['returncode'],sample_start_ns=negative['sample_start_ns'],
                sampler_spawn_returned_ns=sample['spawn_returned_ns'],sample_end_ns=negative['sampler_reap_observation_ns'],
                finish_request_ns=fixture_stream['quit_before_ns'],fixture_terminal_ns=m.pump.children['fixture']['terminal_ns'])
            return row,negative['sample_start_ns'],copy.deepcopy(lifecycle_inputs),copy.deepcopy(m.pump.final_manifest)
    finally:w.p=old


def main():
    run_case('strict');run_case()
    for failure in ('mid-generation','early-sample','wait-status','post-stopped','post-absent','early-note','late-note','late-sample','final-context','status-file','stale-report','late-report','signalled','overflow','cancel','sample-spawn'):
        run_case(failure=failure)
    run_case('strict',failure='replaced-report')
    run_case(failure='primary-undrained');run_case(failure='late-cancel')
    print(json.dumps(dict(kind='native_alarm_control_body_pipe_models',count=len(results),controls=results,
        real_pipe_IO=True,all_Popen_native_packets_signals_queues_timers_modeled=True,prepared_context_stubbed=True,
        native_execution=False,native_controls_qualified=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
