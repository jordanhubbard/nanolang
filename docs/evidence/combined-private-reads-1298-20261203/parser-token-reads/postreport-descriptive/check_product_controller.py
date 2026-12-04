"""I run the product controller over real pipes, synthetic reports and modeled PIDs.

I execute no product, helper, sampler or native exit queue. I exercise the real
identity, report, phase, owner and final-custody readers without stubbing them.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

BASE=Path(__file__).resolve().parent


def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,BASE/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


d=load('product_driver_controls','product_controller.py')
w=load('product_driver_pipe_models','check_watched_pump.py')
g=load('product_driver_identity_data','check_identity.py')
reports=load('product_driver_report_data','check_sample_report.py')
results=[]


def equal(actual,expected):
    if actual!=expected:raise RuntimeError((actual,expected))


def check(name,action):
    action();results.append(dict(name=name,passed=True))


def run_case(scenario='positive',environment=None):
    old=w.p;w.p=d.capture
    try:
        with w.model(pump_type=d.ownership.OwnedPump) as m:
            root=Path(m.root)/'repo';(root/'bin').mkdir(parents=True);(root/'tests').mkdir()
            image=bytes(reports.mach.fixture());image_path=root/'bin/nanoc_c';image_path.write_bytes(image);image_path.chmod(0o700)
            query=Path(m.root)/'query_identity';query.write_bytes(b'modeled helper');query.chmod(0o700)
            sample=Path(m.root)/'sample';sample.write_bytes(b'modeled sample');sample.chmod(0o700)
            state=dict(parent=None,sampler=None,query_count=0,sample_count=0,emitted=set(),interrupted=False,cleanup_active=False,clock_failed=False,cleanup_failed=False)
            clock=m.clock;child=60000
            if scenario=='symlink-obj':
                (root/'foreign-obj').mkdir();(root/'obj').symlink_to(root/'foreign-obj')
            if scenario=='file-obj':(root/'obj').write_text('foreign')
            if scenario=='nonempty-cache':
                (root/'obj/module_cache').mkdir(parents=True);(root/'obj/module_cache/foreign').write_text('foreign')
            if scenario=='missing-tool':query.unlink()
            if scenario=='nonexecutable-tool':query.chmod(0o600)
            def marker(name,moment,value=0):return w.phases.phase_ns(name,moment,value,pid=child)
            def wire(row):return json.dumps({k:v for k,v in row.items() if k!='_stream'},separators=(',',':')).encode()+b'\n'
            class Process(w.legacy.SimulatedPopen):
                def __init__(self,argv,**options):
                    super().__init__(argv,**options);self.argv=list(argv)
                    if Path(argv[0]).name=='nanoc_c':
                        state['parent']=self;state['dispatch']=clock.value+90*d.NS
                        self.write('stderr',b'compiler setup\n')
                        if scenario=='stale-report':(Path(m.root)/'observer/sample.txt').write_bytes(b'foreign')
                        self.write('stdout',b'compiler output' if scenario=='unterminated-stdout' else b'compiler output\n')
                    elif Path(argv[0]).name=='query_identity':
                        state['query_count']+=1;parent_pid,child_pid=map(int,argv[1:])
                        start=clock.value+100
                        with patch.object(g,'EXE',os.fsencode(image_path)):
                            packet=dict(kind='raw_darwin_parent_child_identity',clock='CLOCK_MONOTONIC',
                                helper_pid=self.pid,helper_ppid=os.getpid(),before_ok=True,after_ok=True,
                                before_ns=start,after_ns=start+40,state_constants=dict(SRUN=2,SSLEEP=3,SZOMB=5,SSTOP=4),
                                parent=g.process(parent_pid,os.getpid(),start+10),child=g.process(child_pid,parent_pid,start+20))
                        if scenario=='changed-generation' and state['query_count']==2:
                            packet['child']['usage']['start_absolute']+=1
                        self.write('stdout',json.dumps(packet,separators=(',',':')).encode()+b'\n')
                        if scenario in ('query-stderr','teardown-clock'):self.write('stderr',b'helper diagnostic\n')
                        self.finish()
                    elif Path(argv[0]).name=='sample':
                        state['sampler']=self;state['sample_start']=clock.value;state['sample_count']+=1
                        state['report_path']=Path(argv[-1])
                        if scenario=='stored-sampler-cancel':m.pump._receive(d.ownership.signal.SIGINT,None)
                    else:raise RuntimeError('I refuse an unmodeled executable: '+str(argv[0]))
            original_tick=m.pump.tick;selector=m.pump.selector.select
            def tick(timeout=.002):
                if state['parent'] is not None:
                    remaining=state['dispatch']-clock.value
                    step=min(d.NS,remaining-5_000_000) if remaining>10_000_000 else 2_000_000
                    if scenario in ('compiler-stdout-overflow','compiler-stderr-overflow') and state.get('flood_count',0)<=d.MAX_PHASE_BYTES:
                        state['parent'].write('stdout' if 'stdout' in scenario else 'stderr',b'x'*4096)
                        state['flood_count']=state.get('flood_count',0)+4096;step=0
                    clock.value+=step
                    dispatch=state['dispatch'];parent=state['parent']
                    returned=dispatch+(8_430_000_000 if scenario=='late-report' else 7_500_000_000)
                    events=[('dispatch-start',dispatch,10),('report-start',returned-100_000_000,1150),
                            ('report-returned',returned,1)]
                    for name,moment,value in events:
                        if name not in state['emitted'] and clock.value>=moment:
                            parent.write('stderr',wire(marker(name,moment,value)));state['emitted'].add(name)
                    sampler=state['sampler']
                    if sampler is not None and sampler.exit_status is None:
                        if scenario in ('interrupt-sample','cleanup-failure') and not state['interrupted']:
                            state['interrupted']=True;m.pump._receive(d.ownership.signal.SIGINT,None)
                        if scenario!='sample-timeout' and clock.value>=state['sample_start']+d.NS:
                            state['report_path'].write_bytes(reports.report(pid=child,parent=parent.pid,
                                header_path=str(image_path),image_path=str(image_path)))
                            if scenario=='missing-report':state['report_path'].unlink()
                            if scenario=='empty-report':state['report_path'].write_bytes(b'')
                            if scenario=='oversize-report':
                                with state['report_path'].open('wb') as stream:stream.truncate(d.reports.MAX_REPORT+1)
                            if scenario=='symlink-report':
                                state['report_path'].unlink();state['report_path'].symlink_to(query)
                            if scenario=='hardlink-report':os.link(state['report_path'],state['report_path'].with_suffix('.link'))
                            if scenario in ('sample-stdout-overflow','sample-stderr-overflow'):
                                channel='stdout' if 'stdout' in scenario else 'stderr'
                                if not state.get('overflow_prefix'):
                                    sampler.write(channel,b'x'*8192);state['overflow_prefix']=True
                                else:sampler.write(channel,b'x');sampler.finish()
                                return original_tick(timeout)
                            sampler.write('stderr',b'unknown sample diagnostic\n' if scenario=='sample-stderr' else d.status.expected_stderr(sampler.argv))
                            sampler.finish(1 if scenario=='sample-nonzero' else 0)
                    if 'supervisor' not in state['emitted'] and clock.value>=dispatch+10*d.NS:
                        status=marker('supervisor-status',dispatch+10*d.NS);status['pid']=parent.pid;status.pop('value')
                        status.update(child_pid=child,wait_result=child,wait_status=9,reaped=True,signal=9,exit_code=-1,
                            parent_timeout=True,clock_failure=False,completed=False,deadline_seconds=10,parent_start_clock_ok=True)
                        w.phases.moment(status,dispatch,'parent_start_')
                        raw=wire(status)
                        parent.write('stderr',raw[:-1] if scenario=='unterminated-stderr' else raw)
                        state['emitted'].add('supervisor')
                        if scenario=='image-tamper':image_path.write_bytes(image+b'X')
                        if scenario=='query-file-tamper':
                            path=m.pump.directory/'post-query.stdout'
                            if path.exists():path.write_bytes(b'X'+path.read_bytes()[1:])
                    if 'exit' not in state['emitted'] and clock.value>=dispatch+10*d.NS+10_000_000:
                        parent.finish(1);w.emit(m,m.pump.children[d.LABEL]);state['emitted'].add('exit')
                return original_tick(timeout)
            def make_owner(directory):
                m.pump.directory.rename(directory);m.pump.directory=Path(directory)
                if scenario=='pending-parent-cancel':m.pump._receive(d.ownership.signal.SIGINT,None)
                return m.pump
            original_after=d.image_after;original_read=d.read_report;original_close=m.pump.close
            original_finish=d.finish_owned;original_now=d.capture.now_ns;original_cleanup=m.pump.cleanup_owned
            original_spawn=m.pump.spawn
            def spawn(label,*args,**kwargs):
                if scenario=='pending-sampler-cancel' and label=='sample':m.pump._receive(d.ownership.signal.SIGINT,None)
                return original_spawn(label,*args,**kwargs)
            def publish(*args,**kwargs):raise OSError('modeled forensic publication failure')
            def image_after(*args,**kwargs):
                result=original_after(*args,**kwargs)
                if scenario=='late-image-interrupt':m.pump._receive(d.ownership.signal.SIGINT,None)
                return result
            def read_report(*args,**kwargs):
                if scenario in ('late-report-interrupt','interrupt-over-refusal'):
                    m.pump._receive(d.ownership.signal.SIGINT,None)
                    if scenario=='interrupt-over-refusal':raise RuntimeError('modeled ordinary report refusal')
                return original_read(*args,**kwargs)
            def close(*args,**kwargs):
                if scenario=='report-tamper-finalization':state['report_path'].write_bytes(b'changed after initial report read')
                result=original_close(*args,**kwargs)
                if scenario=='forensic-publish-failure':raise RuntimeError('modeled post-close finalization failure')
                if scenario=='late-close-interrupt':m.pump._receive(d.ownership.signal.SIGINT,None)
                return result
            def finish(*args,**kwargs):
                state['cleanup_active']=True
                return original_finish(*args,**kwargs)
            def now():
                if scenario=='teardown-clock' and state['cleanup_active'] and not state['clock_failed']:
                    state['clock_failed']=True;raise RuntimeError('modeled teardown clock failure')
                return original_now()
            def cleanup(label,*args,**kwargs):
                if scenario=='cleanup-failure' and label=='sample' and not state['cleanup_failed']:
                    state['cleanup_failed']=True;raise RuntimeError('modeled cleanup failure')
                return original_cleanup(label,*args,**kwargs)
            packet=None;error=None
            try:
                with ExitStack() as hooks,patch.object(d.capture.subprocess,'Popen',Process),patch.object(d,'make_owner',make_owner),\
                     patch.object(m.pump,'tick',tick),patch.object(m.pump.selector,'select',lambda timeout:selector(0)),\
                     patch.object(d,'pause',lambda seconds:None),patch.object(d,'SAMPLE_TOOL',sample),patch.object(d.status,'TOOL',str(sample)),\
                     patch.object(d,'cleanup_clock',clock):
                    for obj,name,value in ((d,'image_after',image_after),(d,'read_report',read_report),(m.pump,'close',close),
                        (d,'finish_owned',finish),(d.capture,'now_ns',now),(m.pump,'cleanup_owned',cleanup),(m.pump,'spawn',spawn)):
                        hooks.enter_context(patch.object(obj,name,value))
                    if scenario=='stale-binding':hooks.enter_context(patch.object(d.exit_binding,'verify',side_effect=RuntimeError('modeled binding drift')))
                    if scenario=='forensic-publish-failure':hooks.enter_context(patch.object(m.pump,'publish_forensics',publish))
                    target=Path(m.root)
                    if scenario=='bad-report-argv':target=target/'invalid\noutput';target.mkdir()
                    try:packet=d.capture_product(root=root,output=target,expected_image=image,
                                                query_executable=query,environment={} if environment is None else environment)
                    except BaseException as caught:
                        error=caught;packet=getattr(caught,'packet',None) or getattr(caught,'product_capture_packet',None)
            finally:m.finalized=m.pump._owner_closed
            return dict(packet=packet,error=error,state=state,
                children={name:dict(returncode=row['returncode'],forced_actions=row['forced_actions'],
                    stderr_bytes=row['channels']['stderr']['total_bytes'],
                    channel_counts={channel:dict(total_bytes=entry['total_bytes'],retained_bytes=entry['retained_bytes'],limit_exceeded=entry['limit_exceeded'])
                        for channel,entry in row['channels'].items()}) for name,row in m.pump.children.items()},
                closed=m.pump._owner_closed)
    finally:w.p=old


def main():
    def positive():
        result=run_case();packet=result['packet']
        if result['error'] is not None:raise result['error']
        equal(packet['classification'],'product_capture_data_valid');equal(packet['attempt_count'],1)
        equal(packet['parent_returncode'],1);equal(packet['parent_forced_cleanup'],False)
        equal(result['state']['sample_count'],1);equal(result['state']['query_count'],2)
        equal(packet['argv'][-2],'-o');equal(packet['argv'][0].rsplit('/',1)[-1],'nanoc_c')
        equal(packet['finalized_window']['published_manifest_checked'],True)
        equal(packet['report_data']['derived_child_pid'],60000)
        equal(packet['report_data']['report_sha256'],hashlib.sha256(reports.report(pid=60000,
            parent=packet['parent_pid'],header_path=bytes.fromhex(packet['disk_guard']['realpath_before_hex']).decode(),
            image_path=bytes.fromhex(packet['disk_guard']['realpath_before_hex']).decode())).hexdigest())
        for name in d.phase.FALSE_CLAIMS:equal(packet[name],False)
        equal(packet['descriptive_raw_report_valid'],False)
        if not result['children']['compiler']['stderr_bytes']>0:raise RuntimeError('I lost compiler phase stderr.')
        equal(result['children']['pre-query']['stderr_bytes'],0);equal(result['closed'],True)
    check('single direct original command binds real readers and finalized modeled capture',positive)
    for scenario,reason,samples in [('late-report','late report marker',0),('query-stderr','unexpected owned fixture stderr',0),
        ('changed-generation','changed child generation',1),('sample-timeout','expired owned operation',1),
        ('image-tamper','empty or oversized observer file',1),('query-file-tamper','incomplete finalized process custody',1),
        ('unterminated-stdout','watched capture',1),('unterminated-stderr','watched capture',1)]:
        def refused(scenario=scenario,reason=reason,samples=samples):
            result=run_case(scenario);packet=result['packet'];error=result['error']
            if not isinstance(error,d.ProductCaptureRefusal):raise RuntimeError((scenario,error))
            detail=str(error.__cause__)
            if reason not in detail and reason not in str(packet):raise RuntimeError((scenario,reason,detail))
            equal(packet['classification'],'observation_refused');equal(packet['descriptive_raw_report_valid'],False)
            equal(packet['attempt_count'],1);equal(result['state']['sample_count'],samples);equal(result['closed'],True)
            if scenario not in ('unterminated-stdout','unterminated-stderr'):
                equal(result['children']['compiler']['forced_actions'],[])
            if scenario=='sample-timeout':
                equal(result['children']['sample']['forced_actions'][0]['group'],True)
        check('one-attempt refusal preserves deadlines and custody: '+scenario,refused)
    def interrupted():
        result=run_case('interrupt-sample');error=result['error'];packet=result['packet']
        equal(isinstance(error,d.ownership.ControllerInterrupted),True)
        equal(packet['owner_finalization']['interrupted'],True);equal(result['closed'],True)
        equal(packet['classification'],'observation_refused')
        equal(result['children']['compiler']['forced_actions'],[])
    check('deferred cancellation preserves its type while owned sample and parent finish',interrupted)
    def override():
        result=run_case(environment={'NANO_SHADOW_TIMEOUT_SECONDS':'20'})
        if 'inherited original-shadow overrides' not in str(result['error']):raise RuntimeError(result['error'])
        equal(result['children'],{})
    check('original shadow override refuses before launching the command',override)
    for scenario in ('late-image-interrupt','late-report-interrupt','late-close-interrupt','interrupt-over-refusal','cleanup-failure'):
        def cancel(scenario=scenario):
            result=run_case(scenario);error=result['error'];packet=result['packet']
            equal(isinstance(error,d.ownership.ControllerInterrupted),True)
            equal(error.signum,d.ownership.signal.SIGINT);equal(result['closed'],True)
            equal(packet['classification'],'observation_refused')
            equal(error.manifest is not None,True)
            equal(result['children']['compiler']['forced_actions'],[])
            if scenario=='cleanup-failure':
                equal(result['state']['cleanup_failed'],True)
                equal(result['children']['sample']['forced_actions'][0]['group'],True)
            if scenario=='interrupt-over-refusal':
                equal('modeled ordinary report refusal' in packet['deferred_cancellation']['prior_error'],True)
        check('late cancellation survives finalization/refusal: '+scenario,cancel)
    for scenario,reason in [('sample-stderr','unexpected whole sampler status'),('sample-nonzero','failed, signaled or forced sampler'),
        ('stale-report','stale or pre-existing'),('symlink-report','Too many levels'),('hardlink-report','multiply linked'),
        ('report-tamper-finalization','replaced sample-report identity'),('teardown-clock','unexpected owned fixture stderr')]:
        def refuse(scenario=scenario,reason=reason):
            result=run_case(scenario);packet=result['packet'];error=result['error']
            equal(isinstance(error,d.ProductCaptureRefusal),True);equal(result['closed'],True)
            if reason not in str(error.__cause__) and reason not in str(packet):raise RuntimeError((scenario,error.__cause__))
            equal(packet['classification'],'observation_refused');equal(packet['attempt_count'],1)
            equal(result['state']['sample_count'],0 if scenario in ('stale-report','teardown-clock') else 1)
            if scenario=='teardown-clock':equal(packet['clock_error_count'],1)
        check('targeted product observer refusal: '+scenario,refuse)
    for scenario in ('nonempty-cache','missing-tool','nonexecutable-tool','symlink-obj','file-obj','stale-binding','bad-report-argv'):
        def preflight(scenario=scenario):
            result=run_case(scenario);equal(result['error'] is not None,True);equal(result['children'],{})
            equal(result['state']['sample_count'],0)
        check('cheap preflight prevents original attempt: '+scenario,preflight)
    check('all inherited shadow prefixes refuse before product',lambda:equal(
        run_case(environment={'NANO_SHADOW_FUTURE_OVERRIDE':'1'})['children'],{}))
    for scenario in ('pending-parent-cancel','pending-sampler-cancel','stored-sampler-cancel'):
        def spawn_cancel(scenario=scenario):
            result=run_case(scenario);equal(isinstance(result['error'],d.ownership.ControllerInterrupted),True)
            equal(result['closed'],True);equal(result['packet']['classification'],'observation_refused')
            equal(result['packet']['attempt_count_semantics'],'authorization_consumed_before_spawn')
            equal(result['state']['sample_count'],1 if scenario=='stored-sampler-cancel' else 0)
            if scenario=='pending-parent-cancel':equal(result['children'],{})
            if scenario=='stored-sampler-cancel':equal(result['children']['sample']['forced_actions'][0]['group'],True)
        check('spawn-time cancellation retains exact ownership: '+scenario,spawn_cancel)
    for scenario in ('missing-report','empty-report','oversize-report','forensic-publish-failure',
                     'sample-stdout-overflow','sample-stderr-overflow','compiler-stdout-overflow','compiler-stderr-overflow'):
        def new_refusal(scenario=scenario):
            result=run_case(scenario);packet=result['packet']
            equal(isinstance(result['error'],d.ProductCaptureRefusal),True)
            equal(result['closed'],True);equal(packet['classification'],'observation_refused')
            if 'overflow' in scenario:
                label='compiler' if scenario.startswith('compiler') else 'sample'
                channel='stdout' if 'stdout' in scenario else 'stderr';cap=d.MAX_PHASE_BYTES if label=='compiler' else 8192
                counts=result['children'][label]['channel_counts'][channel]
                equal(counts['limit_exceeded'],True);equal(counts['retained_bytes'],cap)
                equal(counts['total_bytes']>cap,True)
                equal(result['children'][label]['forced_actions'][0]['group'],True)
            if scenario=='forensic-publish-failure':
                equal(packet['forensic_publication_failed'],True)
                equal(packet['publication_error_count'],1);equal(packet['finalization_error_count'],1)
        check('bounded product/refusal custody: '+scenario,new_refusal)
    print(json.dumps(dict(kind='original_product_controller_real_pipe_model_controls',passed=len(results),
        native_execution=False,model_only=True,identity_and_report_readers_stubbed=False,descriptive_raw_report_valid=False,
        controls=results),indent=2))


if __name__=='__main__':main()
