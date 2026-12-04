"""I exercise the live-control body with real readers/pipes and modeled native data."""
import importlib.util
import json
import os
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import nullcontext

BASE=Path(__file__).resolve().parent

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

n=load('native_live_body_controls','native_controller.py')
w=load('native_live_pipe_models','check_watched_pump.py')
g=load('native_live_identity_models','check_identity.py')
r=load('native_live_report_models','check_sample_report.py')
i=load('native_live_protocol_models','check_owner_fixture_integration.py')


def equal(a,b):
    if a!=b:raise RuntimeError((a,b))


results=[]

def record(name,left,right):
    equal(left,right);results.append(dict(name=name,passed=True))

def run_case(evidence_failure=False,failure=None):
    old=w.p;w.p=n.capture;oldcap=i.cap;i.cap=n.capture
    try:
        with w.model(pump_type=n.owner.OwnedPump) as m:
            root=Path(m.root);helper=root/'query_identity';helper.write_bytes(b'modeled query')
            executable=root/'owned_fixture';image=bytes(r.mach.fixture());executable.write_bytes(image);executable.chmod(0o700)
            state=dict(fixture=None,sampler=None,child_state='live',processes={})
            class Process(w.legacy.SimulatedPopen):
                def __init__(self,argv,**kwargs):
                    super().__init__(argv,**kwargs);self.commands=[];self.input=None;self.argv=list(argv)
                    state['processes'][self.pid]=self
                    if Path(argv[0]).name=='owned_fixture':
                        state['fixture']=self;self.child=self.pid+1;w.legacy.SimulatedPopen.sequence+=10
                        self.stdin.close();self.input,write=os.pipe();self.stdin=os.fdopen(write,'wb',buffering=0)
                        self.emit(dict(event='owned-ready',parent=self.pid,controller=os.getpid(),child=self.child,kind='live',nonfatal_fixture=False))
                    elif Path(argv[0]).name=='query_identity':
                        parent,child=map(int,argv[1:]);start=m.clock.value+100
                        with patch.object(g,'EXE',os.fsencode(executable)):
                            packet=dict(kind='raw_darwin_parent_child_identity',clock='CLOCK_MONOTONIC',helper_pid=self.pid,
                                helper_ppid=os.getpid(),before_ok=True,after_ok=True,before_ns=start,after_ns=start+40,
                                state_constants=dict(SRUN=2,SSLEEP=3,SZOMB=5,SSTOP=4),
                                parent=g.process(parent,os.getpid(),start+10),child=g.process(child,parent,start+20))
                        code=0
                        if state['child_state']=='zombie':
                            for key in ('first_bsd','second_bsd'):packet['child'][key]['status']=5
                            packet['child']['usage']['exit_absolute']=99
                        if state['child_state']=='absent':
                            code=2
                            for key in ('first_bsd','second_bsd'):
                                packet['child'][key].update(result=0,errno=3,pid=0,ppid=0,status=0,start_seconds=0,start_microseconds=0)
                            packet['child']['usage']=dict(result=-1,errno=3,start_absolute=0,exit_absolute=0)
                            packet['child']['path']=dict(result=0,errno=3,capacity=4096,nul_terminated=True,bytes_hex='')
                        self.write('stdout',json.dumps(packet,separators=(',',':')).encode()+b'\n');self.finish(code)
                    elif argv[0]=='/usr/bin/sample':
                        state['sampler']=self;state['sample_spawn']=m.clock.value;state['sample_end']=m.clock.value+n.NS;state['report_path']=Path(argv[-1])
                    else:raise RuntimeError('I attempted an unmodeled native command.')
                def emit(self,row):self.write('stdout',json.dumps(row,separators=(',',':')).encode()+b'\n')
                def command(self,command):
                    if command=='x':state['child_state']='zombie'
                    if command=='r':state['child_state']='absent'
                    i.ThreadFreeProcess.command(self,command)
                    if command=='q':w.emit(m,m.pump.children['fixture'])
                def finish(self,status=0):
                    super().finish(status)
                    if self.input is not None:os.close(self.input);self.input=None
            original_tick=m.pump.tick;selector=m.pump.selector.select;original_finish=n.product.finish_owned;prepared=[]
            def finish(*args,**kwargs):
                value=original_finish(*args,**kwargs)
                if failure=='late-cancel':m.pump._receive(signal.SIGTERM,None)
                return value
            def unchanged(context):
                prepared.append(True)
                if failure=='final-context' and len(prepared)==2:raise RuntimeError('I model live final-context failure.')
                return dict(modeled_context=True)
            def tick(timeout=.002):
                m.clock.value+=1_000_000
                sample=state['sampler']
                if sample is not None and sample.exit_status is None and failure in ('primary-mid','cancel-mid') and not state.get('injected') and m.clock.value>=state['sample_spawn']+20_000_000:
                    state['injected']=True;state['independent_primary_status']=sample.exit_status;state['independent_primary_writers']=set(sample.writers)
                    if failure=='cancel-mid':m.pump._receive(signal.SIGTERM,None)
                    else:raise RuntimeError('I model live sampler primary.')
                if sample is not None and sample.exit_status is None and m.clock.value>=state['sample_end']:
                    parent=state['fixture']
                    state['report_path'].write_bytes(r.report(name='owned_fixture',pid=parent.child,parent=parent.pid,
                        header_path=str(executable),image_path=str(executable)))
                    sample.write('stderr',n.product.status.expected_stderr(sample.argv));sample.finish()
                return original_tick(timeout)
            def write_command(fd,body):
                proc=next(proc for proc in state['processes'].values() if proc.stdin is not None and not proc.stdin.closed and proc.stdin.fileno()==fd)
                count=os.write(fd,body);equal(os.read(proc.input,count),body);proc.command(body.decode());return count
            def make(directory,**kwargs):m.pump.directory.rename(directory);m.pump.directory=Path(directory);return m.pump
            context=dict(source=SimpleNamespace(root=root),toolchain=SimpleNamespace(environment={}),helpers={
                'query_identity':dict(path=str(helper)),'owned_fixture':dict(path=str(executable))})
            try:
                evidence_patch=patch.object(n.files.ReportFile,'evidence',side_effect=RuntimeError('modeled report evidence failure')) if evidence_failure else nullcontext()
                with evidence_patch,patch.object(n.capture.subprocess,'Popen',Process),patch.object(n.owner,'OwnedPump',make),\
                     patch.object(n,'prepared_unchanged',unchanged),patch.object(n.product,'finish_owned',finish),\
                     patch.object(m.pump,'tick',tick),patch.object(m.pump.selector,'select',lambda timeout:selector(0)),\
                     patch.object(n.io,'write_pipe',write_command):
                    value=None
                    try:value=n.live_fixture_control(context,root/'live-control')
                    except BaseException as error:
                        if failure is not None:
                            record('failed live control emits no result '+failure,value,None)
                            expected={'primary-mid':n.LiveSamplerUnresolved,'cancel-mid':n.LiveSamplerUnresolved,
                                'late-cancel':n.owner.ControllerInterrupted,'final-context':RuntimeError}[failure]
                            record('live failure exact type '+failure,type(error),expected)
                            record('live failure retains actual manifest '+failure,error.native_control_manifest==m.pump.final_manifest,True)
                            record('live failure retains cleanup '+failure,set(('manifest_path','forensic_path'))<=error.native_control_cleanup.keys(),True)
                            if failure in ('primary-mid','cancel-mid'):
                                record('independent live sampler active at primary',state['independent_primary_status'],None)
                                record('independent live sampler writers held',state['independent_primary_writers'],{'stdout','stderr'})
                                record('live fatal retains owner and final manifest',error.owner is m.pump and error.manifest==m.pump.final_manifest,True)
                                record('live fatal freezes sampler before cleanup',error.sampler_at_failure['stage'],'primary')
                                if failure=='cancel-mid':
                                    record('live original cancellation exact type',type(error.primary),n.owner.ControllerInterrupted)
                                    record('live original cancellation signum',error.primary.signum,signal.SIGTERM)
                                else:record('live exact original primary',str(error.primary),'I model live sampler primary.')
                            if failure=='late-cancel':record('late live cancellation follows resolved sampler',state['sampler'].exit_status,0)
                            if failure=='final-context':record('live final-context exact cause',str(error),'I model live final-context failure.')
                            return
                        if not evidence_failure:raise
                        record('report evidence failure retains exact original type',type(error),RuntimeError)
                        record('report evidence failure preserves its cause',str(error),'modeled report evidence failure')
                        record('report evidence failure retains finalized owner',m.pump._owner_closed,True)
                        record('report evidence failure attaches cleanup custody',hasattr(error,'native_control_cleanup'),True)
                        return
                    if evidence_failure:raise RuntimeError('I lost the report evidence failure.')
            finally:m.finalized=m.pump._owner_closed
            record('fixture stdout custody',value['data']['fixture_custody']['stdout_custody_checked'],True)
            record('negative lifecycle binding',value['data']['lifecycle']['negative_data_bound'],True)
            record('derived report child',value['data']['report']['derived_child_pid'],state['fixture'].child)
            record('report reverified after finalization',value['data']['report_custody']['reverified_after_owner_finalization'],True)
            record('normal sampler status',value['data']['sampler_status']['returncode'],0)
            record('published owner manifest',value['data']['owner_manifest_storage']['published'],True)
            record('remaining matrix stays unqualified',value['remaining_matrix_not_qualified'],True)
            for name in n.product.phase.FALSE_CLAIMS:record('false claim '+name,value[name],False)
    finally:w.p=old;i.cap=oldcap

def main():
    run_case();run_case(evidence_failure=True)
    for failure in ('primary-mid','cancel-mid','late-cancel','final-context'):run_case(failure=failure)
    print(json.dumps(dict(kind='native_live_control_body_pipe_model',count=len(results),controls=results,
        phase_identity_report_readers_stubbed=False,prepared_context_stubbed=True,native_execution=False,
        native_live_control_positive_executed=False,remaining_matrix_qualified=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
