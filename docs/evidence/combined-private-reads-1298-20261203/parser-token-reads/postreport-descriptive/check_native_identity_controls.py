"""I run identity-control orchestration over real pipes and modeled native state."""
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

n=load('identity_control_source','native_controller.py')
w=load('identity_control_pipes','check_watched_pump.py')
g=load('identity_control_packets','check_identity.py')
r=load('identity_control_image','check_macho_image.py')
i=load('identity_control_protocol','check_owner_fixture_integration.py')
results=[]


def record(name,actual,expected):
    if actual!=expected:raise RuntimeError((name,actual,expected))
    results.append(dict(name=name,passed=True))


def run_case(kind,failure=None):
    old=w.p;w.p=n.capture;oldcap=i.cap;i.cap=n.capture
    try:
        with w.model(pump_type=n.owner.OwnedPump) as m:
            root=Path(m.root);helper=root/'query_identity';helper.write_bytes(b'unexecuted query')
            executable=root/'owned_fixture';executable.write_bytes(bytes(r.fixture()));executable.chmod(0o700)
            processes={};parents={};queues={};prepared=[];queries=[];queue_order=[]
            class Process(w.legacy.SimulatedPopen):
                def __init__(self,argv,**kwargs):
                    super().__init__(argv,**kwargs);self.commands=[];self.input=None;self.argv=list(argv)
                    processes[self.pid]=self
                    if Path(argv[0]).name=='owned_fixture':
                        self.child=self.pid+1;w.legacy.SimulatedPopen.sequence+=10;parents[self.child]=self
                        self.stdin.close();self.input,write=os.pipe();self.stdin=os.fdopen(write,'wb',buffering=0)
                        self.emit(dict(event='owned-ready',parent=self.pid,controller=os.getpid(),child=self.child,
                            kind=argv[1],nonfatal_fixture=argv[1]=='nonfatal'))
                    elif Path(argv[0]).name=='query_identity':
                        parent,child=map(int,argv[1:]);start=m.clock.value+100;actual_parent=parents[child].pid
                        with patch.object(g,'EXE',os.fsencode(executable)):
                            packet=dict(kind='raw_darwin_parent_child_identity',clock='CLOCK_MONOTONIC',helper_pid=self.pid,
                                helper_ppid=os.getpid(),before_ok=True,after_ok=True,before_ns=start,after_ns=start+40,
                                state_constants=dict(SRUN=2,SSLEEP=3,SZOMB=5,SSTOP=4),
                                parent=g.process(parent,os.getpid(),start+10),child=g.process(child,actual_parent,start+20))
                        mixed=parent!=actual_parent
                        if failure=='short-mixed' and mixed:packet['child']['first_bsd']['result']=1
                        if failure=='wrong-second-parent' and mixed:packet['child']['second_bsd']['ppid']=parent
                        if failure=='generation' and len(queries)==1 and kind=='nonfatal':
                            packet['child']['usage']['start_absolute']+=1
                        if failure=='stopped' and kind=='nonfatal' and parents[child].commands==['g','z','a','h']:
                            for key in ('first_bsd','second_bsd'):packet['child'][key]['status']=4
                        raw=json.dumps(packet,separators=(',',':')).encode()+b'\n';queries.append((self.pid,raw))
                        self.write('stdout',raw);self.finish()
                        if failure=='cancel' and len(queries)==2:m.pump._receive(signal.SIGTERM,None)
                    else:raise RuntimeError('I attempted an unmodeled command.')
                def emit(self,row):self.write('stdout',json.dumps(row,separators=(',',':')).encode()+b'\n')
                def command(self,command):
                    if command=='a':
                        m.clock.value+=100_000_000
                        if failure=='ack':raise RuntimeError('modeled handler acknowledgment failure')
                    i.ThreadFreeProcess.command(self,command)
                    if command=='q':queues[self.pid].events=[SimpleNamespace(ident=self.pid,filter=-5,flags=0x8011,
                        fflags=0x80000000,data=0,udata=0)]
                def finish(self,status=0):
                    super().finish(status)
                    if self.input is not None:os.close(self.input);self.input=None
            original_tick=m.pump.tick;selector=m.pump.selector.select;make_notice=n.capture.make_exit_notice
            readback=n.publication.readback
            def read_manifest(*args,**kwargs):
                if failure=='manifest':raise RuntimeError('modeled manifest readback failure')
                return readback(*args,**kwargs)
            def notice(process):
                queue=w.Queue();queues[process.pid]=queue;queue_order.append(queue)
                return make_notice(process)
            def tick(timeout=.002):m.clock.value+=1_000_000;return original_tick(timeout)
            def write_command(fd,body):
                proc=next(p for p in processes.values() if p.stdin is not None and not p.stdin.closed and p.stdin.fileno()==fd)
                count=os.write(fd,body);record('exact modeled command-pipe bytes',os.read(proc.input,count),body)
                proc.command(body.decode());return count
            def make(directory,**kwargs):m.pump.directory.rename(directory);m.pump.directory=Path(directory);return m.pump
            def unchanged(context):prepared.append(True);return dict(modeled_prepared_context=True)
            context=dict(source=SimpleNamespace(root=root),toolchain=SimpleNamespace(environment={}),helpers={
                'query_identity':dict(path=str(helper)),'owned_fixture':dict(path=str(executable))})
            error=None;value=None
            try:
                with patch.object(n.capture.subprocess,'Popen',Process),patch.object(n.capture,'make_exit_notice',notice),\
                     patch.object(n.capture.notice_module,'make_queue',lambda:queue_order[-1]),\
                     patch.object(n.publication,'readback',read_manifest),\
                     patch.object(n.owner,'OwnedPump',make),patch.object(n,'prepared_unchanged',unchanged),\
                     patch.object(m.pump,'tick',tick),patch.object(m.pump.selector,'select',lambda timeout:selector(0)),\
                     patch.object(n.io,'write_pipe',write_command):
                    try:value=n.identity_fixture_control(context,root/'control',kind=kind)
                    except BaseException as caught:error=caught
            finally:m.finalized=m.pump._owner_closed
            record('actual owner closes for '+str(failure),m.pump._owner_closed,True)
            record('every modeled owned process is reaped',all(row['terminal_ns'] is not None for row in m.pump.children.values()),True)
            if failure:
                if error is None:raise RuntimeError('I lost negative model '+failure)
                reasons={'short-mixed':'negative control refusing for an unrelated reason',
                    'wrong-second-parent':'wrong foreign child second BSD parent chain',
                    'ack':'modeled handler acknowledgment failure','stopped':'zombie, stopped or non-live child',
                    'generation':'changed child generation','cancel':'retain owned capture after controller interruption',
                    'manifest':'modeled manifest readback failure'}
                record('failure has its intended cause '+failure,reasons[failure] in str(error),True)
                if failure=='cancel':record('cancellation retains its owner exception type',type(error),n.owner.ControllerInterrupted)
                record('failure retains final manifest',error.native_control_manifest==m.pump.final_manifest,True)
                record('failure attaches cleanup paths',set(('manifest_path','forensic_path'))<=error.native_control_cleanup.keys(),True)
                record('failure never reaches post-context gate',len(prepared),1)
                record('failure has no control result',value,None)
                return
            if error is not None:raise error
            record('both prepared-context gates execute',len(prepared),2)
            record('all raw query bytes survive unchanged',all(
                next(row for row in m.pump.final_manifest['processes'] if row['pid']==pid)['files']['stdout']['sha256']==n.sha(raw)
                for pid,raw in queries),True)
            record('all fixture protocols bind real owner custody',all(row['protocol']['owner_manifest_checked'] and
                row['protocol']['stdout_custody_checked'] for row in value['data']['fixture_custody'].values()),True)
            record('all independent exit registrations survive',all(row['independent_parent_exit']['exit_origin_kind']==
                'owned_parent_native_exit_notice' for row in value['data']['fixture_custody'].values()),True)
            record('all clean rows remain unforced',all(not row['forced_actions'] for row in m.pump.final_manifest['processes']),True)
            if kind=='wrong-parent':
                data=value['data'];record('actual foreign parent differs',data['actual_child_parent']!=data['queried_parent'],True)
                record('wrong-parent reason is exact',data['refusal']['error'],'I refuse a wrong child first BSD parent chain')
                record('two independent parent queues',len(queues),2)
                record('all native-query packets retained',len(queries),5)
                record('no sampling command launched',all(p.argv[0]!='/usr/bin/sample' for p in processes.values()),True)
            else:
                record('handler policy remains incompatible',value['data']['policy_incompatible'],True)
                record('nonfatal post query executes after acknowledged handler',next(iter(parents.values())).commands,
                    ['g','z','a','h','x','r','q'])
                record('nonfatal generations remain identical',value['data']['references']['nonfatal']['pre_live']['generations'],
                    value['data']['references']['nonfatal']['post_live']['generations'])
                record('no arbitrary handler inspection claim',value['data']['arbitrary_signal_handlers_inspected'],False)
            for key in ('descriptive_raw_report_valid',*n.product.phase.FALSE_CLAIMS):record('false claim '+key,value[key],False)
            record('remaining matrix stays unqualified',value['remaining_matrix_not_qualified'],True)
    finally:w.p=old;i.cap=oldcap


def main():
    record('known default-alarm fixture policy admits',n.default_alarm_policy(dict(event='owned-ready',kind='alarm',nonfatal_fixture=False))['default_alarm_fixture_policy'],True)
    run_case('wrong-parent');run_case('nonfatal')
    for failure in ('short-mixed','wrong-second-parent'):run_case('wrong-parent',failure)
    for failure in ('ack','stopped','generation','cancel','manifest'):run_case('nonfatal',failure)
    print(json.dumps(dict(kind='native_identity_control_body_pipe_models',count=len(results),controls=results,
        prepared_context_stubbed=True,identity_protocol_owner_readers_stubbed=False,real_pipe_IO=True,
        all_Popen_queues_and_signals_modeled=True,native_execution=False,native_controls_qualified=False,
        release_accepted=False),indent=2))


if __name__=='__main__':main()
