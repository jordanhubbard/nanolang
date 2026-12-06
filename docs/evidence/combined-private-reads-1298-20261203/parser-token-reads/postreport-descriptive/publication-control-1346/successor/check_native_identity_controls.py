"""I run identity-control orchestration over real pipes and modeled native state."""
import importlib.util
import copy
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
QUERY_LABELS={'wrong-parent':('parent-a-pre','parent-b-pre','wrong-parent-query','parent-a-post','parent-b-post'),
    'nonfatal':('nonfatal-pre','nonfatal-post')}
MATRIX_FAULTS=('retained-links','retained-bytes','retained-generations','retained-child-generations','retained-bracket')
retained_matrix=[]


def record(name,actual,expected):
    if actual!=expected:raise RuntimeError((name,actual,expected))
    results.append(dict(name=name,passed=True))


def run_case(kind,failure=None,*,fault_label=None):
    old=w.p;w.p=n.capture;oldcap=i.cap;i.cap=n.capture
    try:
        with w.model(pump_type=n.owner.OwnedPump) as m:
            root=Path(m.root);helper=root/'query_identity';helper.write_bytes(b'unexecuted query')
            executable=root/'owned_fixture';executable.write_bytes(bytes(r.fixture()));executable.chmod(0o700)
            processes={};parents={};queues={};prepared=[];queries=[];queue_order=[];faults={}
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
                        if failure=='mixed-parent-generation' and mixed:packet['parent']['usage']['start_absolute']+=1
                        if failure=='mixed-child-generation' and mixed:packet['child']['usage']['start_absolute']+=1
                        if failure=='mixed-bracket' and mixed:packet['child']['before_ns']=packet['parent']['after_ns']-1
                        if failure=='wrong-post-generation' and kind=='wrong-parent' and len(queries)==3:packet['child']['usage']['start_absolute']+=1
                        if failure=='short-mixed' and mixed:packet['child']['first_bsd']['result']=1
                        if failure=='wrong-second-parent' and mixed:packet['child']['second_bsd']['ppid']=parent
                        if failure=='generation' and len(queries)==1 and kind=='nonfatal':
                            packet['child']['usage']['start_absolute']+=1
                        if failure=='stopped' and kind=='nonfatal' and parents[child].commands==['g','z','a','h']:
                            for key in ('first_bsd','second_bsd'):packet['child'][key]['status']=4
                        raw=json.dumps(packet,separators=(',',':')).encode()+b'\n';queries.append((self.pid,raw))
                        self.write('stdout',raw);self.finish(2 if failure=='mixed-rc' and mixed else 0)
                        if failure=='cancel' and len(queries)==2:m.pump._receive(signal.SIGTERM,None)
                    else:raise RuntimeError('I attempted an unmodeled command.')
                def emit(self,row):
                    if failure=='invalid-ack' and row.get('command')=='a':row['valid']=False
                    self.write('stdout',json.dumps(row,separators=(',',':')).encode()+b'\n')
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
            readback=n.publication.readback;original_finish=n.product.finish_owned
            original_retained=n._identity_retained_queries;original_ready=n.io.OwnedFixture.ready
            def ready(fixture,deadline):
                if failure=='armed-coverage':m.pump.arm_exit_coverage(fixture.label,m.clock.now())
                value=copy.deepcopy(original_ready(fixture,deadline))
                if failure=='policy-kind':value['kind']='other'
                if failure=='policy-flag':value['nonfatal_fixture']=not value['nonfatal_fixture']
                return value
            def retained(pump,manifest,entries,query_helper,fixture_argv):
                if failure is None or not failure.startswith('retained-'):return original_retained(pump,manifest,entries,query_helper,fixture_argv)
                faults['retained_injected']=True
                document=copy.deepcopy(manifest);inputs=copy.deepcopy(entries)
                record('exact retained-query label set '+kind,set(inputs),set(QUERY_LABELS[kind]))
                record('exact retained-query label count '+kind,len(inputs),len(QUERY_LABELS[kind]))
                label=next(iter(inputs)) if fault_label is None else fault_label
                record('requested retained-query fault label exists '+str(label),label in inputs,True)
                faults['retained_label']=label;entry=inputs[label]
                row=next(row for row in document['processes'] if row['label']==label);file=row['files']['stdout']
                path=pump.directory/(label+'.stdout');raw=path.read_bytes()
                if failure=='retained-links':os.link(path,root/'query-alias')
                if failure in ('retained-bytes','retained-bracket'):
                    if failure=='retained-bytes':raw=b' '+raw
                    else:
                        packet=json.loads(raw);packet['child']['before_ns']=packet['parent']['after_ns']-1
                        raw=json.dumps(packet).encode()+b'\n';entry['raw']=raw
                    path.write_bytes(raw);file.update(bytes=len(raw),sha256=n.sha(raw));row['query_packet']=dict(bytes=len(raw),sha256=n.sha(raw))
                if failure=='retained-path':file['path']=str(root/'wrong-path')
                if failure=='retained-count':file['bytes']+=1
                if failure=='retained-digest':file['sha256']='0'*64
                if failure=='retained-packet-digest':row['query_packet']['sha256']='0'*64
                if failure=='retained-packet-count':row['query_packet']['bytes']+=1
                if failure=='retained-helper-bool':
                    packet=json.loads(raw);packet['helper_pid']=1;raw=json.dumps(packet).encode()+b'\n'
                    path.write_bytes(raw);entry['raw']=raw;entry['context']['helper_pid']=1;row['pid']=True
                    file.update(bytes=len(raw),sha256=n.sha(raw));row['query_packet']=dict(bytes=len(raw),sha256=n.sha(raw))
                if failure=='retained-return-bool':row['returncode']=False
                if failure=='retained-helper-pid':row['pid']+=1
                if failure=='retained-helper-rc':row['returncode']=1
                if failure=='retained-context-rc':entry['context']['helper_returncode']=2
                if failure=='retained-outer-start':row['spawn_start_ns']=entry['context']['outer_start_ns']-1
                if failure=='retained-outer-end':row['terminal_ns']=entry['context']['outer_end_ns']+1
                if failure=='retained-generations':
                    parent=list(entry['generations']['parent']);parent[1]+=1;entry['generations']['parent']=tuple(parent)
                if failure=='retained-child-generations':
                    child=list(entry['generations']['child']);child[1]+=1;entry['generations']['child']=tuple(child)
                record('only requested retained-query entry changed '+kind+' '+failure,
                    {key for key in inputs if inputs[key]!=entries[key]},
                    {label} if failure in ('retained-generations','retained-child-generations','retained-bracket','retained-helper-bool','retained-context-rc') else set())
                record('only requested retained manifest row changed '+kind+' '+failure,
                    {after['label'] for before,after in zip(manifest['processes'],document['processes']) if json.dumps(before,sort_keys=True)!=json.dumps(after,sort_keys=True)},
                    set() if failure in ('retained-links','retained-generations','retained-child-generations','retained-context-rc') else {label})
                return original_retained(pump,document,inputs,query_helper,fixture_argv)

            def finish(pump,parent,packet):
                if failure=='extra-executable':
                    first=next(iter(parents.values()));pump.spawn('unexpected-query',[str(helper),str(first.pid),str(first.child)],cwd=root,env={})
                    while not pump.done('unexpected-query'):pump.tick(.002)
                return original_finish(pump,parent,packet)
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
            def unchanged(context):
                prepared.append(True)
                if failure=='final-context' and len(prepared)==2:raise RuntimeError('I model identity final-context failure.')
                return dict(modeled_prepared_context=not(failure=='changed-context' and len(prepared)==2))
            context=dict(source=SimpleNamespace(root=root),toolchain=SimpleNamespace(environment={}),helpers={
                'query_identity':dict(path=str(helper)),'owned_fixture':dict(path=str(executable))})
            error=None;value=None
            try:
                with patch.object(n.capture.subprocess,'Popen',Process),patch.object(n.capture,'make_exit_notice',notice),\
                     patch.object(n.capture.notice_module,'make_queue',lambda:queue_order[-1]),\
                     patch.object(n.publication,'readback',read_manifest),patch.object(n.product,'finish_owned',finish),\
                     patch.object(n,'_identity_retained_queries',retained),patch.object(n.io.OwnedFixture,'ready',ready),\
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
                    'manifest':'modeled manifest readback failure',
                    'mixed-parent-generation':'changed mixed-query generations','mixed-child-generation':'changed mixed-query generations',
                    'mixed-bracket':'out-of-bracket wrong-parent reads','mixed-rc':'negative control refusing for an unrelated reason',
                    'wrong-post-generation':'changed child generation','invalid-ack':'watched capture','extra-executable':'different identity-control executable inventory',
                    'final-context':'I model identity final-context failure.','changed-context':'changed prepared context across the native identity control',
                    **{name:'changed retained identity-control query bytes' for name in ('retained-links','retained-bytes','retained-path','retained-count','retained-digest','retained-packet-digest','retained-packet-count')},
                    **{name:'changed retained identity-control helper context' for name in ('retained-helper-pid','retained-helper-bool','retained-return-bool','retained-helper-rc','retained-context-rc','retained-outer-start','retained-outer-end')},
                    'retained-generations':'changed retained identity-control generations','retained-child-generations':'changed retained identity-control generations','retained-bracket':'out-of-bracket retained identity reads',
                    'armed-coverage':'an armed identity notice-only fixture',
                    'policy-kind':'non-default alarm fixture policy' if kind=='wrong-parent' else 'invalid nonfatal fixture policy',
                    'policy-flag':'non-default alarm fixture policy' if kind=='wrong-parent' else 'invalid nonfatal fixture policy'}
                record('failure has its intended cause '+failure,reasons[failure] in str(error),True)
                if failure.startswith('retained-'):
                    record('specific retained-evidence fault injected after canonical owner check',faults.get('retained_injected'),True)
                    record('exact retained-query fault label '+kind+' '+failure,faults.get('retained_label'),
                        QUERY_LABELS[kind][0] if fault_label is None else fault_label)
                if failure in ('policy-kind','policy-flag'):
                    record('invalid ready starts no commands',all(parent.commands==[] for parent in parents.values()),True)
                    record('invalid ready launches no query',queries,[])
                if failure=='invalid-ack':record('invalid acknowledgment cause retained','I refuse an invalid or foreign fixture acknowledgment' in str(m.pump.children['nonfatal']['callback_errors']),True)
                if failure=='cancel':record('cancellation retains its owner exception type',type(error),n.owner.ControllerInterrupted)
                record('failure retains final manifest',error.native_control_manifest==m.pump.final_manifest,True)
                record('failure attaches cleanup paths',set(('manifest_path','forensic_path'))<=error.native_control_cleanup.keys(),True)
                record('failure never reaches post-context gate' if failure not in ('final-context','changed-context') else 'final context failure retains endpoint custody',len(prepared),2 if failure in ('final-context','changed-context') else 1)
                record('failure has no control result',value,None)
                if fault_label is not None:retained_matrix.append((kind,fault_label,failure))
                return
            if error is not None:raise error
            record('both prepared-context gates execute',len(prepared),2)
            record('positive result retains exact query label set '+kind,set(value['data']['retained_queries']),set(QUERY_LABELS[kind]))
            record('all raw query bytes survive unchanged',all(
                next(row for row in m.pump.final_manifest['processes'] if row['pid']==pid)['files']['stdout']['sha256']==n.sha(raw)
                for pid,raw in queries),True)
            record('all fixture protocols bind real owner custody',all(row['protocol']['owner_manifest_checked'] and
                row['protocol']['stdout_custody_checked'] for row in value['data']['fixture_custody'].values()),True)
            record('all independent exit registrations survive',all(row['independent_parent_exit']['exit_origin_kind']==
                'owned_parent_native_exit_notice' for row in value['data']['fixture_custody'].values()),True)
            record('notice-only identity data is explicitly unarmed',all(c['exit_data_kind']=='notice_only_unarmed' and c['coverage_armed'] is False and c['independent_parent_exit']['exit_coverage_start_ns'] is None and c['independent_parent_exit']['exit_coverage_index'] is None for c in value['data']['fixture_custody'].values()),True)
            record('retained query bytes are derived from files',all(entry['sha256']==n.sha(raw) and entry['bytes']==len(raw) for pid,raw in queries for entry in value['data']['retained_queries'].values() if entry['context']['helper_pid']==pid),True)
            record('launched executable inventory binds every owned process',{item['label'] for item in value['data']['launched_executables']},set(m.pump.children))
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
    for failure in ('mixed-parent-generation','mixed-child-generation','mixed-bracket','mixed-rc','wrong-post-generation','extra-executable','final-context','changed-context'):
        run_case('wrong-parent',failure)
    run_case('nonfatal','invalid-ack')
    for failure in ('retained-links','retained-bytes','retained-path','retained-count','retained-digest','retained-packet-digest','retained-packet-count',
                    'retained-helper-pid','retained-helper-bool','retained-return-bool','retained-helper-rc','retained-context-rc','retained-outer-start','retained-outer-end','retained-generations','retained-bracket','armed-coverage'):
        run_case('wrong-parent',failure)
    for kind in ('wrong-parent','nonfatal'):
        for failure in ('policy-kind','policy-flag'):run_case(kind,failure)
    expected={(kind,label,failure) for kind,labels in QUERY_LABELS.items() for label in labels for failure in MATRIX_FAULTS}
    for kind,labels in QUERY_LABELS.items():
        for label in labels:
            for failure in MATRIX_FAULTS:run_case(kind,failure,fault_label=label)
    record('all seven query labels reject every retained-field matrix fault',set(retained_matrix),expected)
    record('retained-query matrix has no duplicate or missing scenarios',len(retained_matrix),35)
    print(json.dumps(dict(kind='native_identity_control_body_pipe_models',count=len(results),controls=results,
        prepared_context_stubbed=True,identity_protocol_owner_readers_stubbed=False,real_pipe_IO=True,retained_query_fault_matrix=retained_matrix,
        all_Popen_queues_and_signals_modeled=True,isolated_identity_faults_modify_copies_after_canonical_owner_check=True,native_execution=False,native_controls_qualified=False,
        release_accepted=False),indent=2))


if __name__=='__main__':main()
