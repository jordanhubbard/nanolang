"""I model fixed native stages over actual verified modules and real file custody."""
import contextlib
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
SECRET='FIXED_RUN_PRIVATE_TOKEN_NEVER_EXPORT'
results=[]
spec=importlib.util.spec_from_file_location('fixed_run_test_bootstrap',BASE/'observer_bootstrap.py')
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)


def check(name,value):
    if not value:raise RuntimeError('I fail my fixed-run control: '+name)
    results.append(dict(name=name,passed=True))


def refuse(name,action,kind):
    try:action()
    except BaseException as error:
        check(name+' exact type',type(error) is kind);return error
    raise RuntimeError('I miss my fixed-run refusal: '+name)


def throw(error):raise error


def projection():
    value=dict(kind='last_checked_effective_git_configuration_custody_only',fingerprint_algorithm='private-keyed-BLAKE2b-256')
    for name in ('root','home','environment','job','host','git_tool','query','origin_mapping'):value[name+'_fingerprint']='a'*64
    value.update(option_rows=0,origin_files=[],initial_double_query_checked=True,collector_trusted=True)
    for name in ('configuration_keys_exported','configuration_values_exported','private_captures_exported','authenticated_host_attestation',
        'git_transitive_tools_qualified','native_controls_qualified','whole_main_approved','release_accepted'):value[name]=False
    return value


@contextlib.contextmanager
def fixture(*,empty=False,bootstrap_code=False):
    with tempfile.TemporaryDirectory(prefix='fixed-run-model-') as directory,contextlib.ExitStack() as stack:
        parent=Path(directory).resolve();bundle_root=parent/'bundle';root=parent/'source';private=parent/'private'
        for p in (bundle_root,root,private):p.mkdir(mode=0o700)
        audit=json.loads((BASE/'bootstrap-entry-before-import-audit.json').read_bytes())
        names=sorted({*audit['files'],'main_git_context.py','observer_bootstrap.py','observer_run.py'})
        files={}
        for name in names:
            raw=(BASE/name).read_bytes();(bundle_root/name).write_bytes(raw);files[name]=dict(bytes=len(raw),sha256=h.sha(raw))
        if empty:
            (bundle_root/'zero.data').write_bytes(b'');files['zero.data']=dict(bytes=0,sha256=h.sha(b''))
        code=sorted({*audit['aliases'],'main_git_context.py','observer_run.py',*(['observer_bootstrap.py'] if bootstrap_code else [])})
        manifest=parent/'manifest.json';raw=json.dumps(dict(schema=1,entry=h.ENTRY,files=files,python_files=code)).encode();manifest.write_bytes(raw)
        stack.enter_context(patch.object(subprocess,'Popen',side_effect=AssertionError('I forbid actual process launches.')))
        bundle=stack.enter_context(h.VerifiedBundle(bundle_root,manifest,h.sha(raw)))
        core=bundle.controller();module=bundle.load('verified_fixed_run','observer_run.py')
        env=dict(HOME=str(parent),RUNNER_TEMP=str(private),GITHUB_TOKEN=SECRET)
        state=SimpleNamespace(bundle=bundle,core=core,module=module,root=root,private=private,parent=parent,bundle_root=bundle_root,
            env=env,events=[],exits=[],boundaries=[],git_count=0,product_count=0,prepare_count=0,refreshes=[],depth=0,max_depth=0,
            injection=None,mutate_result=None,resource_fault=None,preexisting_control=None,wrapped_git_fatal=False,run=None)
        baseline=dict(source=dict(job=dict(GITHUB_JOB='model'),host=dict(system='Darwin',machine='arm64')),
            observer={'shape':(1,2)},helpers={'query_identity':{'path':str(root/'query-fixture')}},tools={'complete_executed_host_closure':False},restored={},retained_inputs={})
        state.baseline=baseline
        def resources():return dict(disks=[dict(path=p,free=50*1024**3,total=200*1024**3) for p in (str(root),str(private),'/tmp')],
            memory=dict(MemTotal=64*1024**3,MemAvailable=8*1024**3,vm_stat='modeled vm_stat',page_size=4096))
        def admission(source,path):
            state.events.append('refresh:'+path.name);state.refreshes.append(path)
            require_path=(root/'.test_output/postreport-descriptive-native/resources'/path.name)
            if source!=root or path!=require_path or not path.is_dir():raise RuntimeError('I lose my fixed resource path.')
            value=resources()
            if state.resource_fault:state.resource_fault(value,path)
            (path/'admission.json').write_text(json.dumps(value))
        context=dict(source=SimpleNamespace(root=root,binding=SimpleNamespace(guard=SimpleNamespace(admission=admission))),
            toolchain=SimpleNamespace(environment=env),provider={'images':{'nanoc_c':b'NOT_AN_EXECUTED_IMAGE'}},
            helpers=baseline['helpers'],observer=baseline['observer'],retained={'documents':{'resource-admission':resources()}},
            restored=SimpleNamespace(evidence=lambda:dict(root=str(root),complete=True,files={},plan=[dict(path='bin/nanoc_c',bytes=21,sha256='a'*64,mode=0o700)])),
            native_controls_qualified=False,product_attempted=False,native_execution_approved=False)
        state.context=context
        def prepare(*,archive,metadata,job,output):
            state.events.append('prepare');state.prepare_count+=1
            if (archive,metadata,job)!=('fixture-archive',{'fixture':'metadata'},{'fixture':'job'}):raise RuntimeError('I alter provider inputs.')
            if output!=root/'.test_output/postreport-descriptive-native/fixed-preparation' or output.exists():raise RuntimeError('I alter the fixed preparation path.')
            output.mkdir(mode=0o700);(output/'inputs').mkdir(mode=0o700)
            intent=context['restored'].evidence();intent.update(complete=False,files={})
            for path,value in ((output/'restore-intent.json',intent),(output/'inputs/resource-admission.original.json',resources())):
                path.write_text(json.dumps(value));path.chmod(0o600)
            if state.preexisting_control:(output.parent/'controls'/state.preexisting_control).mkdir(mode=0o700)
            return context
        def prepared(context_value):
            if context_value is not context:raise RuntimeError('I lose my prepared object.')
            state.events.append('prepared');return copy.deepcopy(baseline)
        def control(label,context_value,path,kind=None):
            if context_value is not context or path!=root/'.test_output/postreport-descriptive-native/controls'/label or path.exists():raise RuntimeError('I alter a fixed control path.')
            if (kind is not None)!=(label in ('wrong-parent','nonfatal')) or (kind is not None and kind!=label):raise RuntimeError('I alter a fixed identity kind.')
            earlier=('live','wrong-parent','nonfatal','alarm','forced','held-writer')
            if not all((path.parent.parent/'documents'/(name+'.json')).is_file() for name in earlier[:earlier.index(label)]):raise RuntimeError('I fail to retain an earlier control before the next one.')
            path.mkdir(mode=0o700);state.events.append('control:'+label)
            kinds={'live':'native_live_fixture_source_result','wrong-parent':'native_identity_fixture_source_result','nonfatal':'native_identity_fixture_source_result',
                'alarm':'native_alarm_fixture_source_result','forced':'native_forced_fixture_source_result','held-writer':'native_held_writer_source_result'}
            value=dict(kind=kinds[label],data={'modeled':True},prepared_context=copy.deepcopy(baseline),remaining_matrix_not_qualified=True,
                descriptive_raw_report_valid=False,**{n:False for n in core.product.phase.FALSE_CLAIMS})
            if kind is not None:value['control']=kind
            if label in ('alarm','forced','held-writer'):value['contract']={}
            if label=='forced':value.update(attach_or_suspension_established=False,kill_causation_established=False)
            if label=='held-writer':value.update(kill_causation_established=False,kernel_delivery_bound_established=False)
            if state.mutate_result:state.mutate_result(label,value)
            return value
        def product(**kwargs):
            state.events.append('product');state.product_count+=1
            if kwargs!=dict(root=root,output=root/'.test_output/postreport-descriptive-native/single-product',expected_image=b'NOT_AN_EXECUTED_IMAGE',
                query_executable=baseline['helpers']['query_identity']['path'],environment=env):raise RuntimeError('I alter fixed product arguments.')
            if not kwargs['output'].is_dir() or any(kwargs['output'].iterdir()):raise RuntimeError('I lose fresh product output.')
            value=dict(kind='single_original_product_capture_data_only',classification='product_capture_data_valid',attempt_count=1,sample_attempt_count=1,
                command_seconds=300,shadow_seconds=10,provider_and_same_job_native_admission_not_checked=True,
                descriptive_raw_report_valid=False,**{n:False for n in core.product.phase.FALSE_CLAIMS})
            if state.mutate_result:state.mutate_result('product',value)
            return value
        original_load=bundle.load
        def load(alias,name=h.ENTRY):
            value=original_load(alias,name)
            if name=='main_git_context.py':
                original_class=value.GitContext
                class Git:
                    def __init__(self,b,c):
                        if b is not bundle or c is not core:raise RuntimeError('I lose the actual Git context.')
                        state.git_count+=1;state.events.append('git-context')
                    def evidence(self):state.events.append('git-evidence');return projection()
                    def verify(self):
                        state.events.append('git-verify')
                        if state.wrapped_git_fatal:
                            fatal=core.owner.UnclosedOwnership(SimpleNamespace(final_manifest={}),RuntimeError('model'))
                            state.actual_fatal=fatal
                            try:raise fatal
                            except BaseException:
                                try:raise RuntimeError(SECRET) from None
                                except Exception as original:
                                    instance=original_class.__new__(original_class);instance._bundle=bundle;instance._core=core
                                    instance._failed=False;instance._failure_pair=None
                                    return instance._operation(lambda:throw(original))
                        return projection()
                value.GitContext=Git
            return value
        boundary=bundle.call_owned_stage
        def enter(action):
            state.boundaries.append(state.run._active)
            state.depth+=1;state.max_depth=max(state.depth,state.max_depth)
            def body():
                stage=state.run._active
                if state.injection:state.injection('before',stage)
                result=action()
                if state.injection:state.injection('after',stage)
                return result
            try:return boundary(body)
            finally:state.depth-=1
        for obj,name,value in [(core.admission,'ROOT',root),(module,'_environment',lambda:dict(env)),(bundle,'load',load),
            (bundle,'call_owned_stage',enter),(core,'prepare',prepare),(core,'prepared_unchanged',prepared),(core.product,'capture_product',product),
            (core,'live_fixture_control',lambda c,p:control('live',c,p)),
            (core,'identity_fixture_control',lambda c,p,*,kind:control(p.name,c,p,kind)),
            (core,'alarm_fixture_control',lambda c,p:control('alarm',c,p)),(core,'forced_fixture_control',lambda c,p:control('forced',c,p)),
            (core,'held_writer_control',lambda c,p:control('held-writer',c,p)),(h.os,'_exit',lambda code:state.exits.append(code))]:
            stack.enter_context(patch.object(obj,name,value))
        state.run=module.FixedRun(bundle,core)
        yield state


def execute(f):return f.run.execute(archive='fixture-archive',metadata={'fixture':'metadata'},job={'fixture':'job'})


def success():
    with fixture() as f:
        value=execute(f);packet=value['envelope'];root=f.run._output
        check('actual manifest graph 91 27 42',len(f.bundle._raw)==91 and len(f.bundle._python)==27 and len(f.bundle._modules)==42)
        check('fixed stage order',[e for e in f.events if e.startswith('control:') or e=='product']==['control:'+n for n in f.module.LABELS]+['product'])
        check('sole Git preparation product',f.git_count==f.prepare_count==f.product_count==1)
        check('every boundary nonnested',f.max_depth==1 and f.depth==0)
        for event in [*['control:'+n for n in f.module.LABELS],'product']:
            index=f.events.index(event);label=event.split(':')[-1]
            check('Git prepared resources immediately precede '+label,f.events[index-3:index]==['git-verify','prepared','refresh:'+label])
        check('original preparation references retained',set(packet['preparation_inputs'])=={'restore-intent','original-resources'})
        check('all seven resource labels',[p.name for p in f.refreshes]==[*f.module.LABELS,'product'])
        check('tuple normalized at both sides',f.run._prepared['observer']=={'shape':[1,2]})
        check('public packet never exports token',SECRET not in json.dumps(value))
        check('completed after clean publication',f.run._completed and value['storage']['published'] is True and value['storage']['temporary_removed'] is True)
        check('pending reader classification',packet['classification']=='fixed_run_completed_pending_independent_readback' and packet['independent_full_reader_checked'] is False)
        check('bootstrap binding explicitly unestablished',packet['retained_bootstrap_bytes_bound_to_executing_bootstrap'] is False)
        check('all forbidden flags remain false',packet['descriptive_raw_report_valid'] is False and all(packet[n] is False for n in f.core.product.phase.FALSE_CLAIMS))
        check('retained manifest bytes exact',(root/'verified-bundle/manifest.json').read_bytes()==f.bundle._manifest_raw)
        check('retained complete declared input inventory',set((root/'verified-bundle/files').iterdir())=={root/'verified-bundle/files'/name for name in f.bundle._raw})
        for name,raw in f.bundle._raw.items():
            check('retained exact mode and bytes '+name,(root/'verified-bundle/files'/name).read_bytes()==raw and ((root/'verified-bundle/files'/name).stat().st_mode&0o777)==0o600)
        trace=list(f.run._trace)
        expected=['manifest','layout','git-module','git-context','git-evidence','prepare','prepared','preparation-inputs','baseline-resources','prepared-document','bundle-retention']
        for label in ('live','wrong-parent','nonfatal','alarm','forced','held-writer'):
            expected.extend([label+'-output',label+'-git',label+'-prepared',label+'-preparation-inputs',label+'-resources',label,label+'-document'])
        expected.extend(['product-output','product-git','product-prepared','product-preparation-inputs','product-resources','product','product-document','final-git','final-prepared','final-readback','envelope'])
        check('exact independent whole trace',trace==expected)
        check('every recorded action enters actual boundary',f.boundaries==trace)
        refuse('second execute refuses',lambda:execute(f),f.module.RunRefusal)
        refuse('reinit refuses',lambda:f.module.FixedRun.__init__(f.run,f.bundle,f.core),f.module.RunRefusal)
        check('reuse starts no further phase',f.run._trace==trace)
        return trace


def failure_matrix(trace):
    for stage in trace:
        with fixture() as f:
            error=RuntimeError('fixture '+stage)
            def inject(when,name):
                if name==stage and when=='before':raise error
            f.injection=inject
            caught=refuse('before stage '+stage,lambda:execute(f),type(error))
            check('failure preserves exact primary '+stage,caught is error and not f.run._completed and f.run._trace[-1]==stage)
            count=len(f.run._trace);refuse('failed run cannot resume '+stage,lambda:execute(f),f.module.RunRefusal)
            check('failure starts no later phase '+stage,len(f.run._trace)==count and f.product_count<=1)
    for stage in ('prepare','bundle-retention','live','held-writer','product','final-readback','envelope'):
        with fixture() as f:
            error=RuntimeError('fixture after '+stage)
            def inject(when,name):
                if name==stage and when=='after':raise error
            f.injection=inject
            caught=refuse('after stage '+stage,lambda:execute(f),type(error))
            check('post-action refusal prevents completion '+stage,caught is error and not f.run._completed and f.run._trace[-1]==stage)
            if stage=='envelope':check('file alone never completes caller',(f.run._output/'run-envelope.json').exists())



def fatal_matrix(trace):
    for stage in trace:
        for wrapped in (False,True):
            held=[]
            def run():
                with fixture() as f:
                    fatal=f.core.owner.UnclosedOwnership(SimpleNamespace(final_manifest={}),RuntimeError('fixture'));held.append((f,fatal))
                    def inject(when,name):
                        if when=='before' and name==stage:
                            if not wrapped:raise fatal
                            try:raise fatal
                            except BaseException:raise RuntimeError('suppressed fixture owner') from None
                    f.injection=inject;execute(f)
            error=refuse('fatal matrix '+stage+' '+str(wrapped),run,h.FatalBoundaryFailure);f,fatal=held[0]
            check('fatal exact owner and sole exit '+stage+' '+str(wrapped),error.record['matched'] is fatal and f.exits==[70])
            check('fatal matrix stops current stage '+stage+' '+str(wrapped),not f.run._completed and f.run._trace[-1]==stage and f.product_count<=1)
            check('fatal matrix boundaries cover trace '+stage+' '+str(wrapped),f.boundaries==f.run._trace and f.max_depth==1)
    held=[]
    def after_document():
        with fixture() as f:
            fatal=f.core.owner.UnclosedOwnership(SimpleNamespace(final_manifest={}),RuntimeError('fixture'));held.append((f,fatal))
            def inject(when,name):
                if when=='after' and name=='live-document':
                    f.published_before_fatal=(f.run._output/'documents/live.json').is_file()
                    try:raise fatal
                    except BaseException:raise RuntimeError('suppressed post-publication owner') from None
            f.injection=inject;execute(f)
    error=refuse('fatal after document publication',after_document,h.FatalBoundaryFailure);f,fatal=held[0]
    check('post-publication fatal preserves exact owner',error.record['matched'] is fatal and f.exits==[70])
    check('published document cannot grant continuation',f.published_before_fatal and f.run._trace[-1]=='live-document' and not f.run._completed and 'control:wrong-parent' not in f.events)
    check('post-publication fatal boundaries exact',f.boundaries==f.run._trace)


def refusal_controls():
    with fixture(empty=True) as f:
        refuse('zero bundle before side effects',lambda:execute(f),f.module.RunRefusal)
        check('zero starts no Git or prepare',not f.git_count and not f.prepare_count and not (f.root/'.test_output').exists())
    refuse('bootstrap code role rejected before imports',lambda:fixture(bootstrap_code=True).__enter__(),h.BootstrapRefusal)
    for label in (*('live','wrong-parent','nonfatal','alarm','forced','held-writer'),'product'):
        with fixture() as f:
            def mutate(name,value):
                if name==label:value['kind']='wrong-kind'
            f.mutate_result=mutate
            refuse('wrong kind '+label,lambda:execute(f),f.module.RunRefusal)
            check('malformed result leaves no final envelope '+label,not (f.run._output/'run-envelope.json').exists())
    for label in ('wrong-parent','nonfatal'):
        with fixture() as f:
            f.mutate_result=lambda name,value:value.update(control='wrong-label') if name==label else None
            refuse('wrong identity label '+label,lambda:execute(f),f.module.RunRefusal)
    for label in ('live','wrong-parent','nonfatal','alarm','forced','held-writer'):
        with fixture() as f:
            f.preexisting_control=label
            refuse('preexisting control '+label,lambda:execute(f),f.module.RunRefusal)
            check('existing path never invoked '+label,'control:'+label not in f.events)
    for fault in ('disk','memory','path','schema'):
        with fixture() as f:
            def resource(value,path):
                if fault=='disk':value['disks'][0]['free']=1
                if fault=='memory':value['memory']['MemAvailable']=0
                if fault=='path':value['disks'][1]['path']='/wrong/private'
                if fault=='schema':value['unexpected']=True
            f.resource_fault=resource
            refuse('resource '+fault,lambda:execute(f),f.module.RunRefusal)
            check('resource refusal prevents first control '+fault,'control:live' not in f.events)
    with fixture() as f:
        f.baseline['observer']['bad']=float('nan')
        refuse('NaN is not normalized',lambda:execute(f),ValueError)
        check('NaN stops before controls',not any(e.startswith('control:') for e in f.events))
    with fixture() as f:
        def mode(when,name):
            if when=='after' and name=='live':(f.run._output/'documents/prepared.json').chmod(0o644)
        f.injection=mode
        refuse('changed document mode',lambda:execute(f),f.module.RunRefusal)
    held=[]
    def changed_source():
        with fixture() as f:
            held.append(f)
            def source(when,name):
                if when=='after' and name=='live':(f.bundle_root/'observer_run.py').write_bytes(b'changed')
            f.injection=source;execute(f)
    refuse('source mutation at boundary',changed_source,h.BootstrapRefusal)
    check('source mutation starts no next control','control:wrong-parent' not in held[0].events)
    with fixture() as f:
        def source(when,name):
            if when=='after' and name=='live':(f.run._output/'verified-bundle/files/observer_run.py').write_bytes(b'changed')
        f.injection=source
        refuse('retained source mutation refuses',lambda:execute(f),f.core.admission.AdmissionRefusal)
    for original in ('restore-intent.json','inputs/resource-admission.original.json'):
        with fixture() as f:
            def change(when,name):
                if when=='after' and name=='live':(f.run._output/'fixed-preparation'/original).write_bytes(b'{}')
            f.injection=change
            refuse('original preparation mutation '+original,lambda:execute(f),f.module.RunRefusal)
            check('preparation mutation starts no next control '+original,'control:wrong-parent' not in f.events and f.product_count==0)
    with fixture() as f:
        with patch.object(f.module.os,'statvfs',lambda path:SimpleNamespace(f_favail=1000)):
            refuse('inode floor exact1000 refuses',lambda:execute(f),f.module.RunRefusal)
        check('inode refusal before Git preparation',not f.git_count and not f.prepare_count)
    with fixture() as f:
        actual=f.core.publication.publish
        def publish(value,path,storage,**kwargs):
            answer=actual(value,path,storage,**kwargs)
            if Path(path).name=='inventory.json':Path(path).chmod(0o644)
            return answer
        with patch.object(f.core.publication,'publish',publish):
            refuse('source inventory wrong mode',lambda:execute(f),f.module.RunRefusal)
        check('bad inventory prevents first control','control:live' not in f.events)
    with fixture() as f:
        f.bundle.controller()
        refuse('duplicate actual core registry',lambda:execute(f),f.module.RunRefusal)
        check('duplicate core starts no stages',f.run._trace==[])
    with fixture() as f:
        refuse('caller cannot select stages',lambda:f.run.execute(archive='fixture-archive',metadata={},job={},stages=[]),TypeError)
        check('foreign callback rejected before authorization',not f.run._consumed)
    held=[]
    def fatal_git():
        with fixture() as f:
            held.append(f);f.wrapped_git_fatal=True;execute(f)
    error=refuse('actual suppressed Git fatal',fatal_git,h.FatalBoundaryFailure);f=held[0]
    check('actual Git fatal matches exact owner',error.record['matched'] is f.actual_fatal and f.exits==[70])
    check('fatal Git starts no native control or product',not any(e.startswith('control:') or e=='product' for e in f.events))
    for wrapped in (False,True):
        held=[]
        def fatal_native():
            with fixture() as f:
                fatal=f.core.owner.UnclosedOwnership(SimpleNamespace(final_manifest={}),RuntimeError('fixture'));held.append((f,fatal))
                def inject(when,name):
                    if when=='before' and name=='live':
                        if not wrapped:raise fatal
                        try:raise fatal
                        except BaseException:raise RuntimeError('wrapped') from None
                f.injection=inject;execute(f)
        error=refuse('native fatal '+str(wrapped),fatal_native,h.FatalBoundaryFailure);f,fatal=held[0]
        check('fatal exit preserves owner '+str(wrapped),error.record['matched'] is fatal and f.exits==[70] and f.product_count==0)
    with fixture() as f:
        cancel=f.core.owner.ControllerInterrupted(signal.SIGTERM)
        def inject(when,name):
            if when=='before' and name=='live':raise cancel
        f.injection=inject;error=refuse('ordinary cancellation aborts',lambda:execute(f),type(cancel))
        check('cancellation identity and no later native',error is cancel and not f.exits and 'control:live' not in f.events and f.product_count==0)
    with fixture() as f:
        f.mutate_result=lambda name,value:value.update(accepted_speedup=True) if name=='live' else None
        refuse('inflated control claim',lambda:execute(f),f.module.RunRefusal)
    with fixture() as f:
        f.mutate_result=lambda name,value:value.update(attempt_count=True) if name=='product' else None
        refuse('boolean product attempt count',lambda:execute(f),f.module.RunRefusal)
    with fixture() as f:
        actual=f.core.publication.readback
        def readback(value,path,storage,**kwargs):
            if Path(path).name=='run-envelope.json':raise OSError('fixture final readback failure')
            return actual(value,path,storage,**kwargs)
        with patch.object(f.core.publication,'readback',readback):
            refuse('actual final readback failure',lambda:execute(f),OSError)
        check('published file after readback failure not completed',(f.run._output/'run-envelope.json').exists() and not f.run._completed)


def main():
    if h.sys.flags.optimize:
        refuse('optimized startup refuses',h.runtime,h.BootstrapRefusal);mode='optimized-admission-refusal-only'
    else:
        trace=success();failure_matrix(trace);fatal_matrix(trace);refusal_controls();mode='isolated-source-data-model-only'
    print(json.dumps(dict(kind='fixed_observer_run_source_data_controls',mode=mode,count=len(results),controls=results,
        real_files_and_publication=True,native_stages_and_Git_context_modeled=True,actual_processes_or_native_helpers=False,
        all_exits_mocked=True,whole_main_approved=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
