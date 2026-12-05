"""I model entry custody with actual bootstrap/files and no native/process action."""
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
SECRET='ENTRY_PRIVATE_TOKEN_NEVER_PRINT'
results=[]


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def check(name,value):
    if not value:raise RuntimeError('I fail my entry model: '+name)
    results.append(dict(name=name,passed=True))


def throw(error):raise error


@contextlib.contextmanager
def fixture(fault=None,setup=None):
    hook=sys.excepthook
    with tempfile.TemporaryDirectory(prefix='entry-model-') as directory,contextlib.ExitStack() as stack:
        parent=Path(directory).resolve();bundle_root=parent/'bundle';root=parent/'source';private=parent/'private'
        for p in (bundle_root,root,private):p.mkdir(mode=0o700)
        audit=json.loads((BASE/'bootstrap-entry-before-import-audit.json').read_bytes())
        names=sorted({*audit['files'],'main_git_context.py','observer_bootstrap.py','observer_run.py','observer_entry.py'})
        files={}
        for name in names:
            raw=(BASE/name).read_bytes();(bundle_root/name).write_bytes(raw)
            files[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        code=sorted({*audit['aliases'],'main_git_context.py','observer_run.py'})
        raw=json.dumps(dict(schema=1,entry='native_controller.py',files=files,python_files=code)).encode()
        manifest=parent/'manifest.json';manifest.write_bytes(raw)
        model_zip=b'MODELED_NOT_AN_EXECUTABLE_ZIP'
        archive=parent/'provider.zip';archive.write_bytes(model_zip)
        metadata=parent/'metadata.json';metadata.write_bytes(b'{"api":"metadata","nested":[1,true]}')
        job=parent/'job.json';job.write_bytes(b'{"api":"job"}')
        entry=load('entry_model',BASE/'observer_entry.py')
        entry.__file__=str(bundle_root/'observer_entry.py')
        values=dict(manifest=str(manifest),manifest_sha256=hashlib.sha256(raw).hexdigest(),
            bootstrap_sha256=files['observer_bootstrap.py']['sha256'],entry_sha256=files['observer_entry.py']['sha256'],
            provider_archive=str(archive),provider_metadata=str(metadata),provider_job=str(job))
        argv=[item for name in entry.OPTIONS for item in (name,values[name[2:].replace('-','_')])]
        state=SimpleNamespace(entry=entry,stack=stack,root=root,bundle_root=bundle_root,parent=parent,private=private,metadata=metadata,job=job,
            archive=archive,values=values,argv=argv,depth=0,max_depth=0,calls=[],body_calls=0,exits=[],diagnostics=[],fault=fault,
            env=dict(RUNNER_TEMP=str(private),GITHUB_ACTIONS='true',GITHUB_REPOSITORY='jordanhubbard/nanolang',
                GITHUB_RUN_ID='1',GITHUB_RUN_ATTEMPT='1',GITHUB_JOB='model',GITHUB_SHA='9'*40))
        original_loader=entry._load_bootstrap
        def bootstrap(*args):
            h,initial,source=original_loader(*args);state.bootstrap=h
            original_controller=h.VerifiedBundle.controller;original_load=h.VerifiedBundle.load
            original_stage=h.VerifiedBundle.call_owned_stage;original_exit=h.VerifiedBundle.__exit__
            def controller(bundle):
                state.bundle=bundle;core=original_controller(bundle);state.core=core
                stack.enter_context(patch.object(core.admission,'ROOT',root))
                stack.enter_context(patch.object(core.admission,'host_identity',lambda:dict(system='Darwin',machine='arm64',kernel_release='model',kernel_version='model',macos_version='model')))
                stack.enter_context(patch.object(core.admission.provider,'ZIP_BYTES',len(model_zip)))
                stack.enter_context(patch.object(core.admission.provider,'ZIP_SHA',hashlib.sha256(model_zip).hexdigest()))
                return core
            def native_run(run,*,archive,metadata,job):
                state.body_calls+=1;check('execute outside entry stage',state.depth==0)
                check('actual fixed run constructor class',type(run) is state.run_module.FixedRun)
                check('exact parsed body inputs',archive==state.archive and metadata==json.loads(state.metadata.read_bytes()) and job==json.loads(state.job.read_bytes()))
                owner=state.core.owner
                if fault=='ordinary':raise RuntimeError(SECRET)
                if fault=='keyboard':raise KeyboardInterrupt(SECRET)
                if fault=='interrupt-receive':
                    pump=owner.OwnedPump.__new__(owner.OwnedPump)
                    pump._pending_signal=None;pump._pending_count=0;pump._signal_clock_failure=False;pump._cleanup_depth=0
                    with patch.object(owner.io.capture,'now_ns',lambda:17):pump._receive(int(signal.SIGTERM),None)
                    pump._pending()
                if fault in ('interrupt','enum','bad-signum','rebound','two-owners'):
                    error=owner.ControllerInterrupted(int(signal.SIGTERM) if fault!='enum' else signal.SIGTERM)
                    if fault=='bad-signum':error.signum=True
                    if fault=='rebound':owner.ControllerInterrupted=type('ControllerInterrupted',(BaseException,),{})
                    if fault=='two-owners':state.bundle._modules.append(dict(file='controller_owner.py',module=owner,executed=True))
                    raise error
                if fault in ('fatal','two-owners-fatal'):
                    if fault=='two-owners-fatal':state.bundle._modules.append(dict(file='controller_owner.py',module=owner,executed=True))
                    state.fatal=owner.UnclosedOwnership(SimpleNamespace(final_manifest={}),RuntimeError(SECRET))
                    return state.bundle.call_owned_stage(lambda:throw(state.fatal))
                if fault=='foreign':
                    state.foreign=type('ControllerInterrupted',(BaseException,),{})(SECRET);raise state.foreign
                if fault=='system-exit':raise SystemExit(0)
                output=root/'.test_output/postreport-descriptive-native';output.mkdir(mode=0o700)
                envelope=dict(kind='fixed_observer_run_body_source_result',classification='fixed_run_completed_pending_independent_readback',
                    product=state.core.admission.PRODUCT,controls=list(state.run_module.LABELS),product_authorizations=1,native_controls_returned_normally=True,
                    whole_main_approved=False,independent_full_reader_checked=False,retained_bootstrap_bytes_bound_to_executing_bootstrap=False,
                    verified_bundle=dict(complete_transitive_inventory_proved=False,retained_bootstrap_bytes_bound_to_executing_bootstrap=False),
                    descriptive_raw_report_valid=False,**{k:False for k in state.core.product.phase.FALSE_CLAIMS})
                if fault=='inflated':envelope['release_accepted']=True
                storage={};state.core.publication.publish(envelope,output/'run-envelope.json',storage,limit=64*1024*1024)
                if fault=='envelope-bytes':(output/'run-envelope.json').write_bytes(b'{}')
                if fault in ('input-change','swap-restore'):
                    initial=state.archive.read_bytes();state.archive.write_bytes(b'x'*len(initial))
                    if fault=='swap-restore':state.archive.write_bytes(initial)
                if fault=='metadata-mutation':metadata['nested'][0]=True
                if fault=='subclass':metadata['api']=type('StringSubclass',(str,),{})('metadata')
                if fault=='retained-existing':(output/'entry-inputs').mkdir(mode=0o700)
                if fault=='parent-replace':
                    output.parent.rename(root/'moved-parent');(root/'.test_output').mkdir(mode=0o700)
                if fault=='environment':state.env['GITHUB_RUN_ID']='2'
                if fault=='narrow-retained':state.saved_umask=os.umask(0o777)
                if fault=='ready-postlink':
                    original_publish=state.core.publication.publish
                    def failed_publish(value,path,storage,**kwargs):
                        result=original_publish(value,path,storage,**kwargs)
                        if path.name=='entry-ready.json':raise RuntimeError(SECRET)
                        return result
                    stack.enter_context(patch.object(state.core.publication,'publish',failed_publish))
                return dict(envelope=envelope,storage=storage)
            def bundle_load(bundle,alias,name=h.ENTRY):
                value=original_load(bundle,alias,name)
                if name=='observer_run.py':
                    state.run_module=value;stack.enter_context(patch.object(value.FixedRun,'execute',native_run))
                return value
            def stage(bundle,action):
                state.calls.append(action.__name__);state.depth+=1;state.max_depth=max(state.max_depth,state.depth)
                try:return original_stage(bundle,action)
                finally:state.depth-=1
            def exit_bundle(bundle,*args):
                value=original_exit(bundle,*args)
                if fault=='late-exit' and args[1] is None:raise RuntimeError(SECRET)
                return value
            for obj,name,value in ((h.VerifiedBundle,'controller',controller),(h.VerifiedBundle,'load',bundle_load),
                (h.VerifiedBundle,'call_owned_stage',stage),(h.VerifiedBundle,'__exit__',exit_bundle)):
                stack.enter_context(patch.object(obj,name,value))
            return h,initial,source
        stack.enter_context(patch.object(entry,'_load_bootstrap',bootstrap))
        stack.enter_context(patch.object(entry,'_environment',lambda:dict(state.env)))
        stack.enter_context(patch.object(entry,'_diagnostic',lambda raw:state.diagnostics.append(raw)))
        stack.enter_context(patch.object(subprocess,'Popen',side_effect=AssertionError('I forbid actual process/native launch.')))
        stack.enter_context(patch.object(os,'_exit',lambda code:state.exits.append(code)))
        if setup:setup(state)
        try:yield state
        finally:
            if hasattr(state,'saved_umask'):os.umask(state.saved_umask)
            sys.excepthook=hook


def invoke(f):return f.entry.main(f.argv)


def success():
    with fixture() as f:
        check('success code',invoke(f)==0)
        output=f.root/'.test_output/postreport-descriptive-native'
        ready=json.loads((output/'entry-ready.json').read_bytes())
        check('exact entry stage order',f.calls==['admit_roles','load_controller','prerequisites','admit_inputs','parent','construct_run','finish','ready'])
        check('sole body and nonnested stages',f.body_calls==1 and f.max_depth==1 and f.depth==0)
        check('source inventory floor 92 27',len(f.bundle._raw)==92 and len(f.bundle._python)==27)
        check('receipt no private token',SECRET not in json.dumps(ready))
        check('all acceptance false',all(ready[k] is False for k in f.core.product.phase.FALSE_CLAIMS))
        check('body false inventory flags preserved',ready['complete_transitive_inventory_proved'] is False and ready['retained_bootstrap_bytes_bound_to_executing_bootstrap'] is False)
        check('entry consistency flags scoped',ready['entry_bootstrap_snapshot_matches_verified_bundle'] is True and ready['entry_file_snapshot_matches_verified_bundle'] is True)
        check('private directories',all((p.stat().st_mode&0o777)==0o700 for p in (output.parent,output,output/'entry-inputs')))
        for name,path in [('provider.zip',f.archive),('provider-metadata.json',f.metadata),('provider-job.json',f.job)]:
            target=output/'entry-inputs'/name
            check('exact retained '+name,target.read_bytes()==path.read_bytes() and target.stat().st_mode&0o777==0o600)
        before=list(f.calls);check('second attempt code',invoke(f)==70);check('second attempt no new phase',f.calls==before and f.body_calls==1)
    with fixture(setup=lambda f:(f.root/'.test_output').mkdir(mode=0o755)) as f:check('existing 0755 parent',invoke(f)==0)


def failures():
    ordinary=('ordinary','keyboard','interrupt','interrupt-receive','enum','bad-signum','rebound','two-owners','inflated','envelope-bytes','input-change',
        'swap-restore','metadata-mutation','subclass','retained-existing','parent-replace','environment','late-exit','narrow-retained','ready-postlink')
    for fault in ordinary:
        with fixture(fault=fault) as f:
            code=invoke(f);expected={'keyboard':130,'interrupt':143,'interrupt-receive':143}.get(fault,70)
            check(fault+' code',code==expected)
            check(fault+' no real exit',not f.exits)
            check(fault+' no private diagnostic',all(SECRET.encode() not in raw and b'Traceback' not in raw for raw in f.diagnostics))
            check(fault+' ready custody', (f.root/'.test_output/postreport-descriptive-native/entry-ready.json').exists()==(fault in ('late-exit','ready-postlink')))
    for fault in ('fatal','two-owners-fatal','foreign','system-exit'):
        with fixture(fault=fault) as f:
            caught=None
            try:invoke(f)
            except BaseException as error:caught=error
            if fault in ('fatal','two-owners-fatal'):
                check(fault+' exact fatal class',type(caught) is f.bootstrap.FatalBoundaryFailure)
                check(fault+' single exit',f.exits==[70])
                check(fault+' matched owner',f.bundle._fatal_record['matched'] is f.fatal)
            elif fault=='foreign':check('foreign same-name unchanged',caught is f.foreign)
            else:check('unexpected SystemExit0 explicitly propagates',type(caught) is SystemExit and caught.code==0)
            check(fault+' no diagnostics',not f.diagnostics)
            check(fault+' no later phase',f.calls[:6]==['admit_roles','load_controller','prerequisites','admit_inputs','parent','construct_run'] and f.calls[6:]==(['<lambda>'] if fault in ('fatal','two-owners-fatal') else []))


def prebundle_failures():
    for name in ('_stdlib','_runtime','_parse','_initial_snapshot','_sha'):
        with fixture() as f:
            with patch.object(f.entry,name,side_effect=RuntimeError(SECRET)):
                check(name+' fixed prebundle refusal',invoke(f)==70)
            check(name+' no bundle or body',f.calls==[] and f.body_calls==0)
            check(name+' no private text',f.diagnostics==[b'I refuse my trusted observer entry.\n'])
    with fixture() as f:
        with patch('builtins.compile',side_effect=SyntaxError(SECRET)):
            check('bootstrap compile fixed refusal',invoke(f)==70)
        check('compile no bundle/body',not f.calls and not f.body_calls)
        check('compile no private source',f.diagnostics==[b'I refuse my trusted observer entry.\n'])


def inputs_and_parents():
    setups={
        'duplicate-json':lambda f:f.metadata.write_bytes(b'{"a":1,"a":2}'),
        'nonfinite':lambda f:f.metadata.write_bytes(b'{"a":NaN}'),
        'overflow':lambda f:f.metadata.write_bytes(b'{"a":1e999}'),
        'utf16':lambda f:f.metadata.write_bytes('{"a":1}'.encode('utf-16')),
        'oversized-api':lambda f:f.metadata.write_bytes(b' '*(1024*1024)+b'{}'),
        'bom':lambda f:f.metadata.write_bytes(b'\xef\xbb\xbf{}'),
        'root-list':lambda f:f.metadata.write_bytes(b'[]'),
        'metadata-mode':lambda f:f.metadata.chmod(0o666),
        'metadata-hardlink':lambda f:os.link(f.metadata,f.parent/'linked.json'),
        'zip-digest':lambda f:f.archive.write_bytes(b'x'*len(f.archive.read_bytes())),
        'zip-oversize':lambda f:f.archive.write_bytes(f.archive.read_bytes()+b'x'),
        'same-input':lambda f:f.argv.__setitem__(f.argv.index('--provider-job')+1,str(f.metadata)),
        'parent-mode':lambda f:((f.root/'.test_output').mkdir(mode=0o700),(f.root/'.test_output').chmod(0o777)),
        'parent-symlink':lambda f:(f.root/'.test_output').symlink_to(f.private,target_is_directory=True),
        'bootstrap-pin':lambda f:f.argv.__setitem__(f.argv.index('--bootstrap-sha256')+1,'0'*64),
        'entry-pin':lambda f:f.argv.__setitem__(f.argv.index('--entry-sha256')+1,'0'*64),
        'manifest-pin':lambda f:f.argv.__setitem__(f.argv.index('--manifest-sha256')+1,'0'*64),
    }
    for name,setup in setups.items():
        with fixture(setup=setup) as f:
            check(name+' refuses',invoke(f)==70);check(name+' no body',f.body_calls==0)
    for permission in (0o777,):
        with fixture() as f:
            previous=os.umask(permission)
            try:check('narrow parent umask refuses',invoke(f)==70 and f.body_calls==0)
            finally:os.umask(previous)
    with fixture() as f:
        f.entry._stdlib()
        malformed=[[],['--h'],['-h'],['@file'],['--manifest=x'],[SECRET],['\ud800'],['\x01'],[*f.argv,'extra'],f.argv[:-1],
            [*f.argv[:2],*f.argv[:2],*f.argv[4:]]]
        for i,argv in enumerate(malformed):check('CLI refusal '+str(i),f.entry.main(argv)==2)
        check('bad CLI never consumes attempt',f.entry._ATTEMPTED is False)
        check('valid after bad CLI',invoke(f)==0)


if __name__=='__main__':
    if sys.flags.optimize:
        try:load('entry_optimized_refusal',BASE/'observer_entry.py')
        except SystemExit as error:check('optimized startup silent70',error.code==70)
        else:raise RuntimeError('I accept optimized entry startup.')
    else:success();failures();inputs_and_parents();prebundle_failures()
    print(json.dumps(dict(kind='trusted_entry_source_data_controls',count=len(results),controls=results,
        native_execution=False,body_execution='modeled; actual FixedRun constructor, bootstrap and file publication',
        whole_main_approved=False,independent_reader_checked=False,release_accepted=False),indent=2))
