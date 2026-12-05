"""I model native preparation using temporary files and no real compiler/helpers.

I test exclusive restore, header closure, selected-tool data and build plans.
A modeled command writes synthetic Mach-O output; it preprocesses no C source.
The positive live fixture control still needs actual hosted qualification.
"""
import hashlib
import importlib.util
import importlib.machinery
import inspect
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

n=load('native_preparation_controls','native_controller.py')
mach=load('native_preparation_macho_data','check_macho_image.py')
models=load('native_preparation_pipe_models','check_watched_pump.py')
integration=load('native_preparation_fixture_models','check_owner_fixture_integration.py')
results=[]
_REAL_OWNED_SIGNATURE=inspect.signature(n.owned_command)
LEDGER_HISTORY=[]
ADAPTER_CHECKS=[]
_CAPTURE_MODEL=None


def equal(a,b):
    if a!=b:raise RuntimeError((a,b))


def check(name,fn,error=False):
    try:fn()
    except (ValueError,RuntimeError,OSError,TypeError):
        if not error:raise
    else:
        if error:raise RuntimeError('I missed refusal: '+name)
    results.append(dict(name=name,passed=True))


def executable(path,body):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(body);path.chmod(0o700);return path


def tool_fixture(root):
    developer=root/'Developer';tools=developer/'Toolchains/XcodeDefault.xctoolchain/usr/bin'
    compiler=executable(tools/'clang',b'modeled clang executable')
    assembler=executable(tools/'as',b'modeled assembler executable')
    executable(tools/'ld',b'modeled linker executable')
    sdk=developer/'SDKs/MacOSX27.2.sdk';sdk.mkdir(parents=True)
    (sdk/'SDKSettings.json').write_text(json.dumps(dict(Version='27.2')))
    (sdk/'header.h').write_text('modeled SDK header')
    resource=tools.parent/'lib/clang/21';resource.mkdir(parents=True);(resource/'resource.h').write_text('modeled compiler header')
    pins={name:n.sha(path.read_bytes()) for name,path in [('clang',compiler),('as',assembler)]}
    script=root/'scripts/ci_select_capture_clang.py';script.parent.mkdir()
    script.write_text('from pathlib import Path\nDEVELOPER=Path('+repr(str(developer))+')\nSDK=Path('+repr(str(sdk))+')\n'+
        'SDK_VERSION="27.2"\nPINS='+repr(pins)+'\ndef wrapper_source(compiler): return "modeled wrapper "+str(compiler)+"\\n"\n'+
        'def select(*args): raise RuntimeError("I never provision from a data model.")\n')
    source=SimpleNamespace(root=root,sources={'scripts/ci_select_capture_clang.py':dict(sha256=n.sha(script.read_bytes()))},
                           unchanged=lambda:dict(source_model=True),evidence=lambda:dict(source_model_only=True,native_qualified=False))
    wrappers={}
    for name in ('cc','clang'):
        path=executable(root/('.test_output/retirement/selected-tools/'+name),('modeled wrapper '+str(compiler)+'\n').encode())
        wrappers[name]=dict(path=str(path),sha256=n.sha(path.read_bytes()))
    record=dict(developer_dir=str(developer),sdk_root=str(sdk),sdk_version='27.2',sdk_resolved=str(sdk),
        sdk_settings_sha256=n.sha((sdk/'SDKSettings.json').read_bytes()),
        tools={name:dict(path=str(path),sha256=pins[name]) for name,path in [('clang',compiler),('as',assembler)]},
        wrappers=wrappers,version='Apple clang version 21.0.0 (clang-2100.4.1.1)\n')
    record_path=root/'.test_output/retirement/capture-toolchain.json';record_path.write_text(json.dumps(record))
    paths={'cc':wrappers['cc']['path']}
    for name in ('make','python3','as','ld'):paths[name]=str(executable(root/('path-tools/'+name),('modeled '+name).encode()))
    sample=executable(root/'sample',b'modeled sampler')
    env=dict(PATH=str(root/'path-tools'),SDKROOT=str(sdk),DEVELOPER_DIR=str(developer),GH_TOKEN='synthetic-non-secret')
    return SimpleNamespace(source=source,record=record,record_path=record_path,paths=paths,sample=sample,
        environment=env,resource=resource,sdk=sdk,compiler=compiler)



def _must(value,message):
    if not value:raise RuntimeError('I fail my current preparation adapter: '+message)
    ADAPTER_CHECKS.append(message)


def helper_ledgers():
    value=dict(resolution_values={},resolution_storage={},command_values={},command_storage={},
        command_attempts={},resource_values={},resource_storage={},resource_attempts={})
    _must(len({id(row) for row in value.values()})==8 and all(type(row) is dict and not row for row in value.values()),'eight fresh distinct ledgers')
    _must(all(not any(row is old for old in prior.values()) for row in value.values() for prior in LEDGER_HISTORY),'ledger maps never reused')
    LEDGER_HISTORY.append(value);return value


def _checked_owned(function):
    _must(inspect.signature(function)==_REAL_OWNED_SIGNATURE,'installed command signature '+function.__name__)
    return function


def _capture_model():
    global _CAPTURE_MODEL
    if _CAPTURE_MODEL is None:
        path=BASE/'command-producer-capture-model.py.txt';alias='current_preparation_capture_data'
        loader=importlib.machinery.SourceFileLoader(alias,str(path))
        spec=importlib.util.spec_from_file_location(alias,path,loader=loader)
        _CAPTURE_MODEL=importlib.util.module_from_spec(spec);spec.loader.exec_module(_CAPTURE_MODEL)
    _must(_CAPTURE_MODEL.SOURCE_HASHES=={name:n.sha((BASE/name).read_bytes()) for name in ('process_pump.py','controller_owner.py')},'capture model binds sealed current serializer source')
    return _CAPTURE_MODEL


def modeled_command_result(directory,label,argv,*,cwd,environment,custody,seconds,stdout,stderr):
    n.require(type(seconds) is int and 0<seconds<=60,'an invalid preparatory command deadline')
    n.require(type(custody) is dict and not custody,'a reused preparatory owner custody slot')
    _must(type(stdout) is bytes and type(stderr) is bytes,'synthetic compiler channels are bytes')
    capture=Path(directory)/'capture';capture.mkdir(mode=0o700)
    packet=_capture_model().model(stdout,stderr,label=label,argv=tuple(argv),cwd=str(cwd),capture=str(capture))
    manifest=json.loads(packet[0]);row=manifest['processes'][0]
    _must((row['label'],row['argv'],row['cwd'])==(label,list(argv),str(cwd)),'synthetic manifest binds caller identity')
    for channel,body in (('stdout',stdout),('stderr',stderr)):
        path=capture/(label+'.'+channel);path.write_bytes(body);path.chmod(0o600)
        _must(row['files'][channel]['path']==str(path) and row['files'][channel]['bytes']==len(body) and row['files'][channel]['sha256']==n.sha(body),'synthetic stream binds '+channel)
    storage={};path=Path(directory)/'manifest.json';n.publication.publish(manifest,path,storage);n.publication.readback(manifest,path,storage)
    n.completed_capture_reference(storage,n.capture_policy.MAX_MANIFEST)
    completion=n.command_deadline.verify(row['spawn_start_ns'],row['spawn_returned_ns'],row['terminal_ns'],
        row['channels']['stdout']['eof_processing_complete_ns'],row['channels']['stderr']['eof_processing_complete_ns'],seconds)
    custody.update(stage='returned',owner_finalized=True,owner_manifest_storage=storage)
    value=dict(stdout=stdout,stderr=stderr,manifest=manifest,storage=storage,wait_completion=completion)
    _must(set(value)=={'stdout','stderr','manifest','storage','wait_completion'} and type(completion) is tuple and all(type(t) is int for t in completion),'exact synthetic owned-command return')
    _must(set(custody)=={'stage','owner_finalized','owner_manifest_storage'} and custody['owner_manifest_storage'] is value['storage'],'exact synthetic custody and storage identity')
    return value


def current_command(compiler_data):
    def command(directory,label,argv,*,cwd,environment,custody,seconds=60):
        n.require(type(seconds) is int and 0<seconds<=60,'an invalid preparatory command deadline')
        n.require(type(custody) is dict and not custody,'a reused preparatory owner custody slot')
        data=compiler_data(directory,label,argv,cwd=cwd,environment=environment)
        return modeled_command_result(directory,label,argv,cwd=cwd,environment=environment,custody=custody,seconds=seconds,**data)
    return _checked_owned(command)


def validate_current_adapters(fixture,tools,compiler_data,root):
    source=root/'adapter-extra-source';source.mkdir()
    for name in ('query_identity','owned_fixture','owned_held_writer'):(source/(name+'.c')).write_text('modeled '+name+' source')
    maps=helper_ledgers();command=current_command(compiler_data)
    with patch.object(n,'BASE',source),patch.object(n,'owned_command',_checked_owned(command)):
        n.build_helpers(fixture.source,tools,root/'adapter-extra-helpers',observer=n.snapshots(list(source.glob('*.c'))),**maps)
        n.build_held_writer(fixture.source,tools,root/'adapter-extra-held',observer=n.snapshots(list(source.glob('*.c'))),**maps)
    n.completed_command_entries(maps['command_values'],maps['command_storage'],maps['command_attempts'],maps['resource_values'],maps['resource_storage'],maps['resource_attempts'])
    _must(len(maps['command_values'])==10,'independent completed ten-command contract')
    first=maps['command_values']['helpers:compiler-version']['outcome'];slot=maps['command_attempts']['helpers:compiler-version']['owner']
    for label,kwargs in [('non-dict',dict(custody=[])),('reused',dict(custody=slot)),('bool seconds',dict(custody={},seconds=True)),('zero seconds',dict(custody={},seconds=0)),('over seconds',dict(custody={},seconds=61))]:
        try:command(root/'unused-invalid', 'invalid', [],cwd=fixture.source.root,environment={},**kwargs)
        except n.admission.AdmissionRefusal as error:
            expected='a reused preparatory owner custody slot' if label in ('non-dict','reused') else 'an invalid preparatory command deadline'
            _must(str(error)=='I refuse '+expected+'.','precise adapter precondition '+label)
        else:raise RuntimeError('I accepted an invalid synthetic command invocation.')
    for label in ('keys','identity','publication'):
        import copy
        old_outcome=maps['command_values']['helpers:compiler-version']['outcome'];old_storage=slot['owner_manifest_storage']
        try:
            if label=='keys':maps['command_values']['helpers:compiler-version']['outcome']=dict(first,extra=1)
            elif label=='identity':slot['owner_manifest_storage']=copy.deepcopy(first['storage'])
            else:maps['command_storage']['helpers:compiler-version']['nlink']=2
            try:n.completed_command_entries(maps['command_values'],maps['command_storage'],maps['command_attempts'],maps['resource_values'],maps['resource_storage'],maps['resource_attempts'])
            except n.admission.AdmissionRefusal as error:
                expected={'keys':'incomplete completed command outcome','identity':'changed original completed command objects','publication':'an unclean completed capture reference'}[label]
                _must(str(error)=='I refuse '+expected+'.','precise independent adapter mutation '+label)
            else:raise RuntimeError('I accepted a corrupt modeled command outcome.')
        finally:
            maps['command_values']['helpers:compiler-version']['outcome']=old_outcome;slot['owner_manifest_storage']=old_storage
            if label=='publication':maps['command_storage']['helpers:compiler-version']['nlink']=1


def main():
    with tempfile.TemporaryDirectory(prefix='native-preparation-data-') as temp:
        root=Path(temp)
        restore_root=root/'restore';restore_root.mkdir()
        plan=[('bin/nanoc_c',b'modeled image',0o700),('modules/index.json',b'{"model":true}\n',0o600)]
        restored=n.RestoredFiles(restore_root,plan);receipt=restored.install()
        check('exclusive restore retains exact bodies and modes',lambda:equal(
            ((restore_root/'bin/nanoc_c').read_bytes(),(restore_root/'modules/index.json').stat().st_mode & 0o777),
            (b'modeled image',0o600)))
        check('restored image and generated index bind independently',lambda:equal(len(receipt['files']),2))
        check('unchanged restore verifies actual files',restored.verify)
        check('restore cannot repeat',restored.install,True)
        check('same-byte foreign image refuses before overwrite',lambda:n.RestoredFiles(restore_root,plan),True)
        for relative in ('/absolute','../escape','bin/../escape','./spelling','bin//double','bad\npath','.'):
            check('restore path refuses '+repr(relative),lambda relative=relative:n.RestoredFiles(restore_root,[(relative,b'x',0o600)]),True)
        check('duplicate restore destinations refuse before any write',lambda:n.RestoredFiles(restore_root,[('new',b'a',0o600),('new',b'b',0o600)]),True)
        check('invalid boolean restore mode refuses',lambda:n.RestoredFiles(restore_root,[('new',b'a',True)]),True)
        check('empty restore body refuses',lambda:n.RestoredFiles(restore_root,[('new',b'',0o600)]),True)
        foreign=root/'foreign';foreign.mkdir();(foreign/'value').write_bytes(b'foreign')
        (restore_root/'indirect').symlink_to(foreign,target_is_directory=True)
        check('symlink parent refuses without touching foreign file',lambda:n.RestoredFiles(restore_root,[('indirect/value',b'x',0o600)]),True)
        check('foreign bytes preserved',lambda:equal((foreign/'value').read_bytes(),b'foreign'))
        (restore_root/'dangling').symlink_to(root/'missing')
        check('dangling destination refuses',lambda:n.RestoredFiles(restore_root,[('dangling',b'x',0o600)]),True)
        race=n.RestoredFiles(restore_root,[('raced/file',b'owned',0o600)])
        (restore_root/'raced').symlink_to(foreign,target_is_directory=True)
        check('parent symlink introduced after planning refuses',race.install,True)
        (restore_root/'modules/index.json').write_bytes(b'changed')
        check('restored generated index mutation refuses',restored.verify,True)
        partial_root=root/'partial';partial_root.mkdir()
        partial=n.RestoredFiles(partial_root,[('first',b'owned-first',0o600),('second',b'owned-second',0o600)])
        original_write=n.os.write
        def collision(fd,body):
            if not (partial_root/'second').exists():(partial_root/'second').write_bytes(b'foreign-second')
            return original_write(fd,body)
        captured=[]
        def partial_install():
            try:partial.install()
            except BaseException as error:captured.append(error);raise
        with patch.object(n.os,'write',collision):check('late foreign collision refuses without rollback deletion',partial_install,True)
        check('partial restore exception carries actual owned records and plan',lambda:equal(
            (set(captured[0].native_restoration_custody['files']),len(captured[0].native_restoration_custody['plan'])),({'first'},2)))
        check('partial own output and foreign collision remain reviewable',lambda:equal(
            ((partial_root/'first').read_bytes(),(partial_root/'second').read_bytes(),partial.complete),
            (b'owned-first',b'foreign-second',False)))
        try:partial.verify()
        except n.admission.AdmissionRefusal:pass
        else:raise RuntimeError('I accepted an incomplete restore ledger.')
        contracts={path.name for path in n.observer_paths()}
        check('observer custody includes contracts and their approved reviews',lambda:equal(
            {'design.md','sample-identity-amendment.md','sample-status-contract-binding.json',
             'current-postreport-sample-status-design-schema-fixed-1298-review.json'}<=contracts,True))
        sdk=root/'deps-sdk';sdk.mkdir();header=sdk/'header.h';header.write_text('header')
        src=root/'control.c';src.write_text('modeled source')
        good=('owned-helper: '+str(src)+' \\\n '+str(header)+'\n').encode()
        check('one fixed-target dependency rule binds actual source and SDK header',lambda:equal(
            n.dep_paths(good,source=src,allowed_roots=[sdk]),sorted([src,header])))
        alias=root/'sdk-alias';alias.symlink_to(sdk,target_is_directory=True)
        aliased=('owned-helper: '+str(src)+' '+str(alias/'header.h')+'\n').encode()
        check('admitted SDK alias resolves to the same physical header',lambda:equal(n.dep_paths(aliased,source=src,allowed_roots=[sdk]),sorted([src,header])))
        for label,body in [('wrong target',good.replace(b'owned-helper',b'foreign')),('no source',('owned-helper: '+str(header)+'\n').encode()),
            ('relative header',b'owned-helper: relative.h\n'),('duplicate header',('owned-helper: '+str(src)+' '+str(src)+'\n').encode()),
            ('variable',b'owned-helper: $(SDK)/h\n'),('comment',b'owned-helper: /h # comment\n'),('missing LF',good[:-1]),
            ('foreign header',('owned-helper: '+str(src)+' '+str(foreign/'value')+'\n').encode())]:
            check('dependency refusal '+label,lambda body=body:n.dep_paths(body,source=src,allowed_roots=[sdk]),True)
        fixture_root=root/'tool-model';fixture_root.mkdir();fixture=tool_fixture(fixture_root)
        original_snapshot=n.product.tool_snapshot
        def tool_snapshot(path):return original_snapshot(fixture.sample if path==Path('/usr/bin/sample') else path)
        with patch.dict(n.os.environ,fixture.environment,clear=True),patch.object(n.shutil,'which',lambda name,**kwargs:fixture.paths.get(name)),\
             patch.object(n.product,'tool_snapshot',tool_snapshot):
            tools=n.Toolchain(fixture.source)
            check('selected-tool data model verifies immutable files',tools.verify)
            check('qualified tool data cannot silently change',lambda:equal(tools.selected['compiler-clang']['sha256'],n.sha(fixture.compiler.read_bytes())))
            previous_make=fixture.paths['make'];fixture.paths['make']=str(executable(root/'new-make',b'new shadowing tool'))
            check('PATH redirection refuses even when the old selected tool survives',tools.verify,True)
            fixture.paths['make']=previous_make
            fake_sources=root/'helper-sources';fake_sources.mkdir()
            for name in ('query_identity','owned_fixture'):(fake_sources/(name+'.c')).write_text('modeled '+name+' source')
            calls=[]
            def compiler_data(directory,label,argv,*,cwd,environment,**kwargs):
                calls.append(dict(label=label,argv=list(argv),environment=dict(environment)))
                if label=='compiler-version':return dict(stdout=tools.record['version'].encode(),stderr=b'')
                if label=='compiler-resources':return dict(stdout=(str(fixture.resource)+'\n').encode(),stderr=b'')
                path=Path(argv[argv.index('-MF')+1]);source=next(Path(arg) for arg in argv if arg.endswith('.c'))
                path.write_text('owned-helper: '+str(source)+' '+str(fixture.sdk/'header.h')+' '+str(fixture.resource/'resource.h')+'\n')
                if '-o' in argv:
                    executable(Path(argv[argv.index('-o')+1]),bytes(mach.fixture()))
                return dict(stdout=b'',stderr=b'')
            command=current_command(compiler_data)
            with patch.object(n,'BASE',fake_sources),patch.object(n,'owned_command',_checked_owned(command)):
                helpers=n.build_helpers(fixture.source,tools,root/'built-model',observer=n.snapshots(list(fake_sources.glob('*.c'))),**helper_ledgers())
            class BuildProcess(models.legacy.SimulatedPopen):
                def __init__(self,argv,**kwargs):
                    super().__init__(argv,**kwargs)
                    if '--version' in argv:label='compiler-version'
                    elif '-print-resource-dir' in argv:label='compiler-resources'
                    else:
                        source_path=next(Path(arg) for arg in argv if arg.endswith('.c'))
                        label=source_path.stem.replace('_','-')+('-dependencies' if '-M' in argv else '-build')
                    value=compiler_data(root,label,argv,cwd=fixture.source.root,environment=kwargs['env'])
                    if value['stdout']:self.write('stdout',value['stdout'])
                    if value['stderr']:self.write('stderr',value['stderr'])
                    self.finish()
            with patch.object(n,'BASE',fake_sources),patch.object(n.capture.subprocess,'Popen',BuildProcess),\
                 patch.object(n.capture,'get_process_group',lambda pid:pid),\
                 patch.object(n.capture,'signal_group',lambda pid,sig:models.legacy.SimulatedPopen.instances[pid].kill()):
                real_capture=n.build_helpers(fixture.source,tools,root/'built-real-capture-model',
                                            observer=n.snapshots(list(fake_sources.glob('*.c'))),**helper_ledgers())
            labels=[]
            for manifest in sorted((root/'built-real-capture-model').glob('*/manifest.json')):
                labels.append(json.loads(manifest.read_bytes())['processes'][0]['label'])
            check('actual helper labels pass real owned-pump validation with modeled compiler',lambda:equal(set(labels),{
                'compiler-version','compiler-resources','query-identity-dependencies','query-identity-build',
                'owned-fixture-dependencies','owned-fixture-build'}))
            check('full real-pump build model creates both final helper records',lambda:equal(set(real_capture),{'query_identity','owned_fixture'}))
            check('both helper plans produce guarded synthetic Mach-O metadata',lambda:equal(set(helpers),{'query_identity','owned_fixture'}))
            check('all build plans use fixed architecture strict flags and dependency output',lambda:equal(
                all('-arch' in row['argv'] and row['argv'][row['argv'].index('-arch')+1]=='arm64' and '-Werror' in row['argv'] and '-MD' in row['argv'] for row in helpers.values()),True))
            check('build plans never pass inherited tokens',lambda:equal(all('GH_TOKEN' not in row['environment'] for row in calls),True))
            check('each helper retains complete source/SDK/resource dependency data',lambda:equal([len(row['dependencies']) for row in helpers.values()],[3,3]))
            for name,row in helpers.items():check('helper '+name+' target bytes match its retained hash',lambda row=row:equal(n.sha(Path(row['path']).read_bytes()),row['image']['sha256']))
            payload=dict(images={name:('model '+name).encode() for name in ('nanoc_c','nano_virt','nano_vm','nvm2c','nanoisa','nano_aot_runtime.o')},
                hosts={'modules/model/.nano-gen-'+str(k)+'/libmodel.dylib':('host'+str(k)).encode() for k in range(6)},
                generated_index=b'{"model":true}\n',source_tree=b'modeled source tree\n',bootstrap=dict(model_only=True),custody=dict(model_only=True))
            observer=n.snapshots([n.BASE/name for name in n.RUNTIME_FILES])
            retained=n.retain_inputs(fixture.source,tools,payload,helpers,observer,root/'retained-inputs',resource_raw=b'{"modeled_resource_admission":true}\n')
            check('all provider inputs and index remain separate retained roles',lambda:equal(
                len([name for name in retained['roles'] if name.startswith(('image:','host:'))]),12))
            check('retained selected compiler byte copy matches its admitted digest',lambda:equal(
                n.sha((Path(retained['root'])/retained['roles']['tool:compiler-clang']['path']).read_bytes()),tools.selected['compiler-clang']['sha256']))
            check('retained input file ledger verifies real bytes',retained['files'].verify)
            check('retained role document requires clean exact publication readback',lambda:n.publication.readback(
                retained['documents']['roles'],Path(retained['root'])/'roles.json',retained['storage']['roles']))
            original_header=(fixture.sdk/'header.h').read_bytes()
            def changed_header(directory,label,argv,*,cwd,environment,custody,seconds=60):
                value=command(directory,label,argv,cwd=cwd,environment=environment,custody=custody,seconds=seconds)
                if label=='query-identity-build':(fixture.sdk/'header.h').write_bytes(b'changed during build')
                return value
            with patch.object(n,'BASE',fake_sources),patch.object(n,'owned_command',_checked_owned(changed_header)):
                check('header changed between preprocessing and compile closure refuses',lambda:n.build_helpers(fixture.source,tools,root/'changed-header-model',observer=n.snapshots(list(fake_sources.glob('*.c'))),**helper_ledgers()),True)
            (fixture.sdk/'header.h').write_bytes(original_header)
            def changed_version(directory,label,argv,*,cwd,environment,custody,seconds=60):
                if label=='compiler-version':return modeled_command_result(directory,label,argv,cwd=cwd,environment=environment,custody=custody,seconds=seconds,stdout=b'foreign compiler version\n',stderr=b'')
                return command(directory,label,argv,cwd=cwd,environment=environment,custody=custody,seconds=seconds)
            with patch.object(n,'BASE',fake_sources),patch.object(n,'owned_command',_checked_owned(changed_version)):
                check('actual compiler version output mismatch blocks helper plans',lambda:n.build_helpers(fixture.source,tools,root/'wrong-version-model',observer=n.snapshots(list(fake_sources.glob('*.c'))),**helper_ledgers()),True)
            validate_current_adapters(fixture,tools,compiler_data,root)
            sdk_settings=fixture.sdk/'SDKSettings.json';sdk_settings.write_text('{"Version":"different"}')
            check('post-build SDK settings mutation refuses',tools.verify,True)
    canonical_job=dict(GITHUB_ACTIONS='true',GITHUB_REPOSITORY='jordanhubbard/nanolang',GITHUB_RUN_ID='1',GITHUB_RUN_ATTEMPT='1',GITHUB_JOB='synthetic_fixture',GITHUB_SHA='a'*40)
    with patch.dict(n.os.environ,canonical_job,clear=True),patch.object(n,'build_helpers') as build,patch.object(n.admission.platform,'system',return_value='Linux'):
        check('actual unadmitted local prepare refuses before any helper build',lambda:n.prepare(archive='/missing',metadata={},job={},output='/missing'),True)
        check('local refusal invokes no helper build',lambda:equal(build.call_count,0))
        try:n.prepare(archive='/missing',metadata={},job={},output='/missing')
        except BaseException as error:
            check('prepare exception retains stage and no-product state',lambda:equal(
                (error.native_preparation_custody['active_stage'],error.native_preparation_custody['restored'],
                 error.native_preparation_custody['product_attempted']),('source-admission',None,False)))
        else:raise RuntimeError('I accepted an unadmitted local native preparation.')
    with tempfile.TemporaryDirectory(prefix='native-prepare-failure-data-') as temporary:
        root=Path(temporary);output=root/'output';order=[]
        payload=dict(images={name:('model '+name).encode() for name in ('nanoc_c','nano_virt','nano_vm','nvm2c','nanoisa','nano_aot_runtime.o')},
                     hosts={'modules/model/'+str(k):b'host' for k in range(6)},generated_index=b'{}')
        def resources(root,output):(output/'admission.json').write_text('{"model_resource_only":true}\n')
        def provider(*args):order.append('provider');return payload
        source=SimpleNamespace(root=root,binding=SimpleNamespace(guard=SimpleNamespace(admission=resources)),
                               read_provider=provider)
        def toolchain(*args):order.append('toolchain');return SimpleNamespace()
        original_write=n.os.write
        def collision(fd,body):
            target=root/'bin/nano_virt'
            if not target.exists():target.write_bytes(b'foreign after intent')
            return original_write(fd,body)
        caught=None
        with patch.object(n.admission,'SourceAdmission',lambda *args:source),patch.object(n,'Toolchain',toolchain),\
             patch.object(n,'build_helpers') as build,patch.object(n.os,'write',collision):
            try:n.prepare(archive='/model',metadata={},job={},output=output)
            except OSError as error:caught=error
            else:raise RuntimeError('I accepted a mid-restore foreign collision.')
            check('mid-prepare failure blocks every helper build',lambda:equal(build.call_count,0))
        check('provider cohort validates before evaluating the selector',lambda:equal(order,['provider','toolchain']))
        intent=json.loads((output/'restore-intent.json').read_bytes())
        check('restore intent precedes all created-file records',lambda:equal((len(intent['plan']),intent['files']),(13,{})))
        custody=caught.native_preparation_custody
        check('mid-prepare failure reports exact active/completed stage',lambda:equal(
            (custody['active_stage'],custody['last_completed_stage']),('provider-restoration','toolchain-admission')))
        check('mid-prepare propagates partial and nested restore ownership',lambda:equal(
            (set(custody['restored']['files']),set(custody['nested_restoration']['files'])),
            ({'bin/nano_aot_runtime.o'},{'bin/nano_aot_runtime.o'})))
        check('mid-prepare preserves the colliding foreign bytes',lambda:equal((root/'bin/nano_virt').read_bytes(),b'foreign after intent'))
    # I execute only real pipe capture around MODELED Popen; no compiler process.
    old=models.p;models.p=n.capture
    try:
        for code in (0,1):
            with models.model(pump_type=n.owner.OwnedPump) as m:
                process_type=models.legacy.SimulatedPopen
                class Process(process_type):
                    def __init__(self,argv,**kwargs):
                        super().__init__(argv,**kwargs);self.write('stdout',b'modeled command\n');self.finish(code)
                directory=Path(m.root)/'command';directory.mkdir()
                def make(directory,**kwargs):m.pump.directory.rename(directory);m.pump.directory=Path(directory);return m.pump
                with patch.object(n.capture.subprocess,'Popen',Process),patch.object(n.owner,'OwnedPump',make):
                    try:
                        if code==0:
                            value=n.owned_command(directory,'command',['not-executed'],cwd=m.root,environment={},custody={})
                            check('owned preparatory capture retains exact stdout',lambda:equal(value['stdout'],b'modeled command\n'))
                        else:check('owned preparatory nonzero command refuses',lambda:n.owned_command(directory,'command',['not-executed'],cwd=m.root,environment={},custody={}),True)
                    finally:m.finalized=m.pump._owner_closed
        with models.model(pump_type=n.owner.OwnedPump) as m:
            executable_path=Path(m.root)/'owned_fixture';executable_path.write_bytes(b'unexecuted control fixture')
            processes={}
            old_cap=integration.cap;integration.cap=n.capture
            class FixtureProcess(integration.ThreadFreeProcess):
                def __init__(self,*args,**kwargs):
                    super().__init__(*args,**kwargs);processes[self.pid]=self
                def command(self,command):
                    super().command(command)
                    if command=='q':models.emit(m,m.pump.children['fixture'])
            def write_command(fd,body):
                proc=next(proc for proc in processes.values() if proc.stdin.fileno()==fd)
                count=os.write(fd,body);received=os.read(proc.input,count)
                equal(received,body);proc.command(received.decode());return count
            try:
                with patch.object(n.capture.subprocess,'Popen',FixtureProcess),patch.object(n.io,'write_pipe',write_command):
                    fixture=n.io.OwnedFixture(m.pump,'fixture',executable_path,kind='live',cwd=m.root,env={},observe_exit=True)
                    fixture.ready(n.capture.now_ns()+n.NS)
                    check('fixture opt-in stores independent exit registration before commands',lambda:equal(
                        (fixture.row['exit_notice_required'],fixture.row['exit_notice'].registration['outcome']=='registered',fixture.row['process'].poll_calls),(True,True,0)))
                    for command in 'gxrq':fixture.command(command,n.capture.now_ns()+n.NS)
                    manifest=m.pump.close();m.finalized=True
                    check('watched fixture protocol still binds finalized owner bytes',lambda:equal(fixture.bind_capture(manifest)['stdout_custody_checked'],True))
                    check('watched fixture retains native-notice model and later reap',lambda:equal(
                        (fixture.row['returncode'],fixture.row['terminal_ns']>=fixture.row['exit_notice'].notice_ns),(0,True)))
            finally:integration.cap=old_cap
    finally:models.p=old
    print(json.dumps(dict(kind='native_preparation_source_data_models',count=len(results),controls=results,
        native_tools_or_helpers_executed=False,C_preprocessing_executed=False,
        toolchain_and_build_positive_paths_modeled=True,native_live_control_executed=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
