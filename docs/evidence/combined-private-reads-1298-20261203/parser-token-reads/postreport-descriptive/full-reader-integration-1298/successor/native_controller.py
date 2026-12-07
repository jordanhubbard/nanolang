"""I prepare my future native controller; I expose no CLI or execution approval.

My source, tool, restore and build operations precede native fixture controls.
The standalone main, fixture matrix, fatal entry-point exit and ZIP reader must
still be assembled and reviewed before any hosted execution. I launch nothing
at import time. No local native build or preprocessing qualifies this source.
"""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import sys
import types

BASE=Path(__file__).resolve().parent


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


product=load('native_preparation_product','product_controller.py')
admission=load('native_preparation_admission','native_admission.py')
death_sampler=load('native_death_sampler','death_sampler.py')
forced_sampler=load('native_forced_sampler','forced_sampler.py')
sampler_policy=load('native_sampler_policy','sampler_policy.py')
held_writer=load('native_held_writer','held_writer.py')
dependency_words=load('native_dependency_words','helper_dependencies.py')
build_argv=load('native_helper_build_argv','helper_build_argv.py')
command_deadline=load('native_helper_command_deadline','helper_command_deadline.py')
capture_policy=load('native_helper_capture_policy','helper_capture_policy.py')
owner=product.ownership
io=owner.io
capture=io.capture
files=product.files
publication=owner.publication
require=admission.require
NS=1_000_000_000
MAX_FILE=1024*1024*1024
MAX_HELPER_DEPENDENCIES=512
MAX_RESOLUTION_RECEIPT=32*1024*1024
RUNTIME_FILES=('sampler_policy.py','helper_capture_policy.py','helper_command_deadline.py','helper_build_argv.py','helper_dependencies.py','held_writer.py','detached_identity.py','owned_held_writer.c','forced_sampler.py','sampler_custody.py','death_sampler.py','guard_commands.py','native_controller.py','native_admission.py','provider_binding.py','product_controller.py',
 'controller_owner.py','controller_io.py','process_pump.py','exit_notice.py','exit_window.py','phase_window.py',
 'identity.py','fixture_protocol.py','fixture_checks.py','sample_report.py','macho_image.py','sample_status.py',
 'observer_file.py','publication.py','verify-exit-origin-binding.py','query_identity.c','owned_fixture.c')


def sha(raw):return hashlib.sha256(raw).hexdigest()


def verified_bytes(name):
    """I read my admitted bundle; an unbound standalone caller must refuse."""
    try:
        reader=globals().get('_bundle_data')
        body=reader.verified_bytes(name)
        require(type(body) is bytes,'a missing or invalid verified bundle-data reader')
        return body
    except Exception:
        require(False,'a missing or invalid verified bundle-data reader')


def observer_paths():
    names=set(RUNTIME_FILES)|{'design.md','sample-identity-amendment.md','sample-identity-design-binding.json',
        'exit-origin-amendment.md','exit-origin-design-projection.json','exit-origin-design-binding.proposed.json',
        'design-with-exit-origin.proposed.md','exit-origin-design-binding.json','design-with-exit-origin.md',
        'sample-status-contract-binding.json','sample-status-contract.md','sample-status-clarifications.md',
        'alarm-control-contract-binding.json','alarm-control-contract.md',
        'control_source_inverse.py','control-integration-source-delta.json','control-integration-source-pins.json',
        'death-sampler.before-forced.py.txt','control-integration-before-native.py.txt','control-integration-plan.md','control-integration-clarifications.md','control-integration-review-fixes.md',
        'check_control_integration.py','check_control_report_data.py','check_native_live_control.py',
        'check_native_identity_controls.py','check_native_alarm_control.py','check_native_forced_control.py',
        'check_held_data.py','check_held_gates.py',
        'forced-sampler-contract-binding.json','forced-sampler-contract.md',
        'held-writer-contract-binding.json','held-writer-contract.md','held-writer-clarifications.md','held-writer-tick-clarification.md'}
    for name in ('sample-identity-design-binding.json','exit-origin-design-binding.json','sample-status-contract-binding.json','alarm-control-contract-binding.json','forced-sampler-contract-binding.json','held-writer-contract-binding.json'):
        value=json.loads(verified_bytes(name),object_pairs_hook=product.phase.unique_object)
        for key in ('approved_review','approved_invocation'):
            if key in value:
                file=value[key]
                require(type(file) is str and re.fullmatch(r'[A-Za-z0-9_.-]+',file) is not None,'an indirect contract custody filename')
                require(sha(verified_bytes(file))==value[key+'_sha256'],'changed approved contract custody')
                names.add(file)
        if name in ('sample-status-contract-binding.json','alarm-control-contract-binding.json','forced-sampler-contract-binding.json','held-writer-contract-binding.json'):names.update(value['files'])
    for name in names:
        require(re.fullmatch(r'[A-Za-z0-9_.-]+',name) is not None,'a nonlocal observer input')
    return [BASE/name for name in sorted(names)]


def local_path(root,relative):
    require(type(relative) is str and relative and not any(c in relative for c in '\0\n\r'),
            'invalid restore-path bytes')
    part=Path(relative)
    require(not part.is_absolute() and '..' not in part.parts and str(part)==relative and relative!='.',
            'a noncanonical restore path')
    root=Path(root)
    require(root.is_dir() and root==root.resolve(strict=True),'an indirect restore root')
    target=root/part
    for parent in reversed(target.parents):
        if parent==root or root in parent.parents:
            require(not parent.is_symlink() and (not parent.exists() or parent.is_dir()),
                    'an indirect or non-directory restore parent')
    return target


class RestoredFiles:
    """I create admitted files exclusively and retain partial failure custody.

    I never overwrite or remove a foreign/stale file. On failure I leave my own
    partial output for evidence; the caller must refuse and start no later phase.
    """
    def __init__(self,root,entries):
        self.root=Path(root);self.entries=[];self.records={};self.complete=False
        require(type(entries) is list and bool(entries),'an empty restore plan')
        seen=set()
        for item in entries:
            require(type(item) is tuple and len(item)==3,'a malformed restore entry')
            relative,body,mode=item
            target=local_path(self.root,relative)
            require(relative not in seen,'duplicate restore destinations');seen.add(relative)
            require(type(body) is bytes and 0<len(body)<=MAX_FILE and type(mode) is int and mode in (0o600,0o700),
                    'invalid restore bytes or mode')
            require(not os.path.lexists(target),'a foreign or stale restore destination')
            self.entries.append((relative,body,mode))

    def evidence(self):
        return dict(root=str(self.root),complete=self.complete,files=copy.deepcopy(self.records),
                    plan=[dict(path=name,bytes=len(body),sha256=sha(body),mode=mode) for name,body,mode in self.entries])

    def install(self):
        try:return self._install()
        except BaseException as error:
            error.native_restoration_custody=self.evidence()
            raise

    def _install(self):
        require(not self.records and not self.complete,'a repeated restore attempt')
        for relative,body,mode in self.entries:
            target=local_path(self.root,relative)
            target.parent.mkdir(parents=True,exist_ok=True)
            target=local_path(self.root,relative)
            descriptor=os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,mode)
            try:
                status=os.fstat(descriptor)
                row=dict(path=str(target),device=status.st_dev,inode=status.st_ino,expected_bytes=len(body),
                         expected_sha256=sha(body),mode=mode,complete=False)
                self.records[relative]=row
                os.fchmod(descriptor,mode)
                offset=0
                while offset<len(body):
                    wrote=os.write(descriptor,body[offset:offset+65536])
                    require(type(wrote) is int and 0<wrote<=min(65536,len(body)-offset),'an invalid restore write count')
                    offset+=wrote
                os.fsync(descriptor)
                row['written_bytes']=offset
            finally:files.close_descriptor(descriptor)
            raw,metadata=snapshot(target,len(body),executable=mode==0o700)
            require(raw==body and (metadata['device'],metadata['inode'])==(row['device'],row['inode']) and
                    metadata['links']==1 and stat.S_IMODE(metadata['mode'])==mode,'changed restored file custody')
            row.update(metadata=metadata,complete=True)
        self.complete=True
        return self.verify()

    def verify(self):
        require(self.complete and len(self.records)==len(self.entries),'incomplete provider restoration')
        for relative,body,mode in self.entries:
            target=local_path(self.root,relative);row=self.records[relative]
            raw,metadata=snapshot(target,len(body),executable=mode==0o700)
            require(raw==body and metadata==row['metadata'],'changed restored bytes, identity or permissions')
        return dict(kind='exclusive_restored_file_custody',complete=True,files=copy.deepcopy(self.records),
                    source_host_identity_only=True,native_execution_approved=False)


def provider_entries(payload):
    require(type(payload) is dict and type(payload.get('images')) is dict and type(payload.get('hosts')) is dict and set(payload['images'])=={'nanoc_c','nano_virt','nano_vm','nvm2c','nanoisa','nano_aot_runtime.o'}
            and len(payload['hosts'])==6,'an incomplete provider restore set')
    entries=[('bin/'+name,body,0o700) for name,body in sorted(payload['images'].items())]
    entries.extend((name,body,0o600) for name,body in sorted(payload['hosts'].items()))
    entries.append(('modules/index.json',payload['generated_index'],0o600))
    return entries


def dependency_resolution(raw,*,source,allowed_roots):
    """I retain the raw word and its single strict resolution for future receipts."""
    ok=False;value=None
    try:
        require(type(MAX_HELPER_DEPENDENCIES) is int and MAX_HELPER_DEPENDENCIES>0,
                'an invalid helper dependency bound')
        names=dependency_words.tokenize(raw)
        result=[];rows=[];source=Path(source)
        dependency_words.canonical_path(str(source))
        for name in names:
            dependency_words.raw_path(name)
            path=Path(name)
            require(path.is_absolute(),'a relative helper dependency')
            path=path.resolve(strict=True)
            canonical=str(path);dependency_words.canonical_path(canonical)
            require(path==source or any(root==path.parent or root in path.parents for root in allowed_roots),
                    'a helper header outside the selected SDK/resource closure')
            result.append(path);rows.append((name,canonical))
        require(source in result,'a dependency rule without its helper source')
        paths=sorted(set(result))
        require(len(paths)<=MAX_HELPER_DEPENDENCIES,'too many canonical helper dependencies')
        value=(paths,tuple(rows));ok=True
    except Exception:pass
    if not ok:raise dependency_words.DependencyRefusal('I refuse my helper dependency words.')
    return value


def dep_paths(raw,*,source,allowed_roots):
    """I preserve my Path-list API; my builder retains receipt rows through the core."""
    return dependency_resolution(raw,source=source,allowed_roots=allowed_roots)[0]


def helper_resolution_value(raw,rows,*,helper,stage,source,allowed_roots,dependencies):
    """I describe already observed resolutions; I never resolve a path here."""
    require(helper in ('query_identity','owned_fixture','owned_held_writer') and
            stage in ('preprocess','compile'),'an unknown helper resolution role')
    require(type(rows) is tuple and all(type(row) is tuple and len(row)==2 and
            all(type(value) is str for value in row) for row in rows),'invalid helper resolution rows')
    require(type(allowed_roots) is tuple and len(allowed_roots)==2,'invalid helper resolution roots')
    for path in (source,*allowed_roots):dependency_words.canonical_path(path)
    names=dependency_words.tokenize(raw)
    require(tuple(names)==tuple(row[0] for row in rows),'changed helper dependency words')
    canonical=[]
    for word,resolved in rows:
        dependency_words.raw_path(word);dependency_words.canonical_path(resolved)
        require(resolved==source or any(dependency_words.beneath(resolved,root) for root in allowed_roots),
                'a reported helper dependency outside its roots')
        canonical.append(resolved)
    require(type(dependencies) is tuple and len(dependencies)<=MAX_HELPER_DEPENDENCIES and
            dependencies==tuple(sorted(set(canonical))) and source in dependencies,
            'changed helper resolution dependency keys')
    return dict(kind='helper_dependency_resolution',version=1,stage=stage,helper=helper,
        raw_bytes=len(raw),raw_sha256=sha(raw),source=source,allowed_roots=list(allowed_roots),
        tokens=[dict(raw=word,resolved=resolved) for word,resolved in rows])


def publish_helper_resolution(raw,rows,*,helper,stage,source,allowed_roots,dependencies,output,
                              resolution_values,resolution_storage):
    """I retain the original value and attempted storage before publication."""
    require(type(resolution_values) is dict and type(resolution_storage) is dict and
            resolution_values is not resolution_storage,'invalid helper resolution ledgers')
    key=helper+':'+stage
    require(key not in resolution_values and key not in resolution_storage,'a duplicate helper resolution slot')
    value=helper_resolution_value(raw,rows,helper=helper,stage=stage,source=source,
        allowed_roots=allowed_roots,dependencies=dependencies)
    suffix='before' if stage=='preprocess' else 'after'
    path=Path(output)/(helper+'.'+suffix+'.resolution.json')
    storage={};resolution_values[key]=value;resolution_storage[key]=storage
    publication.publish(value,path,storage,limit=MAX_RESOLUTION_RECEIPT)
    publication.readback(value,path,storage,limit=MAX_RESOLUTION_RECEIPT)
    return copy.deepcopy(storage)


def snapshot(path,limit,*,executable=False):
    original=path;path=Path(path);resolved=path.resolve(strict=True)
    bundled=resolved.parent==BASE
    require(not bundled or path==resolved,'an aliased verified bundle snapshot')
    raw,metadata=files.snapshot(original,limit,executable=executable)
    if bundled:
        retained=verified_bytes(path.name)
        require(raw==retained,'changed verified bundle snapshot bytes')
        raw=retained
    return raw,metadata


def snapshots(paths):
    result={}
    for path in paths:
        _,metadata=snapshot(path,MAX_FILE)
        result[str(path)]=metadata
    return result


class Toolchain:
    def __init__(self,source):
        self.source=source;root=source.root
        filename='scripts/ci_select_capture_clang.py';raw=(root/filename).read_bytes()
        require(sha(raw)==source.sources[filename]['sha256'],'a changed qualified capture selector')
        selector=types.ModuleType('admitted_capture_selector')
        exec(compile(raw,'admitted-ci_select_capture_clang.py','exec',optimize=0),selector.__dict__)
        # I define no alternative pins and never call the selector's provisioning.
        record_path=root/'.test_output/retirement/capture-toolchain.json'
        record_raw,record_metadata=snapshot(record_path,1024*1024)
        record=json.loads(record_raw,object_pairs_hook=product.phase.unique_object)
        require(type(record) is dict and set(record)=={'developer_dir','sdk_root','sdk_version','sdk_resolved','sdk_settings_sha256','tools','wrappers','version'},
                'an unexpected selected toolchain record')
        require(record['developer_dir']==str(selector.DEVELOPER) and record['sdk_root']==str(selector.SDK) and
                record['sdk_version']==selector.SDK_VERSION and record['sdk_resolved']==str(selector.SDK.resolve(strict=True)),
                'a foreign qualified developer/SDK selection')
        environment=dict(os.environ)
        require(environment.get('DEVELOPER_DIR')==record['developer_dir'] and environment.get('SDKROOT')==record['sdk_root'],
                'an environment differing from the selected toolchain')
        require(type(record['tools']) is dict and type(record['wrappers']) is dict and type(record['version']) is str and
                record['version'].splitlines() and record['version'].splitlines()[0]=='Apple clang version 21.0.0 (clang-2100.4.1.1)' and
                set(record['tools'])==set(selector.PINS) and set(record['wrappers'])=={'cc','clang'},
                'a changed selected tool inventory')
        selected={}
        for name,pin in selector.PINS.items():
            row=record['tools'][name];path=(selector.DEVELOPER/'Toolchains/XcodeDefault.xctoolchain/usr/bin'/name).resolve(strict=True)
            require(set(row)=={'path','sha256'} and row==dict(path=str(path),sha256=pin),'changed capture tool pins')
            metadata=product.tool_snapshot(path);require(metadata['sha256']==pin,'changed qualified tool bytes')
            selected['compiler-'+name]=metadata
        self.compiler=Path(record['tools']['clang']['path'])
        for name,row in record['wrappers'].items():
            path=root/'.test_output/retirement/selected-tools'/name
            require(set(row)=={'path','sha256'} and row['path']==str(path),'a foreign selected compiler wrapper')
            expected=selector.wrapper_source(self.compiler).encode()
            raw,metadata=snapshot(path,len(expected),executable=True)
            require(raw==expected and sha(raw)==row['sha256'],'changed compiler wrapper bytes')
            selected['wrapper-'+name]=metadata
        for name in ('cc','make','python3','as','ld'):
            actual=shutil.which(name,path=environment.get('PATH',''))
            require(actual is not None,'a missing selected tool '+name)
            if name=='cc':require(actual==record['wrappers']['cc']['path'],'an unqualified PATH compiler')
            selected['path-'+name]=product.tool_snapshot(Path(actual).resolve(strict=True))
        require(environment.get('CC') in (None,'cc',record['wrappers']['cc']['path']),'an unqualified CC override')
        selected['python-controller']=product.tool_snapshot(Path(sys.executable).resolve(strict=True))
        selected['sample']=product.tool_snapshot(Path('/usr/bin/sample'))
        # I retain the driver's actual sibling linker as well as PATH's shim.
        self.linker=(self.compiler.parent/'ld').resolve(strict=True)
        selected['compiler-ld']=product.tool_snapshot(self.linker)
        settings=Path(record['sdk_resolved'])/'SDKSettings.json'
        settings_raw,settings_metadata=snapshot(settings,1024*1024)
        require(sha(settings_raw)==record['sdk_settings_sha256'] and
                json.loads(settings_raw)['Version']==selector.SDK_VERSION,'changed selected SDK settings')
        selected['sdk-settings']=settings_metadata
        self.record,self.record_path,self.record_metadata=record,record_path,record_metadata
        self.selected=selected;self.sdk=Path(record['sdk_resolved']);self.environment=environment
        self.developer=Path(record['developer_dir']).resolve(strict=True)
        self.resource=None

    def verify(self):
        self.source.unchanged()
        require(Path(self.record['sdk_root']).resolve(strict=True)==self.sdk and
                Path(self.record['developer_dir']).resolve(strict=True)==self.developer,'changed selected developer/SDK alias')
        for name in ('cc','make','python3','as','ld'):
            actual=shutil.which(name,path=os.environ.get('PATH',''))
            require(actual is not None and str(Path(actual).resolve(strict=True))==self.selected['path-'+name]['path'],
                    'changed PATH tool selection')
            if name=='cc':require(actual==self.record['wrappers']['cc']['path'],'changed PATH compiler wrapper')
        _,record_metadata=snapshot(self.record_path,1024*1024)
        require(record_metadata==self.record_metadata,'changed selected-toolchain record custody')
        for row in self.selected.values():
            _,metadata=snapshot(row['path'],MAX_FILE)
            require(metadata==row,'changed selected tool/SDK bytes or identity')
        return dict(kind='native_selected_tools_and_SDK_custody',tools=copy.deepcopy(self.selected),
                    record=copy.deepcopy(self.record),complete_executed_host_closure=False,native_execution_approved=False)


def command_environment(toolchain):
    env={name:toolchain.environment[name] for name in ('PATH','SDKROOT','DEVELOPER_DIR','LANG','LC_ALL') if name in toolchain.environment}
    require(all(type(value) is str and '\0' not in value for value in env.values()),'an invalid helper command environment')
    return env


def command_environment_digest(environment):
    require(type(environment) is dict and set(environment)<=set(('PATH','SDKROOT','DEVELOPER_DIR','LANG','LC_ALL')) and
        all(type(value) is str and '\0' not in value for value in environment.values()),'an invalid passed helper environment')
    return sha(json.dumps(environment,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode())


def command_environment_sha(toolchain):
    return command_environment_digest(command_environment(toolchain))


def stream_snapshot(path):
    """I retain bounded regular stream bytes, including an empty stream."""
    descriptor=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
    try:
        before=files.identity(os.fstat(descriptor))
        require(stat.S_ISREG(before['mode']) and 0<=before['size']<=capture_policy.MAX_STREAM,'an invalid captured stream')
        chunks=[];left=before['size']+1
        while left:
            chunk=os.read(descriptor,min(left,65536))
            if not chunk:break
            chunks.append(chunk);left-=len(chunk)
        raw=b''.join(chunks)
        require(len(raw)==before['size'] and files.identity(os.fstat(descriptor))==before,'changed captured stream bytes or metadata')
        return raw,dict(before,path=str(path),sha256=sha(raw))
    finally:files.close_descriptor(descriptor)


def publication_failure_metadata(storage):
    """I export bounded publication facts without raw error messages or values."""
    if type(storage) is not dict:return None
    result={};omitted=False
    for key in ('path','published','temporary_path','temporary_removed','nlink','bytes','sha256','device','inode'):
        value=storage.get(key)
        if value is None or type(value) is bool or (type(value) is int and -(2**127)<=value<2**127) or (type(value) is str and len(value)<=8192):result[key]=value
        else:result[key]=None;omitted=True
    result.update(error_present=storage.get('error') is not None,temporary_cleanup_failed=storage.get('temporary_cleanup_error') is not None,
        post_publication_stat_failed=storage.get('post_publication_stat_error') is not None,metadata_fields_omitted=omitted)
    return result


def construction_failure_metadata(value):
    """I project provided owner-construction facts without restoration messages."""
    if type(value) is not dict:return None
    result={}
    for key in ('cancellation_signals_deferred','interrupted','first_signal','first_signal_monotonic_ns','signal_clock_failure','signal_count','finalization_complete','native_ownership_controls_not_checked'):
        item=value.get(key)
        if item is None or type(item) is bool or (type(item) is int and -(2**127)<=item<2**127):result[key]=item
    errors=value.get('handler_restoration_errors')
    result['restoration_error_count']=len(errors) if type(errors) is list and len(errors)<=128 else None
    dispositions=value.get('initial_dispositions')
    result['initial_dispositions']=(dict(dispositions) if type(dispositions) is dict and len(dispositions)<=128 and
        all(type(key) is str and key.isascii() and key.isdecimal() and len(key)<=3 and type(item) is str and
            item in ('SIG_DFL','SIG_IGN_restored_by_Popen','default_int_handler') for key,item in dispositions.items()) else None)
    mask=value.get('initial_mask')
    result['initial_mask']=list(mask) if type(mask) is list and len(mask)<=128 and all(type(item) is int and 0<item<=128 for item in mask) else None
    return result


def bounded_command_failure_text(value):
    return value if type(value) is str and len(value)<=8192 else None


def command_failure_custody(command_attempts,command_storage,resource_attempts,resource_storage):
    commands={};resources={}
    for key in capture_policy.COMMAND_KEYS:
        if key not in command_attempts:continue
        attempt=command_attempts[key];owned=attempt.get('owner',{})
        commands[key]=dict(stage=bounded_command_failure_text(attempt.get('stage')),directory=bounded_command_failure_text(attempt.get('directory')),
            directory_metadata_omitted=bounded_command_failure_text(attempt.get('directory')) is None,owner_stage=bounded_command_failure_text(owned.get('stage')),
            owner_finalized=owned.get('owner_finalized') is True,owner_construction_failed=owned.get('construction_failed') is True,
            construction_metadata_present=owned.get('construction_metadata_present') is True,
            construction_metadata=construction_failure_metadata(owned.get('construction_metadata')),
            owner_metadata_failed=owned.get('metadata_failed') is True,
            owner_manifest_storage=publication_failure_metadata(owned.get('owner_manifest_storage')),
            receipt_storage=publication_failure_metadata(command_storage.get(key)))
    for group,_ in capture_policy.GROUPS:
        if group in resource_attempts:resources[group]=dict(stage=bounded_command_failure_text(resource_attempts[group].get('stage')),receipt_storage=publication_failure_metadata(resource_storage.get(group)))
    return dict(commands=commands,resources=resources,command_attempted_keys=sorted(commands),
        command_receipt_attempted_keys=sorted(key for key in capture_policy.COMMAND_KEYS if key in command_storage),
        command_receipt_published_keys=sorted(key for key in capture_policy.COMMAND_KEYS if type(command_storage.get(key)) is dict and command_storage[key].get('published') is True),
        owner_manifest_published_keys=sorted(key for key,slot in commands.items() if type(slot['owner_manifest_storage']) is dict and slot['owner_manifest_storage'].get('published') is True),
        resource_attempted_keys=sorted(resources),resource_receipt_attempted_keys=sorted(group for group,_ in capture_policy.GROUPS if group in resource_storage),
        resource_receipt_published_keys=sorted(group for group,_ in capture_policy.GROUPS if type(resource_storage.get(group)) is dict and resource_storage[group].get('published') is True))


def safe_command_failure_custody(command_attempts,command_storage,resource_attempts,resource_storage):
    """I preserve the already active preparation error across this projection."""
    try:
        value=command_failure_custody(command_attempts,command_storage,resource_attempts,resource_storage)
        require(type(value) is dict,'an invalid command failure projection')
        value['projection_failed']=False
        return value
    except BaseException:return dict(projection_failed=True)


def completed_capture_reference(value,limit):
    keys=('path','published','error','temporary_path','temporary_removed','nlink','bytes','sha256','device','inode')
    require(type(value) is dict and set(value)==set(keys),'an incomplete completed capture reference')
    require(value['published'] is True and value['error'] is None and value['temporary_removed'] is True and
        type(value['nlink']) is int and value['nlink']==1,'an unclean completed capture reference')
    require(type(limit) is int and 0<limit<=capture_policy.MAX_MANIFEST and type(value['bytes']) is int and 0<value['bytes']<=limit and
        all(type(value[name]) is int and 0<=value[name]<(1<<127) for name in ('device','inode')) and value['inode']>0,
        'invalid completed capture reference numbers')
    require(all(type(value[name]) is str and 0<len(value[name])<=4096 for name in ('path','temporary_path')) and
        type(value['sha256']) is str and re.fullmatch(r'[0-9a-f]{64}',value['sha256']) is not None,
        'invalid completed capture reference text')

    for name in ('path','temporary_path'):dependency_words.canonical_path(value[name])
    prefix=value['path'].rpartition('/')[0]+'/.owned-capture-'
    require(value['temporary_path'].startswith(prefix) and
        re.fullmatch(r'[A-Za-z0-9_-]{1,200}',value['temporary_path'][len(prefix):]) is not None,
        'an invalid completed capture temporary path')


def completed_command_entries(command_values,command_storage,command_attempts,resource_values,resource_storage,resource_attempts):
    observations=('observer_before','tools_before','observer_after','tools_after')
    for key in capture_policy.COMMAND_KEYS:
        entry=command_values[key];attempt=command_attempts[key]
        require(type(entry) is dict and set(entry)==set((*observations,'outcome','receipt')) and
            type(attempt) is dict and set(attempt)=={'stage','directory','owner'} and attempt['stage']=='complete',
            'incomplete completed command entries')
        outcome=entry['outcome'];owned=attempt['owner'];value=entry['receipt']
        require(type(outcome) is dict and set(outcome)=={'stdout','stderr','manifest','storage','wait_completion'} and
            type(owned) is dict and set(owned)=={'stage','owner_finalized','owner_manifest_storage'} and
            owned['stage']=='returned' and owned['owner_finalized'] is True,'incomplete completed command outcome')
        require(type(value) is dict and all(value.get(name) is entry[name] for name in observations) and
            owned['owner_manifest_storage'] is outcome['storage'] and value['owner_manifest']==outcome['storage'],
            'changed original completed command objects')
        wait=outcome['wait_completion']
        require(type(wait) is tuple and len(wait)==2 and all(type(stamp) is int for stamp in wait) and
            value['wait_completion']==dict(deadline_ns=wait[0],completion_ns=wait[1]),'changed completed wait observations')
        completed_capture_reference(outcome['storage'],capture_policy.MAX_MANIFEST)
        completed_capture_reference(command_storage[key],capture_policy.MAX_COMMAND_RECEIPT)
    for group,_ in capture_policy.GROUPS:
        entry=resource_values[group];attempt=resource_attempts[group]
        require(type(entry) is dict and set(entry)=={'raw_stdout','raw_decoded','receipt'} and type(attempt) is dict and
            set(attempt)=={'stage'} and attempt['stage']=='complete','incomplete completed resource entries')
        completed_capture_reference(resource_storage[group],capture_policy.MAX_RESOURCE_RECEIPT)


def helper_commands_public(toolchain,command_values,command_storage,command_attempts,resource_values,resource_storage,resource_attempts):
    maps=(command_values,command_storage,command_attempts,resource_values,resource_storage,resource_attempts)
    require(all(type(value) is dict for value in maps) and len({id(value) for value in maps})==6,'invalid helper command ledgers')
    keys=set(capture_policy.COMMAND_KEYS);groups={group for group,_ in capture_policy.GROUPS}
    require(all(set(value)==keys for value in maps[:3]) and all(set(value)==groups for value in maps[3:]),'incomplete helper command custody')
    require(all(command_attempts[key].get('stage')=='complete' for key in keys) and all(resource_attempts[group].get('stage')=='complete' for group in groups),'incomplete helper command outcomes')
    completed_command_entries(command_values,command_storage,command_attempts,resource_values,resource_storage,resource_attempts)
    environment_digest=command_environment_sha(toolchain)
    require(all(command_values[key]['receipt']['environment_sha256']==environment_digest for key in keys),'different original helper command environments')
    return dict(environment_sha256=environment_digest,commands=copy.deepcopy(command_storage),resources=copy.deepcopy(resource_storage))


def owned_command(directory,label,argv,*,cwd,environment,custody,seconds=60):
    """I retain caller-owned attempt metadata even when no result returns."""
    require(type(seconds) is int and 0<seconds<=60,'an invalid preparatory command deadline')
    require(type(custody) is dict and not custody,'a reused preparatory owner custody slot')
    custody.update(stage='constructing-owner',owner_finalized=False,owner_manifest_storage=None)
    try:pump=owner.OwnedPump(Path(directory)/'capture',memory_limit=capture_policy.MAX_STREAM)
    except BaseException as error:
        custody.update(construction_failed=True,construction_metadata_present=hasattr(error,'controller_owner_failure'),
            construction_metadata=getattr(error,'controller_owner_failure',None))
        raise
    row=None;primary=None;manifest=None;completion=None
    try:
        custody['stage']='capturing'
        row=pump.spawn(label,argv,cwd=cwd,env=environment,stdin_pipe=False,start_new_session=True,observe_exit=False,reap_after_finalizers=False,
            retention_limits=dict(stdout=capture_policy.MAX_STREAM,stderr=capture_policy.MAX_STREAM))
        require(pump.wait_until(label,row['spawn_start_ns']+seconds*NS),'an expired preparatory command')
        require(pump.capture_complete(label) and row['returncode']==0 and not row['callback_errors'],'a failed preparatory command')
        completion=command_deadline.verify(row['spawn_start_ns'],row['spawn_returned_ns'],row['terminal_ns'],
            row['channels']['stdout']['eof_processing_complete_ns'],row['channels']['stderr']['eof_processing_complete_ns'],seconds)
    except BaseException as error:primary=error
    packet=dict(manifest_path=str(Path(directory)/'manifest.json'),forensic_path=str(Path(directory)/'forensic.json'))
    custody['stage']='finalizing-owner'
    try:manifest=product.finish_owned(pump,None,packet)
    except BaseException as error:
        if primary is None or not isinstance(error,Exception):primary=error
    try:custody.update(owner_finalized=pump._owner_closed,owner_manifest_storage=pump.final_manifest_storage)
    except BaseException as error:
        custody['metadata_failed']=True
        if primary is None or not isinstance(error,Exception):primary=error
    if not pump._owner_closed:primary=owner.UnclosedOwnership(pump,primary)
    elif pump._pending_signal is not None:primary=owner.ControllerInterrupted(pump._pending_signal,manifest=pump.final_manifest)
    if primary is not None:
        primary.preparation_packet=packet
        raise primary
    custody['stage']='checking-capture'
    require(not any(packet.get(name+'_error_count',0) for name in ('clock','cleanup','drain','finalization','publication')),'recorded preparatory cleanup/finalization errors')
    require(type(manifest) is dict and type(manifest.get('processes')) is list and len(manifest['processes'])==1,'an invalid preparatory owner manifest')
    ticks=manifest['ticks'];require(type(ticks) is list and 2<=len(ticks)<=capture_policy.MAX_TICKS and len(ticks)%2==0,'an excessive or partial preparatory tick journal')
    require(all(proc['capture_complete'] and not proc['forced_actions'] and not proc['callback_errors'] for proc in manifest['processes']),'unclean preparatory owner capture')
    storage=custody['owner_manifest_storage']
    require(type(storage) is dict and type(storage.get('bytes')) is int and 0<storage['bytes']<=capture_policy.MAX_MANIFEST,'an oversized preparatory owner manifest')
    proc=manifest['processes'][0]
    require(proc['label']==label and proc['argv']==list(argv) and proc['cwd']==str(cwd),'changed preparatory command identity')
    require(command_deadline.verify(proc['spawn_start_ns'],proc['spawn_returned_ns'],proc['terminal_ns'],
        proc['channels']['stdout']['eof_processing_complete_ns'],proc['channels']['stderr']['eof_processing_complete_ns'],seconds)==completion,'changed preparatory completion observations')
    streams={}
    for name in ('stdout','stderr'):
        raw=bytes(row['buffers'][name]);file=proc['files'][name]
        require(len(raw)==row['channels'][name]['total_bytes']==file['bytes'] and len(raw)<=capture_policy.MAX_STREAM and
            file['sha256']==sha(raw) and file['path']==str(Path(directory)/'capture'/(label+'.'+name)),'changed or oversized preparatory stream custody')
        streams[name]=raw
    io.check_owner_manifest(pump,manifest,require_published=True)
    publication.readback(manifest,Path(directory)/'manifest.json',storage,limit=capture_policy.MAX_MANIFEST)
    owner.verify_owner_boundary()
    custody['stage']='returned'
    return dict(stdout=streams['stdout'],stderr=streams['stderr'],manifest=manifest,storage=storage,wait_completion=completion)


def _build_helpers_for(source,toolchain,output,*,observer,names,resolution_values,resolution_storage,command_values,command_storage,command_attempts,resource_values,resource_storage,resource_attempts):
    """I call no compiler until the future whole-controller entry point admits it."""
    require(names in (('query_identity','owned_fixture'),('owned_held_writer',)),'an unknown native helper plan')
    require(type(resolution_values) is dict and type(resolution_storage) is dict and
            resolution_values is not resolution_storage,'invalid helper resolution ledgers')
    maps=(resolution_values,resolution_storage,command_values,command_storage,command_attempts,resource_values,resource_storage,resource_attempts)
    require(all(type(value) is dict for value in maps) and len({id(value) for value in maps})==8,'invalid helper command ledgers')
    group='held-helper' if names==('owned_held_writer',) else 'helpers'
    output=Path(output);output.mkdir(mode=0o700,exist_ok=False)
    env=command_environment(toolchain)
    environment_digest=command_environment_digest(env)
    require(type(observer) is dict and bool(observer),'missing reviewed observer source custody')
    def command(name,argv):
        key=group+':'+name
        require(key in capture_policy.COMMAND_KEYS and key not in command_values and key not in command_storage and key not in command_attempts,'a duplicate or foreign helper command')
        directory=output/name;entry={};attempt=dict(stage='observer-before',directory=str(directory),owner={})
        command_values[key]=entry;command_attempts[key]=attempt
        require(command_environment_sha(toolchain)==environment_digest,'changed original helper command environment')
        entry['observer_before']=snapshots([Path(path) for path in observer])
        require(entry['observer_before']==observer,'changed observer source before native preparation command')
        attempt['stage']='tools-before';entry['tools_before']=toolchain.verify()
        directory.mkdir(mode=0o700);label=name.replace('_','-')
        require(re.fullmatch(r'[a-z0-9][a-z0-9-]{0,79}',label) is not None,'an invalid preparation command label')
        require(command_environment_digest(env)==environment_digest,'changed passed helper environment before capture')
        attempt['stage']='owned-command'
        result=owned_command(directory,label,argv,cwd=source.root,environment=env,custody=attempt['owner'],seconds=60)
        entry['outcome']=result;attempt['stage']='observer-after'
        require(command_environment_digest(env)==environment_digest,'changed passed helper environment during capture')
        entry['observer_after']=snapshots([Path(path) for path in observer])
        require(entry['observer_after']==observer,'changed observer source during native preparation command')
        attempt['stage']='tools-after';entry['tools_after']=toolchain.verify()
        require(command_environment_sha(toolchain)==environment_digest,'changed helper command environment during capture')
        proc=result['manifest']['processes'][0]
        value=dict(kind='preparatory_command_capture',version=1,key=key,argv=list(argv),cwd=str(source.root),
            environment_sha256=environment_digest,declared_spawn_policy=dict(stdin_pipe=False,start_new_session=True,observe_exit=False,reap_after_finalizers=False,close_fds=True,restore_signals=True),
            wait_completion=dict(deadline_ns=result['wait_completion'][0],completion_ns=result['wait_completion'][1]),
            owner_manifest=copy.deepcopy(result['storage']),stdout=copy.deepcopy(proc['files']['stdout']),stderr=copy.deepcopy(proc['files']['stderr']),
            observer_before=entry['observer_before'],observer_after=entry['observer_after'],tools_before=entry['tools_before'],tools_after=entry['tools_after'],caller_returned=True)
        entry['receipt']=value;command_storage[key]={};attempt['stage']='publishing-receipt'
        publication.publish(value,directory/'command.json',command_storage[key],limit=capture_policy.MAX_COMMAND_RECEIPT)
        publication.readback(value,directory/'command.json',command_storage[key],limit=capture_policy.MAX_COMMAND_RECEIPT)
        attempt['stage']='complete'
        return result
    version=command('compiler-version',[str(toolchain.compiler),'--version'])
    require(version['stdout']==toolchain.record['version'].encode(),'a changed actual compiler version report')
    resources=command('compiler-resources',[str(toolchain.compiler),'-print-resource-dir'])
    require(group not in resource_values and group not in resource_storage and group not in resource_attempts,'a duplicate compiler resource slot')
    raw=resources['stdout'];resource_values[group]=dict(raw_stdout=raw);resource_attempts[group]=dict(stage='decoding-resource')
    require(raw.endswith(b'\n') and raw.count(b'\n')==1,'an ambiguous compiler resource directory')
    decoded=raw[:-1].decode('utf-8');dependency_words.raw_path(decoded)
    resource_values[group]['raw_decoded']=decoded;resource_attempts[group]['stage']='resolving-resource'
    resource=Path(decoded).resolve(strict=True)
    require(toolchain.compiler.parent.parent/'lib/clang' in resource.parents,'a foreign compiler resource directory')
    dependency_words.canonical_path(str(resource));dependency_words.canonical_path(str(toolchain.sdk))
    require(str(toolchain.sdk)==toolchain.record['sdk_resolved'],'changed helper SDK resolution')
    toolchain.resource=resource
    resource_value=dict(kind='compiler_resource_resolution',version=1,group=group,command_key=group+':compiler-resources',
        command_receipt_sha256=command_storage[group+':compiler-resources']['sha256'],raw_bytes=len(raw),raw_sha256=sha(raw),raw_decoded=decoded,
        canonical_resource=str(resource),compiler_resource_parent=str(toolchain.compiler.parent.parent/'lib/clang'))
    resource_values[group]['receipt']=resource_value;resource_storage[group]={};resource_attempts[group]['stage']='publishing-resource'
    publication.publish(resource_value,output/'compiler-resource-resolution.json',resource_storage[group],limit=capture_policy.MAX_RESOURCE_RECEIPT)
    publication.readback(resource_value,output/'compiler-resource-resolution.json',resource_storage[group],limit=capture_policy.MAX_RESOURCE_RECEIPT)
    resource_attempts[group]['stage']='complete'
    result={}
    for name in names:
        path=(BASE/(name+'.c')).resolve(strict=True);before_source=snapshot(path,1024*1024)[1]
        target=output/name;before_dep=output/(name+'.before.d');after_dep=output/(name+'.after.d')
        require(not any(os.path.lexists(p) for p in (target,before_dep,after_dep)),'stale helper build outputs')
        command(name+'-dependencies',build_argv.dependency_argv(compiler=str(toolchain.compiler),source=str(path),
            sdk=str(toolchain.sdk),resource=str(resource),depfile=str(before_dep)))
        before_raw=snapshot(before_dep,8*1024*1024)[0]
        dependencies,before_rows=dependency_resolution(before_raw,source=path,allowed_roots=[toolchain.sdk,resource])
        before_ref=publish_helper_resolution(before_raw,before_rows,helper=name,stage='preprocess',
            source=str(path),allowed_roots=(str(toolchain.sdk),str(resource)),
            dependencies=tuple(sorted(map(str,dependencies))),output=output,
            resolution_values=resolution_values,resolution_storage=resolution_storage)
        before=snapshots(dependencies)
        argv=build_argv.compile_argv(helper=name,compiler=str(toolchain.compiler),source=str(path),
            sdk=str(toolchain.sdk),resource=str(resource),linker=str(toolchain.linker),output=str(target),depfile=str(after_dep))
        command(name+'-build',argv)
        after_raw=snapshot(after_dep,8*1024*1024)[0]
        after_paths,after_rows=dependency_resolution(after_raw,source=path,allowed_roots=[toolchain.sdk,resource])
        after_ref=publish_helper_resolution(after_raw,after_rows,helper=name,stage='compile',
            source=str(path),allowed_roots=(str(toolchain.sdk),str(resource)),
            dependencies=tuple(sorted(map(str,after_paths))),output=output,
            resolution_values=resolution_values,resolution_storage=resolution_storage)
        require(after_paths==dependencies and snapshots(after_paths)==before,'changed helper header/source closure')
        require(snapshot(path,1024*1024)[1]==before_source,'changed helper source while building')
        image,metadata=snapshot(target,capture_policy.MAX_HELPER_IMAGE,executable=True)
        product.reports.macho.image_metadata(image)
        result[name]=dict(path=str(target),image=metadata,source=before_source,dependencies=before,
                          preprocess_dep_sha256=sha(before_raw),compile_dep_sha256=sha(after_raw),argv=argv,
                          compiler_resource_root=str(resource),dependency_resolution=dict(preprocess=before_ref,compile=after_ref))
        toolchain.verify()
    return result


def build_helpers(source,toolchain,output,*,observer,resolution_values,resolution_storage,command_values,command_storage,command_attempts,resource_values,resource_storage,resource_attempts):
    return _build_helpers_for(source,toolchain,output,observer=observer,names=('query_identity','owned_fixture'),
        resolution_values=resolution_values,resolution_storage=resolution_storage,command_values=command_values,command_storage=command_storage,command_attempts=command_attempts,resource_values=resource_values,resource_storage=resource_storage,resource_attempts=resource_attempts)


def build_held_writer(source,toolchain,output,*,observer,resolution_values,resolution_storage,command_values,command_storage,command_attempts,resource_values,resource_storage,resource_attempts):
    return _build_helpers_for(source,toolchain,output,observer=observer,names=('owned_held_writer',),
        resolution_values=resolution_values,resolution_storage=resolution_storage,command_values=command_values,command_storage=command_storage,command_attempts=command_attempts,resource_values=resource_values,resource_storage=resource_storage,resource_attempts=resource_attempts)


def retain_inputs(source,toolchain,payload,helpers,observer,output,*,resource_raw):
    """I keep byte copies for the future independent artifact reader."""
    output=Path(output);output.mkdir(mode=0o700,exist_ok=False)
    entries=[];roles={}
    def add(role,path,body):
        require(role not in roles,'duplicate retained input roles')
        roles[role]=dict(path=path,sha256=sha(body),bytes=len(body))
        entries.append((path,body,0o600))
    for name,body in sorted(payload['images'].items()):add('image:'+name,'images/'+name,body)
    for number,(name,body) in enumerate(sorted(payload['hosts'].items())):add('host:'+name,'hosts/'+str(number),body)
    add('generated-index','generated-index.json',payload['generated_index'])
    add('provider-source-tree','provider-source-tree.txt',payload['source_tree'])
    add('resource-admission','resource-admission.original.json',resource_raw)
    seen={}
    for name,row in sorted(toolchain.selected.items()):
        raw,current=snapshot(row['path'],MAX_FILE)
        require(current==row,'changed tool bytes while retaining input custody')
        path='tools/'+row['sha256']
        if path not in seen:add('tool:'+name,path,raw);seen[path]=roles['tool:'+name]
        else:roles['tool:'+name]=dict(seen[path])
    for row in helpers.values():
        for path,expected in row['dependencies'].items():
            raw,current=snapshot(path,MAX_FILE)
            require(current==expected,'changed dependency while retaining helper inputs')
            target='dependencies/'+current['sha256']
            if target not in seen:add('dependency:'+path,target,raw);seen[target]=roles['dependency:'+path]
            else:roles['dependency:'+path]=dict(seen[target])
    for filename,expected in sorted(observer.items()):
        path=Path(filename);name=path.name;raw,current=snapshot(path,MAX_FILE)
        require(current==expected,'changed observer source/data while retaining input custody')
        add('observer:'+name,'observer/'+name,raw)
    retained=RestoredFiles(output,entries);retained.install()
    documents=dict(roles=roles,bootstrap=payload['bootstrap'],provider_custody=payload['custody'],
                   selected_toolchain=toolchain.record,source_custody=source.evidence())
    storage={}
    for name,value in documents.items():
        path=output/(name+'.json');record={}
        publication.publish(value,path,record);publication.readback(value,path,record)
        storage[name]=record
    return dict(files=retained,roles=roles,documents=documents,storage=storage,root=str(output))


def prepare(*,archive,metadata,job,output):
    """I prepare the exact provider and helpers; native-control admission is separate.

    I have no caller/CLI yet. Whole-controller review must precede any use of
    this positive native path. I never launch the original product here.
    """
    completed=None;active='source-admission';restored=None
    helper_resolution_values={};helper_resolution_storage={}
    command_values={};command_storage={};command_attempts={};resource_values={};resource_storage={};resource_attempts={}
    try:
        active='source-admission'
        source=admission.SourceAdmission(admission.ROOT,dict(os.environ))
        product.reports._contract();product.exit_binding.verify();product.status.verify_binding()
        observer=snapshots(observer_paths())
        output=Path(output);relative=str(output.relative_to(source.root));local_path(source.root,relative)
        require(not os.path.lexists(output),'a reused native preparation directory')
        completed='source-admission';active='resource-admission'
        output.mkdir(parents=True,mode=0o700)
        source.binding.guard.admission(source.root,output)
        admission_raw,admission_metadata=snapshot(output/'admission.json',1024*1024)
        completed='resource-admission';active='provider-admission'
        payload=source.read_provider(archive,metadata,job)
        completed='provider-admission';active='toolchain-admission'
        toolchain=Toolchain(source)
        completed='toolchain-admission';active='provider-restoration'
        restored=RestoredFiles(source.root,provider_entries(payload))
        restore_intent={};publication.publish(restored.evidence(),output/'restore-intent.json',restore_intent)
        publication.readback(restored.evidence(),output/'restore-intent.json',restore_intent)
        restored.install()
        source.unchanged();toolchain.verify()
        completed='provider-restoration';active='helper-build'
        helpers=build_helpers(source,toolchain,output/'helpers',observer=observer,
            resolution_values=helper_resolution_values,resolution_storage=helper_resolution_storage,command_values=command_values,command_storage=command_storage,command_attempts=command_attempts,resource_values=resource_values,resource_storage=resource_storage,resource_attempts=resource_attempts)
        helpers.update(build_held_writer(source,toolchain,output/'held-helper',observer=observer,
            resolution_values=helper_resolution_values,resolution_storage=helper_resolution_storage,command_values=command_values,command_storage=command_storage,command_attempts=command_attempts,resource_values=resource_values,resource_storage=resource_storage,resource_attempts=resource_attempts))
        source.unchanged();toolchain.verify();restored.verify()
        completed='helper-build';active='retaining-inputs'
        require(snapshot(output/'admission.json',1024*1024)[1]==admission_metadata,'changed resource admission custody')
        retained=retain_inputs(source,toolchain,payload,helpers,observer,output/'inputs',resource_raw=admission_raw)
        admission_storage={};admission_value=json.loads(admission_raw,object_pairs_hook=product.phase.unique_object)
        publication.publish(admission_value,output/'inputs/resource-admission.json',admission_storage)
        publication.readback(admission_value,output/'inputs/resource-admission.json',admission_storage)
        retained['documents']['resource-admission']=admission_value;retained['storage']['resource-admission']=admission_storage
        completed='retaining-inputs'
        return dict(source=source,toolchain=toolchain,provider=payload,restored=restored,helpers=helpers,observer=observer,retained=retained,
                    helper_resolution_values=helper_resolution_values,helper_resolution_storage=helper_resolution_storage,
                    command_values=command_values,command_storage=command_storage,command_attempts=command_attempts,resource_values=resource_values,resource_storage=resource_storage,resource_attempts=resource_attempts,
                    helper_commands=helper_commands_public(toolchain,command_values,command_storage,command_attempts,resource_values,resource_storage,resource_attempts),
                    native_controls_qualified=False,product_attempted=False,native_execution_approved=False)

    except BaseException as error:
        try:
            error.native_preparation_custody=dict(output=str(output),last_completed_stage=completed,active_stage=active,
                restored=None if restored is None else restored.evidence(),
                nested_restoration=getattr(error,'native_restoration_custody',None),product_attempted=False,
                helper_resolution_storage=copy.deepcopy(helper_resolution_storage),
                helper_resolution_attempted_keys=sorted(helper_resolution_storage),
                helper_resolution_published_keys=sorted(key for key,slot in helper_resolution_storage.items()
                    if slot.get('published') is True),
                command_capture=safe_command_failure_custody(command_attempts,command_storage,resource_attempts,resource_storage),
                full_entry_point_must_not_continue=True)
        except BaseException:
            try:
                error.native_preparation_custody={
                    'preparation_custody_projection_failed':True,
                    'product_attempted':False,
                    'full_entry_point_must_not_continue':True}
            except BaseException:
                pass
        raise


def prepared_unchanged(context):
    context['source'].unchanged();context['toolchain'].verify();context['restored'].verify()
    retained=context['retained'];retained['files'].verify()
    for name,value in retained['documents'].items():
        publication.readback(value,Path(retained['root'])/(name+'.json'),retained['storage'][name])
    product.reports._contract();product.exit_binding.verify();product.status.verify_binding()
    require(snapshots(observer_paths())==context['observer'],'changed observer source/binding code custody')
    helpers=context['helpers'];values=context['helper_resolution_values'];storage=context['helper_resolution_storage']
    names=('query_identity','owned_fixture','owned_held_writer');stages=('preprocess','compile')
    expected={name+':'+stage for name in names for stage in stages}
    require(type(helpers) is dict and set(helpers)==set(names) and type(values) is dict and
            type(storage) is dict and values is not storage and set(values)==set(storage)==expected,
            'incomplete prepared helper resolution custody')
    root=Path(retained['root']).parent;sdk=str(context['toolchain'].sdk)
    require(sdk==context['toolchain'].record['sdk_resolved'],'changed prepared SDK resolution')
    for name,row in helpers.items():
        folder=root/('held-helper' if name=='owned_held_writer' else 'helpers')
        require(row['path']==str(folder/name),'changed prepared helper output path')
        resource=row['compiler_resource_root'];dependency_words.canonical_path(resource)
        require(context['toolchain'].compiler.parent.parent/'lib/clang' in Path(resource).parents,
                'changed prepared compiler resource root')
        argv=row['argv']
        for flag,operand in (('-isysroot',sdk),('-resource-dir',resource)):
            require(type(argv) is list and argv.count(flag)==1 and argv.index(flag)+1<len(argv) and
                    argv[argv.index(flag)+1]==operand,'changed prepared helper root argv')
        build_argv.verify_compile(argv,helper=name,compiler=str(context['toolchain'].compiler),
            source=row['source']['path'],sdk=sdk,resource=resource,linker=str(context['toolchain'].linker),
            output=row['path'],depfile=str(folder/(name+'.after.d')))
        refs=row['dependency_resolution']
        require(type(refs) is dict and set(refs)==set(stages),'incomplete helper resolution references')
        for stage,suffix in (('preprocess','before'),('compile','after')):
            key=name+':'+stage;path=folder/(name+'.'+suffix+'.resolution.json')
            require(refs[stage]==storage[key],'changed helper resolution publication reference')
            raw=snapshot(folder/(name+'.'+suffix+'.d'),8*1024*1024)[0]
            require(sha(raw)==row[stage+'_dep_sha256'],'changed prepared raw helper dependency rule')
            value=values[key]
            rows=tuple((token['raw'],token['resolved']) for token in value['tokens'])
            require(helper_resolution_value(raw,rows,helper=name,stage=stage,source=row['source']['path'],
                    allowed_roots=(sdk,resource),dependencies=tuple(sorted(row['dependencies'])))==value,
                    'changed original helper resolution value')
            publication.readback(value,path,storage[key],limit=MAX_RESOLUTION_RECEIPT)
        _,metadata=snapshot(row['path'],capture_policy.MAX_HELPER_IMAGE,executable=True)
        require(metadata==row['image'],'changed prepared native helper custody')
        require(snapshots([Path(path) for path in row['dependencies']])==row['dependencies'],'changed prepared helper header/source closure')
    helper_commands=helper_commands_public(context['toolchain'],context['command_values'],context['command_storage'],context['command_attempts'],context['resource_values'],context['resource_storage'],context['resource_attempts'])
    require(helper_commands==context['helper_commands'],'changed public helper command references')
    tools=context['toolchain'].verify()
    for key in capture_policy.COMMAND_KEYS:
        group,name=key.split(':');directory=root/group/name;entry=context['command_values'][key];value=entry['receipt'];outcome=entry['outcome']
        require(value['environment_sha256']==helper_commands['environment_sha256'] and value['observer_before']==value['observer_after']==context['observer'] and value['tools_before']==value['tools_after']==tools,'changed original command observations')
        require(value['owner_manifest']==outcome['storage'],'changed original owner storage reference')
        publication.readback(outcome['manifest'],directory/'manifest.json',outcome['storage'],limit=capture_policy.MAX_MANIFEST)
        for channel in ('stdout','stderr'):
            raw,metadata=stream_snapshot(directory/'capture'/(name.replace('_','-')+'.'+channel))
            require(raw==outcome[channel] and value[channel]==outcome['manifest']['processes'][0]['files'][channel] and
                value[channel]==dict(path=metadata['path'],bytes=len(raw),sha256=sha(raw)),'changed original command stream')
        publication.readback(value,directory/'command.json',context['command_storage'][key],limit=capture_policy.MAX_COMMAND_RECEIPT)
    for group,group_names in capture_policy.GROUPS:
        entry=context['resource_values'][group];value=entry['receipt'];raw=context['command_values'][group+':compiler-resources']['outcome']['stdout']
        require(entry['raw_stdout']==raw and value['raw_bytes']==len(raw) and value['raw_sha256']==sha(raw) and value['raw_decoded']==entry['raw_decoded']==raw[:-1].decode('utf-8') and
            value['command_receipt_sha256']==context['command_storage'][group+':compiler-resources']['sha256'] and
            all(context['helpers'][name]['compiler_resource_root']==value['canonical_resource'] for name in group_names),'changed original resource resolution')
        publication.readback(value,root/group/'compiler-resource-resolution.json',context['resource_storage'][group],limit=capture_policy.MAX_RESOURCE_RECEIPT)
    return dict(source=context['source'].evidence(),retained_inputs=context['retained']['files'].verify(),observer=copy.deepcopy(context['observer']),tools=context['toolchain'].verify(),
                restored=context['restored'].verify(),helpers=copy.deepcopy(context['helpers']),helper_commands=copy.deepcopy(helper_commands))


def expected_refusal(action,message):
    try:action()
    except product.identity.Refusal as error:
        require(message in str(error),'a negative control refusing for an unrelated reason')
        return dict(expected_refusal=True,error=str(error))
    raise admission.AdmissionRefusal('I refuse a negative control that unexpectedly passed.')


def live_fixture_control(context,output):
    """I assemble the native happy sample and full live/zombie/reaped lifecycle.

    I share collect_sample with the product, including exact argv/status and
    deadlines. I admit no product: the remaining native matrix and whole-main
    review/entry point are still required. This function has not run natively.
    """
    output=_control_output(output,'live');before=prepared_unchanged(context)
    _created_control_output(output)
    helper=Path(context['helpers']['query_identity']['path'])
    executable=Path(context['helpers']['owned_fixture']['path'])
    image=snapshot(executable,MAX_FILE,executable=True)[0]
    disk,image_identity=product.image_before(executable,image)
    environment={name:context['toolchain'].environment[name] for name in ('PATH','SDKROOT','DEVELOPER_DIR','LANG','LC_ALL')
                 if name in context['toolchain'].environment}
    fixture=None;primary=None;data={};after=None
    report=files.ReportFile(output/'sample.txt',product.reports.MAX_REPORT)
    cleanup=dict(manifest_path=str(output/'manifest.json'),forensic_path=str(output/'forensic.json'))
    pump=owner.OwnedPump(output/'capture')
    try:
        fixture=io.OwnedFixture(pump,'fixture',executable,kind='live',cwd=context['source'].root,env=environment,observe_exit=True)
        ready=fixture.ready(capture.now_ns()+2*NS);policy=default_alarm_policy(ready)
        start_command=fixture.command('g',capture.now_ns()+2*NS)
        pump.arm_exit_coverage('fixture',capture.now_ns())
        pre,pre_context=fixture.query('live-pre',helper,capture.now_ns()+product.phase.REACTION_NS)
        pre_packet=product.identity.parse_query(pre);pre_live=product.identity.validate_query(pre_packet,**pre_context)
        status,sample=product.collect_sample(pump,label='sample',target_pid=ready['child'],report=report,
            root=context['source'].root,environment=environment,deadline_ns=capture.now_ns()+product.phase.SAMPLE_NS,
            watched=['fixture'],allow_stderr=[])
        require(pump.children['sample'] is sample,'changed live sampler row identity')
        retained_sample_policy=sampler_policy.capture(sample)
        sample_start=status['sample_start_ns'];sample_end=status['sampler_reap_observation_ns']
        post,post_context=fixture.query('live-post',helper,sample_end+product.phase.POST_NS)
        pair=product.identity.validate_pair(pre_packet,product.identity.parse_query(post),pre_context=pre_context,
            post_context=post_context,sample_start_ns=sample_start,sample_end_ns=sample_end)
        require(post_context['outer_end_ns']-pre_context['outer_start_ns']<=product.phase.ADMISSION_NS,'a late native fixture schedule')
        heartbeat=fixture.command('h',capture.now_ns()+2*NS)
        request_exit=fixture.command('x',capture.now_ns()+2*NS)
        notes=[row['row'] for row in fixture.stream.rows if row['row'].get('event')=='owned-exit-note']
        require(len(notes)==1,'an ambiguous native fixture exit notice')
        zombie,zombie_context=fixture.query('owned-zombie',helper,capture.now_ns()+product.phase.REACTION_NS)
        zombie_packet=product.identity.parse_query(zombie)
        zombie_reason='zombie, stopped' if zombie_context['helper_returncode']==0 else 'failed identity helper'
        zombie_refusal=expected_refusal(lambda:product.identity.validate_query(zombie_packet,**zombie_context),zombie_reason)
        zombie_data=product.identity.decode_unlive(zombie_packet,state='zombie',
            expected_generations=pre_live['generations'],**zombie_context)
        reap=fixture.command('r',capture.now_ns()+2*NS)
        absent,absent_context=fixture.query('owned-absent',helper,capture.now_ns()+product.phase.REACTION_NS)
        absent_packet=product.identity.parse_query(absent)
        absent_refusal=expected_refusal(lambda:product.identity.validate_query(absent_packet,**absent_context),'failed identity helper')
        absent_data=product.identity.decode_unlive(absent_packet,state='absent',
            expected_generations=pre_live['generations'],**absent_context)
        finish_request=capture.now_ns();fixture.command('q',finish_request+2*NS)
        lifecycle=io.protocol.checks.bind_negative_lifecycle(pre_packet=pre_packet,pre_context=pre_context,
            zombie_packet=zombie_packet,zombie_context=zombie_context,absent_packet=absent_packet,absent_context=absent_context,
            ready=ready,request_exit=request_exit,note=notes[0],reap=reap,finished=fixture.stream.finished,
            fixture_returncode=fixture.row['returncode'],finish_request_ns=finish_request,fixture_terminal_ns=fixture.row['terminal_ns'])
        product.image_after(executable,disk,fixture.row,image_identity)
        raw=report.read()
        parsed=product.reports.read_fixture_report(raw,image,pre_packet=pre,post_packet=post,
            pre_context=pre_context,post_context=post_context,sample_start_ns=sample_start,sample_end_ns=sample_end,disk_guard=disk)
        data.update(ready=ready,policy=policy,pre_context=pre_context,post_context=post_context,sampler_status=status,sampler_row_policy=retained_sample_policy,pair=pair,
            start_command=start_command,heartbeat=heartbeat,zombie_context=zombie_context,absent_context=absent_context,lifecycle=lifecycle,
            zombie=zombie_data,absent=absent_data,report=parsed,disk_guard=disk,
            zombie_refusal=zombie_refusal,absent_refusal=absent_refusal,finish_request_ns=finish_request)
    except BaseException as error:
        primary=_sampler_control_error(pump,_retain_control_error(primary,error),LiveSamplerUnresolved,stage='primary')
    try:
        manifest=product.finish_owned(pump,None,cleanup)
        if primary is None and pump._owner_closed and pump._pending_signal is None:
            require(not any(cleanup.get(name+'_error_count',0) for name in ('clock','cleanup','drain','finalization','publication')),
                    'native fixture finalization errors')
            require(all(row['capture_complete'] and not row['forced_actions'] and not row['callback_errors'] for row in manifest['processes']),
                    'an incomplete or forced native happy-path capture')
            io.check_owner_manifest(pump,manifest,require_published=True)
            publication.readback(manifest,output/'manifest.json',pump.final_manifest_storage)
            publication_storage,publication_receipt=publication.retained_readback(manifest,output/'manifest.json',pump.final_manifest_storage)
            sampler_policy.verify_unchanged(retained_sample_policy,pump.children['sample'])
            report.verify_after_finalization()
            data['fixture_custody']=fixture.bind_capture(manifest)
            data['owner_manifest_storage']=publication_storage
            data['owner_manifest_readback']=publication_receipt
            # I exercise actual native snapshots against deliberately wrong expected
            # path/generation, retaining raw packets rather than editing their bytes.
            wrong_path=dict(pre_context,executable=str(executable.parent/'wrong-owned_fixture'))
            path_refusal=expected_refusal(lambda:product.identity.validate_query(pre_packet,**wrong_path),'retained executable path')
            wrong_generation=copy.deepcopy(pre_live['generations'])
            child=list(wrong_generation['child']);child[-1]=1 if child[-1]!=1 else 2;wrong_generation['child']=tuple(child)
            generation_refusal=expected_refusal(lambda:product.identity.validate_query(pre_packet,**pre_context,
                expected_generations=wrong_generation),'changed child generation')
            data.update(path_refusal=path_refusal,generation_refusal=generation_refusal)
            data['independent_parent_exit']=pump.exit_evidence(fixture.row)
            after=prepared_unchanged(context)
            require(before==after,'changed prepared context across the native live control')
    except BaseException as error:
        primary=_retain_control_error(primary,error)
    finally:
        try:report.close()
        except BaseException as error:
            primary=_retain_control_error(primary,error)
        try:data['report_custody']=report.evidence()
        except BaseException as error:
            primary=_retain_control_error(primary,error)
    _raise_control_error(pump,primary,cleanup,LiveSamplerUnresolved)
    return dict(kind='native_live_fixture_source_result',data=data,prepared_context=after,
                remaining_matrix_not_qualified=True,descriptive_raw_report_valid=False,
                **{name:False for name in product.phase.FALSE_CLAIMS})


class ControlUnresolved(owner.UnclosedOwnership):
    """I keep my exact primary while bounding its diagnostic rendering."""
    TEXT_LIMIT=4096

    def __init__(self,pump,primary):
        super().__init__(pump,primary)
        self.args=(self.args[0]+' Primary: '+_control_error_text(primary),)


class LiveSamplerUnresolved(ControlUnresolved):pass


class AlarmSamplerUnresolved(ControlUnresolved):pass


def _control_error_text(error,*,representation=False):
    try:text=repr(error) if representation else str(error)
    except BaseException:text='<unprintable>'
    text=type(error).__name__+': '+text;limit=ControlUnresolved.TEXT_LIMIT;marker='[truncated]'
    return text if len(text)<=limit else text[:limit-len(marker)]+marker


def _retain_control_error(primary,error):
    if primary is None or primary is error:return error
    if not isinstance(primary,owner.UnclosedOwnership) and not isinstance(error,Exception):
        error.replaced_primary=primary
        return error
    errors=getattr(primary,'secondary_control_errors',[])
    if len(errors)<16:errors.append(_control_error_text(error,representation=True))
    else:primary.dropped_secondary_control_errors=getattr(primary,'dropped_secondary_control_errors',0)+1
    primary.secondary_control_errors=errors
    return primary


def _sampler_control_error(pump,primary,subtype,*,stage):
    try:
        if stage=='primary' and primary is None:return None
        row=pump.children.get('sample')
        if row is None or row['process'] is None:return primary
        states={name:{key:state[key] for key in ('end','first_read_zero_ns','eof_processing_complete_ns')}
            for name,state in row['channels'].items()}
        missing=(row['terminal_ns'] is None or row['setup_error'] is not None or set(states)!={'stdout','stderr'} or
            any(state['end']!='eof' or state['first_read_zero_ns'] is None or state['eof_processing_complete_ns'] is None
                for state in states.values()))
        if not missing:return primary
        original=primary if primary is not None else RuntimeError('I retain missing sampler EOF after finalization.')
        fatal=primary if isinstance(primary,owner.UnclosedOwnership) else subtype(pump,original)
        if not hasattr(fatal,'sampler_at_failure'):
            fatal.sampler_at_failure=copy.deepcopy(dict(stage=stage,process_stored=True,label='sample',pid=row['pid'],
                argv=row['argv'],returncode=row['returncode'],terminal_ns=row['terminal_ns'],setup_error=row['setup_error'],channels=states))
        return fatal
    except BaseException as classification_error:
        original=primary if primary is not None else classification_error
        fatal=primary if isinstance(primary,owner.UnclosedOwnership) else subtype(pump,original)
        fatal.sampler_classification_failed=True
        if not hasattr(fatal,'sampler_classification_error'):fatal.sampler_classification_error=classification_error
        return _retain_control_error(fatal,classification_error)


def _raise_control_error(pump,primary,cleanup,subtype):
    primary=_sampler_control_error(pump,primary,subtype,stage='after-finalization')
    if not pump._owner_closed and not isinstance(primary,owner.UnclosedOwnership):primary=ControlUnresolved(pump,primary)
    if pump._pending_signal is not None:
        if isinstance(primary,(owner.UnclosedOwnership,owner.ControllerInterrupted)):primary.pending_control_signal=pump._pending_signal
        elif not isinstance(primary,owner.ControllerInterrupted):
            interrupted=owner.ControllerInterrupted(pump._pending_signal,manifest=pump.final_manifest)
            if primary is not None:interrupted.primary=primary
            primary=interrupted
    if primary is not None:
        primary.native_control_cleanup=cleanup;primary.native_control_manifest=pump.final_manifest
        if isinstance(primary,(owner.UnclosedOwnership,owner.ControllerInterrupted)):primary.manifest=pump.final_manifest
        raise primary


def _control_output(output,kind):
    output=Path(output)
    require(output.is_absolute() and output.parent==output.parent.resolve(strict=True) and not os.path.lexists(output),
        'an indirect or reused '+kind+'-control output')
    return output


def _created_control_output(output):
    output.mkdir(mode=0o700)
    require(output==output.resolve(strict=True),'an indirect created control output')


def _nonfatal_fixture_policy(ready):
    product.identity.require(type(ready) is dict and ready.get('event')=='owned-ready' and
        ready.get('kind')=='nonfatal' and ready.get('nonfatal_fixture') is True,
        'I refuse an invalid nonfatal fixture policy')
    return dict(known_nonfatal_fixture_policy=True,arbitrary_signal_handlers_inspected=False)


def _sampler_report_argv(row,report,output,target_pid):
    argv=row['argv']
    require(type(argv) is list and len(argv)==6 and argv[0]=='/usr/bin/sample' and argv[1]==str(target_pid) and
        argv[2:5]==['1','10','-file'] and argv[5]==str(report.path)==str(output/'sample.txt'),
        'a mismatched forced sampler report argument or target')


def _identity_packet_facts(raw,context,actual_child_parent):
    packet=product.identity.parse_query(raw)
    before,after,start,end,path,parent,pb=product.identity._query_parent(packet,**context)
    child,cb=product.identity.process_read(packet['child'],context['child_pid'],actual_child_parent,path,'retained child')
    require(before<=start<=pb[0]<pb[1]<=cb[0]<cb[1]<=end<=after,'out-of-bracket retained identity reads')
    return dict(generations=dict(parent=parent,child=child),brackets=dict(outer=(before,after),collection=(start,end),parent=pb,child=cb))


def _identity_retained_queries(pump,manifest,queries,helper,fixture_argv):
    expected=dict(fixture_argv)
    for label,entry in queries.items():
        context=entry['context'];expected[label]=[str(helper),str(context['parent_pid']),str(context['child_pid'])]
    rows=manifest['processes']
    require(len(rows)==len(expected) and {row['label'] for row in rows}==set(expected),'a different identity-control executable inventory')
    require(all(row['argv']==expected[row['label']] for row in rows),'changed identity-control executable argv')
    retained={}
    for label,entry in queries.items():
        row=next(row for row in rows if row['label']==label);context=entry['context'];file=row['files']['stdout']
        path=pump.directory/(label+'.stdout');raw,metadata=snapshot(path,product.identity.MAX_QUERY_BYTES)
        require(metadata['links']==1 and file['path']==str(path) and raw==entry['raw'] and
            file['bytes']==len(raw) and file['sha256']==sha(raw) and row['query_packet']==dict(bytes=len(raw),sha256=sha(raw)),
            'changed retained identity-control query bytes')
        require(type(row['pid']) is int and row['pid']==context['helper_pid'] and type(row['returncode']) is int and row['returncode']==context['helper_returncode']==0 and
            all(type(row[key]) is int for key in ('spawn_start_ns','spawn_returned_ns','terminal_ns')) and
            context['outer_start_ns']<=row['spawn_start_ns']<=row['spawn_returned_ns']<=row['terminal_ns']<=context['outer_end_ns'],
            'changed retained identity-control helper context')
        facts=_identity_packet_facts(raw,context,entry['actual_child_parent'])
        require(facts['generations']==entry['generations'],'changed retained identity-control generations')
        retained[label]=dict(bytes=len(raw),sha256=sha(raw),context=copy.deepcopy(context),**facts)
    return retained,[{key:copy.deepcopy(row[key]) for key in ('label','pid','argv')} for row in rows]


def default_alarm_policy(ready):
    """I admit only my known default-handler fixture policy, never arbitrary handlers."""
    product.identity.require(type(ready) is dict and ready.get('event')=='owned-ready' and
        ready.get('kind') in ('live','alarm') and ready.get('nonfatal_fixture') is False,
        'I refuse a non-default alarm fixture policy')
    return dict(default_alarm_fixture_policy=True,arbitrary_signal_handlers_inspected=False)


def identity_fixture_control(context,output,*,kind):
    """I assemble wrong-actual-parent or nonfatal-handler controls, without sampling.

    I collect native packets unchanged and require positive live references and
    exact negative reasons. Only future same-job native execution can qualify
    these controls. I expose no entry point and grant no product admission.
    """
    require(type(kind) is str and kind in ('wrong-parent','nonfatal'),'an unknown identity control')
    output=_control_output(output,'identity');before=prepared_unchanged(context)
    _created_control_output(output)
    helper=Path(context['helpers']['query_identity']['path'])
    executable=Path(context['helpers']['owned_fixture']['path'])
    image=snapshot(executable,MAX_FILE,executable=True)[0]
    disk,image_identity=product.image_before(executable,image)
    environment={name:context['toolchain'].environment[name] for name in ('PATH','SDKROOT','DEVELOPER_DIR','LANG','LC_ALL')
                 if name in context['toolchain'].environment}
    fixtures=[];primary=None;data={};references={};queries={};after=None
    cleanup=dict(manifest_path=str(output/'manifest.json'),forensic_path=str(output/'forensic.json'))
    pump=owner.OwnedPump(output/'capture')
    try:
        labels=('parent-a','parent-b') if kind=='wrong-parent' else ('nonfatal',)
        for label in labels:
            fixture=io.OwnedFixture(pump,label,executable,kind='live' if kind=='wrong-parent' else 'nonfatal',
                cwd=context['source'].root,env=environment,observe_exit=True)
            fixtures.append(fixture)
            ready=fixture.ready(capture.now_ns()+2*NS)
            policy=default_alarm_policy(ready) if kind=='wrong-parent' else _nonfatal_fixture_policy(ready)
            start=fixture.command('g',capture.now_ns()+2*NS)
            raw,query_context=fixture.query(label+'-pre',helper,capture.now_ns()+product.phase.REACTION_NS)
            live=product.identity.validate_query(product.identity.parse_query(raw),**query_context)
            references[label]=dict(ready=ready,policy=policy,start_command=start,pre_context=query_context,pre_live=live)
            queries[label+'-pre']=dict(raw=raw,context=copy.deepcopy(query_context),actual_child_parent=fixture.row['pid'],generations=copy.deepcopy(live['generations']))
        require(len({pid for f in fixtures for pid in (f.row['pid'],f.stream.ready['child'])})==2*len(fixtures),
            'overlapping identity-control fixture generations')
        if kind=='wrong-parent':
            a,b=fixtures
            policies=[default_alarm_policy(f.stream.ready) for f in fixtures]
            raw,mixed_context=io.collect_query(pump,'wrong-parent-query',helper,parent_pid=a.row['pid'],
                child_pid=b.stream.ready['child'],executable=executable,cwd=context['source'].root,
                env=environment,deadline_ns=capture.now_ns()+product.phase.REACTION_NS,watched=list(labels))
            packet=product.identity.parse_query(raw)
            refusal=expected_refusal(lambda:product.identity.validate_query(packet,**mixed_context),'wrong child first BSD parent chain')
            # I prove that this is the other owned live child, rather than a
            # short read, changed image, recycled PID or unrelated helper failure.
            before_ns,after_ns,whole_start,whole_end,path,parent,parent_bracket=product.identity._query_parent(packet,**mixed_context)
            child,child_bracket=product.identity.process_read(packet['child'],b.stream.ready['child'],b.row['pid'],path,'foreign child')
            require(parent==references[a.label]['pre_live']['generations']['parent'] and
                child==references[b.label]['pre_live']['generations']['child'],'changed mixed-query generations')
            require(before_ns<=whole_start<=parent_bracket[0]<parent_bracket[1]<=child_bracket[0]<child_bracket[1]<=whole_end<=after_ns,
                'out-of-bracket wrong-parent reads')
            queries['wrong-parent-query']=dict(raw=raw,context=copy.deepcopy(mixed_context),actual_child_parent=b.row['pid'],
                generations=dict(parent=references[a.label]['pre_live']['generations']['parent'],child=references[b.label]['pre_live']['generations']['child']))
            data.update(mixed_context=mixed_context,refusal=refusal,actual_child_parent=b.row['pid'],
                queried_parent=a.row['pid'],policies=policies,raw_query_rewritten=False)
        else:
            fixture=fixtures[0]
            arm=fixture.command('z',capture.now_ns()+2*NS)
            acknowledgment=fixture.command('a',capture.now_ns()+2*NS)
            heartbeat=fixture.command('h',capture.now_ns()+2*NS)
            require(fixture.stream.started and fixture.stream.armed and fixture.stream.acked and fixture.stream.note is None,
                'an unacknowledged or exited nonfatal handler control')
            refusal=expected_refusal(lambda:default_alarm_policy(fixture.stream.ready),'non-default alarm fixture policy')
            data.update(arm=arm,handler_acknowledgment=acknowledgment,heartbeat=heartbeat,refusal=refusal,
                policy_incompatible=True,arbitrary_signal_handlers_inspected=False)
        # I prove the genuine ownership/generation again after the negative
        # operation and before asking each original fixture parent to reap.
        for fixture in fixtures:
            raw,query_context=fixture.query(fixture.label+'-post',helper,capture.now_ns()+product.phase.REACTION_NS)
            live=product.identity.validate_query(product.identity.parse_query(raw),**query_context,
                expected_generations=references[fixture.label]['pre_live']['generations'])
            references[fixture.label].update(post_context=query_context,post_live=live)
            queries[fixture.label+'-post']=dict(raw=raw,context=copy.deepcopy(query_context),actual_child_parent=fixture.row['pid'],generations=copy.deepcopy(references[fixture.label]['pre_live']['generations']))
        for fixture in fixtures:
            commands={command:fixture.command(command,capture.now_ns()+2*NS) for command in ('x','r','q')}
            references[fixture.label]['finish_commands']=commands
    except BaseException as error:primary=_retain_control_error(primary,error)
    try:
        manifest=product.finish_owned(pump,None,cleanup)
        if primary is None and pump._owner_closed and pump._pending_signal is None:
            require(not any(cleanup.get(name+'_error_count',0) for name in ('clock','cleanup','drain','finalization','publication')),
                'identity-control finalization errors')
            require(all(row['capture_complete'] and row['returncode']==0 and not row['forced_actions'] and not row['callback_errors']
                for row in manifest['processes']),'an incomplete or forced identity-control capture')
            io.check_owner_manifest(pump,manifest,require_published=True)
            publication.readback(manifest,output/'manifest.json',pump.final_manifest_storage)
            publication_storage,publication_receipt=publication.retained_readback(manifest,output/'manifest.json',pump.final_manifest_storage)
            custody={}
            for fixture in fixtures:
                guard=copy.deepcopy(disk)
                product.image_after(executable,guard,fixture.row,image_identity)
                exit_data=pump.exit_evidence(fixture.row)
                require(all(fixture.row[key] is None and exit_data[key] is None for key in ('exit_coverage_start_ns','exit_coverage_index')),
                    'an armed identity notice-only fixture')
                custody[fixture.label]=dict(protocol=fixture.bind_capture(manifest),disk_guard=guard,
                    independent_parent_exit=exit_data,exit_data_kind='notice_only_unarmed',coverage_armed=False)
            fixture_argv={fixture.label:[str(executable),'live' if kind=='wrong-parent' else 'nonfatal'] for fixture in fixtures}
            retained,inventory=_identity_retained_queries(pump,manifest,queries,helper,fixture_argv)
            data.update(references=references,fixture_custody=custody,owner_manifest_storage=publication_storage,owner_manifest_readback=publication_receipt,
                retained_queries=retained,launched_executables=inventory)
            if kind=='wrong-parent':data['mixed_query']=retained['wrong-parent-query']
            after=prepared_unchanged(context)
            require(before==after,'changed prepared context across the native identity control')
    except BaseException as error:
        primary=_retain_control_error(primary,error)
    _raise_control_error(pump,primary,cleanup,ControlUnresolved)
    return dict(kind='native_identity_fixture_source_result',control=kind,data=data,prepared_context=after,
        remaining_matrix_not_qualified=True,descriptive_raw_report_valid=False,
        **{name:False for name in product.phase.FALSE_CLAIMS})


def alarm_fixture_control(context,output):
    """I bind a default-alarm death inside one attempted sampler outer bracket.

    My negative status record cannot admit a report or product. Actual native
    control qualification and whole-main review remain mandatory.
    """
    output=_control_output(output,'alarm')
    contract=death_sampler.verify_binding();before=prepared_unchanged(context)
    _created_control_output(output)
    helper=Path(context['helpers']['query_identity']['path']);executable=Path(context['helpers']['owned_fixture']['path'])
    image=snapshot(executable,MAX_FILE,executable=True)[0]
    disk,image_identity=product.image_before(executable,image)
    environment={name:context['toolchain'].environment[name] for name in ('PATH','SDKROOT','DEVELOPER_DIR','LANG','LC_ALL')
                 if name in context['toolchain'].environment}
    primary=None;fixture=None;sample=None;data={};after=None
    report=files.NegativeReportFile(output/'sample.txt',product.reports.MAX_REPORT)
    cleanup=dict(manifest_path=str(output/'manifest.json'),forensic_path=str(output/'forensic.json'))
    pump=owner.OwnedPump(output/'capture')
    try:
        fixture=io.OwnedFixture(pump,'fixture',executable,kind='alarm',cwd=context['source'].root,env=environment,observe_exit=True)
        ready=fixture.ready(capture.now_ns()+2*NS);policy=default_alarm_policy(ready)
        start_command=fixture.command('g',capture.now_ns()+2*NS)
        pump.arm_exit_coverage('fixture',capture.now_ns())
        pre,pre_context=fixture.query('alarm-pre',helper,capture.now_ns()+product.phase.REACTION_NS)
        pre_packet=product.identity.parse_query(pre);pre_live=product.identity.validate_query(pre_packet,**pre_context)
        sample,sample_start,deadline=product.start_sample(pump,label='sample',target_pid=ready['child'],report=report,
            root=context['source'].root,environment=environment,deadline_ns=capture.now_ns()+product.phase.SAMPLE_NS,
            watched=['fixture'],allow_stderr=[])
        try:
            require(not pump.done('sample'),'a sampler already terminal before the alarm mid-query')
            mid,mid_context=fixture.query('alarm-mid',helper,min(deadline,sample['spawn_returned_ns']+product.phase.REACTION_NS))
            mid_packet=product.identity.parse_query(mid)
            product.identity.validate_query(mid_packet,**mid_context,expected_generations=pre_live['generations'])
            require(not pump.done('sample'),'a sampler already terminal before the alarm arm')
            arm=fixture.command('z',min(deadline,capture.now_ns()+2*NS))
            io.wait_for(pump,lambda:fixture.stream.note is not None,deadline,watched=['fixture','sample'],allow_stderr=['sample'])
            note=copy.deepcopy(fixture.stream.note)
            io.wait_for(pump,lambda:pump.done('sample'),deadline,watched=['fixture','sample'],allow_stderr=['sample'])
            require(pump.capture_complete('sample'),'incomplete negative sampler capture')
            negative_status=death_sampler.record_from_row(sample,sample_start_ns=sample_start)
            retained_sample_policy=sampler_policy.capture(sample)
            sample_end=sample['terminal_ns']
            require(note['after_ns']<sample_end,'an exit note outside the negative sampler bracket')
            report_mode=report.after_negative_sampler()
        except BaseException:
            pump._retain_exit_exception(sample,'I refuse failed negative sampler collection or custody.')
            raise
        zombie,zombie_context=fixture.query('alarm-zombie',helper,sample_end+product.phase.POST_NS)
        zombie_packet=product.identity.parse_query(zombie)
        reason='zombie, stopped' if zombie_context['helper_returncode']==0 else 'failed identity helper'
        zombie_refusal=expected_refusal(lambda:product.identity.validate_query(zombie_packet,**zombie_context),reason)
        product.identity.decode_unlive(zombie_packet,state='zombie',expected_generations=pre_live['generations'],**zombie_context)
        reap=fixture.command('r',capture.now_ns()+2*NS)
        absent,absent_context=fixture.query('alarm-absent',helper,capture.now_ns()+product.phase.REACTION_NS)
        absent_packet=product.identity.parse_query(absent)
        absent_refusal=expected_refusal(lambda:product.identity.validate_query(absent_packet,**absent_context),'failed identity helper')
        finish_request=capture.now_ns();fixture.command('q',finish_request+2*NS)
        lifecycle=io.protocol.checks.bind_alarm_lifecycle(pre_packet=pre_packet,pre_context=pre_context,
            mid_packet=mid_packet,mid_context=mid_context,zombie_packet=zombie_packet,zombie_context=zombie_context,
            absent_packet=absent_packet,absent_context=absent_context,ready=ready,arm=arm,note=note,reap=reap,
            finished=fixture.stream.finished,fixture_returncode=fixture.row['returncode'],sample_start_ns=sample_start,
            sampler_spawn_returned_ns=sample['spawn_returned_ns'],sample_end_ns=sample_end,
            finish_request_ns=finish_request,fixture_terminal_ns=fixture.row['terminal_ns'])
        product.image_after(executable,disk,fixture.row,image_identity)
        report.read_negative_after_fixture()
        data.update(ready=ready,policy=policy,start_command=start_command,pre_context=pre_context,mid_context=mid_context,
            zombie_context=zombie_context,absent_context=absent_context,arm=arm,note=note,reap=reap,lifecycle=lifecycle,
            negative_sampler=negative_status,sampler_row_policy=retained_sample_policy,zombie_refusal=zombie_refusal,absent_refusal=absent_refusal,
            report_mode=report_mode,disk_guard=disk,attach_success_established=False,finish_request_ns=finish_request)
    except BaseException as error:
        primary=_sampler_control_error(pump,_retain_control_error(primary,error),AlarmSamplerUnresolved,stage='primary')
    try:
        manifest=product.finish_owned(pump,None,cleanup)
        if primary is None and pump._owner_closed and pump._pending_signal is None:
            require(not any(cleanup.get(name+'_error_count',0) for name in ('clock','cleanup','drain','finalization','publication')),
                'alarm-control finalization errors')
            require(all(row['capture_complete'] and not row['forced_actions'] and not row['callback_errors']
                for row in manifest['processes']),'an incomplete or forced alarm capture')
            io.check_owner_manifest(pump,manifest,require_published=True)
            publication.readback(manifest,output/'manifest.json',pump.final_manifest_storage)
            publication_storage,publication_receipt=publication.retained_readback(manifest,output/'manifest.json',pump.final_manifest_storage)
            require(death_sampler.record_from_row(sample,sample_start_ns=sample_start)==data['negative_sampler'],
                'changed negative sampler status after finalization')
            sampler_policy.verify_unchanged(retained_sample_policy,pump.children['sample'])
            data['sampler_custody']=death_sampler.bind_finalized(data['negative_sampler'],manifest,pump.directory)
            report.verify_negative_after_finalization()
            data.update(fixture_custody=fixture.bind_capture(manifest),owner_manifest_storage=publication_storage,owner_manifest_readback=publication_receipt,
                independent_parent_exit=pump.exit_evidence(fixture.row))
            after=prepared_unchanged(context)
            require(before==after,'changed prepared context across the native alarm control')
    except BaseException as error:
        primary=_retain_control_error(primary,error)
    finally:
        try:report.close()
        except BaseException as error:
            primary=_retain_control_error(primary,error)
        try:data['report_custody']=report.negative_evidence()
        except BaseException as error:
            primary=_retain_control_error(primary,error)
    _raise_control_error(pump,primary,cleanup,AlarmSamplerUnresolved)
    return dict(kind='native_alarm_fixture_source_result',contract=contract,data=data,prepared_context=after,
        remaining_matrix_not_qualified=True,descriptive_raw_report_valid=False,
        **{name:False for name in product.phase.FALSE_CLAIMS})


class ForcedSamplerUnresolved(ControlUnresolved):
    """I retain fatal missing sampler EOF even if later cleanup abandons capture."""


def forced_fixture_control(context,output):
    """I remove one owned sampler and bind subsequent target identity/progress.

    I establish neither attach/suspension nor physical kill causation. I expose
    no entry point and qualify no native or product attempt from this source.
    """
    output=Path(output)
    require(output.is_absolute() and output.parent==output.parent.resolve(strict=True),
        'an indirect forced-control output parent')
    require(not os.path.lexists(output),'a reused forced-control output')
    contract=forced_sampler.verify_binding();before=prepared_unchanged(context)
    _created_control_output(output)
    helper=Path(context['helpers']['query_identity']['path']);executable=Path(context['helpers']['owned_fixture']['path'])
    image=snapshot(executable,MAX_FILE,executable=True)[0];disk,image_identity=product.image_before(executable,image)
    environment={name:context['toolchain'].environment[name] for name in ('PATH','SDKROOT','DEVELOPER_DIR','LANG','LC_ALL')
                 if name in context['toolchain'].environment}
    report=files.ForcedReportFile(output/'sample.txt',product.reports.MAX_REPORT)
    primary=None;fixture=None;sample=None;data={};after=None
    cleanup=dict(manifest_path=str(output/'manifest.json'),forensic_path=str(output/'forensic.json'))
    def retain(error):
        nonlocal primary
        primary=_retain_control_error(primary,error)
    pump=owner.OwnedPump(output/'capture')
    try:
        fixture=io.OwnedFixture(pump,'fixture',executable,kind='live',cwd=context['source'].root,env=environment,observe_exit=True)
        ready=fixture.ready(capture.now_ns()+2*NS);policy=default_alarm_policy(ready)
        fixture.command('g',capture.now_ns()+2*NS);pump.arm_exit_coverage('fixture',capture.now_ns())
        pre,pc=fixture.query('forced-pre',helper,capture.now_ns()+product.phase.REACTION_NS)
        pre_packet=product.identity.parse_query(pre);pre_live=product.identity.validate_query(pre_packet,**pc)
        sample,start,_=product.start_sample(pump,label='sample',target_pid=ready['child'],report=report,
            root=context['source'].root,environment=environment,deadline_ns=capture.now_ns()+product.phase.SAMPLE_NS,
            watched=['fixture'],allow_stderr=[])
        _sampler_report_argv(sample,report,output,ready['child'])
        deadline=start+forced_sampler.CONTROL_NS;cleanup_deadline=deadline+forced_sampler.CLEANUP_NS
        first=product.status.expected_stderr(sample['argv']).splitlines(keepends=True)[0]
        def prekill_health():
            io.healthy(pump,'fixture',empty_stderr=True);io.healthy(pump,'sample',empty_stderr=False)
            require(not pump.done('sample'),'an early terminal forced-control sampler')
            require(bytes(sample['buffers']['stdout'])==b'' and first.startswith(bytes(sample['buffers']['stderr'])),
                'unknown forced sampler startup prefix')
        startup_deadline=min(deadline,sample['spawn_returned_ns']+product.phase.REACTION_NS)
        while len(sample['buffers']['stderr'])<len(first):
            prekill_health();left=startup_deadline-capture.now_ns()
            require(left>0,'a late forced sampler startup line')
            pump.tick(min(.002,left/NS))
        prekill_health();startup=forced_sampler.startup_from_row(sample,observed_ns=capture.now_ns())
        mid,mc=fixture.query('forced-mid',helper,startup_deadline)
        mid_packet=product.identity.parse_query(mid)
        product.identity.validate_query(mid_packet,**mc,expected_generations=pre_live['generations'])
        while True:
            prekill_health();forced_sampler.startup_from_row(sample,observed_ns=capture.now_ns())
            left=deadline-capture.now_ns()
            if left<=0:break
            pump.tick(min(.002,left/NS))
        pump.tick(0);prekill_health();forced_sampler.startup_from_row(sample,observed_ns=capture.now_ns())
        refusal=capture.now_ns();require(refusal>=deadline,'an early forced sampler refusal stamp')
        require(pump.kill_owned('sample',forced_sampler.REASON,process_group=True) is True,'a missing forced sampler kill action')
        while not pump.done('sample'):
            io.healthy(pump,'fixture',empty_stderr=True)
            left=cleanup_deadline-capture.now_ns()
            if left<=0:
                raise ForcedSamplerUnresolved(pump,TimeoutError('I lack sampler EOF/reap after its fixed owned-group cleanup deadline.'))
            pump.tick(min(.002,left/NS))
        forced=forced_sampler.record_from_row(sample,sample_start_ns=start,startup=startup,refusal_ns=refusal)
        retained_sample_policy=sampler_policy.capture(sample)
        report_mode=report.after_negative_sampler()
        post,poc=fixture.query('forced-post',helper,sample['terminal_ns']+product.phase.POST_NS)
        post_packet=product.identity.parse_query(post)
        product.identity.validate_query(post_packet,**poc,expected_generations=pre_live['generations'])
        fixture.command('h',poc['outer_end_ns']+product.phase.POST_NS)
        for command in ('x','r','q'):fixture.command(command,capture.now_ns()+2*NS)
        lifecycle=forced_sampler.bind_lifecycle(pre_packet=pre_packet,pre_context=pc,mid_packet=mid_packet,mid_context=mc,
            post_packet=post_packet,post_context=poc,ready=ready,rows=fixture.stream.rows,writes=fixture.stream.writes,
            finished=fixture.stream.finished,fixture_returncode=fixture.row['returncode'],sampler=forced,
            spawn_returned_ns=sample['spawn_returned_ns'],fixture_terminal_ns=fixture.row['terminal_ns'])
        product.image_after(executable,disk,fixture.row,image_identity);report.read_negative_after_fixture()
        data.update(ready=ready,policy=policy,pre_context=pc,mid_context=mc,post_context=poc,lifecycle=lifecycle,
            forced_sampler=forced,sampler_row_policy=retained_sample_policy,report_mode=report_mode,disk_guard=disk,observation_refused_before_cleanup=True)
    except BaseException as error:
        retain(error)
        primary=_sampler_control_error(pump,primary,ForcedSamplerUnresolved,stage='primary')
        stored=pump.children.get('sample')
        if stored is not None and stored['process'] is not None:
            try:_sampler_report_argv(stored,report,output,ready['child'])
            except BaseException as argv_error:retain(argv_error)
    try:
        manifest=product.finish_owned(pump,None,cleanup)
        if primary is None and pump._owner_closed and pump._pending_signal is None:
            require(not any(cleanup.get(name+'_error_count',0) for name in ('clock','cleanup','drain','finalization','publication')),
                'forced-control finalization errors')
            data['owner_manifest_storage'],data['owner_manifest_readback']=publication.retained_readback(manifest,output/'manifest.json',pump.final_manifest_storage)
            matches=[row for row in manifest['processes'] if row['label']=='sample']
            require(len(matches)==1,'an ambiguous forced sampler report argument')
            for retained in (matches[0],pump.children['sample'],data['forced_sampler']):
                _sampler_report_argv(retained,report,output,ready['child'])
            data['sampler_custody']=forced_sampler.bind_finalized(data['forced_sampler'],pump,manifest,owner_io=io)
            require(forced_sampler.record_from_row(sample,sample_start_ns=start,startup=startup,refusal_ns=refusal)==data['forced_sampler'],
                'changed forced sampler record after finalization')
            sampler_policy.verify_unchanged(retained_sample_policy,pump.children['sample'])
            report.verify_negative_after_finalization();data['fixture_custody']=fixture.bind_capture(manifest)
            data['independent_parent_exit']=pump.exit_evidence(fixture.row)
            require(set(os.listdir(output))==({'capture','manifest.json','sample.txt'} if report_mode=='present' else {'capture','manifest.json'}),
                'unexpected forced-control output entries')
            expected={row['label']+'.'+channel for row in manifest['processes'] for channel in ('stdout','stderr')}
            require(set(os.listdir(pump.directory))==expected,'unexpected forced-control capture entries')
            after=prepared_unchanged(context);require(before==after,'changed prepared context across forced sampler control')
    except BaseException as error:retain(error)
    finally:
        try:report.close()
        except BaseException as error:retain(error)
        try:data['report_custody']=report.negative_evidence()
        except BaseException as error:retain(error)
    _raise_control_error(pump,primary,cleanup,ForcedSamplerUnresolved)
    return dict(kind='native_forced_fixture_source_result',contract=contract,data=data,prepared_context=after,
        remaining_matrix_not_qualified=True,attach_or_suspension_established=False,kill_causation_established=False,
        descriptive_raw_report_valid=False,**{name:False for name in product.phase.FALSE_CLAIMS})


class HeldWriterUnresolved(owner.UnclosedOwnership):
    """I keep uncertain descendant cleanup fatal even after forensic owner close."""


def held_writer_control(context,output):
    """I exercise the unchanged public two-second drain refusal and owned cleanup."""
    output=Path(output);require(output.is_absolute() and output.parent==output.parent.resolve(strict=True) and
        not os.path.lexists(output),'an indirect or reused held-control output')
    contract=held_writer.verify_binding();before=prepared_unchanged(context);output.mkdir(mode=0o700)
    helper=Path(context['helpers']['query_identity']['path']);executable=Path(context['helpers']['owned_held_writer']['path'])
    image=snapshot(executable,MAX_FILE,executable=True)[0];disk,image_identity=product.image_before(executable,image)
    environment={name:context['toolchain'].environment[name] for name in ('PATH','SDKROOT','DEVELOPER_DIR','LANG','LC_ALL')
        if name in context['toolchain'].environment}
    row=None;stream=None;primary=None;data={};after=None
    cleanup=dict(manifest_path=str(output/'manifest.json'),forensic_path=str(output/'forensic.json'))
    packets={};absence_packets=[];absence_attempts=[]
    def retain(error):
        nonlocal primary
        if isinstance(primary,owner.UnclosedOwnership):
            extra=getattr(primary,'secondary_control_errors',[])
            if len(extra)<16:extra.append(repr(error))
            primary.secondary_control_errors=extra
        elif primary is None or not isinstance(error,Exception):primary=error
    def healthy():
        io.healthy(pump,'held-parent',empty_stderr=True)
    def wait(predicate,deadline):
        while True:
            healthy();require(capture.now_ns()<=deadline,'an expired held protocol operation')
            if predicate():return
            left=deadline-capture.now_ns();require(left>0,'an expired held protocol operation')
            pump.tick(min(.002,left/NS))
    def command(value,deadline):
        pump.tick(0);healthy()
        while True:
            moment=capture.now_ns();require(moment<deadline,'a late held command write')
            copy.deepcopy(stream).written(value,moment,moment,1)
            start=capture.now_ns()
            try:count=io.write_pipe(row['process'].stdin.fileno(),value.encode('ascii'))
            except (BlockingIOError,InterruptedError):
                left=deadline-capture.now_ns();require(left>0,'a late held command write');pump.tick(min(.002,left/NS));continue
            end=capture.now_ns();stream.written(value,start,end,count);return
    pump=owner.OwnedPump(output/'capture')
    try:
        row=pump.spawn('held-parent',[str(executable)],cwd=context['source'].root,env=environment,stdin_pipe=True,
            observe_exit=True,retention_limits=dict(stdout=held_writer.LIMIT,stderr=held_writer.LIMIT))
        try:
            stream=held_writer.HeldStream(row['pid'],os.getpid(),row['spawn_start_ns'])
            os.set_blocking(row['process'].stdin.fileno(),False)
            row['callbacks']['stdout']=lambda chunk:stream.feed(chunk,capture.now_ns())
            row['end_callbacks']['stdout']=lambda:stream.finish(capture.now_ns())
        except BaseException as error:
            row['setup_error']='I failed held protocol setup: '+repr(error);raise
        wait(lambda:stream.ready is not None,capture.now_ns()+2*NS)
        command('g',capture.now_ns()+2*NS);wait(lambda:stream.started is not None,capture.now_ns()+2*NS)
        g_received=stream.rows[1]['received_ns'];pump.arm_exit_coverage('held-parent',capture.now_ns())
        raw,pc=io.collect_query(pump,'held-pre',helper,parent_pid=row['pid'],child_pid=stream.ready['writer'],executable=executable,
            cwd=context['source'].root,env=environment,deadline_ns=g_received+product.phase.REACTION_NS,watched=['held-parent'])
        packets['held-pre']=raw;pre=product.identity.parse_query(raw);live=product.identity.validate_query(pre,**pc)
        command('x',g_received+200_000_000);wait(lambda:stream.exiting is not None,g_received+300_000_000)
        x_received=stream.rows[2]['received_ns']
        wait(lambda:row['exit_notice'].notice_ns is not None,x_received+NS)
        notice=row['exit_notice'].notice_ns
        raw,dc=io.collect_query(pump,'held-detached',helper,parent_pid=row['pid'],child_pid=stream.ready['writer'],executable=executable,
            cwd=context['source'].root,env=environment,deadline_ns=notice+product.phase.REACTION_NS,watched=['held-parent'])
        packets['held-detached']=raw;detached_packet=product.identity.parse_query(raw)
        held_writer.detached.decode_detached(detached_packet,dc,live['generations'])
        group_before=capture.now_ns()
        try:pgid=capture.get_process_group(stream.ready['writer'])
        except BaseException as error:raise HeldWriterUnresolved(pump,error)
        group_after=capture.now_ns()
        if pgid!=row['pid']:raise HeldWriterUnresolved(pump,ValueError('I refuse a changed held writer process group.'))
        group=dict(before_ns=group_before,after_ns=group_after,pid=stream.ready['writer'],pgid=pgid)
        require(all(pump.done(label) for label in pump.children if label!='held-parent'),'an active helper at the held refusal')
        while True:
            healthy();require(row['terminal_ns'] is None and all(s['end'] is None for s in row['channels'].values()),
                'early held EOF or ordinary reap')
            try:pump.tick(.002)
            except capture.ExitCaptureRefusal as refusal:
                require(type(refusal) is capture.ExitCaptureRefusal and refusal.label=='held-parent' and refusal.row is row,
                    'a foreign held deadline refusal')
                break
        pre_cleanup=dict(checked_ns=capture.now_ns(),parent_returncode=row['process'].returncode,terminal_ns=row['terminal_ns'],
            stdout_end=row['channels']['stdout']['end'],stderr_end=row['channels']['stderr']['end'],
            stdout_zero_ns=row['channels']['stdout']['first_read_zero_ns'],stderr_zero_ns=row['channels']['stderr']['first_read_zero_ns'],
            stdout_processing_ns=row['channels']['stdout']['eof_processing_complete_ns'],stderr_processing_ns=row['channels']['stderr']['eof_processing_complete_ns'],
            exit_refusals=copy.deepcopy(row['exit_refusals']))
        refs=pre_cleanup['exit_refusals'];require(len(refs)==2 and [r['message'] for r in refs]==[held_writer.DEADLINE_REFUSAL,held_writer.TICK_REFUSAL] and
            all(set(r)=={'message','monotonic_ns'} and type(r['monotonic_ns']) is int for r in refs),
            'a different held public-tick refusal')
        require(all(v is None for k,v in pre_cleanup.items() if k not in ('checked_ns','exit_refusals')) and
            notice+2*NS<=refs[0]['monotonic_ns']<=refs[1]['monotonic_ns']<=pre_cleanup['checked_ns']<=notice+2*NS+held_writer.GAP,
            'a late, early-EOF or reaped held refusal')
        count=len(row['exit_iterations']);coverage_start=row['exit_coverage_index'];cleanup_deadline=notice+7*NS
        try:
            completed=pump.kill_owned('held-parent',held_writer.REASON,process_group=True)
            require(completed is True,'a missing held group cleanup action')
        except Exception as error:raise HeldWriterUnresolved(pump,error)
        if row['forced_actions'][-1].get('reserved_group_absent'):
            raise HeldWriterUnresolved(pump,ProcessLookupError('I refuse an absent held writer group.'))
        with pump.failure_drain():
            while not pump.done('held-parent'):
                left=cleanup_deadline-capture.now_ns()
                if left<=0:raise HeldWriterUnresolved(pump,TimeoutError('I lack held cleanup EOF/reap by my fixed deadline.'))
                pump.tick(min(.002,left/NS))
        for index,offset in enumerate(held_writer.OFFSETS):
            scheduled=row['terminal_ns']+offset;deadline=min(scheduled+product.phase.REACTION_NS,cleanup_deadline)
            require(scheduled<deadline,'missing time for a required held absence slot')
            with pump.failure_drain():
                while capture.now_ns()<scheduled:
                    left=scheduled-capture.now_ns();pump.tick(min(.002,max(0,left/NS)))
            label='held-absence-'+str(index)
            raw,ac=io.collect_query_after_refusal(pump,label,helper,parent_pid=row['pid'],child_pid=stream.ready['writer'],executable=executable,
                cwd=context['source'].root,env=environment,deadline_ns=deadline)
            packets[label]=raw;absence_packets.append(raw)
            try:state=held_writer.detached.decode_after_cleanup(product.identity.parse_query(raw),ac,live['generations'])['state']
            except BaseException as error:raise HeldWriterUnresolved(pump,error)
            absence_attempts.append(dict(label=label,scheduled_ns=scheduled,state=state,context=ac,bytes=len(raw),sha256=sha(raw)))
            if state=='absent':break
        record=held_writer.record_from_row(row,generations=live['generations'],g_ack_ns=stream.started['after_ns'],
            pre_cleanup=pre_cleanup,absence_attempts=absence_attempts)
        data['row_policy']=sampler_policy.capture_held(row)
        require(row is pump.children['held-parent'] and data['row_policy']['pid']==record['parent_pid'],
            'changed held-parent row identity')
        lifecycle=held_writer.bind_lifecycle(record,pre_packet=pre,pre_context=pc,detached_packet=detached_packet,
            detached_context=dc,absence_packets=absence_packets,protocol=stream.result,group=group,
            iterations=copy.deepcopy(row['exit_iterations'][coverage_start:count]))
        product.image_after(executable,disk,row,image_identity)
        data.update(guard=record,lifecycle=lifecycle,protocol=stream.result,pre_context=pc,detached_context=dc,
            writer_group=group,disk_guard=disk,coverage_count=count,coverage_start_index=coverage_start)
    except BaseException as error:retain(error)
    try:
        manifest=product.finish_owned(pump,None,cleanup)
        if primary is None and pump._owner_closed and pump._pending_signal is None:
            require(not any(cleanup.get(name+'_error_count',0) for name in ('clock','cleanup','drain','finalization','publication')),
                'held-control finalization errors')
            data['owner_manifest_storage'],data['owner_manifest_readback']=publication.retained_readback(manifest,output/'manifest.json',pump.final_manifest_storage)
            data['final_custody']=held_writer.bind_finalized(data['guard'],pump,manifest,owner_io=io,protocol=stream.result,
                query_packets=packets,argv=[str(executable)])
            require(row is pump.children['held-parent'] and data['row_policy']['pid']==data['guard']['parent_pid'],
                'changed finalized held-parent row identity')
            sampler_policy.verify_unchanged_held(data['row_policy'],row)
            require(held_writer.record_from_row(row,generations=live['generations'],g_ack_ns=stream.started['after_ns'],
                pre_cleanup=pre_cleanup,absence_attempts=absence_attempts)==data['guard'],'changed held record after finalization')
            require(set(os.listdir(output))=={'capture','manifest.json'} and set(os.listdir(pump.directory))==
                {p['label']+'.'+c for p in manifest['processes'] for c in ('stdout','stderr')},'unexpected held output/capture entries')
            after=prepared_unchanged(context);require(before==after,'changed prepared context across held writer control')
    except BaseException as error:retain(error)
    if row is not None and primary is not None and any(s['end']!='eof' for s in row['channels'].values()) and not isinstance(primary,owner.UnclosedOwnership):
        primary=HeldWriterUnresolved(pump,primary)
    if not pump._owner_closed and not isinstance(primary,owner.UnclosedOwnership):primary=owner.UnclosedOwnership(pump,primary)
    elif pump._pending_signal is not None and not isinstance(primary,owner.UnclosedOwnership):primary=owner.ControllerInterrupted(pump._pending_signal,manifest=pump.final_manifest)
    if primary is not None:
        primary.native_control_cleanup=cleanup;primary.native_control_manifest=pump.final_manifest
        if isinstance(primary,owner.UnclosedOwnership):primary.manifest=pump.final_manifest
        raise primary
    return dict(kind='native_held_writer_source_result',contract=contract,data=data,prepared_context=after,
        remaining_matrix_not_qualified=True,kill_causation_established=False,kernel_delivery_bound_established=False,
        descriptive_raw_report_valid=False,**{name:False for name in product.phase.FALSE_CLAIMS})
