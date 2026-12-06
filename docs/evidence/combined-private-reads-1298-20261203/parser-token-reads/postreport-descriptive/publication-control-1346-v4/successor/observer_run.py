"""I sequence fixed run actions; entry, reader and native admission stay separate.

I expose no CLI. My trusted caller first admits my complete external manifest.
My own success is pending independent readback, never release acceptance.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import types

MAX_DOCUMENT=64*1024*1024
MAX_INPUT=16*1024*1024
MAX_TOTAL=128*1024*1024
MAX_FILES=512
LABELS=('live','wrong-parent','nonfatal','alarm','forced','held-writer')
GIT_KEYS=frozenset(('kind','fingerprint_algorithm','root_fingerprint','home_fingerprint','environment_fingerprint',
 'job_fingerprint','host_fingerprint','git_tool_fingerprint','query_fingerprint','origin_mapping_fingerprint',
 'option_rows','origin_files','initial_double_query_checked','configuration_keys_exported','configuration_values_exported',
 'private_captures_exported','collector_trusted','authenticated_host_attestation','git_transitive_tools_qualified',
 'native_controls_qualified','whole_main_approved','release_accepted'))


class RunRefusal(RuntimeError):pass


def require(value,message):
    if not value:raise RunRefusal('I refuse '+message+'.')


def _environment():return dict(os.environ)


def _nonfinite(value):raise RunRefusal('I refuse nonfinite run data.')


def _sha(raw):return hashlib.sha256(raw).hexdigest()


def _raw_shape(value):
    infinity=float('inf');active=set();completed={}
    frames=[(None,value,iter((value,)))]
    while frames:
        identity,container,children=frames[-1]
        try:item=next(children)
        except StopIteration:
            frames.pop()
            if identity is not None:
                active.remove(identity);completed[identity]=container
            continue
        kind=type(item)
        if item is None or kind is str or kind is int or kind is bool:continue
        if kind is float:
            require(item==item and -infinity<item<infinity,'a nonfinite raw run float')
            continue
        require(kind is dict or kind is list or kind is tuple,'a non-builtin raw run value')
        identity=id(item)
        require(identity not in active,'a cyclic raw run graph')
        if identity in completed:
            require(completed[identity] is item,'a changed raw run identity')
            continue
        if kind is dict:
            require(all(type(key) is str for key in item),'a non-string raw run key')
            children=iter(item.values())
        else:children=iter(item)
        active.add(identity);frames.append((identity,item,children))


def _equivalent_json(left,right):
    _raw_shape(left);_raw_shape(right)
    def dictionary_pairs(first,second):
        for key in first:yield first[key],second[key]
    completed={};frames=[(None,left,right,iter(((left,right),)))]
    while frames:
        identity,first,second,children=frames[-1]
        try:a,b=next(children)
        except StopIteration:
            frames.pop()
            if identity is not None:completed[identity]=(first,second)
            continue
        ak=type(a);bk=type(b)
        array_a=ak is list or ak is tuple;array_b=bk is list or bk is tuple
        if (array_a and array_b) or (ak is dict and bk is dict):
            identity=(id(a),id(b))
            if identity in completed:
                saved=completed[identity]
                require(saved[0] is a and saved[1] is b,'a changed run comparison identity')
                continue
        if array_a or array_b:
            if not (array_a and array_b) or len(a)!=len(b):return False
            children=zip(a,b)
        elif ak is not bk:return False
        elif ak is dict:
            if a.keys()!=b.keys():return False
            children=dictionary_pairs(a,b)
        else:
            if a!=b:return False
            if ak is float and a==0 and float.__repr__(a)!=float.__repr__(b):return False
            continue
        frames.append((identity,a,b,children))
    return True


def _source_uid_value():
    value=os.geteuid();require(type(value) is int and 0<=value<=2**32-1,'an invalid fixed-run source UID')
    return value


class FixedRun:
    def __init__(self,bundle,core):
        require(not hasattr(self,'_consumed'),'reinitializing a fixed run')
        self._bundle=bundle;self._core=core;self._consumed=False;self._completed=False;self._active=None
        self._trace=[];self._documents={};self._resources={};self._product_authorizations=0
        self._uid_constructing=True;self._source_uid=None
        try:
            self._guard();self._source_uid=_source_uid_value()
        finally:self._uid_constructing=False

    def _guard(self):
        self._bundle.require_active()
        controllers=[r for r in self._bundle._modules if r['file']=='native_controller.py' and r['executed'] is True]
        runs=[r for r in self._bundle._modules if r['file']=='observer_run.py' and r['executed'] is True]
        require(type(self._core) is types.ModuleType and len(controllers)==1 and controllers[0]['module'] is self._core,
            'a foreign or ambiguous fixed-run controller')
        require(len(runs)==1 and runs[0]['module'].FixedRun is type(self),'a foreign or ambiguous fixed-run class')
        if self._uid_constructing is not True:self._require_uid()

    def _require_uid(self):
        require(type(self._source_uid) is int and 0<=self._source_uid<=2**32-1,'an uninitialized fixed-run source UID')
        require(_source_uid_value()==self._source_uid,'a changed fixed-run source UID')

    def _source_identity(self):
        self._guard();require(self._uid_constructing is False,'an unfinished fixed-run UID constructor')
        return dict(kind='reported_fixed_run_effective_uid_v1',effective_uid=self._source_uid,
            boundary_policy='checked_at_fixed_run_boundaries',host_authenticated=False)

    def _stage(self,name,action):
        self._guard();require(self._uid_constructing is False,'an unfinished fixed-run UID constructor');require(self._active is None,'nested fixed-run boundaries')
        self._active=name;self._trace.append(name)
        try:return self._bundle.call_owned_stage(action)
        finally:self._active=None

    def _normalize(self,value):
        _raw_shape(value)
        raw=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
        require(len(raw)<=MAX_DOCUMENT,'oversized run JSON')
        return json.loads(raw,object_pairs_hook=self._core.product.phase.unique_object,parse_constant=_nonfinite)

    def _preflight(self):
        self._bundle.verify_disk();raw=self._bundle._manifest_raw
        require(type(raw) is bytes and _sha(raw)==self._bundle.expected_sha256,'changed fixed-run manifest')
        document=json.loads(raw,object_pairs_hook=self._core.product.phase.unique_object,parse_constant=_nonfinite)
        require(type(document) is dict and set(document)=={'schema','entry','files','python_files'} and
            type(document['schema']) is int and document['schema']==1 and document['entry']=='native_controller.py',
            'a different fixed-run manifest schema')
        files=document['files'];code=document['python_files']
        require(type(files) is dict and 1<=len(files)<=MAX_FILES and type(code) is list and
            all(type(n) is str for n in code) and code==sorted(set(code)) and set(code)<=set(files),
            'a malformed fixed-run input inventory')
        require(set(files)==set(self._bundle._raw) and set(code)==self._bundle._python,
            'different verified manifest roles')
        require({'observer_bootstrap.py','observer_run.py','main_git_context.py','native_controller.py'}<=set(files) and
            {'observer_run.py','main_git_context.py','native_controller.py'}<=set(code) and 'observer_bootstrap.py' not in code,
            'missing or conflicting fixed-run code roles')
        require(not any(r['file']=='main_git_context.py' and r['executed'] is True for r in self._bundle._modules),
            'a preexisting Git context module')
        entries=[];inventory=[];total=0
        for name,row in sorted(files.items()):
            require(type(name) is str and re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}',name) is not None,
                'an indirect retained bundle name')
            body=self._bundle.verified_bytes(name);total+=len(body)
            require(type(body) is bytes and 0<len(body)<=min(MAX_INPUT,self._core.MAX_FILE) and total<=MAX_TOTAL,
                'empty or oversized fixed-run inputs')
            require(type(row) is dict and set(row)=={'bytes','sha256'} and type(row['bytes']) is int and
                row['bytes']==len(body) and row['sha256']==_sha(body),'different retained bundle bytes')
            path='files/'+name;entries.append((path,body,0o600))
            inventory.append(dict(name=name,role='code' if name in code else 'data',bytes=len(body),sha256=_sha(body),path=path))
        self._manifest=raw;self._entries=entries
        observer=self._core.snapshots(self._core.observer_paths());self._observer_check(observer)
        self._observer_initial={key:dict(value) for key,value in observer.items()}
        self._inventory=dict(kind='declared_verified_source_bundle_only',external_manifest_sha256=self._bundle.expected_sha256,
            manifest_bytes=len(raw),manifest_sha256=_sha(raw),files=inventory,complete_transitive_inventory_proved=False,
            retained_bootstrap_bytes_bound_to_executing_bootstrap=False)

    def _directory(self,path,*,create=False):
        if create:path.mkdir(mode=0o700,exist_ok=False)
        value=os.stat(path,follow_symlinks=False)
        require(path==path.resolve(strict=True) and stat.S_ISDIR(value.st_mode) and
            stat.S_IMODE(value.st_mode)==0o700 and value.st_uid==os.geteuid(),'changed fixed-run directory custody')
        return (value.st_dev,value.st_ino,value.st_mode,value.st_uid,value.st_gid)

    def _inodes(self):
        value=os.statvfs(self._root).f_favail
        require(type(value) is int and value>1000,'insufficient observed free inodes')

    def _layout(self):
        self._environment=_environment();self._root=self._core.admission.ROOT
        require(type(self._root) is Path or isinstance(self._root,Path),'a nonpath admitted root')
        self._root=self._root.resolve(strict=True)
        self._output=self._core.local_path(self._root,'.test_output/postreport-descriptive-native')
        parent=Path(self._environment['RUNNER_TEMP']).resolve(strict=True)
        for other in (self._bundle.root,parent):
            require(not self._output.is_relative_to(other) and not other.is_relative_to(self._output),
                'a fixed-run output overlapping source bundle or private captures')
        require(not os.path.lexists(self._output),'a reused fixed-run output')
        self._inodes();self._output.parent.mkdir(parents=True,exist_ok=True)
        self._directory(self._output,create=True);self._directory_marks={}
        for label in ('controls','resources','documents'):
            path=self._output/label;self._directory_marks[path]=self._directory(path,create=True)
        self._directory_marks[self._output]=self._directory(self._output)

    def _layout_unchanged(self):
        for path,mark in self._directory_marks.items():require(self._directory(path)==mark,'changed run layout identity')
        require(_environment()==self._environment,'changed fixed-run actual environment')

    def _git_projection(self,value):
        value=self._normalize(value)
        require(type(value) is dict and set(value)==GIT_KEYS and value['kind']=='last_checked_effective_git_configuration_custody_only'
            and value['fingerprint_algorithm']=='private-keyed-BLAKE2b-256','a different public Git projection')
        for name in ('root','home','environment','job','host','git_tool','query','origin_mapping'):
            require(type(value[name+'_fingerprint']) is str and re.fullmatch('[0-9a-f]{64}',value[name+'_fingerprint']) is not None,
                'an invalid public Git fingerprint')
        require(value['initial_double_query_checked'] is True and value['collector_trusted'] is True and
            all(value[n] is False for n in ('configuration_keys_exported','configuration_values_exported','private_captures_exported',
                'authenticated_host_attestation','git_transitive_tools_qualified','native_controls_qualified','whole_main_approved','release_accepted')),
            'an inflated public Git claim')
        require(type(value['option_rows']) is int and 0<=value['option_rows']<=4096 and
            type(value['origin_files']) is list and len(value['origin_files'])<=64,'invalid public Git counts')
        keys={'st_dev','st_ino','st_mode','st_nlink','st_uid','st_gid','st_size','st_mtime_ns','st_ctime_ns'}
        for row in value['origin_files']:
            require(type(row) is dict and set(row)=={'path_fingerprint','contents_fingerprint','scopes','metadata'} and
                type(row['metadata']) is dict and set(row['metadata'])==keys and all(type(v) is int for v in row['metadata'].values()),
                'invalid public Git origin metadata')
            require(all(type(row[k]) is str and re.fullmatch('[0-9a-f]{64}',row[k]) is not None for k in ('path_fingerprint','contents_fingerprint')) and
                type(row['scopes']) is list and bool(row['scopes']) and all(type(s) is str and s in ('system','global','local','worktree') for s in row['scopes'])
                and len(set(row['scopes']))==len(row['scopes']),'invalid public Git origin projection')
        return value

    def _git_check(self):
        value=self._git_projection(self._git.verify());require(value==self._git_initial,'changed public Git continuity')

    def _observer_check(self,observer):
        paths=self._core.observer_paths();root=self._bundle.root
        require(type(paths) is list and all(type(path) is type(root) and path.parent==root for path in paths) and
            len({str(path) for path in paths})==len(paths),'indirect or repeated observer bundle paths')
        require(type(observer) is dict and all(type(key) is str for key in observer) and
            set(observer)=={str(path) for path in paths},'different observer bundle map keys')
        manifest=json.loads(self._manifest,object_pairs_hook=self._core.product.phase.unique_object,parse_constant=_nonfinite)
        require(self._manifest==self._bundle._manifest_raw,'changed observer manifest binding')
        fields={'device':0,'inode':1,'mode':2,'links':3,'size':6,'mtime_ns':7,'ctime_ns':8}
        for path in paths:
            name=path.name;row=observer[str(path)];body=self._bundle.verified_bytes(name)
            require(type(row) is dict and set(row)==set(fields)|{'path','sha256'} and
                all(type(row[key]) is int for key in fields) and type(row['path']) is type(row['sha256']) is str,
                'a malformed exact observer metadata row')
            mark=self._bundle._metadata[name];entry=manifest['files'][name]
            require(type(mark) is tuple and len(mark)==9 and all(type(value) is int for value in mark) and
                all(row[key]==mark[index] for key,index in fields.items()),'different verified observer physical custody')
            require(type(body) is bytes and len(body)>0 and row['path']==str(path) and
                row['size']==entry['bytes']==len(body) and row['sha256']==entry['sha256']==_sha(body),
                'different verified observer source bytes')

    def execution_residuals(self):
        self._guard();source=self._context['source'];provider=self._core.admission.provider
        plans=(('scripts/ci_select_capture_clang.py','whole_module',None),
            ('scripts/ci_selfhosted_compound_audit.py','whole_frozen_guard',provider.GUARD_SHA),
            ('scripts/ci_current_emitter_cpu.py','provider_bytes_ast_only',provider.CONTROLLER_SHA))
        rows=[]
        for path,form,pinned in plans:
            digest=source.sources[path]['sha256']
            require(type(digest) is str and re.fullmatch(r'[0-9a-f]{64}',digest) is not None and
                (pinned is None or digest==pinned),'different admitted repo-tree execution digest')
            rows.append(dict(path=path,form=form,admitted_sha256=digest,outside_verified_bundle=True,
                bootstrap_ast_scan_checked=False,executable_closure_qualified=False))
        return dict(kind='unqualified_repo_tree_execution_admission',admitted_digests_only=True,sources=rows,
            open_boundaries=['Git configuration-driven execution','transitive tools','stdlib and launcher trust'],
            git_configuration_execution=dict(kind='unqualified_git_configuration_execution',policy='record_only_no_key_policy',
                route_inventory='declared_source_routes_only',unowned_git_routes_present=True,
                configuration_policy_enforced=False,configuration_child_census_checked=False,transitive_execution_qualified=False,
                absence_of_configuration_execution_established=False,fingerprints_establish_execution_policy=False,
                configuration_keys_exported=False,configuration_values_exported=False,
                routes=[dict(file='native_admission.py',symbol='git',argv0='/usr/bin/git',root_process_owned=False),
                    dict(file='guard_commands.py',symbol='PinnedCommands.check_output',argv0='/usr/bin/git',root_process_owned=False),
                    dict(file='main_git_context.py',symbol='GitContext._query',argv0='/usr/bin/git',root_process_owned=True)]))

    def _prepared_check(self):
        self._layout_unchanged();self._observer_check(self._context['observer'])
        require(self._context['observer']==self._observer_initial,'changed initial observer bundle map')
        value=self._normalize(self._core.prepared_unchanged(self._context))
        require(value['observer']==self._normalize(self._context['observer']) and
            value['helpers']==self._normalize(self._context['helpers']),'different prepared observer/helper records')
        require(_equivalent_json(value['observer'],self._context['observer']) and
            _equivalent_json(value['helpers'],self._context['helpers']),'different exact prepared observer/helper types')
        if hasattr(self,'_prepared'):
            require(value==self._prepared,'changed prepared run context')
            require(_equivalent_json(value,self._prepared),'changed exact prepared run types')
        return value

    def _json_mode(self,path):
        status=os.stat(path,follow_symlinks=False)
        require(stat.S_ISREG(status.st_mode) and stat.S_IMODE(status.st_mode)==0o600 and
            status.st_nlink==1 and status.st_uid==os.geteuid(),'changed run JSON file mode or custody')

    def _publish(self,label,value):
        self._inodes();require(label not in self._documents,'repeated run document publication')
        value=self._normalize(value);path=self._output/'documents'/(label+'.json');storage={}
        self._core.publication.publish(value,path,storage,limit=MAX_DOCUMENT)
        self._core.publication.readback(value,path,storage,limit=MAX_DOCUMENT);self._json_mode(path)
        reference=dict(path=str(path.relative_to(self._output)),bytes=storage['bytes'],sha256=storage['sha256'])
        self._documents[label]=(value,path,storage,reference)
        return reference

    def _retain_bundle(self):
        self._inodes();self._bundle.verify_disk();root=self._output/'verified-bundle'
        self._directory_marks[root]=self._directory(root,create=True)
        self._directory_marks[root/'files']=self._directory(root/'files',create=True)
        entries=[*self._entries,('manifest.json',self._manifest,0o600)]
        self._retained=self._core.RestoredFiles(root,entries);self._retained.install()
        self._inventory_path=root/'inventory.json';self._inventory_storage={}
        self._core.publication.publish(self._inventory,self._inventory_path,self._inventory_storage,limit=MAX_DOCUMENT)
        self._retention_check()

    def _retention_check(self):
        self._layout_unchanged();self._bundle.verify_disk();self._retained.verify()
        self._core.publication.readback(self._inventory,self._inventory_path,self._inventory_storage,limit=MAX_DOCUMENT)
        self._json_mode(self._inventory_path)

    def _preparation_inputs(self):
        state=self._context['restored'].evidence()
        intent=dict(root=state['root'],complete=False,files={},plan=state['plan'])
        expected={'restore-intent':(self._output/'fixed-preparation/restore-intent.json',intent),
            'original-resources':(self._output/'fixed-preparation/inputs/resource-admission.original.json',
                self._context['retained']['documents']['resource-admission'])}
        self._preparation_records={}
        for label,(path,value) in expected.items():
            raw,metadata=self._core.files.snapshot(path,1024*1024);self._json_mode(path)
            actual=json.loads(raw,object_pairs_hook=self._core.product.phase.unique_object,parse_constant=_nonfinite)
            require(self._normalize(actual)==self._normalize(value),'different original preparation input')
            require(_equivalent_json(actual,value),'different exact original preparation types')
            self._preparation_records[label]=(path,metadata,len(raw),_sha(raw))

    def _preparation_readback(self):
        for path,metadata,size,digest in self._preparation_records.values():
            raw,current=self._core.files.snapshot(path,1024*1024);self._json_mode(path)
            require(current==metadata and len(raw)==size and _sha(raw)==digest,'changed original preparation input custody')

    def _resource_policy(self,value):
        require(type(value) is dict and set(value)=={'disks','memory'} and type(value['disks']) is list and len(value['disks'])==3,
            'a different frozen resource schema')
        paths=[str(self._root),self._environment['RUNNER_TEMP'],'/tmp']
        for row,path in zip(value['disks'],paths):
            require(type(row) is dict and set(row)=={'path','free','total'} and row['path']==path and
                type(row['free']) is int and type(row['total']) is int and row['total']>0 and row['free']>=20*1024**3 and
                row['free']/row['total']>=.10,'insufficient or different frozen disk resources')
        memory=value['memory']
        require(type(memory) is dict and set(memory)=={'MemTotal','MemAvailable','vm_stat','page_size'} and
            all(type(memory[n]) is int for n in ('MemTotal','MemAvailable','page_size')) and memory['MemTotal']>0 and
            memory['MemAvailable']/memory['MemTotal']>.10 and memory['page_size']>0 and type(memory['vm_stat']) is str,
            'insufficient or different frozen memory resources')

    def _refresh(self,label):
        self._layout_unchanged();self._inodes();directory=self._output/'resources'/label
        self._directory_marks[directory]=self._directory(directory,create=True)
        self._context['source'].binding.guard.admission(self._context['source'].root,directory)
        path=directory/'admission.json';raw,metadata=self._core.files.snapshot(path,1024*1024)
        value=json.loads(raw,object_pairs_hook=self._core.product.phase.unique_object,parse_constant=_nonfinite)
        self._resource_policy(value);self._resources[label]=(path,metadata,_sha(raw))

    def _false_claims(self,value):
        require(value['descriptive_raw_report_valid'] is False and
            all(value[name] is False for name in self._core.product.phase.FALSE_CLAIMS),'an inflated run component claim')

    def _control_result(self,label,value):
        require(type(value) is dict,'a non-dict raw control result')
        value=self._normalize(value);self._false_claims(value)
        kinds={'live':'native_live_fixture_source_result','wrong-parent':'native_identity_fixture_source_result',
            'nonfatal':'native_identity_fixture_source_result','alarm':'native_alarm_fixture_source_result',
            'forced':'native_forced_fixture_source_result','held-writer':'native_held_writer_source_result'}
        common={'kind','data','prepared_context','remaining_matrix_not_qualified','descriptive_raw_report_valid',*self._core.product.phase.FALSE_CLAIMS}
        extra={'live':set(),'wrong-parent':{'control'},'nonfatal':{'control'},'alarm':{'contract'},
            'forced':{'contract','attach_or_suspension_established','kill_causation_established'},
            'held-writer':{'contract','kill_causation_established','kernel_delivery_bound_established'}}[label]
        require(set(value)==common|extra and value['kind']==kinds[label] and type(value['data']) is dict and
            value['remaining_matrix_not_qualified'] is True and value['prepared_context']==self._prepared,'a different fixed control result')
        require(_equivalent_json(value['prepared_context'],self._prepared),'different exact control prepared types')
        if label in ('wrong-parent','nonfatal'):require(value['control']==label,'a different identity control label')
        if label in ('alarm','forced','held-writer'):require(type(value['contract']) is dict,'a malformed control contract')
        for name in extra-{'control','contract'}:require(value[name] is False,'an inflated negative control claim')
        if label in ('forced','held-writer'):
            data=value['data'];receipt=data.get('owner_manifest_readback')
            require(type(data) is dict and type(receipt) is dict and type(receipt.get('uid')) is int and
                type(receipt.get('effective_uid')) is int and receipt['uid']==receipt['effective_uid']==self._source_uid,
                'a control publication UID differing from its fixed run')
        return value

    def _before_native(self,label):
        self._stage(label+'-git',self._git_check)
        self._stage(label+'-prepared',self._prepared_check)
        self._stage(label+'-preparation-inputs',self._preparation_readback)
        self._stage(label+'-resources',lambda:self._refresh(label))

    def _control(self,label,action):
        self._stage(label+'-output',lambda:require(not os.path.lexists(self._output/'controls'/label),'a reused native control output'))
        self._before_native(label)
        result=self._stage(label,lambda:self._control_result(label,action()))
        self._stage(label+'-document',lambda:self._publish(label,result))

    def _readback(self):
        self._retention_check();self._preparation_readback()
        for value,path,storage,unused in self._documents.values():
            self._core.publication.readback(value,path,storage,limit=MAX_DOCUMENT);self._json_mode(path)
        for path,metadata,digest in self._resources.values():
            raw,current=self._core.files.snapshot(path,1024*1024)
            require(current==metadata and _sha(raw)==digest,'changed fresh resource receipt')

    def execute(self,*,archive,metadata,job):
        self._guard();require(self._uid_constructing is False,'an unfinished fixed-run UID constructor');require(not self._consumed,'a second fixed run attempt');self._consumed=True
        require(type(archive) is bytes and len(archive)==self._core.admission.provider.ZIP_BYTES and
            _sha(archive)==self._core.admission.provider.ZIP_SHA,'different admitted fixed-run provider bytes')
        self._stage('manifest',self._preflight);self._stage('layout',self._layout)
        module=self._stage('git-module',lambda:self._bundle.load('fixed_run_git','main_git_context.py'))
        self._git=self._stage('git-context',lambda:module.GitContext(self._bundle,self._core))
        self._git_initial=self._stage('git-evidence',lambda:self._git_projection(self._git.evidence()))
        def prepare():
            context=self._core.prepare(archive=archive,metadata=metadata,job=job,output=self._output/'fixed-preparation')
            require(context['source'].root==self._root and context['toolchain'].environment==self._environment and
                context['native_controls_qualified'] is False and context['product_attempted'] is False and
                context['native_execution_approved'] is False,'different native preparation admission')
            self._observer_check(context['observer'])
            require(context['observer']==self._observer_initial,'different prepared observer admission')
            return context
        self._context=self._stage('prepare',prepare)
        self._prepared=self._stage('prepared',self._prepared_check)
        self._stage('preparation-inputs',self._preparation_inputs)
        self._stage('baseline-resources',lambda:self._resource_policy(self._context['retained']['documents']['resource-admission']))
        self._stage('prepared-document',lambda:self._publish('prepared',self._prepared))
        self._stage('bundle-retention',self._retain_bundle)
        controls=self._output/'controls';c=self._context;n=self._core
        self._control('live',lambda:n.live_fixture_control(c,controls/'live'))
        self._control('wrong-parent',lambda:n.identity_fixture_control(c,controls/'wrong-parent',kind='wrong-parent'))
        self._control('nonfatal',lambda:n.identity_fixture_control(c,controls/'nonfatal',kind='nonfatal'))
        self._control('alarm',lambda:n.alarm_fixture_control(c,controls/'alarm'))
        self._control('forced',lambda:n.forced_fixture_control(c,controls/'forced'))
        self._control('held-writer',lambda:n.held_writer_control(c,controls/'held-writer'))
        target=self._output/'single-product'
        self._stage('product-output',lambda:self._directory(target,create=True));self._before_native('product')
        self._product_authorizations=1
        packet=self._stage('product',lambda:n.product.capture_product(root=n.admission.ROOT,output=target,
            expected_image=c['provider']['images']['nanoc_c'],query_executable=c['helpers']['query_identity']['path'],environment=c['toolchain'].environment))
        def product_result():
            require(type(packet) is dict,'a non-dict raw product result')
            value=self._normalize(packet);self._false_claims(value)
            require(value['kind']=='single_original_product_capture_data_only' and value['classification']=='product_capture_data_valid' and
                type(value['attempt_count']) is int and value['attempt_count']==1 and type(value['sample_attempt_count']) is int and
                value['sample_attempt_count']==1 and type(value['command_seconds']) is int and value['command_seconds']==300 and
                type(value['shadow_seconds']) is int and value['shadow_seconds']==10 and
                value['provider_and_same_job_native_admission_not_checked'] is True,'a different sole product result')
            return self._publish('product',value)
        self._stage('product-document',product_result)
        self._stage('final-git',self._git_check);self._stage('final-prepared',self._prepared_check)
        self._stage('final-readback',self._readback)
        def finish():
            self._inodes()
            require(tuple(self._resources)==(*LABELS,'product') and set(self._documents)=={'prepared',*LABELS,'product'},'an incomplete fixed run inventory')
            envelope=self._normalize(dict(kind='fixed_observer_run_body_source_result',classification='fixed_run_completed_pending_independent_readback',
                product=n.admission.PRODUCT,controls=list(LABELS),product_authorizations=self._product_authorizations,
                stages=list(self._trace),documents={label:row[3] for label,row in self._documents.items()},
                resources={label:dict(path=str(row[0].relative_to(self._output)),sha256=row[2]) for label,row in self._resources.items()},
                preparation_inputs={label:dict(path=str(row[0].relative_to(self._output)),bytes=row[2],sha256=row[3]) for label,row in self._preparation_records.items()},
                verified_bundle=self._inventory,git_custody=self._git_initial,native_controls_returned_normally=True,
                source_identity=self._source_identity(),
                repo_tree_execution=self.execution_residuals(),
                whole_main_approved=False,independent_full_reader_checked=False,retained_bootstrap_bytes_bound_to_executing_bootstrap=False,
                descriptive_raw_report_valid=False,**{name:False for name in n.product.phase.FALSE_CLAIMS}))
            storage={};path=self._output/'run-envelope.json'
            n.publication.publish(envelope,path,storage,limit=MAX_DOCUMENT)
            n.publication.readback(envelope,path,storage,limit=MAX_DOCUMENT);self._json_mode(path)
            return dict(envelope=envelope,storage=storage)
        result=self._stage('envelope',finish);self._completed=True;return result
