"""I admit one fixed observer run; my receipt still needs trusted outer exit/readback.

My launcher trusts this file, Python and stdlib before execution. It supplies FD2
as a pipe/socket/character device and captures diagnostics outside this process.
My self-read proves consistency only. I grant no native or release approval.
"""
import sys

_STARTUP_OK=False
try:
    f=sys.flags
    if not (sys.version_info>=(3,11) and
        f.isolated==f.no_site==f.no_user_site==f.ignore_environment==f.dont_write_bytecode==f.safe_path==1
        and f.optimize==0 and not f.inspect and not f.interactive and 'site' not in sys.modules):
        raise SystemExit(70)
    if 'posix' not in sys.builtin_module_names or '_thread' not in sys.builtin_module_names:raise SystemExit(70)
    if type(sys.modules) is not dict:raise SystemExit(70)
    _PRELOADED_POSIX=sys.modules.get('posix');_PRELOADED_THREAD=sys.modules.get('_thread')
    if _PRELOADED_POSIX is None or _PRELOADED_THREAD is None:raise SystemExit(70)
    import posix
    import _thread
    if posix is not _PRELOADED_POSIX or _thread is not _PRELOADED_THREAD:raise SystemExit(70)
    for descriptor in (0,1,2):posix.fstat(descriptor)
    status=posix.fstat(2)
    if status.st_mode&0o170000 not in (0o010000,0o020000,0o140000):raise SystemExit(70)
    _STDERR=(status.st_dev,status.st_ino,status.st_mode,status.st_rdev)
    if set(sys._current_frames())!={_thread.get_ident()} or _thread._count()!=0:raise SystemExit(70)
    if not all(type(p) is str and p.startswith('/') for p in sys.path):raise SystemExit(70)
    _STARTUP_OK=True
except BaseException:pass
if not _STARTUP_OK:raise SystemExit(70)


def _diagnostic(raw):
    try:
        while raw:
            status=posix.fstat(2)
            if (status.st_dev,status.st_ino,status.st_mode,status.st_rdev)!=_STDERR:break
            count=posix.write(2,raw)
            if type(count) is not int or not 0<count<=len(raw):break
            raw=raw[count:]
    except BaseException:pass


def _hook(kind,error,traceback):_diagnostic(b'I refuse my trusted observer entry.\n')


sys.excepthook=_hook
_ATTEMPTED=False
OPTIONS=('--manifest','--manifest-sha256','--bootstrap-sha256','--entry-sha256',
    '--provider-archive','--provider-metadata','--provider-job')
STAGES=('live','wrong-parent','nonfatal','alarm','forced','held-writer')
MAX_API=1024*1024
MAX_DOCUMENT=64*1024*1024


class EntryRefusal(RuntimeError):pass
class ParseRefusal(ValueError):pass


def _stdlib():
    _preimport()
    global argparse,copy,hashlib,json,math,os,Path,re,stat,threading,types
    import argparse
    import copy
    import hashlib
    import json
    import math
    import os
    from pathlib import Path
    import re
    import stat
    import threading
    import types


def require(value):
    if not value:raise EntryRefusal('I refuse my trusted observer entry.')


_PREIMPORT_BASELINE=None


def _preimport_parts(text):
    require(type(text) is str and 0<len(text)<=4096 and text.startswith('/') and '\0' not in text)
    if text=='/':return ()
    parts=text[1:].split('/')
    require(len(parts)<=256 and all(part and part not in ('.','..') for part in parts))
    return tuple(parts)


def _preimport_mark(status):
    mark=tuple(getattr(status,key) for key in ('st_dev','st_ino','st_mode','st_uid','st_gid'))
    require(all(type(value) is int for value in mark))
    return mark


def _preimport_record(marks,text,status):
    mark=None if status is None else _preimport_mark(status)
    if text in marks:require(marks[text]==mark)
    marks[text]=mark


def _preimport_walk(text,kind,owners,marks,*,missing=False,final_strict=True):
    parts=_preimport_parts(text)
    paths=['/']+['/'+ '/'.join(parts[:end]) for end in range(1,len(parts)+1)]
    for index,path in enumerate(paths):
        final=index==len(paths)-1
        try:status=posix.lstat(path)
        except FileNotFoundError:
            require(final and missing)
            _preimport_record(marks,path,None)
            return None
        require(status.st_mode&0o170000==(kind if final else 0o040000))
        if owners is not None:
            require(status.st_uid in owners and not status.st_mode&(0o022 if final and final_strict else 0o002))
        _preimport_record(marks,path,status)
    return status


def _preimport_below(text,root):return text==root or text.startswith(root.rstrip('/')+'/')


def _preimport():
    # I check one import window against an externally trusted stable installation.
    # I do not authenticate Python, class methods, stdlib bytes or later imports.
    global _PREIMPORT_BASELINE
    f=sys.flags
    require(sys.version_info>=(3,11) and
        f.isolated==f.no_site==f.no_user_site==f.ignore_environment==f.dont_write_bytecode==f.safe_path==1
        and f.optimize==0 and not f.inspect and not f.interactive and 'site' not in sys.modules)
    require(type(sys.modules) is dict and sys.modules.get('posix') is posix is _PRELOADED_POSIX and
        sys.modules.get('_thread') is _thread is _PRELOADED_THREAD)
    require(set(sys._current_frames())=={_thread.get_ident()} and _thread._count()==0)
    require(type(sys.path) is list and len(sys.path)==3 and type(sys.meta_path) is list and len(sys.meta_path)==3 and
        type(sys.path_hooks) is list and len(sys.path_hooks)==2 and type(sys.path_importer_cache) is dict and len(sys.path_importer_cache)<=4096)
    marks={};source=__file__;_preimport_parts(source)
    require(source!='/')
    parent=source.rsplit('/',1)[0] or '/';cwd=posix.getcwd()
    _preimport_walk(source,0o100000,None,marks)
    _preimport_walk(cwd,0o040000,None,marks)
    executable=sys.executable;_preimport_parts(executable);require(executable!='/')
    target=posix.stat(executable);target_mark=_preimport_mark(target)
    require(target.st_mode&0o170000==0o100000 and target.st_mode&0o111 and not target.st_mode&0o022)
    euid=posix.geteuid();require(type(euid) is int)
    owners=frozenset((0,euid,target.st_uid))
    _preimport_walk(executable.rsplit('/',1)[0] or '/',0o040000,owners,marks,final_strict=False)
    anchor=posix.lstat(executable)
    require(anchor.st_uid in owners and anchor.st_mode&0o170000 in (0o100000,0o120000))
    _preimport_record(marks,executable,anchor)
    link=None
    if anchor.st_mode&0o170000==0o120000:
        link=posix.readlink(executable)
        require(type(link) is str and 0<len(link)<=4096 and '\0' not in link)
    else:require(not anchor.st_mode&0o022 and _preimport_mark(anchor)==target_mark)
    stdlib=sys._stdlib_dir;parts=_preimport_parts(stdlib);require(bool(parts))
    zip_path=(stdlib.rsplit('/',1)[0] or '')+'/python'+str(sys.version_info[0])+str(sys.version_info[1])+'.zip'
    dynamic=stdlib+'/lib-dynload'
    require(all(type(item) is str for item in sys.path) and sys.path==[zip_path,stdlib,dynamic])
    for root in sys.path:
        require(not _preimport_below(parent,root) and not _preimport_below(cwd,root))
    # My ZIP must stay absent; only its final FileNotFoundError is admissible.
    require(_preimport_walk(zip_path,0o100000,owners,marks,missing=True) is None)
    _preimport_walk(stdlib,0o040000,owners,marks)
    _preimport_walk(dynamic,0o040000,owners,marks)
    core=sys.modules.get('_frozen_importlib');external=sys.modules.get('_frozen_importlib_external');zip_module=sys.modules.get('zipimport')
    for module,name in ((core,'_frozen_importlib'),(external,'_frozen_importlib_external'),(zip_module,'zipimport')):
        require(type(module) is type(sys) and module.__spec__.name==name and module.__spec__.origin=='frozen')
    meta=(core.BuiltinImporter,core.FrozenImporter,external.PathFinder)
    require(all(actual is expected for actual,expected in zip(sys.meta_path,meta)))
    require(sys.path_hooks[0] is zip_module.zipimporter)
    details=external._get_supported_file_loaders()
    require(type(details) is list and 0<len(details)<=16)
    loaders=[]
    for row in details:
        require(type(row) is tuple and len(row)==2 and type(row[0]) is type and type(row[1]) is list and 0<len(row[1])<=32)
        for suffix in row[1]:
            require(type(suffix) is str and 0<len(suffix)<=128)
            loaders.append((suffix,row[0]))
    reference=external.FileFinder.path_hook(*details);hook=sys.path_hooks[1]
    require(type(hook) is type(_preimport) and hook.__code__ is reference.__code__ and hook.__globals__ is external.__dict__ and
        hook.__defaults__ is reference.__defaults__ is None and hook.__kwdefaults__ is reference.__kwdefaults__ is None)
    closure=hook.__closure__
    require(type(closure) is tuple and len(closure)==2 and closure[0].cell_contents is external.FileFinder)
    closed=closure[1].cell_contents
    require(type(closed) is tuple and len(closed)==len(details))
    for actual,expected in zip(closed,details):
        require(type(actual) is tuple and len(actual)==2 and actual[0] is expected[0] and type(actual[1]) is list and
            len(actual[1])==len(expected[1]) and all(type(suffix) is str for suffix in actual[1]) and actual[1]==expected[1])
    for key,finder in sys.path_importer_cache.items():
        _preimport_parts(key)
        if key==source:require(finder is None);continue
        if key==zip_path:require(finder is None);continue
        require(_preimport_below(key,stdlib) and type(finder) is external.FileFinder and type(finder.path) is str and finder.path==key)
        _preimport_walk(key,0o040000,owners,marks)
        actual=finder._loaders
        require(type(actual) is list and len(actual)==len(loaders))
        for row,expected in zip(actual,loaders):
            require(type(row) is tuple and len(row)==2 and type(row[0]) is str and row[0]==expected[0] and row[1] is expected[1])
    primitive=(source,cwd,executable,stdlib,tuple(sys.path),owners,target_mark,link)
    critical=(core,external,zip_module,*meta,zip_module.zipimporter,external.FileFinder,hook,hook.__code__,hook.__globals__,
        *(row[0] for row in details))
    if _PREIMPORT_BASELINE is not None:
        previous,objects,seen=_PREIMPORT_BASELINE
        require(primitive==previous and len(critical)==len(objects) and all(a is b for a,b in zip(critical,objects)))
        # Removed cache keys still have their retained directory identities checked.
        for path,mark in seen.items():
            if path not in marks:
                require(mark is not None)
                _preimport_walk(path,0o040000,owners,marks)
            require(marks[path]==mark)
    _PREIMPORT_BASELINE=(primitive,critical,marks)


def _sha(raw):return hashlib.sha256(raw).hexdigest()


def _environment():return dict(os.environ)


def _runtime():
    _preimport()
    require(threading.current_thread() is threading.main_thread() and threading.active_count()==1)
    source=Path(__file__)
    require(source.is_absolute() and str(source)==__file__ and source==source.resolve(strict=True) and source.name=='observer_entry.py')
    cwd=Path.cwd().resolve(strict=True)
    for item in sys.path:require(Path(item).resolve(strict=False) not in (source.parent,cwd))


def _parse(argv):
    valid=type(argv) is list and all(type(v) is str for v in argv)
    if valid:
        for value in argv:
            try:value.encode('utf-8',errors='strict')
            except UnicodeError:valid=False
            if any(ord(c)<32 or 127<=ord(c)<=159 for c in value):valid=False
    if not valid:raise ParseRefusal('I refuse my entry arguments.')
    if argv==['--help']:
        kwargs=dict(prog='observer_entry.py',add_help=False,allow_abbrev=False,
            description='I admit one fixed observer run pending trusted outer exit and readback.')
        if sys.version_info>=(3,14):kwargs['color']=False
        parser=argparse.ArgumentParser(**kwargs)
        for name in OPTIONS:parser.add_argument(name,required=True)
        parser.print_help();return None
    if len(argv)!=14:raise ParseRefusal('I refuse my entry arguments.')
    pairs=list(zip(argv[::2],argv[1::2]));names=[name for name,value in pairs]
    if len(set(names))!=7 or set(names)!=set(OPTIONS) or any(not value or value.startswith(('-', '@')) for name,value in pairs):
        raise ParseRefusal('I refuse my entry arguments.')
    values={name[2:].replace('-','_'):value for name,value in pairs}
    if not all(re.fullmatch('[0-9a-f]{64}',values[k]) is not None for k in ('manifest_sha256','bootstrap_sha256','entry_sha256')):
        raise ParseRefusal('I refuse my entry arguments.')
    return values


def _identity(status):
    return tuple(getattr(status,k) for k in ('st_dev','st_ino','st_mode','st_nlink','st_uid','st_gid','st_size','st_mtime_ns','st_ctime_ns'))


def _directory(path,*,exact=None):
    require(path.is_absolute() and path==path.resolve(strict=True))
    status=os.stat(path,follow_symlinks=False)
    require(stat.S_ISDIR(status.st_mode) and status.st_uid==os.geteuid() and not status.st_mode&0o022)
    if exact is not None:require(stat.S_IMODE(status.st_mode)==exact)
    return tuple(getattr(status,k) for k in ('st_dev','st_ino','st_mode','st_uid','st_gid'))


def _initial_snapshot(path,limit):
    text=os.fspath(path);path=Path(text)
    require(path.is_absolute() and str(path)==text and path==path.resolve(strict=True))
    mark=_directory(path.parent)
    parent=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_CLOEXEC|os.O_NOFOLLOW)
    try:
        require(tuple(getattr(os.fstat(parent),k) for k in ('st_dev','st_ino','st_mode','st_uid','st_gid'))==mark)
        descriptor=os.open(path.name,os.O_RDONLY|os.O_NONBLOCK|os.O_CLOEXEC|os.O_NOFOLLOW,dir_fd=parent)
        try:
            before=os.fstat(descriptor)
            require(stat.S_ISREG(before.st_mode) and before.st_nlink==1 and before.st_uid==os.geteuid() and not before.st_mode&0o022 and 0<before.st_size<=limit)
            chunks=[];count=0
            while True:
                raw=os.read(descriptor,min(65536,limit-count+1))
                require(type(raw) is bytes)
                if not raw:break
                chunks.append(raw);count+=len(raw);require(count<=limit)
            require(count==before.st_size and _identity(before)==_identity(os.fstat(descriptor))==_identity(os.stat(path,follow_symlinks=False)))
        finally:os.close(descriptor)
        require(_directory(path.parent)==mark and path==path.resolve(strict=True))
        require(tuple(getattr(os.fstat(parent),k) for k in ('st_dev','st_ino','st_mode','st_uid','st_gid'))==mark)
        return b''.join(chunks),_identity(before),mark
    finally:os.close(parent)


def _load_bootstrap(root,options):
    manifest=_initial_snapshot(options['manifest'],MAX_API)
    require(_sha(manifest[0])==options['manifest_sha256'])
    path=root/'observer_bootstrap.py';snapshot=_initial_snapshot(str(path),MAX_API)
    require(_sha(snapshot[0])==options['bootstrap_sha256'])
    module=types.ModuleType('trusted_observer_bootstrap');module.__file__=str(path);module.__package__=None
    raw=snapshot[0]
    exec(compile(raw,str(path),'exec',dont_inherit=True,optimize=0),module.__dict__)
    return module,manifest,snapshot


def _exact_json(value):
    kind=type(value)
    if kind is dict:
        require(all(type(k) is str for k in value))
        for item in value.values():_exact_json(item)
    elif kind is list:
        for item in value:_exact_json(item)
    else:require(value is None or kind in (str,int,bool) or kind is float and math.isfinite(value))


def _json(raw,bootstrap):
    require(type(raw) is bytes and not raw.startswith(b'\xef\xbb\xbf') and b'\0' not in raw)
    text=raw.decode('utf-8',errors='strict')
    value=json.loads(text,object_pairs_hook=bootstrap.unique,parse_constant=lambda v:require(False))
    require(type(value) is dict);_exact_json(value)
    return value


def _canonical_json(value):
    _exact_json(value)
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def _interrupt_types(records):
    owners=[r for r in records if r['file']=='controller_owner.py']
    require(len(owners)==1 and owners[0]['executed'] is True)
    candidate=owners[0]['module'].__dict__.get('ControllerInterrupted')
    require(type(candidate) is type and issubclass(candidate,BaseException) and not issubclass(candidate,(Exception,KeyboardInterrupt)))
    return (candidate,)


class _Entry:
    def __init__(self,bundle,bootstrap,options,kinds,manifest,snapshot):
        self.bundle=bundle;self.bootstrap=bootstrap;self.options=options;self.kinds=kinds
        self.manifest=manifest;self.bootstrap_snapshot=snapshot

    def _snapshot(self,path,limit):
        path=self.bootstrap.canonical(path);mark=_directory(path.parent)
        value=self.bootstrap.absolute_snapshot(path,limit)
        require(value[2]==mark and _directory(path.parent)==mark and
            _identity(os.stat(path,follow_symlinks=False))==value[1] and path==path.resolve(strict=True))
        return value

    def admit_roles(self):
        b=self.bundle;files=set(b._raw);code=b._python
        require({'observer_entry.py','observer_bootstrap.py','observer_run.py','main_git_context.py','native_controller.py'}<=files)
        require({'observer_run.py','main_git_context.py','native_controller.py'}<=code and
            not {'observer_entry.py','observer_bootstrap.py'}&code)
        require(b._manifest_raw==self.manifest[0] and b.verified_bytes('observer_bootstrap.py')==self.bootstrap_snapshot[0])
        self.entry_snapshot=self._snapshot(b.root/'observer_entry.py',MAX_API)
        require(_sha(self.entry_snapshot[0])==self.options['entry_sha256'] and self.entry_snapshot[0]==b.verified_bytes('observer_entry.py'))
        require(self._snapshot(b.manifest,MAX_API)==self.manifest and self._snapshot(b.root/'observer_bootstrap.py',MAX_API)==self.bootstrap_snapshot)

    def load_controller(self):
        self.core=self.bundle.controller()
        require(type(self.core) is types.ModuleType)
        self.kinds['records']=self.bundle._modules
        self.kinds['interrupt']=_interrupt_types(self.kinds['records'])

    def prerequisites(self):
        self.environment=_environment();self.core.admission.admitted_environment(self.environment)
        self.core.admission.host_identity()
        self.root=self.bootstrap.canonical(self.core.admission.ROOT);self.root_mark=_directory(self.root)
        self.temporary=self.bootstrap.canonical(self.environment['RUNNER_TEMP']);self.temp_mark=_directory(self.temporary)
        self.output=self.root/'.test_output/postreport-descriptive-native'
        for other in (self.bundle.root,self.temporary):
            require(not self.output.is_relative_to(other) and not other.is_relative_to(self.output))
        require(not os.path.lexists(self.output))
        if os.path.lexists(self.output.parent):_directory(self.output.parent)

    def admit_inputs(self):
        self.inputs={};paths=[];inodes=[]
        for key,name,limit in (('provider_archive','provider.zip',self.core.admission.provider.ZIP_BYTES),
            ('provider_metadata','provider-metadata.json',MAX_API),('provider_job','provider-job.json',MAX_API)):
            path=self.bootstrap.canonical(self.options[key])
            require(not path.is_relative_to(self.bundle.root) and not path.is_relative_to(self.output))
            value=self._snapshot(path,limit);require(bool(value[0]))
            paths.append(path);inodes.append(value[1][:2]);self.inputs[name]=(path,limit,value)
        require(len(set(paths))==len(set(inodes))==3)
        archive=self.inputs['provider.zip'][2][0]
        require(len(archive)==self.core.admission.provider.ZIP_BYTES and _sha(archive)==self.core.admission.provider.ZIP_SHA)
        self.archive=archive
        self.metadata=copy.deepcopy(_json(self.inputs['provider-metadata.json'][2][0],self.bootstrap))
        self.job=copy.deepcopy(_json(self.inputs['provider-job.json'][2][0],self.bootstrap))

    def parent(self):
        self._prerequisites_unchanged()
        path=self.output.parent
        if not os.path.lexists(path):path.mkdir(mode=0o700,exist_ok=False);self.parent_mark=_directory(path,exact=0o700)
        else:self.parent_mark=_directory(path)

    def construct_run(self):
        self.run_module=self.bundle.load('verified_entry_run','observer_run.py')
        self.run=self.run_module.FixedRun(self.bundle,self.core)
        require(type(self.run) is self.run_module.FixedRun)

    def _prerequisites_unchanged(self):
        require(_environment()==self.environment and _directory(self.root)==self.root_mark and _directory(self.temporary)==self.temp_mark)

    def _input_check(self):
        require(self.archive is self.inputs['provider.zip'][2][0])
        for path,limit,initial in self.inputs.values():require(self._snapshot(path,limit)==initial)
        require(_canonical_json(self.metadata)==_canonical_json(_json(self.inputs['provider-metadata.json'][2][0],self.bootstrap)))
        require(_canonical_json(self.job)==_canonical_json(_json(self.inputs['provider-job.json'][2][0],self.bootstrap)))

    def _file_mode(self,path):
        value=os.stat(path,follow_symlinks=False)
        require(stat.S_ISREG(value.st_mode) and stat.S_IMODE(value.st_mode)==0o600 and value.st_uid==os.geteuid() and value.st_nlink==1)

    def _inodes(self):
        for path in (self.root,self.output):
            count=os.statvfs(path).f_favail;require(type(count) is int and count>1000)

    def _envelope_check(self):
        self.core.publication.readback(self.envelope,self.output/'run-envelope.json',self.result['storage'],limit=MAX_DOCUMENT)
        self._file_mode(self.output/'run-envelope.json')

    def _continuity(self):
        self.bundle.verify_disk();self._prerequisites_unchanged();self._input_check()
        require(_directory(self.output.parent)==self.parent_mark and _directory(self.output,exact=0o700)==self.output_mark)
        require(_directory(self.retained_root,exact=0o700)==self.retained_mark)
        self.retained.verify()
        for name,(path,limit,initial) in self.inputs.items():
            require(self._snapshot(self.retained_root/name,limit)[0]==initial[0]);self._file_mode(self.retained_root/name)
        self._envelope_check()

    def _git_configuration_execution(self,value):
        keys=('kind','policy','route_inventory','unowned_git_routes_present','configuration_policy_enforced',
            'configuration_child_census_checked','transitive_execution_qualified','absence_of_configuration_execution_established',
            'fingerprints_establish_execution_policy','configuration_keys_exported','configuration_values_exported','routes')
        require(type(value) is dict and all(type(key) is str for key in value) and tuple(value)==keys)
        for key,expected in (('kind','unqualified_git_configuration_execution'),('policy','record_only_no_key_policy'),
                ('route_inventory','declared_source_routes_only')):
            require(type(value[key]) is str and value[key]==expected)
        require(value['unowned_git_routes_present'] is True)
        for key in ('configuration_policy_enforced','configuration_child_census_checked','transitive_execution_qualified',
                'absence_of_configuration_execution_established','fingerprints_establish_execution_policy',
                'configuration_keys_exported','configuration_values_exported'):
            require(value[key] is False)
        rows=value['routes'];plans=(('native_admission.py','git',False),
            ('guard_commands.py','PinnedCommands.check_output',False),('main_git_context.py','GitContext._query',True))
        require(type(rows) is list and len(rows)==len(plans))
        for row,(file,symbol,owned) in zip(rows,plans):
            require(type(row) is dict and all(type(key) is str for key in row) and
                tuple(row)==('file','symbol','argv0','root_process_owned'))
            require(all(type(row[key]) is str for key in ('file','symbol','argv0')) and
                row['file']==file and row['symbol']==symbol and row['argv0']=='/usr/bin/git' and
                row['root_process_owned'] is owned)

    def _source_identity(self,value):
        require(type(value) is dict and all(type(key) is str for key in value) and
            tuple(value)==('kind','effective_uid','boundary_policy','host_authenticated'))
        require(type(value['kind']) is str and value['kind']=='reported_fixed_run_effective_uid_v1' and
            type(value['boundary_policy']) is str and value['boundary_policy']=='checked_at_fixed_run_boundaries' and
            value['host_authenticated'] is False)
        current=os.geteuid();require(type(current) is int and 0<=current<=2**32-1)
        require(type(value['effective_uid']) is int and value['effective_uid']==current)

    def _execution_residuals(self,value):
        require(type(value) is dict and set(value)=={'kind','admitted_digests_only','sources','open_boundaries','git_configuration_execution'} and
            value['kind']=='unqualified_repo_tree_execution_admission' and value['admitted_digests_only'] is True)
        rows=value['sources'];plans=(('scripts/ci_select_capture_clang.py','whole_module'),
            ('scripts/ci_selfhosted_compound_audit.py','whole_frozen_guard'),
            ('scripts/ci_current_emitter_cpu.py','provider_bytes_ast_only'))
        require(type(rows) is list and len(rows)==len(plans))
        for row,(path,form) in zip(rows,plans):
            require(type(row) is dict and set(row)=={'path','form','admitted_sha256','outside_verified_bundle',
                'bootstrap_ast_scan_checked','executable_closure_qualified'} and
                all(type(row[key]) is str for key in ('path','form','admitted_sha256')) and row['path']==path and row['form']==form and
                re.fullmatch(r'[0-9a-f]{64}',row['admitted_sha256']) is not None and
                row['outside_verified_bundle'] is True and row['bootstrap_ast_scan_checked'] is False and
                row['executable_closure_qualified'] is False)
        require(rows[1]['admitted_sha256']==self.core.admission.provider.GUARD_SHA and
            rows[2]['admitted_sha256']==self.core.admission.provider.CONTROLLER_SHA)
        require(value['open_boundaries']==['Git configuration-driven execution','transitive tools','stdlib and launcher trust'])
        self._git_configuration_execution(value['git_configuration_execution'])
        require(value==self.run.execution_residuals())

    def finish(self):
        require(type(self.result) is dict and set(self.result)=={'envelope','storage'})
        self.envelope=self.result['envelope'];e=self.envelope
        require(type(e) is dict);_exact_json(e)
        require(e['kind']=='fixed_observer_run_body_source_result' and e['classification']=='fixed_run_completed_pending_independent_readback'
            and e['product']==self.core.admission.PRODUCT and e['controls']==list(STAGES)
            and type(e['product_authorizations']) is int and e['product_authorizations']==1 and e['native_controls_returned_normally'] is True)
        require(all(e[k] is False for k in ('whole_main_approved','independent_full_reader_checked',
            'retained_bootstrap_bytes_bound_to_executing_bootstrap','descriptive_raw_report_valid',*self.core.product.phase.FALSE_CLAIMS)))
        self._source_identity(e.get('source_identity'));self._execution_residuals(e['repo_tree_execution'])
        require(e['verified_bundle']['complete_transitive_inventory_proved'] is False and
            e['verified_bundle']['retained_bootstrap_bytes_bound_to_executing_bootstrap'] is False)
        self._prerequisites_unchanged();self._input_check();require(_directory(self.output.parent)==self.parent_mark)
        self.output_mark=_directory(self.output,exact=0o700);self._envelope_check();self._inodes()
        self.retained_root=self.output/'entry-inputs';self.retained_root.mkdir(mode=0o700,exist_ok=False)
        self.retained_mark=_directory(self.retained_root,exact=0o700)
        self.retained=self.core.RestoredFiles(self.retained_root,[(name,row[2][0],0o600) for name,row in self.inputs.items()])
        self.retained.install();self._continuity()

    def ready(self):
        self._continuity();self._inodes()
        raw=self.bundle._manifest_raw
        value=dict(kind='fixed_observer_entry_ready_for_outer_exit_readback',
            classification='entry_ready_pending_trusted_outer_exit_and_independent_readback',product=self.core.admission.PRODUCT,
            body_authorizations=1,controls=list(STAGES),
            run_envelope=dict(path='run-envelope.json',bytes=self.result['storage']['bytes'],sha256=self.result['storage']['sha256']),
            inputs={name:dict(path='entry-inputs/'+name,bytes=len(row[2][0]),sha256=_sha(row[2][0]),
                original_file_identity=list(row[2][1]),original_parent_identity=list(row[2][2])) for name,row in self.inputs.items()},
            entry_sha256=_sha(self.entry_snapshot[0]),bootstrap_sha256=_sha(self.bootstrap_snapshot[0]),manifest_sha256=_sha(raw),
            entry_bootstrap_snapshot_matches_verified_bundle=True,entry_file_snapshot_matches_verified_bundle=True,
            zip_claim='same_file_identity_and_bytes_before_and_after_body',
            retained_bootstrap_bytes_bound_to_executing_bootstrap=self.envelope['retained_bootstrap_bytes_bound_to_executing_bootstrap'],
            complete_transitive_inventory_proved=self.envelope['verified_bundle']['complete_transitive_inventory_proved'],
            whole_main_approved=False,independent_full_reader_checked=False,descriptive_raw_report_valid=False,
            **{k:False for k in self.core.product.phase.FALSE_CLAIMS})
        value=json.loads(json.dumps(value,allow_nan=False));_exact_json(value)
        storage={};path=self.output/'entry-ready.json'
        self.core.publication.publish(value,path,storage,limit=MAX_DOCUMENT)
        self.core.publication.readback(value,path,storage,limit=MAX_DOCUMENT);self._file_mode(path)
        self._continuity()


def _execute(options,kinds):
    root=Path(__file__).parent
    bootstrap,manifest,snapshot=_load_bootstrap(root,options)
    kinds['fatal']=(bootstrap.FatalBoundaryFailure,)
    bundle=bootstrap.VerifiedBundle(root,options['manifest'],options['manifest_sha256'])
    state=_Entry(bundle,bootstrap,options,kinds,manifest,snapshot)
    with bundle:
        bundle.call_owned_stage(state.admit_roles)
        bundle.call_owned_stage(state.load_controller)
        bundle.call_owned_stage(state.prerequisites)
        bundle.call_owned_stage(state.admit_inputs)
        bundle.call_owned_stage(state.parent)
        bundle.call_owned_stage(state.construct_run)
        state.result = state.run.execute(archive=state.archive, metadata=state.metadata, job=state.job)
        bundle.call_owned_stage(state.finish)
        bundle.call_owned_stage(state.ready)
    return 0


def main(argv=None):
    global _ATTEMPTED
    kinds={'fatal':(),'interrupt':(),'records':[]}
    try:
        _stdlib();_runtime()
        options=_parse(list(sys.argv[1:]) if argv is None else argv)
        if options is None:return 0
        require(not _ATTEMPTED);_ATTEMPTED=True
        return _execute(options,kinds)
    except kinds['fatal']:raise
    except KeyboardInterrupt:
        _diagnostic(b'I interrupt my trusted observer entry.\n');return 130
    except kinds['interrupt'] as error:
        matched=False
        try:matched=_interrupt_types(kinds['records'])==kinds['interrupt']
        except Exception:pass
        signum=None
        if matched:
            try:signum=error.signum
            except Exception:pass
        if matched and type(signum) is int and signum in (1,2,15):
            _diagnostic(b'I interrupt my trusted observer entry.\n');return 128+signum
        _diagnostic(b'I refuse my trusted observer entry.\n');return 70
    except ParseRefusal:
        _diagnostic(b'I refuse my entry arguments.\n');return 2
    except Exception:
        _diagnostic(b'I refuse my trusted observer entry.\n');return 70


if __name__=='__main__':raise SystemExit(main())
