"""I verify a flat observer bundle and stop fatal owned stages; I expose no CLI.

My launcher must already trust Python, stdlib, this file and the external
manifest digest. I redirect local source imports only. Existing data reads,
repo-root scripts and native admission remain the future whole main's work.
"""
import ast
import hashlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys
import threading
import types

MAX_MANIFEST=1024*1024
MAX_FILE=16*1024*1024
MAX_TOTAL=128*1024*1024
MAX_FILES=512
MAX_MODULES=256
MAX_ERRORS=256
MAX_ERROR_EDGES=1024
FATAL_EXIT=70
ENTRY='native_controller.py'
PROOF_INPUTS=frozenset(('death-sampler.before-forced.py.txt','fixture-checks.before-alarm.py.txt',
    'observer-file.before-alarm.py.txt','observer-file.before-forced.py.txt','product-controller.before-alarm-launch.py.txt'))
STDLIB_IMPORTS=frozenset(('argparse','ast','contextlib','copy','errno','functools','hashlib','importlib','io','json',
    'os','pathlib','platform','re','select','selectors','shlex','shutil','signal','stat','struct','subprocess',
    'sys','tempfile','threading','time','types','uuid','zipfile'))
# I pin six AST nodes inside three separately admitted exec(compile(...)) statements.
EXEC_NODES={('native_controller.py', 287, 'compile'): '29e34f5995aefa3e8677e3a1a96dec4037c4f7d1af952ce61710fbe0028b5090', ('native_controller.py', 287, 'exec'): '924392fe3df0a9739a1d4ed79e57ad008e6f0e7303b26237deca0f6b6d1d56e2', ('provider_binding.py', 58, 'compile'): '2a095f6b7d4a7f0373b9b353467460b4888aaaee6c724f2e72c70223cce0a39a', ('provider_binding.py', 58, 'exec'): '8aeb2fd149b306235674cc0408fa0c69e93702c35f4284f91aa3f632af8c86ad', ('provider_binding.py', 72, 'compile'): 'fb085cf3ab4f261339010a71ff1559e7d587e9d2e62db90143c17d36d2f9c2b0', ('provider_binding.py', 72, 'exec'): '3b544c8e38ec8269a681c11df871eb572650c088699fd2a49667e8f3df77b528'}
ORIGINAL_SPEC=importlib.util.spec_from_file_location
_ACTIVE=None


class BootstrapRefusal(RuntimeError):pass


class FatalBoundaryFailure(BaseException):
    """I retain an impossible returned/raised exit or an already latched fatal."""
    def __init__(self,record,exit_error=None):
        super().__init__('I retain a fatal observer boundary; I permit no later stage on this bundle.')
        self.record=record;self.primary=record['error'];self.exit_error=exit_error


def require(value,message):
    if not value:raise BootstrapRefusal('I refuse '+message+'.')


def sha(raw):return hashlib.sha256(raw).hexdigest()


def runtime():
    flags=sys.flags
    require(threading.current_thread() is threading.main_thread() and threading.active_count()==1,
        'a bootstrap outside my sole Python main thread')
    require(flags.isolated==flags.no_site==flags.no_user_site==flags.ignore_environment==flags.dont_write_bytecode==flags.safe_path==1
        and flags.optimize==0 and not flags.inspect and not flags.interactive and 'site' not in sys.modules,
        'a bootstrap without real isolated no-site no-bytecode unoptimized startup')


def local_name(name):
    require(type(name) is str and re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}',name) is not None
        and name not in ('.','..'),'a nonlocal bootstrap input name')
    return name


def canonical(path):
    text=os.fspath(path)
    require(type(text) is str,'non-text bootstrap path bytes')
    result=Path(text)
    require(result.is_absolute() and str(result)==text and result==result.resolve(strict=True),
        'an indirect or noncanonical bootstrap path')
    return result


def identity(status):
    return tuple(getattr(status,key) for key in ('st_dev','st_ino','st_mode','st_nlink','st_uid','st_gid',
        'st_size','st_mtime_ns','st_ctime_ns'))


def directory_identity(status):
    # I tolerate undeclared entries; they cannot execute through my hook.
    return tuple(getattr(status,key) for key in ('st_dev','st_ino','st_mode','st_uid','st_gid'))


def snapshot(directory,name,limit):
    descriptor=os.open(name,os.O_RDONLY|os.O_NONBLOCK|os.O_CLOEXEC|os.O_NOFOLLOW,dir_fd=directory)
    try:
        before=os.fstat(descriptor)
        require(stat.S_ISREG(before.st_mode) and before.st_nlink==1,'a nonregular or linked bootstrap input')
        require(before.st_uid==os.geteuid() and not before.st_mode&0o022,'foreign or writable bootstrap input custody')
        require(type(before.st_size) is int and 0<=before.st_size<=limit,'an oversized bootstrap input')
        chunks=[];count=0
        while True:
            raw=os.read(descriptor,min(65536,limit-count+1))
            require(type(raw) is bytes,'a non-byte bootstrap read')
            if not raw:break
            count+=len(raw);require(count<=limit,'an overflowing bootstrap input');chunks.append(raw)
        after=os.fstat(descriptor)
        require(identity(before)==identity(after) and count==before.st_size,'changed bootstrap input during read')
        return b''.join(chunks),identity(after)
    finally:os.close(descriptor)


def absolute_snapshot(path,limit):
    path=canonical(path)
    parent=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_CLOEXEC|os.O_NOFOLLOW)
    try:
        before=directory_identity(os.fstat(parent));raw,metadata=snapshot(parent,path.name,limit)
        require(before==directory_identity(os.fstat(parent))==directory_identity(os.stat(path.parent,follow_symlinks=False)),
            'changed bootstrap manifest parent')
        return raw,metadata,before
    finally:os.close(parent)


def unique(pairs):
    result={}
    for key,value in pairs:
        require(key not in result,'duplicate bootstrap manifest keys');result[key]=value
    return result


def manifest_document(raw):
    try:return json.loads(raw,object_pairs_hook=unique,parse_constant=lambda value:require(False,'nonfinite bootstrap JSON'))
    except (ValueError,UnicodeError,RecursionError) as error:
        raise BootstrapRefusal('I refuse malformed bootstrap manifest JSON.') from error


def ast_pin(node):
    def value(item):
        if isinstance(item,ast.AST):
            return [type(item).__name__,[[name,value(child)] for name,child in ast.iter_fields(item) if child is not None]]
        if isinstance(item,list):return [value(child) for child in item]
        return item
    return sha(json.dumps(value(node),ensure_ascii=True,separators=(',',':')).encode())


def reader_binding(node):
    reserved='_bundle_data'
    if isinstance(node,ast.Name):return node.id==reserved and isinstance(node.ctx,(ast.Store,ast.Del))
    if isinstance(node,ast.Attribute):return node.attr==reserved and isinstance(node.ctx,(ast.Store,ast.Del))
    if isinstance(node,(ast.Global,ast.Nonlocal)):return reserved in node.names
    if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):return node.name==reserved
    if isinstance(node,ast.arg):return node.arg==reserved
    if isinstance(node,ast.alias):return node.asname==reserved or node.asname is None and node.name.split('.')[0]==reserved
    if isinstance(node,ast.ExceptHandler):return node.name==reserved
    if isinstance(node,(ast.MatchAs,ast.MatchStar)):return node.name==reserved
    if isinstance(node,ast.MatchMapping):return node.rest==reserved
    if type(node).__name__ in ('TypeVar','ParamSpec','TypeVarTuple'):return node.name==reserved
    return False


def scan_python(name,raw):
    tree=ast.parse(raw,filename=name);permitted=set();seen=set()
    for node in ast.walk(tree):require(not reader_binding(node),'a reserved bundle-data reader binding')
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('exec','compile','eval','__import__'):
            key=(name,node.lineno,node.func.id)
            require(key in EXEC_NODES and key not in seen and ast_pin(node)==EXEC_NODES[key],
                'an unreviewed direct code-execution site')
            seen.add(key);permitted.add(id(node.func))
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[alias.name for alias in node.names] if isinstance(node,ast.Import) else [node.module or '']
            require(not isinstance(node,ast.ImportFrom) or node.level==0,'a relative bootstrap code import')
            for module in names:
                require(module.split('.')[0] in STDLIB_IMPORTS and not module.startswith(('importlib.machinery','ctypes')),
                    'an unreviewed bootstrap code import')
            require(not isinstance(node,ast.ImportFrom) or not (node.module or '').startswith('importlib'),
                'a copied importlib loader alias')
        if isinstance(node,ast.Name):
            require(node.id not in ('exec','compile','eval','__import__','spec_from_file_location') or id(node) in permitted,
                'an unreviewed builtin or loader alias')
        if isinstance(node,ast.Attribute):
            require(node.attr not in ('SourceFileLoader','SourcelessFileLoader','ExtensionFileLoader','__import__','eval','exec','import_module'),
                'an unreviewed loader or execution attribute')
            require(not (node.attr=='compile' and isinstance(node.value,ast.Name) and node.value.id in ('builtins','__builtins__')),
                'an unreviewed builtin execution attribute')
    return sorted(seen)


class VerifiedData:
    """I expose one retained generation; I grant no pathname fallback."""
    __slots__=('_bundle','_record')
    def __init__(self,bundle,record):self._bundle=bundle;self._record=record
    def verified_bytes(self,name):
        require(type(self) is VerifiedData and type(self._bundle) is VerifiedBundle,'a foreign bundle-data reader')
        bundle=self._bundle;bundle.require_active()
        require(any(record is self._record for record in bundle._modules),'an unregistered bundle-data reader')
        require(self._record['reader'] is self and self._record['module'].__dict__.get('_bundle_data') is self,
                'a replaced bundle-data reader')
        body=bundle.verified_bytes(name)
        require(type(body) is bytes,'non-byte retained bundle data')
        return body


class VerifiedLoader:
    def __init__(self,bundle,name,alias):self.bundle,self.name,self.alias=bundle,name,alias
    def create_module(self,spec):return None
    def exec_module(self,module):
        bundle=self.bundle;bundle.require_active()
        require(self.name not in bundle._executing,'an active recursive bootstrap import')
        require(len(bundle._modules)<MAX_MODULES,'too many bootstrap module instances')
        require('_bundle_data' not in module.__dict__,'a preexisting bundle-data reader')
        record=dict(file=self.name,alias=self.alias,module=module,executed=False,reader=None)
        reader=VerifiedData(bundle,record);record['reader']=reader;module.__dict__['_bundle_data']=reader
        bundle._modules.append(record);bundle._executing.add(self.name)
        try:
            exec(compile(bundle._raw[self.name],str(bundle.root/self.name),'exec',dont_inherit=True,optimize=0),module.__dict__)
            bundle._data_bindings();record['executed']=True
        finally:bundle._executing.remove(self.name)


class VerifiedBundle:
    """I retain flat input snapshots and bind my declared data readers."""
    def __init__(self,root,manifest,expected_sha256):
        self.root_argument=root;self.manifest_argument=manifest;self.expected_sha256=expected_sha256
        self.root=None;self.manifest=None;self._root_fd=None;self._root_identity=None
        self._raw={};self._metadata={};self._modules=[];self._executing=set();self._python=set();self.ast_sites=[]
        self._entered=False;self._ever_entered=False;self._closed=False;self._fatal=False
        self._fatal_record=dict(error=None,matched=None,classification=None,modules=self._modules)
        self._hook=self._spec;self._previous=None;self._owner_binding=None

    def _fatal_refusal(self):
        if self._fatal:raise FatalBoundaryFailure(self._fatal_record) from self._fatal_record['error']

    def __enter__(self):
        global _ACTIVE
        self._fatal_refusal();runtime()
        require(not self._ever_entered and not self._closed and _ACTIVE is None,'reentered or overlapping bootstrap contexts')
        require(importlib.util.spec_from_file_location is ORIGINAL_SPEC,'a preexisting foreign import hook')
        self._ever_entered=True
        try:
            self.root=canonical(self.root_argument);self.manifest=canonical(self.manifest_argument)
            require(self.manifest.parent!=self.root,'a manifest inside my source bundle')
            require(type(self.expected_sha256) is str and re.fullmatch(r'[0-9a-f]{64}',self.expected_sha256) is not None,
                'an invalid external manifest digest')
            self._root_fd=os.open(self.root,os.O_RDONLY|os.O_DIRECTORY|os.O_CLOEXEC|os.O_NOFOLLOW)
            status=os.fstat(self._root_fd)
            require(status.st_uid==os.geteuid() and not status.st_mode&0o022,'foreign or writable bootstrap root custody')
            self._root_identity=directory_identity(status)
            raw,self._manifest_metadata,self._manifest_parent=absolute_snapshot(self.manifest,MAX_MANIFEST)
            require(sha(raw)==self.expected_sha256,'a changed externally pinned bootstrap manifest')
            self._manifest_raw=raw;document=manifest_document(raw)
            require(type(document) is dict and set(document)=={'schema','entry','python_files','files'} and
                type(document['schema']) is int and document['schema']==1 and document['entry']==ENTRY,
                'a different bootstrap manifest schema or entry')
            entries=document['files'];code=document['python_files']
            require(type(entries) is dict and 1<=len(entries)<=MAX_FILES and
                type(code) is list and all(type(name) is str for name in code),'an invalid bootstrap input inventory')
            require(code==sorted(set(code)) and ENTRY in code and set(code)<=set(entries) and
                all(name.endswith('.py') for name in code),'an invalid bootstrap code-role inventory')
            require(PROOF_INPUTS|{ENTRY}<=set(entries),'missing required bootstrap proof inputs')
            total=0
            for name,row in entries.items():
                local_name(name)
                require(type(row) is dict and set(row)=={'bytes','sha256'} and type(row['bytes']) is int and
                    0<=row['bytes']<=MAX_FILE and type(row['sha256']) is str and re.fullmatch(r'[0-9a-f]{64}',row['sha256']) is not None,
                    'invalid bootstrap file bounds or digest')
                total+=row['bytes'];require(total<=MAX_TOTAL,'an oversized bootstrap bundle')
            for name,row in sorted(entries.items()):
                body,metadata=snapshot(self._root_fd,name,MAX_FILE)
                require(len(body)==row['bytes'] and sha(body)==row['sha256'],'changed declared bootstrap input bytes')
                self._raw[name]=body;self._metadata[name]=metadata
            self._python=set(code)
            for name in code:self.ast_sites.extend(scan_python(name,self._raw[name]))
            self._previous=ORIGINAL_SPEC;self._entered=True;_ACTIVE=self
            importlib.util.spec_from_file_location=self._hook
            self.verify_disk()
            return self
        except BaseException:
            if _ACTIVE is self:
                importlib.util.spec_from_file_location=self._previous;_ACTIVE=None
            self._entered=False;self._closed=True
            if self._root_fd is not None:os.close(self._root_fd);self._root_fd=None
            raise

    def _data_bindings(self):
        require(type(self._modules) is list and len(self._modules)<=MAX_MODULES,'a malformed verified module census')
        for record in self._modules:
            require(type(record) is dict,'a malformed verified module record')
            module=record.get('module');reader=record.get('reader')
            require(type(module) is types.ModuleType and type(reader) is VerifiedData and
                reader._bundle is self and reader._record is record and module.__dict__.get('_bundle_data') is reader,
                'a missing or replaced verified bundle-data reader')

    def require_active(self):
        self._fatal_refusal();runtime()
        require(self._entered and not self._closed and _ACTIVE is self,'an inactive bootstrap context')
        require(importlib.util.spec_from_file_location is self._hook,'a replaced bootstrap import hook')
        self._data_bindings()

    def verify_disk(self):
        self.require_active()
        require(self.root==self.root.resolve(strict=True) and self._root_identity==directory_identity(os.fstat(self._root_fd))
            ==directory_identity(os.stat(self.root,follow_symlinks=False)),'changed bootstrap root custody')
        raw,metadata,parent=absolute_snapshot(self.manifest,MAX_MANIFEST)
        require(raw==self._manifest_raw and metadata==self._manifest_metadata and parent==self._manifest_parent,
            'changed bootstrap manifest custody')
        for name in sorted(self._raw):
            raw,metadata=snapshot(self._root_fd,name,MAX_FILE)
            require(raw==self._raw[name] and metadata==self._metadata[name],'changed bootstrap input custody')

    def verified_bytes(self,name):
        self.require_active();local_name(name)
        require(name in self._raw,'undeclared retained bootstrap bytes')
        return self._raw[name]

    def _spec(self,name,location=None,*,loader=None,submodule_search_locations=None):
        self.require_active()
        require(type(name) is str and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*',name) is not None and name!='__main__',
            'an invalid bootstrap module alias')
        require(loader is None and submodule_search_locations is None,'custom bootstrap loader or package arguments')
        path=os.fspath(location)
        require(type(path) is str,'non-text bootstrap code location')
        candidate=Path(path)
        require(candidate.is_absolute() and str(candidate)==path and candidate.parent==self.root and candidate.name in self._python,
            'undeclared or external bootstrap Python code')
        spec=importlib.machinery.ModuleSpec(name,VerifiedLoader(self,candidate.name,name),origin=path)
        spec.has_location=True
        return spec

    def load(self,alias,name=ENTRY):
        self.require_active();local_name(name)
        spec=self._spec(alias,self.root/name);module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module);self.verify_disk()
        require(Path(module.__file__).resolve(strict=True)==self.root/name,'changed bootstrap module file identity')
        return module

    def controller(self):
        module=self.load('verified_native_controller')
        paths=module.observer_paths()
        require(type(paths) is list and all(type(path) is Path or isinstance(path,Path) for path in paths),
            'a malformed observer input path inventory')
        require(all(path.parent==self.root and path.name in self._raw and path.resolve(strict=True)==path for path in paths),
            'an observer input outside my preverified inventory')
        self.verify_disk();return module

    def fatal_types(self):
        result=[]
        for record in self._modules:
            if record['file']=='controller_owner.py':
                candidate=record['module'].__dict__.get('UnclosedOwnership')
                if candidate is not None:
                    require(type(candidate) is type and issubclass(candidate,BaseException),'a malformed verified ownership exception class')
                    result.append(candidate)
        return tuple(result)

    def owner_boundary(self):
        owners=[row for row in self._modules if row['file']=='controller_owner.py']
        cores=[row for row in self._modules if row['file']=='native_controller.py']
        if not owners and not cores and self._owner_binding is None:return
        require(len(owners)==len(cores)==1 and owners[0]['executed'] is True and cores[0]['executed'] is True,
                'missing, partial or ambiguous owner/controller binding')
        module=owners[0]['module'];core=cores[0]['module']
        require(type(module) is types.ModuleType and type(core) is types.ModuleType and core.owner is module,
                'a foreign owner/controller module binding')
        namespace=module.__dict__;registry=namespace.get('_STAGE_OWNERS');owner=namespace.get('OwnedPump')
        audit=namespace.get('verify_owner_boundary');fatal=namespace.get('UnclosedOwnership');io=namespace.get('io')
        require(type(registry) is list and type(owner) is type and owner.__module__==module.__name__ and
                type(audit) is types.FunctionType and audit.__globals__ is namespace and
                type(fatal) is type and fatal.__module__==module.__name__ and
                type(io) is types.ModuleType and io._OWNER_TYPE is owner and self.fatal_types()==(fatal,),
                'a malformed verified owner boundary')
        current=(module,registry,owner,audit,fatal,io)
        if self._owner_binding is None:self._owner_binding=current
        require(type(self._owner_binding) is tuple and len(self._owner_binding)==len(current) and
                all(a is b for a,b in zip(current,self._owner_binding)), 'a replaced verified owner boundary')
        audit()

    def call_owned_stage(self,action):
        return call_owned_stage(self,action)

    def __exit__(self,kind,error,traceback):
        global _ACTIVE
        cleanup=None
        try:
            require(importlib.util.spec_from_file_location is self._hook,'a replaced bootstrap import hook at context exit')
            if error is None:self.verify_disk()
        except BaseException as caught:cleanup=caught
        finally:
            if _ACTIVE is self:
                importlib.util.spec_from_file_location=self._previous;_ACTIVE=None
            self._entered=False;self._closed=True
            if self._root_fd is not None:
                try:os.close(self._root_fd)
                except BaseException as caught:
                    if cleanup is None:cleanup=caught
                self._root_fd=None
        if cleanup is not None:
            if error is None:raise cleanup
            try:error.bootstrap_cleanup_secondary=type(cleanup).__name__
            except BaseException:pass
        return False


def fatal_match(error,classes):
    require(isinstance(error,BaseException),'a non-exception fatal graph root')
    visited=set();active=set();stack=[(error,False)];edge_count=0
    while stack:
        node,leaving=stack.pop();key=id(node)
        if leaving:active.remove(key);continue
        require(key not in active,'a cyclic fatal exception graph')
        if key in visited:continue
        require(len(visited)<MAX_ERRORS,'an oversized fatal exception graph')
        visited.add(key)
        if issubclass(type(node),classes):return node
        active.add(key);stack.append((node,True))
        edges=[]
        for field in ('__cause__','__context__'):
            nested=BaseException.__dict__[field].__get__(node)
            if nested is not None:edges.append(nested)
        if isinstance(node,BaseExceptionGroup):
            members=BaseExceptionGroup.__dict__['exceptions'].__get__(node)
            require(len(members)+len(edges)<=MAX_ERROR_EDGES-edge_count,'too many fatal exception graph edges')
            edges.extend(members)
        edge_count+=len(edges)
        require(edge_count<=MAX_ERROR_EDGES,'too many fatal exception graph edges')
        for nested in reversed(edges):
            require(isinstance(nested,BaseException),'an invalid fatal exception graph edge')
            stack.append((nested,False))
    return None


def hard_exit(bundle,error,matched=None,classification=None):
    if not bundle._fatal:
        bundle._fatal=True
        bundle._fatal_record['error']=error;bundle._fatal_record['matched']=matched
        bundle._fatal_record['classification']=classification
    try:os._exit(FATAL_EXIT)
    except BaseException as exit_error:raise FatalBoundaryFailure(bundle._fatal_record,exit_error) from error
    raise FatalBoundaryFailure(bundle._fatal_record) from error


def _ownership_boundary(bundle,primary=None):
    try:bundle.owner_boundary()
    except BaseException as audit:
        hard_exit(bundle,audit if primary is None else primary,classification=audit)


def call_owned_stage(bundle,action):
    require(type(bundle) is VerifiedBundle,'a foreign fatal-stage bundle')
    bundle._fatal_refusal()
    _ownership_boundary(bundle)
    try:
        bundle.require_active();bundle.verify_disk()
        result=action()
        bundle.verify_disk()
    except BaseException as error:
        if bundle._fatal:bundle._fatal_refusal()
        try:matched=fatal_match(error,bundle.fatal_types())
        except BaseException as classification:hard_exit(bundle,error,classification=classification)
        if matched is not None:hard_exit(bundle,error,matched=matched)
        _ownership_boundary(bundle,error)
        raise
    _ownership_boundary(bundle)
    return result
