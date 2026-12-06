"""I observe effective Git configuration privately; I qualify no native run.

My caller supplies the active verified bundle and its sole controller instance.
Main must call my operations under the bootstrap owned-stage boundary. Raw
configuration and command manifests never form my public evidence.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import types

ARGV=('/usr/bin/git','--no-pager','config','--null','--show-origin','--show-scope','--list')
MAX_RAW=8*1024*1024
MAX_ROWS=4096
MAX_ORIGINS=64
MAX_ORIGIN=1024*1024
MAX_PATH=4096
SCOPES=(b'system',b'global',b'local',b'worktree')
META_KEYS=('st_dev','st_ino','st_mode','st_nlink','st_uid','st_gid','st_size','st_mtime_ns','st_ctime_ns')
DIR_KEYS=('st_dev','st_ino','st_mode','st_uid','st_gid')


class GitContextRefusal(RuntimeError):pass


def require(value,message):
    if not value:raise GitContextRefusal('I refuse '+message+'.')


def _environment():return dict(os.environ)


def _mark(status,keys=META_KEYS):
    values=tuple(getattr(status,key) for key in keys)
    require(all(type(value) is int for value in values),'untyped Git-context metadata')
    return values


def _canonical(path):
    require(type(path) is str and Path(path).is_absolute(),'a nonabsolute Git-context directory')
    value=Path(path)
    require(str(value)==path and value==value.resolve(strict=True),'an indirect Git-context directory')
    return value


def _directory(path):
    status=os.stat(path,follow_symlinks=False)
    require(stat.S_ISDIR(status.st_mode) and status.st_uid==os.geteuid() and not status.st_mode&0o022,
        'foreign or writable Git-context directory custody')
    return _mark(status,DIR_KEYS)


def _disjoint(path,root):
    require(not path.is_relative_to(root) and not root.is_relative_to(path),'a private Git capture overlapping public inputs')


def _records(raw):
    require(type(raw) is bytes and len(raw)<=MAX_RAW,'oversized or non-byte Git configuration output')
    if not raw:return []
    require(raw.count(b'\0')<=3*MAX_ROWS,'too many Git configuration delimiters')
    fields=raw.split(b'\0')
    require(fields[-1]==b'' and (len(fields)-1)%3==0,'malformed Git configuration triples')
    require((len(fields)-1)//3<=MAX_ROWS,'too many Git configuration option rows')
    result=[]
    for index in range(0,len(fields)-1,3):
        scope,origin,opaque=fields[index:index+3]
        require(scope in SCOPES and origin.startswith(b'file:') and opaque,
            'a non-file or malformed Git configuration record')
        path=origin[5:]
        require(0<len(path)<=MAX_PATH and not path.startswith(b'"'),'an empty, oversized or quoted Git origin')
        try:text=path.decode('utf-8')
        except UnicodeError:raise GitContextRefusal('I refuse a non-UTF-8 Git origin.') from None
        require(not any(char in text for char in ('\0','\n','\r')),'an ambiguous Git origin path')
        result.append((scope.decode('ascii'),text))
    return result


class _Capture:
    __slots__=('context','parent','name','path','parent_fd','descriptor','parent_mark','mark','created','cleared','seal')
    def __init__(self,context,parent):
        self.context=context;self.parent=parent;self.name='nanolang-git-context-'+os.urandom(16).hex()
        self.path=parent/self.name;self.parent_fd=None;self.descriptor=None
        self.parent_mark=None;self.mark=None;self.created=False;self.cleared=False;self.seal=None
        context._pending.append(self)
        ready=False
        try:
            _disjoint(self.path,context._root);_disjoint(self.path,context._bundle.root)
            self.parent_mark=_directory(parent)
            self.parent_fd=os.open(parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
            require(_mark(os.fstat(self.parent_fd),DIR_KEYS)==self.parent_mark,'changed private Git capture parent')
            os.mkdir(self.name,mode=0o700,dir_fd=self.parent_fd);self.created=True
            self.descriptor=os.open(self.name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=self.parent_fd)
            self.mark=_mark(os.fstat(self.descriptor),DIR_KEYS)
            require(stat.S_IMODE(self.mark[2])==0o700 and self.mark[3]==os.geteuid(),'nonprivate Git capture permissions')
            self.check();ready=True
        finally:
            if not ready:self.close()

    def check(self):
        require(self.created and not self.cleared and self.path==self.path.resolve(strict=True),'an indirect private Git capture')
        require(_directory(self.parent)==self.parent_mark==_mark(os.fstat(self.parent_fd),DIR_KEYS),
            'changed private Git parent custody')
        require(self.mark==_mark(os.fstat(self.descriptor),DIR_KEYS)==
            _mark(os.stat(self.name,dir_fd=self.parent_fd,follow_symlinks=False),DIR_KEYS),'changed private Git capture custody')
        _disjoint(self.path,self.context._root);_disjoint(self.path,self.context._bundle.root)

    def close(self):
        first,self.descriptor=self.descriptor,None;second,self.parent_fd=self.parent_fd,None
        try:
            if first is not None:self.context._core.files.close_descriptor(first)
        finally:
            if second is not None:self.context._core.files.close_descriptor(second)

    def clear(self):
        self.check();child=None
        try:
            require(set(os.listdir(self.descriptor))=={'capture','manifest.json'},'unexpected private Git capture entries')
            child=os.open('capture',os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=self.descriptor)
            child_mark=_mark(os.fstat(child),DIR_KEYS)
            require(child_mark[3]==os.geteuid() and set(os.listdir(child))=={'git-config.stdout','git-config.stderr'},
                'unexpected private Git stream entries')
            for directory,names in ((self.descriptor,('manifest.json',)),(child,('git-config.stdout','git-config.stderr'))):
                for name in names:
                    status=os.stat(name,dir_fd=directory,follow_symlinks=False)
                    require(stat.S_ISREG(status.st_mode) and status.st_nlink==1 and status.st_uid==os.geteuid(),
                        'indirect or foreign private Git capture files')
            require(self.seal is not None,'an unsealed private Git capture')
            manifest,storage=self.seal
            self.context._core.publication.readback(manifest,self.path/'manifest.json',storage)
            row=manifest['processes'][0]
            for channel in ('stdout','stderr'):
                descriptor=os.open('git-config.'+channel,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC,dir_fd=child)
                try:
                    metadata=self.context._core.files.identity(os.fstat(descriptor))
                    raw=self.context._core.files.read_descriptor(descriptor,metadata,MAX_RAW)
                    require(len(raw)==row['files'][channel]['bytes'] and hashlib.sha256(raw).hexdigest()==row['files'][channel]['sha256'],
                        'changed private Git bytes before deletion')
                finally:self.context._core.files.close_descriptor(descriptor)
            self.check()
            require(child_mark==_mark(os.stat('capture',dir_fd=self.descriptor,follow_symlinks=False),DIR_KEYS),
                'replaced private Git stream directory before deletion')
            for name in ('git-config.stdout','git-config.stderr'):os.unlink(name,dir_fd=child)
            require(child_mark==_mark(os.stat('capture',dir_fd=self.descriptor,follow_symlinks=False),DIR_KEYS),
                'replaced private Git stream directory')
            os.rmdir('capture',dir_fd=self.descriptor);os.unlink('manifest.json',dir_fd=self.descriptor)
            self.check();os.rmdir(self.name,dir_fd=self.parent_fd);self.cleared=True
            self.context._pending.remove(self)
        finally:
            if child is not None:self.context._core.files.close_descriptor(child)


class GitContext:
    """I export a closed last-checked projection, not raw config or host attestation."""
    __slots__=('_bundle','_core','_key','_root','_home','_private_parent','_baseline','_pending','_failed','_ready','_failure_pair')
    def __init__(self,bundle,core):
        self._bundle=bundle;self._core=core;self._key=None;self._root=None;self._home=None;self._private_parent=None
        self._baseline=None;self._pending=[];self._failed=False;self._ready=False;self._failure_pair=None
        self._operation(self._initialize)

    def _guard(self):
        self._bundle.require_active()
        require(not self._failed,'a failed Git context')
        records=[row for row in self._bundle._modules if row['file']=='native_controller.py' and row['executed'] is True]
        require(type(self._core) is types.ModuleType and len(records)==1 and records[0]['module'] is self._core,
            'an ambiguous or foreign Git-context controller instance')

    def _operation(self,action):
        completed=False
        try:
            self._guard();result=action();completed=True;return result
        except Exception as original:
            refusal=GitContextRefusal('I refuse my effective Git configuration context.')
            self._failure_pair=(refusal,original)
            raise refusal from None
        finally:
            if not completed:self._failed=True

    def _digest(self,domain,raw):
        return hashlib.blake2b(domain.encode('ascii')+b'\0'+raw,key=self._key,digest_size=32).hexdigest()

    def _json_digest(self,domain,value):
        return self._digest(domain,json.dumps(value,sort_keys=True,ensure_ascii=True,separators=(',',':')).encode())

    def _facts(self):
        self._guard();self._bundle.verify_disk();environment=_environment()
        job=self._core.admission.admitted_environment(environment);host=self._core.admission.host_identity()
        require(type(host) is dict and host.get('system')=='Darwin' and host.get('machine')=='arm64','a nonnative Git context host')
        root=_canonical(str(self._core.admission.ROOT));home=_canonical(environment.get('HOME'))
        parent=_canonical(environment.get('RUNNER_TEMP'))
        root_mark=_directory(root);home_mark=_directory(home);parent_mark=_directory(parent)
        tool=self._core.product.tool_snapshot(Path(ARGV[0]))
        facts=dict(root=root,home=home,parent=parent,root_mark=root_mark,home_mark=home_mark,parent_mark=parent_mark,
            environment=self._json_digest('environment',environment),job=self._json_digest('job',job),
            host=self._json_digest('host',host),tool=self._json_digest('git-tool',tool))
        return facts,environment

    def _origin(self,scope,spelling,cache):
        path=Path(spelling)
        if not path.is_absolute():path=self._root/path
        require(not path.is_symlink(),'a symlink Git configuration file')
        target=path.resolve(strict=True);descriptor=os.open(target,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
        try:
            status=os.fstat(descriptor);metadata=_mark(status)
            require(stat.S_ISREG(status.st_mode) and status.st_nlink==1 and status.st_uid in (0,os.geteuid()) and
                not status.st_mode&0o022 and 0<=status.st_size<=MAX_ORIGIN,'unsafe Git configuration file custody')
            key=str(target)
            if key in cache:
                prior_metadata,contents=cache[key]
                require(prior_metadata==metadata,'changed Git aliases during census')
            else:
                require(len(cache)<MAX_ORIGINS,'too many Git origin files')
                raw=self._core.files.read_descriptor(descriptor,self._core.files.identity(status),MAX_ORIGIN)
                contents=self._digest('config-contents',raw);cache[key]=(metadata,contents)
            require(_mark(os.fstat(descriptor))==metadata and not path.is_symlink() and path.resolve(strict=True)==target and
                _mark(os.stat(path,follow_symlinks=False))==metadata,'changed Git origin resolution or identity')
            return dict(scope=scope,spelling=spelling,target=str(target),metadata=metadata,
                contents=contents,path=self._digest('config-path',str(target).encode('utf-8')))
        finally:self._core.files.close_descriptor(descriptor)

    def _query(self,facts,environment):
        capture=_Capture(self,self._private_parent)
        try:
            custody={}
            result=self._core.owned_command(capture.path,'git-config',list(ARGV),cwd=self._root,environment=environment,custody=custody,seconds=60)
            capture.check()
            require(type(result) is dict and set(result)=={'stdout','stderr','manifest','storage','wait_completion'},'a different private Git command result')
            require(set(custody)=={'stage','owner_finalized','owner_manifest_storage'} and
                type(custody['stage']) is str and custody['stage']=='returned' and custody['owner_finalized'] is True and
                custody['owner_manifest_storage'] is result['storage'],'unfinished private Git caller custody')
            completion=result['wait_completion']
            require(type(completion) is tuple and len(completion)==2 and all(type(value) is int for value in completion),
                'an invalid private Git command completion')
            records=[row for row in self._bundle._modules if row['file']=='helper_command_deadline.py' and row['executed'] is True]
            require(len(records)==1 and type(records[0]['module']) is types.ModuleType and
                records[0]['module'] is self._core.command_deadline,'a foreign or ambiguous private Git deadline helper')
            deadline=records[0]['module']
            require(type(result['stdout']) is bytes and type(result['stderr']) is bytes and result['stderr']==b'','nonempty Git configuration stderr')
            manifest=result['manifest'];owner=manifest['controller_owner'];rows=manifest['processes']
            require(owner['finalization_complete'] is True and owner['interrupted'] is False and owner['first_signal'] is None and
                owner['handler_restoration_errors']==[],'unfinished private Git command ownership')
            require(len(rows)==1 and rows[0]['label']=='git-config' and rows[0]['argv']==list(ARGV) and rows[0]['cwd']==str(self._root)
                and type(rows[0]['returncode']) is int and rows[0]['returncode']==0 and rows[0]['capture_complete'] is True and
                not rows[0]['forced_actions'] and not rows[0]['io_errors'] and not rows[0]['callback_errors'] and rows[0]['setup_error'] is None,
                'a dirty private Git process')
            row=rows[0]
            require(deadline.verify(row['spawn_start_ns'],row['spawn_returned_ns'],row['terminal_ns'],
                row['channels']['stdout']['eof_processing_complete_ns'],row['channels']['stderr']['eof_processing_complete_ns'],60)==completion,
                'changed private Git command completion')
            for channel in ('stdout','stderr'):
                raw=result[channel];file=rows[0]['files'][channel]
                require(file['bytes']==len(raw) and file['sha256']==hashlib.sha256(raw).hexdigest(),
                    'changed private Git capture bytes')
            self._core.publication.readback(manifest,capture.path/'manifest.json',result['storage'])
            capture.seal=(manifest,result['storage'])
            records=_records(result['stdout']);cache={}
            origins=[self._origin(scope,spelling,cache) for scope,spelling in dict.fromkeys(records)]
            after,unused=self._facts();require(after==facts,'changed Git context around query')
            return dict(facts=facts,query=self._digest('effective-query',result['stdout']),rows=len(records),origins=origins,
                mapping=self._json_digest('origin-order',records)),capture
        finally:capture.close()

    def _fresh_origins(self,observation):
        cache={}
        require([self._origin(row['scope'],row['spelling'],cache) for row in observation['origins']]==observation['origins'],
            'changed Git origin census after observation')

    def _clear(self,capture):
        try:
            capture.parent_fd=os.open(capture.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
            capture.descriptor=os.open(capture.name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=capture.parent_fd)
            capture.clear()
        finally:capture.close()

    def _initialize(self):
        self._key=os.urandom(32)
        facts,environment=self._facts();self._root=facts['root'];self._home=facts['home'];self._private_parent=facts['parent']
        first,a=self._query(facts,environment);second,b=self._query(facts,environment)
        require(first==second,'different initial effective Git configuration observations')
        self._fresh_origins(second);self._baseline=second
        self._clear(a);self._clear(b);self._ready=True

    def _project(self):
        require(self._ready and self._baseline is not None,'an incomplete Git configuration observation')
        baseline=self._baseline;facts=baseline['facts'];origins={}
        for row in baseline['origins']:
            if row['target'] not in origins:
                origins[row['target']]=dict(path_fingerprint=row['path'],contents_fingerprint=row['contents'],
                    scopes=[],metadata=dict(zip(META_KEYS,row['metadata'])))
            if row['scope'] not in origins[row['target']]['scopes']:origins[row['target']]['scopes'].append(row['scope'])
        return dict(kind='last_checked_effective_git_configuration_custody_only',fingerprint_algorithm='private-keyed-BLAKE2b-256',
            root_fingerprint=self._json_digest('root',[str(facts['root']),facts['root_mark']]),home_fingerprint=self._json_digest('home',[str(facts['home']),facts['home_mark']]),
            environment_fingerprint=facts['environment'],job_fingerprint=facts['job'],host_fingerprint=facts['host'],git_tool_fingerprint=facts['tool'],
            query_fingerprint=baseline['query'],origin_mapping_fingerprint=baseline['mapping'],option_rows=baseline['rows'],
            origin_files=list(origins.values()),
            initial_double_query_checked=True,configuration_keys_exported=False,configuration_values_exported=False,
            private_captures_exported=False,collector_trusted=True,authenticated_host_attestation=False,
            git_transitive_tools_qualified=False,native_controls_qualified=False,whole_main_approved=False,release_accepted=False)

    def evidence(self):return self._operation(self._project)

    def verify(self):
        def check():
            require(self._ready,'an incomplete Git configuration context')
            facts,environment=self._facts();require(facts==self._baseline['facts'],'changed Git context facts')
            observation,capture=self._query(facts,environment)
            require(observation==self._baseline,'changed effective Git configuration observation')
            self._fresh_origins(observation);self._clear(capture)
            return self._project()
        return self._operation(check)
