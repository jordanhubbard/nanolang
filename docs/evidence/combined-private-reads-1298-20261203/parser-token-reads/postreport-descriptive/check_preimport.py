"""I model my entry import window; I do not import a target module."""
import ast,collections,copy,hashlib,json,re,sys,types
from pathlib import Path,PurePosixPath
B=Path(__file__).resolve().parent
CHECKS=[];CASES=[]
def check(value,label):
    if not value:raise AssertionError(label)
    CHECKS.append(label)
def case(label):CASES.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(node):
    if isinstance(node,ast.AST):return [type(node).__name__,[[k,canonical(v)] for k,v in ast.iter_fields(node) if v is not None]]
    if isinstance(node,list):return [canonical(v) for v in node]
    if type(node) is bytes:return ['bytes_hex',node.hex()]
    if type(node) is float:return ['float_hex',node.hex()]
    if type(node) is complex:return ['complex_hex',node.real.hex(),node.imag.hex()]
    if node is Ellipsis:return ['ellipsis']
    return node
def ast_sha(node):return sha(json.dumps(canonical(node),ensure_ascii=True,separators=(',',':')).encode())
def selected(tree,names):
    nodes=[copy.deepcopy(n) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    check({n.name for n in nodes}==set(names),'selected definitions '+','.join(sorted(names)))
    return ast.Module(body=nodes,type_ignores=[])
ENTRY=ast.parse((B/'observer_entry.py').read_bytes());OLD=ast.parse((B/'preimport-before.observer_entry.py.txt').read_bytes())
HELPERS={n.name for n in ENTRY.body if isinstance(n,ast.FunctionDef) and n.name.startswith('_preimport')}
DEFS=selected(ENTRY,HELPERS|{'require','EntryRefusal','ParseRefusal','_stdlib','_runtime','main','_interrupt_types'})
class Model:
    def __init__(self,owner=0,euid=1000,version=(3,12,3)):
        self.files={};self.imports=[];self.metadata=[];self.errors={};self.cwd='/cwd';self.target_owner=owner;self.euid=euid
        self.sys=types.ModuleType('sys');s=self.sys
        s.flags=types.SimpleNamespace(**dict.fromkeys(('isolated','no_site','no_user_site','ignore_environment','dont_write_bytecode','safe_path'),1),optimize=0,inspect=0,interactive=0)
        s.version_info=version;s._stdlib_dir='/trusted/lib/python'+str(version[0])+'.'+str(version[1]);s.executable='/trusted/bin/python';self.source='/work/observer_entry.py'
        s.path=['/trusted/lib/python'+str(version[0])+str(version[1])+'.zip',s._stdlib_dir,s._stdlib_dir+'/lib-dynload'];s.builtin_module_names=('sys','posix','_thread');s.argv=['observer_entry.py']
        self.thread=types.SimpleNamespace(get_ident=lambda:17,_count=lambda:0)
        s._current_frames=lambda:{17:object()}
        self.posix=types.SimpleNamespace(lstat=self.lstat,stat=self.stat,getcwd=self.getcwd,geteuid=lambda:self.euid,readlink=self.readlink,fstat=lambda n:self.status(0o020600,1000,700+n))
        s.modules={'posix':self.posix,'_thread':self.thread}
        for name in ('_frozen_importlib','_frozen_importlib_external','zipimport'):s.modules[name]=sys.modules[name]
        self.core=s.modules['_frozen_importlib'];self.external=s.modules['_frozen_importlib_external'];self.zip=s.modules['zipimport']
        s.meta_path=[self.core.BuiltinImporter,self.core.FrozenImporter,self.external.PathFinder]
        self.details=self.external._get_supported_file_loaders();s.path_hooks=[self.zip.zipimporter,self.external.FileFinder.path_hook(*self.details)]
        self.add('/',0o040755,0);self.add(self.cwd,0o040755,euid);self.add(self.source,0o100600,euid);self.add(s.executable,0o100755,owner)
        for path in (s._stdlib_dir,s.path[2],s._stdlib_dir+'/encodings'):self.add(path,0o040755,owner)
        s.path_importer_cache={s.path[0]:None,self.source:None}
        for path in (s._stdlib_dir,s._stdlib_dir+'/encodings'):s.path_importer_cache[path]=self.external.FileFinder(path,*self.details)
        model=self
        class ModelPath(PurePosixPath):
            def resolve(self,strict=False):return self
            @classmethod
            def cwd(cls):return cls(model.cwd)
        self.main_thread=object();threading=types.SimpleNamespace(current_thread=lambda:self.main_thread,main_thread=lambda:self.main_thread,active_count=lambda:1)
        self.fake_imports={name:types.SimpleNamespace() for name in ('argparse','copy','hashlib','json','math','os','re','stat','types')}
        self.fake_imports.update(pathlib=types.SimpleNamespace(Path=ModelPath),threading=threading,posix=self.posix,_thread=self.thread)
        self.ns=dict(sys=s,posix=self.posix,_thread=self.thread,__file__=self.source,_PRELOADED_POSIX=self.posix,_PRELOADED_THREAD=self.thread,_PREIMPORT_BASELINE=None,_ATTEMPTED=False)
        builtins_dict=dict(vars(__import__('builtins')));builtins_dict['__import__']=self.importer;self.ns['__builtins__']=builtins_dict
        exec(compile(copy.deepcopy(DEFS),'<selected-preimport-model>','exec',dont_inherit=True,optimize=0),self.ns)
    def status(self,mode,uid,inode):return types.SimpleNamespace(st_mode=mode,st_uid=uid,st_gid=1000,st_dev=7,st_ino=inode,st_rdev=0)
    def add(self,path,mode,uid,inode=None):
        if path!='/':
            parent=str(PurePosixPath(path).parent)
            if parent not in self.files:self.add(parent,0o040755,uid)
        self.files[path]=self.status(mode,uid,len(self.files)+10 if inode is None else inode)
    def error(self,method,path):
        self.metadata.append((method,path));error=self.errors.get((method,path))
        if error:raise error('I inject a model metadata failure.')
    def lstat(self,path):
        self.error('lstat',path)
        if path not in self.files:raise FileNotFoundError(path)
        return self.files[path]
    def stat(self,path):
        self.error('stat',path)
        if path==self.sys.executable and self.files[path].st_mode&0o170000==0o120000:return self.followed
        return self.lstat(path)
    def getcwd(self):self.error('getcwd','');return self.cwd
    def readlink(self,path):self.error('readlink',path);return self.link
    def importer(self,name,*args,**kwargs):
        self.imports.append(name)
        if name not in self.fake_imports:raise AssertionError('I refuse an undeclared model import: '+name)
        return self.fake_imports[name]
    def guard(self):return self.ns['_preimport']()
    def symlink(self,owner=None):
        self.followed=copy.copy(self.files[self.sys.executable]);self.link='../install/bin/python'
        self.files[self.sys.executable]=self.status(0o120777,self.target_owner if owner is None else owner,900)

def refuses(m,label,action=None,expected=None):
    case(label)
    try:(m.guard if action is None else action)()
    except Exception as error:check(type(error) is (m.ns['EntryRefusal'] if expected is None else expected),label+' exact refusal type')
    else:raise AssertionError(label+' accepted')
    check(m.imports==[],label+' zero imports')

def models():
    for owner,euid in ((0,1000),(1000,1000),(0,0),(2000,1000)):
        m=Model(owner,euid);m.guard();first=m.ns['_PREIMPORT_BASELINE'];m.guard();case('clean owner '+str((owner,euid)));check(m.imports==[],'guard imports none '+str((owner,euid)));check(first[0]==m.ns['_PREIMPORT_BASELINE'][0],'stable primitive baseline '+str((owner,euid)))
    probe=json.loads((B/'preimport-script-startup-probe.json').read_bytes())
    rows=probe['rows'][0]['snapshot']['components'];wanted={'/home/linuxbrew/.linuxbrew/Cellar':29653251,'/home/linuxbrew/.linuxbrew/Cellar/python@3.15':31338504,'/home/linuxbrew/.linuxbrew/bin':29653239}
    for path,inode in wanted.items():
        actual=next(row for group in rows.values() for row in group if row['path']==path)
        check((actual['mode'],actual['uid'],actual['gid'],actual['inode'])==('0o40775',1000,1000,inode),'exact probe fixture '+path)
        for mutation in ('clean','other-write','foreign','symlink','file'):
            m=Model(1000);m.files={};m.add('/',0o040755,0);m.add(m.cwd,0o040755,1000);m.add(m.source,0o100600,1000)
            m.sys.executable='/home/linuxbrew/.linuxbrew/bin/python3.15';m.sys.version_info=(3,15,2)
            m.sys._stdlib_dir='/home/linuxbrew/.linuxbrew/Cellar/python@3.15/3.15.2/lib/python3.15';m.sys.path=['/home/linuxbrew/.linuxbrew/Cellar/python@3.15/3.15.2/lib/python315.zip',m.sys._stdlib_dir,m.sys._stdlib_dir+'/lib-dynload']
            m.add(m.sys.executable,0o100555,1000)
            for root in m.sys.path[1:]:m.add(root,0o040755,1000)
            m.sys.path_importer_cache={m.source:None,m.sys.path[0]:None,m.sys._stdlib_dir:m.external.FileFinder(m.sys._stdlib_dir,*m.details)}
            m.files[path]=m.status(int(actual['mode'],8),actual['uid'],inode)
            if mutation=='other-write':m.files[path].st_mode|=0o002
            if mutation=='foreign':m.files[path].st_uid=3000
            if mutation=='symlink':m.files[path].st_mode=0o120777
            if mutation=='file':m.files[path].st_mode=0o100775
            label='probe ancestor '+path+' '+mutation
            if mutation=='clean':m.guard();case(label);check(not m.imports,label)
            else:refuses(m,label)
    mutations={
        'unsafe flag':lambda m:setattr(m.sys.flags,'safe_path',0),
        'optimized':lambda m:setattr(m.sys.flags,'optimize',1),
        'site loaded':lambda m:m.sys.modules.update(site=object()),
        'posix rebound':lambda m:m.sys.modules.update(posix=object()),
        'thread rebound':lambda m:m.sys.modules.update(_thread=object()),
        'extra thread':lambda m:setattr(m.sys,'_current_frames',lambda:{17:None,18:None}),
        'tuple path':lambda m:setattr(m.sys,'path',tuple(m.sys.path)),
        'relative search':lambda m:m.sys.path.__setitem__(1,'relative'),
        'extra search':lambda m:m.sys.path.append('/foreign'),
        'missing stdlib attr':lambda m:delattr(m.sys,'_stdlib_dir'),
        'missing stdlib':lambda m:m.files.pop(m.sys._stdlib_dir),
        'missing dynamic':lambda m:m.files.pop(m.sys.path[2]),
        'missing zip parent':lambda m:m.files.pop('/trusted/lib'),
        'existing zip':lambda m:m.add(m.sys.path[0],0o100600,1000),
        'symlink root':lambda m:setattr(m.files[m.sys._stdlib_dir],'st_mode',0o120777),
        'group writable final':lambda m:setattr(m.files[m.sys._stdlib_dir],'st_mode',0o040775),
        'other writable ancestor':lambda m:setattr(m.files['/trusted'],'st_mode',0o040757),
        'foreign owner':lambda m:setattr(m.files['/trusted'],'st_uid',3000),
        'wrong source type':lambda m:setattr(m.files[m.source],'st_mode',0o040755),
        'source symlink':lambda m:setattr(m.files[m.source],'st_mode',0o120777),
        'cwd symlink':lambda m:setattr(m.files[m.cwd],'st_mode',0o120777),
        'cwd nondirectory':lambda m:setattr(m.files[m.cwd],'st_mode',0o100755),
        'nonexecutable':lambda m:setattr(m.files[m.sys.executable],'st_mode',0o100644),
        'writable executable':lambda m:setattr(m.files[m.sys.executable],'st_mode',0o100775),
        'wrong executable type':lambda m:setattr(m.files[m.sys.executable],'st_mode',0o040755),
        'meta reorder':lambda m:m.sys.meta_path.reverse(),
        'meta custom':lambda m:m.sys.meta_path.__setitem__(2,object()),
        'meta tuple':lambda m:setattr(m.sys,'meta_path',tuple(m.sys.meta_path)),
        'hook zip wrong':lambda m:m.sys.path_hooks.__setitem__(0,object()),
        'hook code wrong':lambda m:m.sys.path_hooks.__setitem__(1,lambda x:None),
        'cache foreign None':lambda m:m.sys.path_importer_cache.update({'/foreign':None}),
        'cache script finder':lambda m:m.sys.path_importer_cache.update({m.source:m.external.FileFinder(m.source,*m.details)}),
        'cache script relative':lambda m:m.sys.path_importer_cache.update({'observer_entry.py':None}),
        'cache script slash':lambda m:m.sys.path_importer_cache.update({m.source+'/':None}),
        'cache source differs':lambda m:(m.add('/work/other.py',0o100600,1000),m.ns.update(__file__='/work/other.py')),
        'cache None directory':lambda m:m.sys.path_importer_cache.update({m.sys._stdlib_dir:None}),
        'cache wrong object':lambda m:m.sys.path_importer_cache.update({m.sys._stdlib_dir:object()}),
        'cache wrong path':lambda m:setattr(m.sys.path_importer_cache[m.sys._stdlib_dir],'path','/foreign'),
        'cache wrong loaders':lambda m:setattr(m.sys.path_importer_cache[m.sys._stdlib_dir],'_loaders',[]),
    }
    for label,change in mutations.items():
        m=Model();change(m);expected=AttributeError if label=='missing stdlib attr' else None;refuses(m,label,expected=expected)
    def cell(value):return (lambda:value).__closure__[0]
    for label in ('globals','closure class','closure suffix','defaults','finder subclass','loader identity','loader suffix type','cache key subclass'):
        m=Model();hook=m.sys.path_hooks[1]
        if label in ('globals','closure class','closure suffix','defaults'):
            closure=hook.__closure__;globs=hook.__globals__
            if label=='globals':globs=dict(globs)
            if label=='closure class':closure=(cell(object()),closure[1])
            if label=='closure suffix':
                details=[(loader,list(suffixes)) for loader,suffixes in m.details];details[0][1][0]='.wrong'
                closure=(closure[0],cell(tuple(details)))
            altered=types.FunctionType(hook.__code__,globs,closure=closure)
            if label=='defaults':altered.__defaults__=()
            m.sys.path_hooks[1]=altered
        elif label=='finder subclass':
            class SubFinder(m.external.FileFinder):pass
            m.sys.path_importer_cache[m.sys._stdlib_dir]=SubFinder(m.sys._stdlib_dir,*m.details)
        elif label.startswith('loader'):
            finder=m.sys.path_importer_cache[m.sys._stdlib_dir];suffix,loader=finder._loaders[0]
            class Suffix(str):pass
            finder._loaders[0]=(Suffix(suffix),loader) if label=='loader suffix type' else (suffix,object())
        else:
            class Key(str):pass
            finder=m.sys.path_importer_cache.pop(m.sys._stdlib_dir);m.sys.path_importer_cache[Key(m.sys._stdlib_dir)]=finder
        refuses(m,label)
    for value in ('relative','//work/a','/work//a','/work/./a','/work/../a','/work/a/','/work/a\0'):
        m=Model();m.ns['__file__']=value;refuses(m,'lexical source '+repr(value))
        m=Model();m.sys._stdlib_dir=value;refuses(m,'lexical stdlib '+repr(value))
    for where in ('cwd','source'):
        for relationship in ('same','descendant','ancestor'):
            m=Model();path=m.sys._stdlib_dir if relationship=='same' else m.sys._stdlib_dir+'/package' if relationship=='descendant' else '/trusted'
            m.add(path,0o040755,0)
            if where=='cwd':m.cwd=path
            else:
                m.source=path+'/observer_entry.py';m.add(m.source,0o100600,1000);m.sys.path_importer_cache.pop(m.ns['__file__']);m.ns['__file__']=m.source;m.sys.path_importer_cache[m.source]=None
            label=where+' '+relationship
            if relationship=='ancestor':m.guard();case(label);check(not m.imports,label)
            else:refuses(m,label)
    for method,path in (('lstat','/trusted'),('lstat','/work'),('lstat','/cwd'),('lstat','/trusted/lib/python3.12/encodings'),('getcwd',''),('readlink','/trusted/bin/python')):
        for error in (FileNotFoundError,PermissionError,OSError,RuntimeError):
            m=Model();m.symlink();m.errors[(method,path)]=error;refuses(m,method+path+error.__name__,expected=None if method=='lstat' and error is FileNotFoundError else error)
    for error in (PermissionError,OSError,NotADirectoryError,RuntimeError):
        m=Model();m.errors[('lstat',m.sys.path[0])]=error;refuses(m,'ZIP exact error '+error.__name__,expected=error)
    m=Model();m.errors[('lstat',m.sys.path[0])]=FileNotFoundError;m.guard();case('ZIP final missing accepted');check(not m.imports,'ZIP final absence zero imports')
    m=Model();m.files.pop('/trusted/lib');m.errors[('lstat',m.sys.path[0])]=FileNotFoundError
    refuses(m,'missing ZIP parent beats final exception');check(('lstat',m.sys.path[0]) not in m.metadata,'missing ZIP parent checked before final')
    m=Model(2000);m.symlink();m.guard();case('foreign install owner trusted');check(not m.imports,'foreign install owner accepted consequence')
    m=Model(2000);m.symlink(3000);refuses(m,'foreign symlink owner differs')
    for label,change in [('ZIP appears',lambda m:m.add(m.sys.path[0],0o100600,1000)),('target inode changes',lambda m:setattr(m.files[m.sys.executable],'st_ino',999)),('ancestor gid changes',lambda m:setattr(m.files['/trusted'],'st_gid',777)),('cwd changes',lambda m:setattr(m,'cwd','/')),('hook identity changes',lambda m:m.sys.path_hooks.__setitem__(1,m.external.FileFinder.path_hook(*m.details)))]:
        m=Model();m.guard();change(m);refuses(m,'baseline '+label)
    m=Model();m.guard();new=m.sys._stdlib_dir+'/new';m.add(new,0o040755,0);m.sys.path_importer_cache[new]=m.external.FileFinder(new,*m.details);m.guard();m.sys.path_importer_cache.pop(new);m.guard();case('cache growth then removal');check(new in m.ns['_PREIMPORT_BASELINE'][2],'removed cache metadata retained')
    m.files[new].st_ino+=1;refuses(m,'removed cache directory replaced')
    m=Model();m.ns['_stdlib']();check(m.imports==['argparse','copy','hashlib','json','math','os','pathlib','re','stat','threading','types'],'direct stdlib guarded sequence');m.ns['_runtime']();case('stdlib then runtime clean')
    m=Model();m.sys.path.append('/foreign');refuses(m,'direct stdlib failure',m.ns['_stdlib'])
    m=Model();m.ns['_stdlib']();m.imports.clear();m.files['/trusted'].st_ino+=1;refuses(m,'post-stdlib anchor change',m.ns['_runtime'])
    # Historical and one-guard countermodels consume untrusted state; neither edits disk source.
    for label,tree in [('historical',OLD),('disabled guard',ENTRY)]:
        m=Model();m.sys.path.append('/foreign');node=selected(tree,{'_stdlib'})
        if label=='disabled guard':node.body[0].body.pop(0)
        exec(compile(node,'<countermodel>','exec',dont_inherit=True,optimize=0),m.ns);m.ns['_stdlib']();case(label);check(len(m.imports)==11,label+' imports untrusted search without check')
    # The original main flow runs over explicit stage stubs, never a target module.
    for label,error,expected in [('ordinary',ValueError(),70),('parse',None,2),('keyboard',KeyboardInterrupt(),130),('success',None,0)]:
        m=Model();m.ns['_stdlib']=lambda:None;m.ns['_runtime']=lambda:None;m.ns['_diagnostic']=lambda raw:None
        def parse(argv):
            if label=='parse':raise m.ns['ParseRefusal']('I inject a parse refusal.')
            return None if label=='success' else {}
        def execute(options,kinds):raise error
        m.ns['_parse']=parse;m.ns['_execute']=execute
        case('main '+label);check(m.ns['main']([])==expected,'main '+label+' exit')
    class Fatal(BaseException):pass
    class Interrupted(BaseException):
        def __init__(self,signum):self.signum=signum
    for signum in (1,2,15,3,True):
        m=Model();m.ns['_stdlib']=lambda:None;m.ns['_runtime']=lambda:None;m.ns['_parse']=lambda argv:{};m.ns['_diagnostic']=lambda raw:None
        module=types.ModuleType('controller_owner');module.ControllerInterrupted=Interrupted
        def execute(options,kinds):
            kinds['interrupt']=(Interrupted,);kinds['records']=[dict(file='controller_owner.py',executed=True,module=module)]
            raise Interrupted(signum)
        m.ns['_execute']=execute;case('main interrupt '+str(signum));check(m.ns['main']([])==(128+signum if type(signum) is int and signum in (1,2,15) else 70),'matched interrupt '+str(signum))
    m=Model();m.ns['_stdlib']=lambda:None;m.ns['_runtime']=lambda:None;m.ns['_parse']=lambda argv:{};m.ns['_diagnostic']=lambda raw:None
    def execute(options,kinds):kinds['fatal']=(Fatal,);raise Fatal()
    m.ns['_execute']=execute
    try:m.ns['main']([])
    except Fatal:check(True,'original fatal propagates without second exit')
    else:raise AssertionError('fatal swallowed')
    case('main original fatal propagation')
    startup=ast.Module(body=[copy.deepcopy(ENTRY.body[2]),copy.deepcopy(ENTRY.body[3]),copy.deepcopy(ENTRY.body[4])],type_ignores=[])
    check(isinstance(startup.body[0],ast.Assign) and isinstance(startup.body[1],ast.Try) and isinstance(startup.body[2],ast.If),'startup statement selection')
    for label,missing,optimize in [('clean',None,0),('missing posix','posix',0),('missing thread','_thread',0),('optimized',None,1)]:
        m=Model();m.sys.flags.optimize=optimize
        if missing:m.sys.modules.pop(missing)
        try:exec(compile(copy.deepcopy(startup),'<startup-model>','exec',dont_inherit=True,optimize=optimize),m.ns)
        except SystemExit as error:check(label!='clean' and error.code==70,'startup refusal '+label);check(m.imports==[],'startup zero builtin lookup '+label)
        else:check(label=='clean' and m.imports==['posix','_thread'],'startup builtin cache identities')
        case('startup '+label)
    for builtin in ('posix','_thread'):
        for disabled in (False,True):
            m=Model();original=m.importer;original_builtin=m.sys.modules[builtin]
            replacement=types.SimpleNamespace(**vars(original_builtin))
            def swapped(name,*args,**kwargs):
                if name==builtin:m.sys.modules[name]=replacement;m.imports.append(name);return replacement
                return original(name,*args,**kwargs)
            m.ns['__builtins__']['__import__']=swapped;body=copy.deepcopy(startup)
            if disabled:
                before=len(body.body[1].body)
                body.body[1].body=[n for n in body.body[1].body if not(isinstance(n,ast.If) and ast.unparse(n.test)=='posix is not _PRELOADED_POSIX or _thread is not _PRELOADED_THREAD')]
                check(len(body.body[1].body)==before-1,'remove exactly new identity guard '+builtin)
            try:exec(compile(body,'<startup-between-save-import-model>','exec',dont_inherit=True,optimize=0),m.ns)
            except SystemExit as error:check(not disabled and error.code==70,'startup swapped import refuses '+builtin)
            else:check(disabled and m.ns['_STARTUP_OK'] is True,'startup swapped import disabled accepts '+builtin)
            case('startup swapped import '+builtin+' disabled='+str(disabled))
    m=Model();m.ns['_stdlib']=lambda:None;m.ns['_runtime']=lambda:None;m.ns['_parse']=lambda argv:{};m.ns['_diagnostic']=lambda raw:None;attempts=[]
    m.ns['_execute']=lambda options,kinds:attempts.append(options) or 0
    check(m.ns['main']([])==0 and m.ns['main']([])==70 and len(attempts)==1,'single main attempt retained');case('single main attempt')
    # Bootstrap flag admission is extracted with fake sole-thread state only.
    boot=ast.parse((B/'observer_bootstrap.py').read_bytes());runtime=selected(boot,{'runtime'})
    for safe,accepted in ((1,True),(0,False)):
        m=Model();m.sys.flags.safe_path=safe;ns=dict(sys=m.sys,threading=m.fake_imports['threading'],require=lambda value,message:check(value,'bootstrap '+str(safe)) if value else (_ for _ in ()).throw(ValueError(message)))
        exec(compile(copy.deepcopy(runtime),'<bootstrap-runtime-model>','exec',dont_inherit=True,optimize=0),ns)
        try:ns['runtime']()
        except ValueError:check(not accepted,'bootstrap safe_path refusal')
        else:check(accepted,'bootstrap safe_path success')
        case('bootstrap '+str(safe))
    old_boot=ast.parse((B/'preimport-before.observer_bootstrap.py.txt').read_bytes());old_runtime=selected(old_boot,{'runtime'})
    m=Model();m.sys.flags.safe_path=0;ns=dict(sys=m.sys,threading=m.fake_imports['threading'],require=lambda value,message:check(value,'old bootstrap accepts missing safe_path'))
    exec(compile(old_runtime,'<old-bootstrap-runtime-countermodel>','exec',dont_inherit=True,optimize=0),ns);ns['runtime']();case('old bootstrap safe_path missing accepted')

def static():
    preservation=json.loads((B/'preimport-source-preservation.json').read_bytes());pins=json.loads((B/'preimport-static-author-pins.json').read_bytes())
    for name,row in preservation['source'].items():check(sha((B/name).read_bytes())==row['after_sha256'],'source pin '+name)
    census=json.loads((B/'preimport-call-census.json').read_bytes());policy=json.loads((B/'preimport-successor-policy.json').read_bytes())
    for name,rows in census.items():
        tree=ast.parse((B/name).read_bytes());actual=sorted([dict(line=n.lineno,column=n.col_offset,ast_sha256=ast_sha(n)) for n in ast.walk(tree) if isinstance(n,ast.Call)],key=lambda r:(r['line'],r['column'],r['ast_sha256']))
        check(actual==rows,'full call census '+name)
    for name,row in policy['files'].items():check(len((B/name).read_bytes())==row['bytes'] and sha((B/name).read_bytes())==row['sha256'],'package bytes '+name)
    previous=json.loads((B/'verified-read-successor-policy.json').read_bytes());extra={'sys.modules.get','sys.path_importer_cache.items'}
    check(set(previous['primitive_exclusions'])<=set(policy['primitive_exclusions']),'all predecessor exclusions preserved')
    check(set(policy['primitive_exclusions'])-set(previous['primitive_exclusions'])==extra==set(pins['new_primitive_exclusions']),'exact two new container expressions')
    def identity(row):return (row['file'],row['method'],row['ast_sha256'],row['domain'],row['boundary'],tuple(row['targets']),row['dispatch'],tuple(row['literals']))
    old=collections.Counter(identity(r) for r in previous['sites']);new=collections.Counter(identity(r) for r in policy['sites'])
    review=json.loads((B/'preimport-new-io-review.json').read_bytes());reviewed=[r['site'] for r in review['sites']]
    check(not(old-new) and new-old==collections.Counter(identity(r) for r in reviewed) and len(reviewed)==4,'exact four classified IO additions no removed/other-file sites')
    for row in reviewed:
        key=(row['file'],row['line'],row['column'],row['method'],row['ast_sha256'])
        check(sum((r['file'],r['line'],r['column'],r['method'],r['ast_sha256'])==key for r in policy['sites'])==1,'reviewed IO unique policy '+str(key))
        check(sum((r['line'],r['column'],r['ast_sha256'])==(row['line'],row['column'],row['ast_sha256']) for r in census[row['file']])==1,'reviewed IO unique census '+str(key))
    scanner=ast.parse((B/'build_observer_inventory.py').read_bytes());nodes=[n for n in scanner.body if isinstance(n,ast.Assign) or isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name!='main']
    ns=dict(ast=ast,hashlib=hashlib,json=json,Path=Path,re=re)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<unchanged-developer-static-check>','exec',dont_inherit=True,optimize=0),ns)
    ns.update(PRIMITIVE_EXCLUSIONS=policy['primitive_exclusions'],CLASSIFICATION_SHA=pins['classification_sha256'],EXCLUSION_SITES_SHA=pins['exclusions_sha256'])
    for method in ('getcwd','geteuid'):
        nodes=[n for n in ast.walk(ENTRY) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='posix' and n.func.attr==method]
        check(len(nodes)==1 and method not in ns['READS'],'metadata outside unchanged grammar '+method)
        node=nodes[0];key=(node.lineno,node.col_offset,ast_sha(node))
        check(sum((r['line'],r['column'],r['ast_sha256'])==key for r in census['observer_entry.py'])==1 and not any((r['line'],r['column'],r['ast_sha256'])==key for r in policy['sites'] if r['file']=='observer_entry.py'),'metadata complete census not classified '+method)
    manifest,report=ns['build'](policy,{name:(B/name).read_bytes() for name in policy['files']})
    check(pins['manifest_sha256']==sha(manifest)==report['manifest_sha256'],'scanner/author/report manifest SHA equality')
    check(manifest==(B/'preimport-successor-manifest.json').read_bytes(),'unchanged scanner manifest reproduction');check(all(not r['closed'] for r in report['boundaries']),'all boundaries open')
    return report

def main():
    report=static();models()
    check(len(CASES)==len(set(CASES)),'unique case labels');check(len(CHECKS)>len(CASES),'observations distinct from cases')
    print(json.dumps(dict(kind='source_fake_state_models_only',version=sys.version,outer_optimize=sys.flags.optimize,selected_source_optimize=0,checks=len(CHECKS),cases=len(CASES),check_labels=CHECKS,case_labels=CASES,inventory=report,target_imported=False,native_execution=False,tooling_children_spawned_by_checker=False),sort_keys=True))
if __name__=='__main__':main()
