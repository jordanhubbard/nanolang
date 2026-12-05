"""I test preparation correspondence with reported data and actual reader FDs."""
import ast
import builtins
import contextlib
import copy
from dataclasses import asdict,FrozenInstanceError
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission','reader_inputs'):m=load(name,BASE/(name+'.py'))
t=load('inputs_model_tree',BASE/'reader_tree.py')
MODEL=json.loads((BASE/'reader-inputs-model.json').read_bytes());ROOT=Path(MODEL['root'])
PREP=json.loads((ROOT/'documents/prepared.json').read_bytes());DOC={n:json.loads((ROOT/'fixed-preparation/inputs'/(n+'.json')).read_bytes()) for n in m.DOCS}
POLICY=(BASE/'reader-admission-restore-policy.json').read_bytes();INTENT=(ROOT/'fixed-preparation/restore-intent.json').read_bytes();RESOURCE=(ROOT/'fixed-preparation/admission.json').read_bytes()
INDEX={p:(v['bytes'],v['sha256']) for p,v in MODEL['files'].items()}
controls=[]
def sha(raw):return hashlib.sha256(raw).hexdigest()
def body(value):return (json.dumps(value,indent=2)+'\n').encode()
def check(name,value):
    if not value:raise RuntimeError('I fail my preparation reader control: '+name)
    controls.append(dict(name=name,passed=True))
def refuse(name,action,kind=None):
    caught=None
    try:action()
    except Exception as error:caught=error
    check(name+' refusal',caught is not None and (kind is None or isinstance(caught,kind)))
    if kind is m.InputsRefusal:check(name+' fixed error',caught.args==('I refuse my prepared input correspondence.',) and caught.__cause__ is None and caught.__context__ is None)
    return caught
class Case:
    def __init__(self):self.p=copy.deepcopy(PREP);self.docs=copy.deepcopy(DOC);self.index=dict(INDEX);self.raw_docs={};self.intent=INTENT;self.resource=RESOURCE;self.policy=POLICY
    def arguments(self,sync=True):
        if sync and 'source' in self.p:self.docs['source_custody']=copy.deepcopy(self.p['source'])
        if sync and 'tools' in self.p:self.docs['selected_toolchain']=copy.deepcopy(self.p['tools']['record'])
        prepared=body(self.p);self.index['documents/prepared.json']=(len(prepared),sha(prepared));documents=[]
        for n in m.DOCS:
            raw=self.raw_docs.get(n,body(self.docs[n]));self.index['fixed-preparation/inputs/'+n+'.json']=(len(raw),sha(raw));documents.append((n,raw))
        return prepared,tuple(documents),tuple((p,*v) for p,v in sorted(self.index.items())),self.policy,self.intent,self.resource
    def change_role_hash(self,name,digest):
        row=self.docs['roles'][name];row['sha256']=digest;path=row['path'];record=self.p['retained_inputs']['files'][path];record['expected_sha256']=record['metadata']['sha256']=digest
        self.index['fixed-preparation/inputs/'+path]=(row['bytes'],digest)
def bad(name,change,sync=True):
    c=Case();change(c);refuse(name,lambda:m.verify(*c.arguments(sync)),m.InputsRefusal)
def pass_case(name,c=None):
    result=m.verify(*(c or Case()).arguments());check(name,result.reported_copy_relations_match and not result.full_preparation_semantics_checked);return result

def positive():
    with contextlib.ExitStack() as stack:
        spies=[stack.enter_context(patch.object(obj,name,side_effect=RuntimeError('I forbid input-kernel IO.'))) for obj,name in ((builtins,'open'),(os,'open'),(Path,'read_bytes'))]
        result=m.verify(*Case().arguments())
    check('kernel named IO calls zero',all(s.call_count==0 for s in spies))
    check('actual model complete sources and roles',(len(PREP['source']['sources']),result.roles,result.retained_files,result.helper_dependencies,result.observer_files)==(5465,117,114,5,84))
    check('input namespace exact count',len(result.closed_input_paths)==120 and len(set(result.closed_input_paths))==120)
    check('all declared input references represented',len(result.references)==135 and len(result.remaining_preparation_paths)==11)
    check('semantic obligations never empty',result.semantic_obligations==m.PENDING and len(result.semantic_obligations)==8)
    for key,value in asdict(result).items():
        if type(value) is bool:check('result flag '+key,value is (key=='reported_copy_relations_match'))
    error=None
    try:result.roles=0
    except FrozenInstanceError as caught:error=caught
    check('result frozen slots',error is not None and not hasattr(result,'__dict__'))
    roles=DOC['roles']
    check('two ld labels share actual source file',PREP['tools']['tools']['compiler-ld']==PREP['tools']['tools']['path-ld'] and roles['tool:compiler-ld']==roles['tool:path-ld'])
    header=next(p for p in PREP['helpers']['query_identity']['dependencies'] if p.endswith('/header.h'))
    check('header shared by all helper records',all(header in v['dependencies'] for v in PREP['helpers'].values()))
    check('tool and dependency bytes keep separate destinations',roles['tool:path-make']['sha256']==roles['dependency:'+header]['sha256'] and roles['tool:path-make']['path']!=roles['dependency:'+header]['path'])
    source=PREP['helpers']['query_identity']['source']['path']
    check('helper source and observer bytes keep separate destinations',roles['dependency:'+source]['sha256']==roles['observer:query_identity.c']['sha256'] and roles['dependency:'+source]['path']!=roles['observer:query_identity.c']['path'])
    return result

def source_data_and_caps():
    c=Case();old=next(p for p in c.p['helpers']['query_identity']['dependencies'] if p.endswith('/header.h'));new=old.rsplit('/',1)[0]+'/headers+@/header.h'
    for helper in c.p['helpers'].values():
        row=helper['dependencies'].pop(old);row['path']=new;helper['dependencies'][new]=row
    c.docs['roles']['dependency:'+new]=c.docs['roles'].pop('dependency:'+old)
    pass_case('source header plus-at spelling needs no host open',c)
    c=Case();path=next(p for p in c.p['observer'] if p.endswith('/design.md'));metadata=c.p['observer'][path]
    metadata.update(links=2,mode=stat_mode(0o666),device=987654321,inode=456789,mtime_ns=-1)
    pass_case('source host link mode identity and time are reported data',c)
    bad('invented source UID field',lambda c:c.p['observer'][path].__setitem__('uid',1000))
    for cap,actual in (('MAX_DEPENDENCIES',max(len(v['dependencies']) for v in PREP['helpers'].values())),('MAX_OBSERVER',len(PREP['observer'])),('MAX_ARGV',max(len(v['argv']) for v in PREP['helpers'].values()))):
        with patch.object(m,cap,actual):pass_case('exact reduced '+cap)
        with patch.object(m,cap,actual-1):refuse('one over reduced '+cap,lambda:m.verify(*Case().arguments()),m.InputsRefusal)
        with patch.object(m,cap,True):refuse('invalid typed '+cap,lambda:m.verify(*Case().arguments()),m.InputsRefusal)

def mutations():
    pass_case('schema mutation family paired pass')
    for key in PREP:bad('missing prepared '+key,lambda c,key=key:c.p.pop(key))
    bad('extra prepared field',lambda c:c.p.update(extra=False))
    for key in ('product','root','kind','source_tree_sha256'):
        bad('source field '+key,lambda c,key=key:c.p['source'].__setitem__(key,'f'*64))
    bad('source malformed environment digest',lambda c:c.p['source'].__setitem__('environment_sha256','invalid'))
    shifted=Case();shifted.p['source']['environment_sha256']='f'*64;pass_case('coherent reported environment shift stays unauthenticated',shifted)
    for key in m.SOURCE_FALSE:bad('source exact False '+key,lambda c,key=key:c.p['source'].__setitem__(key,0))
    for key in ('source_custody_checked','job_identity_is_not_host_attestation'):bad('source exact True '+key,lambda c,key=key:c.p['source'].__setitem__(key,1))
    for key in PREP['source']['job']:bad('source job '+key,lambda c,key=key:c.p['source']['job'].__setitem__(key,''))
    bad('source host machine',lambda c:c.p['source']['host'].__setitem__('machine','x86_64'))
    bad('source row missing',lambda c:c.p['source']['sources'].pop(next(iter(c.p['source']['sources']))))
    bad('source copy mismatch',lambda c:c.docs['source_custody'].__setitem__('environment_sha256','f'*64),False)
    bad('selected tool copy mismatch',lambda c:c.docs['selected_toolchain'].__setitem__('version','other'),False)
    pass_case('role mutation family paired pass')
    bad('unknown role',lambda c:c.docs['roles'].__setitem__('unknown',dict(next(iter(c.docs['roles'].values())))))
    for prefix in ('image:','host:','tool:','dependency:','observer:','generated-index','provider-source-tree','resource-admission'):
        bad('missing role '+prefix,lambda c,prefix=prefix:c.docs['roles'].pop(next(k for k in c.docs['roles'] if k.startswith(prefix))))
    bad('wrong host numbering',lambda c:c.docs['roles'][next(k for k in c.docs['roles'] if k.startswith('host:'))].__setitem__('path','hosts/99'))
    bad('wrong category path',lambda c:c.docs['roles']['tool:path-make'].__setitem__('path',c.docs['roles']['tool:path-make']['path'].replace('tools/','dependencies/')))
    bad('coherent role hash differs from source metadata',lambda c:c.change_role_hash('observer:query_identity.c','f'*64))
    for name in ('compiler-clang','wrapper-cc','sdk-settings'):
        bad('tool record digest relation '+name,lambda c,name=name:c.p['tools']['tools'][name].__setitem__('sha256','f'*64))
    bad('tools exact kind',lambda c:c.p['tools'].__setitem__('kind','other'))
    bad('tools flag bool type',lambda c:c.p['tools'].__setitem__('complete_executed_host_closure',0))
    bad('tools unknown label',lambda c:c.p['tools']['tools'].__setitem__('extra',copy.deepcopy(next(iter(c.p['tools']['tools'].values())))))
    bad('observer empty',lambda c:c.p.__setitem__('observer',{}))
    path=next(iter(PREP['observer']))
    bad('observer metadata path mismatch',lambda c:c.p['observer'][path].__setitem__('path','/other/value'))
    bad('helper source differs from observer',lambda c:c.p['helpers']['query_identity']['source'].__setitem__('sha256','f'*64))
    header=next(p for p in PREP['helpers']['query_identity']['dependencies'] if p.endswith('/header.h'))
    bad('shared header changed metadata',lambda c:c.p['helpers']['owned_fixture']['dependencies'][header].__setitem__('sha256','f'*64))
    for key in ('preprocess_dep_sha256','compile_dep_sha256'):
        bad('helper depfile hash '+key,lambda c,key=key:c.p['helpers']['query_identity'].__setitem__(key,'f'*64))
    bad('helper image metadata hash',lambda c:c.p['helpers']['query_identity']['image'].__setitem__('sha256','f'*64))
    bad('helper argv compiler',lambda c:c.p['helpers']['query_identity']['argv'].__setitem__(0,'/other/clang'))
    bad('helper missing image path',lambda c:c.index.pop('fixed-preparation/helpers/query_identity'))
    bad('helper missing depfile',lambda c:c.index.pop('fixed-preparation/helpers/query_identity.before.d'))
    bad('helper extra name',lambda c:c.p['helpers'].__setitem__('other',copy.deepcopy(c.p['helpers']['query_identity'])))
    pass_case('retained records family paired pass')
    destination=next(iter(PREP['retained_inputs']['files']))
    for key,value in (('mode',0o700),('written_bytes',0),('complete',1),('expected_sha256','f'*64),('inode',0)):
        bad('retained record '+key,lambda c,key=key,value=value:c.p['retained_inputs']['files'][destination].__setitem__(key,value))
    for key,value in (('links',2),('mode',stat_mode(0o644)),('mtime_ns',1<<127),('sha256','f'*64)):
        bad('retained metadata '+key,lambda c,key=key,value=value:c.p['retained_inputs']['files'][destination]['metadata'].__setitem__(key,value))
    for replacement in (m.SOURCE_ROOT+'/nested/.test_output/postreport-descriptive-native/fixed-preparation/inputs',m.INPUTS+'-lookalike','/other/inputs'):
        bad('resolved source retained root '+replacement,lambda c,replacement=replacement:replace_record_root(c,destination,replacement))
    original=next(iter(PREP['restored']['files'].values()))
    def reuse(c):
        row=c.p['retained_inputs']['files'][destination]
        for key in ('device','inode'):row[key]=row['metadata'][key]=original[key]
    bad('retained reuses original restored identity',reuse)
    bad('retained source host flag',lambda c:c.p['retained_inputs'].__setitem__('source_host_identity_only',1))
    bad('original restored content relation',lambda c:c.p['restored']['files'][next(iter(c.p['restored']['files']))].__setitem__('expected_sha256','f'*64))
    bad('input namespace extra file',lambda c:c.index.__setitem__('fixed-preparation/inputs/extra.json',(1,'f'*64)))
    bad('input namespace publication temp',lambda c:c.index.__setitem__('fixed-preparation/inputs/.owned-capture-x',(1,'f'*64)))
    for key in ('run','job','artifact','zip_bytes'):bad('provider exact '+key,lambda c,key=key:c.docs['provider_custody'].__setitem__(key,1))
    bad('provider missing key',lambda c:c.docs['provider_custody'].pop('release_accepted'))
    bad('resource original not normalized',lambda c:c.docs['resource-admission']['disks'][0].__setitem__('free',123))
    bad('noncanonical input document',lambda c:c.raw_docs.__setitem__('roles',json.dumps(c.docs['roles'],separators=(',',':')).encode()))
    args=Case().arguments();refuse('document pair order',lambda:m.verify(args[0],tuple(reversed(args[1])),*args[2:]),m.InputsRefusal)
    index=list(args[2]);index[0]=(index[0][0],index[0][1], 'f'*64);refuse('inventory reference digest',lambda:m.verify(args[0],args[1],tuple(index),*args[3:]),m.InputsRefusal)

def stat_mode(mode):return 0o100000|mode
def replace_record_root(c,path,replacement):
    row=c.p['retained_inputs']['files'][path];row['path']=row['metadata']['path']=replacement+'/'+path

def authored_controls():
    source=(BASE/'reader_inputs.py').read_text()
    def authored(label,needle,replacement):
        check('unique authored guard '+label,source.count(needle)==1);name='inputs_authored_'+label;module=types.ModuleType(name);sys.modules[name]=module
        exec(compile(source.replace(needle,replacement),'<authored-preparation-control>','exec'),module.__dict__);return module
    cases=[]
    c=Case();c.change_role_hash('observer:query_identity.c','f'*64)
    cases.append(('role',"_need(_same(roles,expected))","_need(True)",c))
    c=Case();replace_record_root(c,next(iter(c.p['retained_inputs']['files'])),m.INPUTS+'-lookalike')
    cases.append(('root',"absolute=INPUTS+'/'+path","absolute=row['path']",c))
    c=Case();c.p['helpers']['query_identity']['preprocess_dep_sha256']='f'*64
    cases.append(('reference',"_need(index.get(path)==(size,digest))","_need(True)",c))
    c=Case();c.index['fixed-preparation/inputs/extra.json']=(1,'f'*64)
    cases.append(('closure',"_need({path for path in index if path.startswith('fixed-preparation/inputs/')}==set(closed))","_need(True)",c))
    c=Case();path=next(iter(c.p['retained_inputs']['files']));row=c.p['retained_inputs']['files'][path];original=next(iter(c.p['restored']['files'].values()))
    for key in ('device','inode'):row[key]=row['metadata'][key]=original[key]
    cases.append(('identity',"_need(identity not in identities)","_need(True)",c))
    for label,needle,replacement,c in cases:
        refuse('guard enabled '+label,lambda c=c:m.verify(*c.arguments()),m.InputsRefusal)
        module=authored(label,needle,replacement);check('guard-disabled exposes '+label,module.verify(*c.arguments()).reported_copy_relations_match)

def parser_and_bootstrap():
    raw=body({'a':[0,1]});check('JSON exact byte limit',m._json(raw,len(raw))=={'a':[0,1]});refuse('JSON one over byte limit',lambda:m._json(raw,len(raw)-1))
    for raw in (b'{"a":1,"a":2}',b'{"a":1.0}',b'{"a":1e2}',b'{"a":NaN}',b'{"a":Infinity}',b'{"a":"\\ud800"}',b'{"a":"\xff"}',b'{"a":'+str(1<<127).encode()+b'}'):
        refuse('JSON strict numeric text refusal',lambda raw=raw:m._json(raw,1024))
    text=b'{"a":"'+b'x'*m.MAX_STRING+b'"}';check('JSON exact string limit',len(m._json(text,len(text))['a'])==m.MAX_STRING)
    refuse('JSON one over string limit',lambda:m._json(text[:-2]+b'x"}',len(text)+1))
    for cap,good,bad_value in (('MAX_TOKENS',6,5),('MAX_VALUES',4,3),('MAX_DEPTH',2,1)):
        with patch.object(m,cap,good):check('JSON exact '+cap,m._json(b'{"a":[0,0]}',1024)=={'a':[0,0]})
        with patch.object(m,cap,bad_value):refuse('JSON one over '+cap,lambda:m._json(b'{"a":[0,0]}',1024))
    for name,cap in [('prepared',m.MAX_PREPARED),*zip(m.DOCS,m.DOC_LIMITS)]:
        padded=b' '*(cap-2)+b'{}';check('JSON full configured byte cap '+name,m._json(padded,cap)=={})
        refuse('JSON one over configured byte cap '+name,lambda padded=padded,cap=cap:m._json(padded+b' ',cap))
    for cap in ('MAX_PREPARED','MAX_DEPTH','MAX_STRING','MAX_TOKENS','MAX_VALUES'):
        with patch.object(m,cap,True):refuse('invalid JSON cap '+cap,lambda:m._json(b'{}',10))
    bootstrap=body(DOC['bootstrap']);check('original pinned bootstrap seventeen floats',len([row for row in DOC['bootstrap']['steps'] if type(row['elapsed_seconds']) is float])==17)
    check('only pinned bootstrap permits floats',m._json(bootstrap,m.DOC_LIMITS[1],pinned_bootstrap=True)==DOC['bootstrap'])
    refuse('ordinary parser rejects original float bootstrap',lambda:m._json(bootstrap,m.DOC_LIMITS[1]))
    with patch.object(m.json,'loads',side_effect=RuntimeError('decoder must not run')) as decoder:
        refuse('bootstrap pin before decoder',lambda:m._json(b'{}',1024,pinned_bootstrap=True));check('poisoned decoder not called',decoder.call_count==0)
    c=Case();c.raw_docs['roles']=bootstrap;refuse('pinned bootstrap under wrong role',lambda:m.verify(*c.arguments()),m.InputsRefusal)
    for token in (b'0.0',b'NaN',b'Infinity',b'1e999'):
        c=Case();c.raw_docs['bootstrap']=bootstrap.replace(b'121.212050208',token,1)
        check('bootstrap token mutation occurred',c.raw_docs['bootstrap']!=bootstrap);refuse('pinned bootstrap mutation',lambda c=c:m.verify(*c.arguments()),m.InputsRefusal)
    c=Case();c.docs['bootstrap']['steps'][0]['elapsed_seconds']+=1;bad_args=c.arguments()
    source=(BASE/'reader_inputs.py').read_text();needle="_need(len(raw)==BOOTSTRAP_BYTES and _sha(raw)==BOOTSTRAP_SHA)";check('unique bootstrap pin mutant',source.count(needle)==1)
    module=types.ModuleType('inputs_no_bootstrap_pin');sys.modules[module.__name__]=module;exec(compile(source.replace(needle,'_need(True)'),'<pinned-bootstrap-authored-mutant>','exec'),module.__dict__)
    check('disabled bootstrap pin exposes changed elapsed',module.verify(*bad_args).reported_copy_relations_match)
    source=source.replace('parse_float=float if pinned_bootstrap else roots._nonnumber','parse_float=float')
    source=source.replace("else:_need(item is None or type(item) in (int,bool) or (pinned_bootstrap and type(item) is float and math.isfinite(item)))","else:_need(item is None or type(item) in (int,bool,float))")
    module=types.ModuleType('inputs_no_integer_hook');sys.modules[module.__name__]=module;exec(compile(source,'<ordinary-number-authored-mutant>','exec'),module.__dict__)
    check('disabled ordinary number guards expose float',module._json(b'{"a":1.0}',100)=={'a':1.0})

def exceptions_and_static():
    args=Case().arguments()
    for error in (KeyboardInterrupt('private'),SystemExit(23)):
        with patch.object(m,'_json',side_effect=error):
            caught=None
            try:m.verify(*args)
            except BaseException as raised:caught=raised
            check('interrupt identity '+type(error).__name__,caught is error)
    with patch.object(m,'_json',side_effect=RuntimeError('secret source path')):
        error=refuse('ordinary private error',lambda:m.verify(*args),m.InputsRefusal);check('private payload absent','secret' not in str(error))
    tree=ast.parse((BASE/'reader_inputs.py').read_bytes());imports={n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}|{a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names}
    check('static import surface',imports=={'dataclasses','hashlib','json','math','re','stat','reader_roots','reader_admission'})
    check('no CLI or source exec',not any(isinstance(n,ast.Name) and n.id in ('exec','eval','__name__','argparse','open') or isinstance(n,ast.Attribute) and n.attr in ('argv','read_bytes','open') for n in ast.walk(tree)))

def fd_models(expected):
    with t.Tree(str(ROOT)) as owner:
        index=owner.index();prepared=owner.read('documents/prepared.json',m.MAX_PREPARED)
        documents=tuple((n,owner.read('fixed-preparation/inputs/'+n+'.json',limit)) for n,limit in zip(m.DOCS,m.DOC_LIMITS))
        result=m.verify(prepared,documents,index,POLICY,owner.read('fixed-preparation/restore-intent.json',m.admission.MAX_JSON),owner.read('fixed-preparation/admission.json',m.admission.MAX_JSON));owner.verify()
    check('actual Tree closes before publication',owner._closed and owner._root_fd is None and result==expected)
    for fault in ('late-mutation','failed-close'):
        with tempfile.TemporaryDirectory(prefix='reader-inputs-fd-',dir='/dev/shm') as directory:
            root=Path(directory)/'reader';root.mkdir(mode=0o700);(root/'packet').write_bytes(b'original');(root/'packet').chmod(0o600);published=[];real_close=t.os.close
            def action():
                with t.Tree(str(root)) as store:
                    store.index();store.read('packet',8)
                    if fault=='late-mutation':(root/'packet').write_bytes(b'modified')
                    store.verify()
                published.append(True)
            if fault=='failed-close':
                real_enter=t.Tree.__enter__;held=[]
                def enter(instance):
                    value=real_enter(instance);held.append(instance);return value
                def close(fd):
                    if held and fd==held[0]._root_fd:raise RuntimeError('I fail final model close.')
                    return real_close(fd)
                # Tree clears _root_fd before close, so capture its original number separately.
                root_fd=[]
                def enter_saved(instance):value=enter(instance);root_fd.append(instance._root_fd);return value
                def close_saved(fd):
                    if root_fd and fd==root_fd[0]:real_close(fd);raise RuntimeError('I fail final model close.')
                    return real_close(fd)
                with patch.object(t.Tree,'__enter__',enter_saved),patch.object(t.os,'close',close_saved):refuse('FD '+fault,action,t.TreeRefusal)
            else:refuse('FD '+fault,action,t.TreeRefusal)
            check('no outside result '+fault,not published)

result=positive();source_data_and_caps();mutations();authored_controls();parser_and_bootstrap();exceptions_and_static();fd_models(result)
print(json.dumps(dict(kind='prepared_input_correspondence_source_data_controls',count=len(controls),controls=controls,result=asdict(result),actual_producer_serializers_used=True,source_host_and_compiler_observations_modeled=True,native_product_or_helper_execution=False,full_preparation_semantics_checked=False,independent_full_reader_checked=False,release_accepted=False),sort_keys=True))
