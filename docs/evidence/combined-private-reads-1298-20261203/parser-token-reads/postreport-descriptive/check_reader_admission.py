"""I test reported admission data and local FD models; I execute no retained image."""
import ast
import builtins
import contextlib
import copy
from dataclasses import asdict,FrozenInstanceError
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission'):module=load(name,BASE/(name+'.py'))
m=module;t=load('admission_model_tree',BASE/'reader_tree.py')
model=json.loads((BASE/'reader-admission-model.json').read_bytes());ROOT=Path(model['root'])
fd_model=json.loads((BASE/'reader-admission-fd-model.json').read_bytes());FDROOT=Path(fd_model['root'])
POLICY=(BASE/'reader-admission-restore-policy.json').read_bytes();INTENT=(ROOT/'intent.json').read_bytes();RESTORED=(ROOT/'restored.json').read_bytes()
ORIGINAL=(ROOT/'resource-original.json').read_bytes();NORMAL=(ROOT/'resource-normalized.json').read_bytes()
REFRESH=tuple((ROOT/'resources'/(label+'.json')).read_bytes() for label in m.LABELS)
RESTORE_ARGS=(INTENT,RESTORED,POLICY);RESOURCE_ARGS=(ORIGINAL,NORMAL,REFRESH)
controls=[]
def sha(raw):return hashlib.sha256(raw).hexdigest()
def body(value):return (json.dumps(value,indent=2)+'\n').encode()
def check(name,value):
    if not value:raise RuntimeError('I fail my admission reader control: '+name)
    controls.append(dict(name=name,passed=True))
def refuse(name,action,kind=m.AdmissionRefusal):
    error=None
    try:action()
    except kind as caught:error=caught
    check(name+' refusal',error is not None)
    if kind is m.AdmissionRefusal:check(name+' fixed error',error.args==('I refuse my reported admission records.',) and error.__cause__ is None and error.__context__ is None)
    return error
def negative_restore(name,args):
    check(name+' paired pass',m.verify_restore(*RESTORE_ARGS).records==13);refuse(name,lambda:m.verify_restore(*args))
def negative_resource(name,args):
    check(name+' paired pass',m.verify_resources(*RESOURCE_ARGS).documents==9);refuse(name,lambda:m.verify_resources(*args))
def resource_args(value):
    raw=body(value);return raw,raw,tuple(raw for label in m.LABELS)
@contextlib.contextmanager
def no_io():
    with contextlib.ExitStack() as stack:
        spies=[stack.enter_context(patch.object(obj,name,side_effect=RuntimeError('I forbid admission-kernel IO.'))) for obj,name in
            [(builtins,'open'),(io,'open'),(subprocess,'Popen')]+[(os,n) for n in ('open','read','stat','lstat','fstat','scandir')]]
        yield spies
def flags(value,label):
    check(label+' frozen slots',not hasattr(value,'__dict__'))
    try:value.native_execution=True
    except FrozenInstanceError:pass
    else:raise RuntimeError('I mutate my admission result.')
    for key,item in asdict(value).items():
        if type(item) is bool:check(label+' flag '+key,item is (key=='reported_policy_relations_match'))

def restore_models():
    with no_io() as spies:value=m.verify_restore(*RESTORE_ARGS)
    check('restore named IO calls zero',all(spy.call_count==0 for spy in spies));check('original policy thirteen entries and bytes',value.records==13 and value.reported_bytes==52644168);flags(value,'restore')
    intent=json.loads(INTENT);restored=json.loads(RESTORED);first=next(iter(restored['files']));row=restored['files'][first]
    for position in range(3):
        args=list(RESTORE_ARGS);args[position]=None;negative_restore('restore input type'+str(position),args)
    negative_restore('wrong policy byte pin',(INTENT,RESTORED,POLICY+b' '))
    for label,action in [('complete',lambda d:d.update(complete=True)),('root',lambda d:d.update(root='/foreign')),
                         ('nonempty initial files',lambda d:d.update(files={'foreign':{}})),('plan order',lambda d:d['plan'].reverse()),
                         ('duplicate plan path',lambda d:d['plan'].__setitem__(1,copy.deepcopy(d['plan'][0]))),('extra field',lambda d:d.update(extra=0))]:
        value=copy.deepcopy(intent);action(value);negative_restore('intent '+label,(body(value),RESTORED,POLICY))
    for key,value in [('complete',False),('source_host_identity_only',False),('native_execution_approved',True),('extra',0)]:
        changed=copy.deepcopy(restored);changed[key]=value;negative_restore('restored root '+key,(INTENT,body(changed),POLICY))
    for label,action in [('missing',lambda d:d['files'].pop(first)),('extra',lambda d:d['files'].__setitem__('foreign',copy.deepcopy(row)))]:
        changed=copy.deepcopy(restored);action(changed);negative_restore('file map '+label,(INTENT,body(changed),POLICY))
    for key,values in [('path',['/foreign']),('device',[True]),('inode',[0,True]),('expected_bytes',[row['expected_bytes']+1,True]),
                       ('expected_sha256',['0'*64]),('mode',[0o644,True]),('complete',[False,1]),('written_bytes',[row['written_bytes']-1,True]),('extra',[0])]:
        for number,bad in enumerate(values):
            changed=copy.deepcopy(restored);changed['files'][first][key]=bad;negative_restore('record '+key+str(number),(INTENT,body(changed),POLICY))
    metadata=row['metadata']
    for key,values in [('device',[metadata['device']+1]),('inode',[metadata['inode']+1]),('size',[metadata['size']+1]),('links',[2,True]),
                       ('mode',[metadata['mode']|0o020]),('path',['/foreign']),('sha256',['0'*64]),('mtime_ns',[True,1.0]),('st_uid',[0])]:
        for number,bad in enumerate(values):
            changed=copy.deepcopy(restored);changed['files'][first]['metadata'][key]=bad;negative_restore('metadata '+key+str(number),(INTENT,body(changed),POLICY))
    changed=copy.deepcopy(restored);second=list(changed['files'])[1]
    for key in ('device','inode'):
        changed['files'][second][key]=row[key];changed['files'][second]['metadata'][key]=row[key]
    negative_restore('duplicate live source identities',(INTENT,body(changed),POLICY))
    duplicate=RESTORED.rstrip()[:-1]+b',"complete":true}';negative_restore('otherwise valid duplicate restore key',(INTENT,duplicate,POLICY))
    with patch.object(m,'SOURCE_ROOT',fd_model['private_model_source_root']),patch.object(m,'POLICY_SHA',fd_model['private_model_policy_sha256']):
        args=tuple((FDROOT/name).read_bytes() for name in ('intent.json','restored.json','policy.json'))
        local=m.verify_restore(*args);check('actual local producer FD records bind under explicit model policy',local.records==13 and local.native_execution is False)
    return value

def resource_models():
    with no_io() as spies:value=m.verify_resources(*RESOURCE_ARGS)
    check('resources named IO calls zero',all(spy.call_count==0 for spy in spies));flags(value,'resources')
    check('all nine resource documents counted',value.documents==9 and value.refreshes==7 and len(value.raw_sha256)==9)
    for position in range(3):
        args=list(RESOURCE_ARGS);args[position]=None;negative_resource('resource input type'+str(position),args)
    negative_resource('refresh list is not tuple',(ORIGINAL,NORMAL,list(REFRESH)))
    negative_resource('refresh missing',(ORIGINAL,NORMAL,REFRESH[:-1]))
    baseline=json.loads(ORIGINAL)
    for key,value in [('extra',0),('disks',[]),('memory',{})]:
        changed=copy.deepcopy(baseline);changed[key]=value;negative_resource('resource root '+key,resource_args(changed))
    for key,value in [('free',m.MIN_DISK_FREE-1),('total',0),('free',True),('free',1.0),('path','/foreign')]:
        changed=copy.deepcopy(baseline);changed['disks'][0][key]=value;negative_resource('disk '+key+str(value),resource_args(changed))
    for path in ('relative','/bad/../path','/bad//path','/bad/./path','/trailing/','/bad\x00path'):
        changed=copy.deepcopy(baseline);changed['disks'][1]['path']=path;negative_resource('temporary noncanonical '+repr(path),resource_args(changed))
    changed=copy.deepcopy(baseline);changed['disks'][1]['path']='/a path/with space'
    check('absolute temp names use POSIX not artifact charset',str(Path(changed['disks'][1]['path']))==changed['disks'][1]['path'] and m.verify_resources(*resource_args(changed)).resource_observation_authenticated is False)
    changed=copy.deepcopy(baseline);changed['disks'][1]['path']='/different/temp'
    negative_resource('cross-refresh temporary path',(ORIGINAL,NORMAL,(body(changed),*REFRESH[1:])))
    changed=copy.deepcopy(baseline);changed['disks'][0]['free']+=1
    negative_resource('normalization values differ',(ORIGINAL,body(changed),REFRESH))
    for key,value in [('MemTotal',0),('MemAvailable',baseline['memory']['MemAvailable']+1),('page_size',4096),('page_size',True),('vm_stat','bad')]:
        changed=copy.deepcopy(baseline);changed['memory'][key]=value;negative_resource('memory '+key+str(value),resource_args(changed))
    corpus=json.loads((BASE/'reader-admission-vm-corpus.json').read_bytes())
    for case in corpus['cases']:
        caught=None;observed=None
        try:observed=m._vmstat(case['text'])
        except m._Invalid as error:caught=error
        if case['strict_expected']:
            check('differential strict value '+case['name'],caught is None and observed==(case['frozen_page_size'],case['frozen_available']))
        else:check('differential strict refusal '+case['name'],caught is not None)
        check('strict never differs from frozen when admitted '+case['name'],caught is not None or observed==(case['frozen_page_size'],case['frozen_available']))
    equal=copy.deepcopy(baseline)
    for row in equal['disks']:row['free']=m.MIN_DISK_FREE;row['total']=m.MIN_DISK_FREE*10
    check('disk exact ten percent is inclusive',m.verify_resources(*resource_args(equal)).documents==9)
    equal=copy.deepcopy(baseline);equal['memory']['MemTotal']=equal['memory']['MemAvailable']*10
    negative_resource('memory exact ten percent is strict',resource_args(equal))
    integer_only=copy.deepcopy(baseline)
    for row in integer_only['disks']:row['free']=1<<100;row['total']=(1<<100)*10+1
    check('disk boundary only integer predicate fails',integer_only['disks'][0]['free']/integer_only['disks'][0]['total']>=.10 and integer_only['disks'][0]['free']*10<integer_only['disks'][0]['total'])
    negative_resource('integer-only disk boundary',resource_args(integer_only))
    float_only=copy.deepcopy(baseline);float_only['memory'].update(MemAvailable=1<<100,MemTotal=(1<<100)*10-1,page_size=1,
        vm_stat='Mach Virtual Memory Statistics: (page size of 1 bytes)\nPages free: '+str(1<<100)+'.\nPages inactive: 0.\nPages speculative: 0.\n')
    check('memory boundary only float predicate fails',float_only['memory']['MemAvailable']*10>float_only['memory']['MemTotal'] and not float_only['memory']['MemAvailable']/float_only['memory']['MemTotal']>.10)
    negative_resource('float-only memory boundary',resource_args(float_only))
    return integer_only,float_only

def mutants(integer_only,float_only):
    source=(BASE/'reader_admission.py').read_text()
    def authored(number,needle,replacement):
        check('single authored admission guard'+str(number),source.count(needle)==1)
        name='admission_authored_mutant'+str(number);module=types.ModuleType(name);module.__file__=str(BASE/'reader_admission.py');sys.modules[name]=module
        exec(compile(source.replace(needle,replacement),module.__file__,'exec'),module.__dict__);return module
    intent=json.loads(INTENT);intent['plan'].reverse()
    module=authored(0,"_need(roots._same(intent['plan'],plan))",'pass');check('disabled intent guard exposes order',module.verify_restore(body(intent),RESTORED,POLICY).records==13)
    restored=json.loads(RESTORED);first=next(iter(restored['files']));restored['files'][first]['metadata']['sha256']='0'*64
    needle="and metadata['sha256']==expected['sha256']";module=authored(1,needle,'');check('disabled metadata guard exposes digest',module.verify_restore(INTENT,body(restored),POLICY).records==13)
    module=authored(2,'_need(free*10>=total)','pass');check('disabled integer threshold exposes disk rounding',module.verify_resources(*resource_args(integer_only)).documents==9)
    module=authored(3,"_need(memory['MemAvailable']/memory['MemTotal']>.10)",'pass');check('disabled float threshold exposes producer boundary',module.verify_resources(*resource_args(float_only)).documents==9)
    changed=json.loads(ORIGINAL);changed['memory']['MemAvailable']+=16384
    module=authored(4,"and memory['MemAvailable']==available",'');check('disabled page arithmetic exposes contradiction',module.verify_resources(*resource_args(changed)).documents==9)
    changed=json.loads(ORIGINAL);changed['disks'][0]['free']+=1
    module=authored(5,'_need(roots._same(original,normalized))','pass');check('disabled normalization exposes mismatch',module.verify_resources(ORIGINAL,body(changed),REFRESH).documents==9)
    duplicate=json.loads(ORIGINAL);duplicate['memory']['vm_stat']+='Pages free: 300000.\n'
    negative_resource('duplicate identical vm counter',resource_args(duplicate))
    module=authored(6,'and label not in counters','');check('disabled counter uniqueness exposes duplicate',module.verify_resources(*resource_args(duplicate)).documents==9)
    for error in (UnicodeError('private'),RecursionError('private'),ValueError('private')):
        with patch.object(m,'_json',side_effect=error):refuse('ordinary fixed admission error '+type(error).__name__,lambda:m.verify_resources(*RESOURCE_ARGS))
    for error in (KeyboardInterrupt(),SystemExit(71)):
        with patch.object(m,'_json',side_effect=error):
            caught=None
            try:m.verify_resources(*RESOURCE_ARGS)
            except BaseException as value:caught=value
            check('admission interrupt identity '+type(error).__name__,caught is error)

def boundaries():
    exact=max(map(len,RESTORE_ARGS))
    with patch.object(m,'MAX_JSON',exact):check('restore JSON cap exact',m.verify_restore(*RESTORE_ARGS).records==13)
    with patch.object(m,'MAX_JSON',exact-1):refuse('restore JSON cap over',lambda:m.verify_restore(*RESTORE_ARGS))
    maximum=max(row['bytes'] for row in json.loads(POLICY)['entries'])
    with patch.object(m,'MAX_FILE',maximum):check('restore member cap exact',m.verify_restore(*RESTORE_ARGS).records==13)
    with patch.object(m,'MAX_FILE',maximum-1):refuse('restore member cap over',lambda:m.verify_restore(*RESTORE_ARGS))
    for constant,action in [('MAX_JSON',lambda:m.verify_restore(*RESTORE_ARGS)),('MAX_FILE',lambda:m.verify_restore(*RESTORE_ARGS)),('MIN_DISK_FREE',lambda:m.verify_resources(*RESOURCE_ARGS))]:
        for number,bad in enumerate((False,0,-1,1.0,'1')):
            with patch.object(m,constant,bad):refuse('invalid admission cap '+constant+str(number),action)
    for raw in (b'{"a":NaN}',b'{"a":1.0}',b'{"a":1,"a":1}',b'{"a":["\\ud800"]}',b'{"a":"\xff"}'):
        check('admission parser paired shape',m._json(b'{"a":["ok"]}')=={'a':['ok']})
        refuse('isolated admission JSON refusal',lambda raw=raw:m._json(raw),(m._Invalid,m.roots._Invalid,m.roots.source._Invalid,UnicodeError,json.JSONDecodeError))
    secret='ADMISSION_PRIVATE_TOKEN_NEVER_PRINT'
    error=refuse('admission payload not formatted',lambda:m.verify_restore(secret.encode(),RESTORED,POLICY))
    check('admission secret absent from message',secret not in str(error))

def parser_compatibility_repair():
    old_raw=(BASE/'reader-admission-before-vm.reader_admission.py.txt').read_bytes()
    check('old admission reader source pin',sha(old_raw)=='43767f4feae1c44214b1bca8089c82c942407f4445f8cbccd7f3578b5085dd87')
    old=types.ModuleType('admission_before_vm_fix');old.__file__=str(BASE/'reader_admission.py');sys.modules[old.__name__]=old
    exec(compile(old_raw,old.__file__,'exec'),old.__dict__)
    corpus=json.loads((BASE/'reader-admission-vm-corpus-v2.json').read_bytes())
    for case in corpus['cases']:
        observed=old._vmstat(case['text'])
        check('old parser accepts incompatible text '+case['name'],observed==(16384,13107200000) and case['frozen_exception']=='KeyError')
        refuse('corrected parser refuses '+case['name'],lambda case=case:m._vmstat(case['text']),m._Invalid)
        changed=json.loads(ORIGINAL);changed['memory']['vm_stat']=case['text']
        negative_resource('public incompatible vm text '+case['name'],resource_args(changed))
    check('refresh label mapping explicitly caller-owned',m.LABELS==('live','wrong-parent','nonfatal','alarm','forced','held-writer','product'))
    check('resource bytes alone do not authenticate label ordering',m.verify_resources(ORIGINAL,NORMAL,tuple(reversed(REFRESH))).resource_observation_authenticated is False)
    for error in (KeyboardInterrupt(),SystemExit(71)):
        with patch.object(m,'_json',side_effect=error):
            caught=None
            try:m.verify_restore(*RESTORE_ARGS)
            except BaseException as value:caught=value
            check('restore interrupt identity '+type(error).__name__,caught is error)
    restored=json.loads(RESTORED);name=next(name for name,row in restored['files'].items() if row['mode']==0o600)
    changed=copy.deepcopy(restored);changed['files'][name]['mode']=0o700;changed['files'][name]['metadata']['mode']=0o100700
    negative_restore('host600 cannot become700',(INTENT,body(changed),POLICY))
    for disk in (1,2):
        changed=json.loads(ORIGINAL);changed['disks'][disk]['free']=m.MIN_DISK_FREE-1;negative_resource('every disk free threshold'+str(disk),resource_args(changed))
    for key in ('mtime_ns','ctime_ns'):
        changed=copy.deepcopy(restored);changed['files'][name]['metadata'][key]=1<<127;negative_restore('timestamp bound '+key,(INTENT,body(changed),POLICY))
    tree=ast.parse((BASE/'reader_admission.py').read_bytes())
    imports={node.module for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)}|{alias.name for node in ast.walk(tree) if isinstance(node,ast.Import) for alias in node.names}
    check('admission static import surface',imports=={'dataclasses','hashlib','re','stat','reader_roots'})
    check('admission no CLI entry or argv',not any(isinstance(node,ast.Name) and node.id in ('__name__','argparse') or isinstance(node,ast.Attribute) and node.attr=='argv' for node in ast.walk(tree)))

def fs_models():
    with t.Tree(str(ROOT)) as owner:
        inventory=owner.index();intent=owner.read('intent.json',m.MAX_JSON);restored=owner.read('restored.json',m.MAX_JSON)
        result=m.verify_restore(intent,restored,POLICY);raw=tuple(owner.read(path,m.MAX_JSON) for path in ('resource-original.json','resource-normalized.json'))
        refresh=tuple(owner.read('resources/'+label+'.json',m.MAX_JSON) for label in m.LABELS);resources=m.verify_resources(*raw,refresh);owner.verify()
    check('admission actual Tree closes before result',owner._closed and owner._root_fd is None and result.records==13 and resources.documents==9)
    for fault in ('mutation','close'):
        with tempfile.TemporaryDirectory(prefix='admission-reader-',dir='/dev/shm') as directory:
            target=Path(directory)/'artifact';shutil.copytree(ROOT,target);published=[]
            def action():
                with t.Tree(str(target)) as store:
                    store.index();a=store.read('intent.json',m.MAX_JSON);b=store.read('restored.json',m.MAX_JSON);value=m.verify_restore(a,b,POLICY)
                    if fault=='mutation':(target/'restored.json').write_bytes(b'changed model')
                    store.verify()
                published.append(value)
            if fault=='close':
                saved_enter=t.Tree.__enter__;saved_close=t.os.close;fd=[None]
                def enter(store):value=saved_enter(store);fd[0]=store._root_fd;return value
                def close(number):
                    saved_close(number)
                    if number==fd[0]:raise OSError('modeled close failure')
                with patch.object(t.Tree,'__enter__',enter),patch.object(t.os,'close',close):refuse('admission FD '+fault,action,t.TreeRefusal)
            else:refuse('admission FD '+fault,action,t.TreeRefusal)
            check('admission no outside result after '+fault,not published)
    return result,resources

restore_models();integer_only,float_only=resource_models();mutants(integer_only,float_only);boundaries();parser_compatibility_repair();restoration,resources=fs_models()
print(json.dumps(dict(kind='reported_admission_source_data_controls',count=len(controls),controls=controls,
    restoration=asdict(restoration),resources=asdict(resources),reported_source_metadata_modeled=True,frozen_resource_commands_and_disks_modeled=True,
    actual_local_producer_restoredfiles_FDs_used=True,native_product_or_helper_execution=False,independent_full_reader_checked=False,release_accepted=False),indent=2))
