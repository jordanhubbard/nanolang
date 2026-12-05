"""I model the producer-root frontier; my retained files grant no native acceptance."""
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
g=load('reader_git_tree',BASE/'reader_git_tree.py')
s=load('reader_source',BASE/'reader_source.py')
m=load('reader_roots',BASE/'reader_roots.py')
t=load('roots_model_byte_tree',BASE/'reader_tree.py')
marker=json.loads((BASE/'reader-roots-model.json').read_bytes());ROOT=Path(marker['root'])
NAMES=('entry-ready.json','run-envelope.json','verified-bundle/manifest.json','verified-bundle/inventory.json')
RAW=tuple((ROOT/name).read_bytes() for name in NAMES)
INDEX=tuple(tuple(row) for row in marker['inventory'])
ARGS=RAW+(INDEX,marker['manifest_sha256'])
controls=[]
def sha(raw):return hashlib.sha256(raw).hexdigest()
def body(value):return (json.dumps(value,indent=2)+'\n').encode()
def check(name,value):
    if not value:raise RuntimeError('I fail my reader roots control: '+name)
    controls.append(dict(name=name,passed=True))

def state():return dict(docs=[json.loads(raw) for raw in RAW],files={path:(size,digest) for path,size,digest in INDEX},pin=ARGS[-1])

def packed(state,*,sync_run=True,raw_overrides=None):
    ready,run,manifest,inventory=copy.deepcopy(state['docs']);raw_overrides=raw_overrides or {}
    values=(ready,run,manifest,inventory);encoded=[]
    for number,value in enumerate(values):
        encoded.append(RAW[number] if m._same(value,json.loads(RAW[number])) else body(value))
    for number,raw in raw_overrides.items():encoded[number]=raw
    if sync_run:
        ready['run_envelope']=dict(path='run-envelope.json',bytes=len(encoded[1]),sha256=sha(encoded[1]))
        encoded[0]=body(ready) if 0 not in raw_overrides else raw_overrides[0]
    files=dict(state['files'])
    for path,raw in zip(NAMES,encoded):files[path]=(len(raw),sha(raw))
    return (*encoded,tuple((path,*row) for path,row in sorted(files.items())),state['pin'])

def retarget_manifest(st):
    ready,run,manifest,inventory=st['docs'];raw=body(manifest);digest=sha(raw)
    inventory.update(manifest_bytes=len(raw),manifest_sha256=digest,external_manifest_sha256=digest)
    run['verified_bundle']=copy.deepcopy(inventory);ready['manifest_sha256']=digest;st['pin']=digest

@contextlib.contextmanager
def no_io():
    with contextlib.ExitStack() as stack:
        spies=[stack.enter_context(patch.object(obj,name,side_effect=RuntimeError('I forbid root-kernel IO.'))) for obj,name in
            [(builtins,'open'),(io,'open'),(subprocess,'Popen')]+[(os,n) for n in ('open','read','stat','lstat','fstat','scandir')]]
        yield spies

def refuse(name,action,kind=m.RootsRefusal):
    caught=None
    try:action()
    except kind as error:caught=error
    check(name+' refuses',caught is not None)
    if kind is m.RootsRefusal:check(name+' fixed error',caught.args==('I refuse my reader root frontier.',) and caught.__cause__ is None and caught.__context__ is None)
    return caught

def negative(name,args):
    check(name+' paired baseline',m.verify(*ARGS).inventory_paths==len(INDEX))
    refuse(name,lambda:m.verify(*args))

def result_data(value,name,index=INDEX):
    check(name+' frozen slots',not hasattr(value,'__dict__') and type(value.references) is tuple and type(value.unresolved_paths) is tuple)
    try:value.inventory_paths=1
    except FrozenInstanceError:pass
    else:raise RuntimeError('I mutate my root frontier.')
    check(name+' references immutable',all(type(ref) is m.Reference and not hasattr(ref,'__dict__') for ref in value.references))
    check(name+' deterministic frontier order',tuple(sorted(value.unresolved_paths))==value.unresolved_paths and tuple(r.role for r in value.references)==tuple(sorted(r.role for r in value.references)))
    check(name+' all paths classified',value.closed_namespace_paths+len(value.unresolved_paths)==value.inventory_paths)
    pending=set(value.unresolved_paths);closed={r.path for r in value.references}-pending;expected_paths={row[0] for row in index}
    check(name+' classification equals supplied path universe',not closed&pending and closed|pending==expected_paths and len(closed)==value.closed_namespace_paths and len(pending)==len(value.unresolved_paths))
    expected={'fixed-preparation/restore-intent.json','fixed-preparation/inputs/resource-admission.original.json'}
    check(name+' direct prep references remain unresolved semantics',expected<=set(value.unresolved_paths) and expected<={r.path for r in value.references})
    for key,item in asdict(value).items():
        if type(item) is bool:check(name+' flag '+key,item is (key in ('supplied_inventory_relations_match','root_schema_relations_match')))

def baseline_and_files():
    check('source helper exact code pin',sha((BASE/'reader_source.py').read_bytes())=='963f163f8004b09480e3bc55be0a2547b5a9477dde10f56e3278eb4cdc0b3e40')
    check('source helper exact limits',s.MAX_DECODED==4096 and s.MAX_RECORDS==6000 and s.MAX_STRING==4096)
    check('actual producer model properties',marker['stage_count']==64 and marker['bundle_files']==92 and marker['actual_fixedrun_and_ready_called'] is True and marker['native_execution'] is False)
    check('fixture single-addition pins',marker['producer_fixture_sha256']=='09344f18019b839a33181e9231bf5b89d18ce3a3c39f907fae866249b8cee51f' and marker['fixture_variant_sha256']=='a1a29bff8b4896fcd351ca50127fb065e3bcfb67a27c74f1cbf9b7366f4a54e0')
    with no_io() as spies:value=m.verify(*ARGS)
    check('root kernel no IO',all(spy.call_count==0 for spy in spies));result_data(value,'pure data')
    check('model manifest pin match grants no authentication',value.provided_manifest_sha256==ARGS[-1] and value.manifest_pin_authenticated is False)
    for position in range(6):
        args=list(ARGS);args[position]=None;negative('wrong input type'+str(position),args)
    for path in ('documents/stray.json','entry-inputs/stray.json','verified-bundle/files/stray.data','resources/live/stray.json','secret.data',
                 'controls/foreign/capture.json','controls/live/.owned-capture-leftover','fixed-preparation/.owned-capture-leftover'):
        st=state();st['files'][path]=(2,sha(b'{}'));negative('unknown or temporary '+path,packed(st))
    for path in ('documents/live.json','entry-inputs/provider.zip','verified-bundle/files/native_controller.py'):
        st=state();del st['files'][path];negative('missing indexed '+path,packed(st))
    for path in ('Documents/other.json','resources','controls/live/../x','/absolute','a//b'):
        st=state();st['files'][path]=(1,sha(b'x'));negative('alias or noncanonical '+path,packed(st))
    st=state();st['files']['controls/live/unresolved.json']=(2,sha(b'{}'));st['files']['single-product/unresolved.json']=(2,sha(b'{}'))
    value=m.verify(*packed(st));check('deep files explicitly unresolved',{'controls/live/unresolved.json','single-product/unresolved.json'}<=set(value.unresolved_paths))
    result_data(value,'deep frontier',packed(st)[4])
    check('supplied inventory order is data',m.verify(*(RAW+(tuple(reversed(INDEX)),ARGS[-1])))==m.verify(*ARGS))
    args=list(ARGS);args[4]=list(INDEX);negative('list instead of immutable index',args)
    for label,row in [('duplicate',INDEX[0]),('bool size',(INDEX[0][0],True,INDEX[0][2])),('uppercase digest',(INDEX[0][0],INDEX[0][1],'A'*64))]:
        args=list(ARGS);args[4]=(row,*INDEX);negative('bad index '+label,args)
    for position in range(4):
        args=list(ARGS);args[position]=b' '*(m.MAX_JSON+1);negative('oversize root'+str(position),args)

def root_mutations():
    for doc in (0,1):
        for key in m.LIMIT_FLAGS:
            st=state();st['docs'][doc][key]=True;negative('inflated flag '+str(doc)+key,packed(st))
        for key in ('kind','classification','product'):
            st=state();st['docs'][doc][key]='other';negative('wrong root label '+str(doc)+key,packed(st))
        st=state();st['docs'][doc]['controls'].reverse();negative('control order'+str(doc),packed(st))
        st=state();st['docs'][doc]['extra']=False;negative('extra root key'+str(doc),packed(st))
    for label,stages in [('missing',list(m.STAGES[:-1])),('reordered',[m.STAGES[1],m.STAGES[0],*m.STAGES[2:]]),('duplicate',[*m.STAGES,m.STAGES[-1]])]:
        st=state();st['docs'][1]['stages']=stages;negative('stage trace '+label,packed(st))
    for doc,key in ((0,'body_authorizations'),(1,'product_authorizations')):
        for value in (True,0,2):
            st=state();st['docs'][doc][key]=value;negative('authorization '+str(doc)+repr(value),packed(st))
    st=state();st['docs'][0]['run_envelope']['sha256']='0'*64;negative('ready wrong run hash',packed(st,sync_run=False))
    for group,label in (('documents','live'),('resources','live'),('preparation_inputs','restore-intent')):
        for key,value in (('sha256','0'*64),('path','other.json'),('extra',0)):
            st=state();st['docs'][1][group][label][key]=value;negative('reference '+group+key,packed(st))
        st=state();del st['docs'][1][group][label];negative('missing reference '+group,packed(st))
    for label in ('provider.zip','provider-metadata.json','provider-job.json'):
        st=state();st['docs'][0]['inputs'][label]['original_file_identity'][4]+=1000;negative('source-parent UID contradiction '+label,packed(st))
        st=state();st['docs'][0]['inputs'][label]['original_file_identity'][3]=2;negative('source hardlink '+label,packed(st))
    st=state()
    for row in st['docs'][0]['inputs'].values():row['original_file_identity'][4]+=1000;row['original_parent_identity'][3]+=1000
    check('source UID differs from current reader but matches parent',m.verify(*packed(st)).host_attestation_checked is False)
    st=state();values=list(st['docs'][0]['inputs'].values());values[1]['original_file_identity'][:2]=values[0]['original_file_identity'][:2]
    negative('source file identities must be distinct',packed(st))
    st=state();st['docs'][0]['inputs']['provider.zip']['sha256']='0'*64;st['files']['entry-inputs/provider.zip']=(m.ZIP_BYTES,'0'*64)
    negative('original provider fixed pin',packed(st))
    for key in m.GIT_FALSE:
        st=state();st['docs'][1]['git_custody'][key]=True;negative('Git inflated '+key,packed(st))
    for key,value in [('root_fingerprint','A'*64),('option_rows',True),('extra',0)]:
        st=state();st['docs'][1]['git_custody'][key]=value;negative('Git shape '+key,packed(st))
    origin=dict(path_fingerprint='a'*64,contents_fingerprint='b'*64,scopes=['system','global'],metadata={key:0 for key in m.METADATA})
    st=state();st['docs'][1]['git_custody']['origin_files']=[origin]
    check('Git origin shape data is not host attestation',m.verify(*packed(st)).host_attestation_checked is False)
    for label,mutate in [('bool metadata',lambda row:row['metadata'].update(st_uid=True)),
                         ('duplicate scope',lambda row:row['scopes'].append('system')),
                         ('unknown scope',lambda row:row['scopes'].append('other'))]:
        bad=copy.deepcopy(st);mutate(bad['docs'][1]['git_custody']['origin_files'][0]);negative('Git origin '+label,packed(bad))
    for doc,key in ((0,'entry_file_snapshot_matches_verified_bundle'),(1,'native_controls_returned_normally')):
        st=state();st['docs'][doc][key]=1;negative('numeric true claim '+str(doc),packed(st))
        st=state();st['docs'][doc]['whole_main_approved']=0;negative('numeric false claim '+str(doc),packed(st))

def bundle_mutations():
    for key,value in [('schema',True),('entry','other.py')]:
        st=state();st['docs'][2][key]=value;retarget_manifest(st);negative('manifest '+key,packed(st))
    for label,action in [('entry as code',lambda d:d['python_files'].append('observer_entry.py')),('missing controller role',lambda d:d['python_files'].remove('native_controller.py')),
                         ('duplicate code',lambda d:d['python_files'].append(d['python_files'][-1]))]:
        st=state();action(st['docs'][2]);retarget_manifest(st);negative('code role '+label,packed(st))
    for key,value in [('complete_transitive_inventory_proved',True),('manifest_bytes',True),('extra',0)]:
        st=state();st['docs'][3][key]=value;st['docs'][1]['verified_bundle']=copy.deepcopy(st['docs'][3]);negative('inventory '+key,packed(st))
    st=state();st['docs'][3]['files'][0]['role']='other';st['docs'][1]['verified_bundle']=copy.deepcopy(st['docs'][3]);negative('bundle row role',packed(st))
    st=state();st['docs'][3]['files'].reverse();st['docs'][1]['verified_bundle']=copy.deepcopy(st['docs'][3]);negative('bundle inventory order',packed(st))
    st=state();st['docs'][0]['entry_sha256']='0'*64;negative('ready entry copy hash',packed(st))
    st=state();st['pin']='0'*64;negative('supplied manifest pin mismatch',packed(st))
    st=state();digest=sha(b'x');st['docs'][2]['files']['one.data']=dict(bytes=1,sha256=digest)
    st['docs'][3]['files'].append(dict(name='one.data',role='data',bytes=1,sha256=digest,path='files/one.data'));st['docs'][3]['files'].sort(key=lambda row:row['name'])
    st['files']['verified-bundle/files/one.data']=(1,digest);retarget_manifest(st)
    check('new supplied manifest remains data not authentication',m.verify(*packed(st)).manifest_pin_authenticated is False)
    bad=copy.deepcopy(st);next(row for row in bad['docs'][1]['verified_bundle']['files'] if row['name']=='one.data')['bytes']=True
    negative('inline inventory bool is not equal to integer',packed(bad))
    return packed(bad)

def parser_and_mutants(bool_args):
    for name,raw in [('surrogate array',b'{"a":["\\ud800"]}'),('invalid UTF8',b'{"a":"\xff"}'),('long digit run',b'{"a":'+b'1'*1000+b'}'),
                    ('NaN',b'{"a":NaN}'),('float',b'{"a":1.0}'),('array depth',b'{"a":'+b'['*17+b'0'+b']'*17+b'}')]:
        check('parser paired '+name,m._json(b'{"a":["x"]}')=={'a':['x']})
        refuse('isolated parser '+name,lambda raw=raw:m._json(raw),(m._Invalid,s._Invalid,UnicodeError,json.JSONDecodeError))
        negative('parser '+name,packed(state(),raw_overrides={0:raw}))
    with patch.object(s,'_json',side_effect=AssertionError('I must use the roots JSON dialect.')) as foreign,patch.object(m.json,'loads',wraps=m.json.loads) as loads:
        value=m._json(b'{"x":'+str(1<<100).encode()+b'}')
    check('own128bit parse_int installed',value['x']==1<<100 and loads.call_args.kwargs['parse_int'] is m._integer and foreign.call_count==0)
    with patch.object(s,'MAX_DECODED',2):
        check('array decoded string paired',m._json(b'{"x":["a"]}')=={'x':['a']})
        refuse('array decoded string bound',lambda:m._json(b'{"x":["\\u00e9\\u00e9"]}'),s._Invalid)
    root_source=(BASE/'reader_roots.py').read_text();source_text=(BASE/'reader_source.py').read_text()
    def authored(name,raw,filename):
        module=types.ModuleType(name);module.__file__=str(BASE/filename);sys.modules[name]=module;exec(compile(raw,module.__file__,'exec'),module.__dict__);return module
    duplicate=RAW[0].rstrip()[:-1]+b',"body_authorizations":1}'
    duplicate_args=packed(state(),raw_overrides={0:duplicate});negative('otherwise valid duplicate ready key',duplicate_args)
    needle='_need(key not in result)';check('duplicate helper guard appears once',source_text.count(needle)==1)
    altered=authored('roots_authored_source_duplicate',source_text.replace(needle,'pass'),'reader_source.py')
    with patch.object(m,'source',altered):check('disabled duplicate guard accepts otherwise valid ready',m.verify(*duplicate_args).inventory_paths==len(INDEX))
    st=state();st['docs'][1]['stages']=[m.STAGES[1],m.STAGES[0],*m.STAGES[2:]];stage_args=packed(st)
    st=state();st['docs'][1]['documents']['live']['sha256']='0'*64;digest_args=packed(st)
    st=state();st['files']['documents/stray.json']=(2,sha(b'{}'));closure_args=packed(st)
    variants=[("and run['stages']==list(STAGES)",'','stage order',stage_args),
              ('and files.get(path)==(size,digest)','','reference digest',digest_args),
              ("_need(closed=={path for path in used if not path.startswith('fixed-preparation/')})",'pass','namespace closure',closure_args),
              ("_same(inventory,run['verified_bundle'])","(inventory==run['verified_bundle'])",'strict inline types',bool_args)]
    for number,(needle,replacement,name,args) in enumerate(variants):
        check('single authored guard '+name,root_source.count(needle)==1);module=authored('roots_guard'+str(number),root_source.replace(needle,replacement),'reader_roots.py')
        check('disabled guard exposes '+name,type(module.verify(*args)) is module.Result)
    needle='_strings(value);return value';check('single string-walk guard',root_source.count(needle)==1)
    module=authored('roots_no_array_string_walk',root_source.replace(needle,'return value'),'reader_roots.py')
    with patch.object(s,'MAX_DECODED',2):check('disabled walk exposes array decoded string',module._json(b'{"x":["\\u00e9\\u00e9"]}')=={'x':['éé']})
    for error in (UnicodeError('private'),RecursionError('private'),ValueError('private'),s.SourceRefusal('private')):
        with patch.object(m,'_json',side_effect=error):refuse('ordinary normalization '+type(error).__name__,lambda:m.verify(*ARGS))
    for error in (KeyboardInterrupt(),SystemExit(72)):
        with patch.object(m,'_json',side_effect=error):
            caught=None
            try:m.verify(*ARGS)
            except BaseException as value:caught=value
            check('interrupt identity '+type(error).__name__,caught is error)

def limit_models():
    data=json.loads(RAW[2]);bundle=data['files']
    dimensions=[('MAX_JSON',max(map(len,RAW))),('MAX_FILES',len(INDEX)),('MAX_FILE',max(row[1] for row in INDEX)),
                ('MAX_TOTAL',sum(row[1] for row in INDEX)),('MAX_BUNDLE_FILES',len(bundle)),
                ('MAX_BUNDLE_FILE',max(row['bytes'] for row in bundle.values())),('MAX_BUNDLE_TOTAL',sum(row['bytes'] for row in bundle.values()))]
    for constant,value in dimensions:
        with patch.object(m,constant,value):check('reduced cap exact '+constant,m.verify(*ARGS).inventory_paths==len(INDEX))
        with patch.object(m,constant,value-1):refuse('reduced cap exceeded '+constant,lambda:m.verify(*ARGS))
    for constant,limit,valid,bad in [('MAX_DEPTH',2,b'{"x":[]}',b'{"x":[{}]}'),('MAX_TOKENS',2,b'{}',b'{"x":0}'),
                                     ('MAX_STRING',2,b'{"x":"ab"}',b'{"x":"abc"}'),('MAX_VALUES',3,b'{"x":["a"]}',b'{"x":["a","b"]}')]:
        with patch.object(m,constant,limit):
            check('parser limit exact '+constant,m._json(valid)==json.loads(valid))
            refuse('parser limit over '+constant,lambda:m._json(bad),m._Invalid)
    check('integer128 extrema',m._json(b'{"x":'+str(-(1<<127)).encode()+b',"y":'+str((1<<127)-1).encode()+b'}')=={'x':-(1<<127),'y':(1<<127)-1})
    refuse('integer128 over',lambda:m._json(b'{"x":'+str(1<<127).encode()+b'}'),m._Invalid)
    for constant in ('MAX_JSON','MAX_DEPTH','MAX_TOKENS','MAX_STRING','MAX_VALUES','MAX_FILES','MAX_FILE','MAX_TOTAL','MAX_BUNDLE_FILES','MAX_BUNDLE_FILE','MAX_BUNDLE_TOTAL'):
        for number,bad in enumerate((False,0,-1,1.0,'1')):
            with patch.object(m,constant,bad):refuse('invalid cap '+constant+str(number),lambda:m.verify(*ARGS))

def source_uid_consistency():
    old_raw=(BASE/'reader-roots-before-uid.reader_roots.py.txt').read_bytes()
    check('old root exact source pin',sha(old_raw)=='2a18fea5971be09201942fa51dc25f91562604fd4c7a7bccef65cd8ac99b3d87')
    anchor=b"    _need(len(set(identities))==3 and ready['inputs']['provider.zip']['bytes']==ZIP_BYTES and ready['inputs']['provider.zip']['sha256']==ZIP_SHA)"
    block=b"""    input_rows=tuple(ready['inputs'].values())
    _need(len({row['original_file_identity'][4] for row in input_rows})==1)
    parents={}
    for row in input_rows:
        parent=tuple(row['original_parent_identity']);key=parent[:2]
        _need(key not in parents or parents[key]==parent)
        parents[key]=parent
"""
    check('single root source-identity insertion',old_raw.count(anchor)==1 and (BASE/'reader_roots.py').read_bytes()==old_raw.replace(anchor,block+anchor))
    old=types.ModuleType('roots_before_uid_model');old.__file__=str(BASE/'reader_roots.py');sys.modules[old.__name__]=old
    exec(compile(old_raw,old.__file__,'exec'),old.__dict__)
    check('old source paired baseline',old.verify(*ARGS).inventory_paths==len(INDEX))
    cases=[]
    st=state();row=next(iter(st['docs'][0]['inputs'].values()));row['original_file_identity'][4]+=1000;row['original_parent_identity'][3]+=1000
    cases.append(('one UID with repeated parent',packed(st)))
    st=state();row=next(iter(st['docs'][0]['inputs'].values()));row['original_file_identity'][4]+=1000;row['original_parent_identity'][3]+=1000;row['original_parent_identity'][1]+=10000
    uid_args=packed(st);cases.append(('one UID with distinct parent',uid_args))
    for label,field in [('parent mode',2),('parent GID',4)]:
        st=state();row=next(iter(st['docs'][0]['inputs'].values()))
        row['original_parent_identity'][field]+=0o010 if field==2 else 1
        cases.append((label,packed(st)))
    for label,args in cases:
        check('old root accepts contradiction '+label,old.verify(*args).root_schema_relations_match is True)
        negative('corrected source consistency '+label,args)
    st=state()
    for row in st['docs'][0]['inputs'].values():row['original_file_identity'][4]+=1000;row['original_parent_identity'][3]+=1000
    check('all source UIDs may differ from reader',m.verify(*packed(st)).host_attestation_checked is False)
    st=state()
    for number,row in enumerate(st['docs'][0]['inputs'].values()):
        row['original_parent_identity'][1]+=number+1;row['original_parent_identity'][4]+=number
        row['original_parent_identity'][2]|=0o010 if number else 0
    check('distinct parents may differ in mode and GID',m.verify(*packed(st)).host_attestation_checked is False)
    st=state();next(iter(st['docs'][0]['inputs'].values()))['original_file_identity'][0]+=10000
    check('source file device need not match parent',m.verify(*packed(st)).host_attestation_checked is False)
    current=(BASE/'reader_roots.py').read_text()
    for number,(needle,label,args) in enumerate([
        ("_need(len({row['original_file_identity'][4] for row in input_rows})==1)",'common source UID',uid_args),
        ('_need(key not in parents or parents[key]==parent)','repeated source parent',cases[-1][1])]):
        check('single source consistency mutant '+label,current.count(needle)==1)
        module=types.ModuleType('roots_source_identity_mutant'+str(number));module.__file__=str(BASE/'reader_roots.py');sys.modules[module.__name__]=module
        exec(compile(current.replace(needle,'pass'),module.__file__,'exec'),module.__dict__)
        check('disabled guard exposes '+label,module.verify(*args).root_schema_relations_match is True)

def real_files():
    with t.Tree(str(ROOT)) as tree:
        indexed=tree.index();check('real retained model inventory matches',indexed==INDEX)
        raw=tuple(tree.read(name,2*1024**2) for name in NAMES);value=m.verify(*raw,indexed,ARGS[-1]);tree.verify()
    check('real model returns only after successful close',tree._closed and tree._root_fd is None);result_data(value,'real FD model')
    if not os.path.ismount('/dev/shm'):raise RuntimeError('I require private model tmpfs.')
    for fault in ('late-mutation','late-close'):
        with tempfile.TemporaryDirectory(prefix='roots-fd-',dir='/dev/shm') as directory:
            target=Path(directory)/'artifact';shutil.copytree(ROOT,target);published=[]
            def read():
                with t.Tree(str(target)) as owner:
                    indexed=owner.index();raw=tuple(owner.read(name,2*1024**2) for name in NAMES);result=m.verify(*raw,indexed,ARGS[-1])
                    if fault=='late-mutation':(target/'documents/live.json').write_bytes(b'changed model bytes')
                    owner.verify()
                published.append(result)
            if fault=='late-close':
                original=t.os.close
                def fail_after_close(fd):
                    original(fd)
                    # I fail only the root descriptor, after a real close, avoiding leaks/retries.
                    if fd==root_fd[0]:raise OSError('modeled root close failure')
                root_fd=[None];original_enter=t.Tree.__enter__
                def enter(owner):
                    value=original_enter(owner);root_fd[0]=owner._root_fd;return value
                with patch.object(t.Tree,'__enter__',enter),patch.object(t.os,'close',fail_after_close):refuse('real FD '+fault,read,t.TreeRefusal)
            else:refuse('real FD '+fault,read,t.TreeRefusal)
            check('no outside result on '+fault,not published)
    return value

baseline_and_files();root_mutations();bool_args=bundle_mutations();parser_and_mutants(bool_args);limit_models();source_uid_consistency();value=real_files()
print(json.dumps(dict(kind='producer_root_reference_frontier_source_data_controls',count=len(controls),controls=controls,
    baseline=dict(inventory_paths=value.inventory_paths,closed_namespace_paths=value.closed_namespace_paths,references=len(value.references),
                  unresolved_paths=value.unresolved_paths,provided_manifest_sha256=value.provided_manifest_sha256),
    native_producer_stages_and_entry_continuity_modeled=True,producer_model_generated_unoptimized_only=True,actual_reader_tree_FDs_exercised=True,
    full_artifact_reference_closure_checked=False,manifest_pin_authenticated=False,native_execution=False,release_accepted=False),indent=2))
