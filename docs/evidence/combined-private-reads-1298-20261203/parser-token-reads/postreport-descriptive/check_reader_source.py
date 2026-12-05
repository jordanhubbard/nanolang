"""I check reported-source bindings with explicit modeled gates and one full original tree."""
import builtins
import contextlib
from dataclasses import FrozenInstanceError,asdict,replace
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import types
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module
g=load('reader_git_tree',BASE/'reader_git_tree.py')
m=load('reader_source',BASE/'reader_source.py')
CATALOG=(BASE/'reader-source-catalog.json').read_bytes()
POLICY=(BASE/'reader-source-provider-sources.json').read_bytes()
INDEX=(BASE/'reader-source-generated-index.json').read_bytes()
COMMIT=(BASE/'reader-original-product.commit.txt').read_bytes()
catalog=json.loads(CATALOG);policy=json.loads(POLICY)
def encoded(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
def project(value):return {name:{k:row[k] for k in ('git_blob','sha256','size')} for name,row in value['sources'].items()}
sources=project(catalog)
def listing(value,extra=()):
    rows=[(name.encode(),row['mode'].encode()+b' blob '+row['git_blob'].encode()+b'\t'+g._quote(name.encode())+b'\n') for name,row in value['sources'].items()]
    return b''.join(row for name,row in sorted(rows+list(extra)))
MINI=listing(catalog)
ARGS=(MINI,COMMIT,CATALOG,POLICY,encoded(sources),POLICY,INDEX)
FIRST=next(iter(sources))
DUPLICATE_RECORD=ARGS[4][:-1]+b','+encoded(FIRST)+b':'+encoded(sources[FIRST])+b'}'
nested=dict(sources);nested.pop(FIRST)
DUPLICATE_FIELD=b'{'+encoded(FIRST)+b':'+encoded(sources[FIRST])[:-1]+b',"size":'+encoded(sources[FIRST]['size'])+b'},'+encoded(nested)[1:]
gate_result=g.Result(root_oid=g.ORIGINAL_TREE,raw_sha256=hashlib.sha256(MINI).hexdigest(),rows=5465,directories=1,
    quoted_paths=0,max_depth=11,max_encoded_path=394,input_bytes=len(MINI),hashed_tree_bytes=0,peak_live_body_bytes=0,
    original_commit_checked=True,source_tree_git_correspondence_checked=True)
controls=[]
def check(name,value):
    if not value:raise RuntimeError('I fail my reader source control: '+name)
    controls.append(dict(name=name,passed=True))
def changed(position,body,args=ARGS):
    result=list(args);result[position]=body;return tuple(result)

@contextlib.contextmanager
def model(module=m,*,rows=5465):
    with patch.object(module.git_tree,'verify_original',return_value=replace(gate_result,rows=rows)) as gate:
        yield gate

def refuse(name,action,error=m.SourceRefusal):
    caught=None
    try:action()
    except error as value:caught=value
    check(name+' refusal',caught is not None)
    if error is m.SourceRefusal:
        check(name+' fixed private error',caught.args==('I refuse my reported source bytes.',) and caught.__cause__ is None and caught.__context__ is None)
    return caught

def negative(name,args,*,gate_calls=0,rows=5465):
    # I pair every public mutation with success through the identical modeled path.
    with model() as gate:
        value=m.verify_original(*ARGS)
        check(name+' paired model succeeds',value.source_records==5465 and gate.call_count==1)
    with model(rows=rows) as gate:
        refuse(name,lambda:m.verify_original(*args))
        check(name+' external Git gate count',gate.call_count==gate_calls)

@contextlib.contextmanager
def no_io():
    with contextlib.ExitStack() as stack:
        spies=[]
        for obj,name in [(builtins,'open'),(io,'open'),(subprocess,'Popen')]+[(os,n) for n in ('open','read','stat','lstat','fstat','scandir')]:
            spies.append(stack.enter_context(patch.object(obj,name,side_effect=RuntimeError('I forbid reader source IO.'))))
        yield spies

def scalar_result(value,label):
    data=asdict(value)
    check(label+' frozen slots',not hasattr(value,'__dict__'))
    try:value.source_records=1
    except FrozenInstanceError:pass
    else:raise RuntimeError('I mutate a frozen reader result.')
    check(label+' exact counts',value.source_records==5465 and value.bootstrap_git_records==1394 and value.catalog_source_bytes==57208909)
    check(label+' exact scalar types',all(type(v) is (bool if k.endswith(('_checked','_original','_approved','_execution','_accepted')) else int if k in ('tree_rows','source_records','bootstrap_git_records','catalog_source_bytes') else str) for k,v in data.items()))
    for key in ('original_commit_checked','original_tree_checked','reported_sources_match_original','reported_bootstrap_sources_match_original','generated_index_bytes_checked'):
        check(label+' '+key+' true',data[key] is True)
    for key in ('transported_source_contents_checked','full_producer_documents_checked','provider_packet_checked','trusted_outcome_checked',
                'independent_full_reader_checked','whole_main_approved','native_execution','release_accepted'):
        check(label+' '+key+' false',data[key] is False)

def public_models():
    with model() as gate,no_io() as spies:
        value=m.verify_original(*ARGS)
    check('modeled pass calls Git gate exactly once',gate.call_count==1 and gate.call_args.args==(MINI,COMMIT))
    check('modeled pass performs no IO',all(spy.call_count==0 for spy in spies))
    scalar_result(value,'modeled (no root claim)')
    check('public signature has seven required bytes inputs and no widening',len(inspect.signature(m.verify_original).parameters)==7 and all(p.default is inspect.Parameter.empty for p in inspect.signature(m.verify_original).parameters.values()))
    for position in range(7):
        for name,bad in [('text','invalid'),('bytearray',bytearray(b'invalid')),('None',None)]:
            negative('input'+str(position)+' '+name,changed(position,bad))
    for position in (2,3,4,5):negative('JSON oversize'+str(position),changed(position,b' '*(m.MAX_JSON+1)))
    exact=ARGS[4]+b' '*(m.MAX_JSON-len(ARGS[4]))
    with model() as gate:
        check('production JSON byte cap exact succeeds',m.verify_original(*changed(4,exact)).source_records==5465 and gate.call_count==1)
    alternative=ARGS[4].replace(b'/',b'\\u002f')
    with model() as gate:
        check('reported JSON valid escaped names preserve byte bindings',m.verify_original(*changed(4,alternative)).source_records==5465 and gate.call_count==1)
    with patch.object(g,'MAX_INPUT',len(MINI)-1),model() as gate:
        refuse('tree input cap before Git',lambda:m.verify_original(*ARGS));check('oversize tree skips Git',gate.call_count==0)
    negative('wrong catalog pin',changed(2,CATALOG+b' '));negative('wrong policy pin',changed(3,POLICY+b' '))
    negative('short commit',changed(1,COMMIT[:-1]));negative('short generated index',changed(6,INDEX[:-1]))
    negative('changed same-size generated index',changed(6,bytes((INDEX[0]^1,))+INDEX[1:]))
    name=next(iter(sources));row=sources[name]
    for label,body in [('missing source',{n:r for n,r in sources.items() if n!=name}),
                       ('extra source',dict(sources,extra=row)),('case alias source',{n.swapcase() if n==name else n:r for n,r in sources.items()})]:
        negative(label,changed(4,encoded(body)))
    for key,values in [('git_blob',['0'*40,'A'*40,'x'*40,0,None]),('sha256',['0'*64,'A'*64,True]),
                       ('size',[row['size']+1,-1,True,1.0,'1',m.MAX_BLOB+1]),('extra',[0])]:
        for number,bad in enumerate(values):
            body=dict(sources);body[name]=dict(row);body[name][key]=bad
            negative('source '+key+' mutation'+str(number),changed(4,encoded(body)))
    body=dict(sources);body[name]=dict(row);del body[name]['size'];negative('source missing field',changed(4,encoded(body)))
    for label,body in [('missing bootstrap',{n:r for n,r in policy.items() if n!=name and n!=m.INDEX_NAME}),
                       ('extra bootstrap',dict(policy,extra='0'*64)),('wrong bootstrap hash',dict(policy,**{next(iter(policy)):'0'*64}))]:
        negative(label,changed(5,encoded(body)))
    negative('source duplicate JSON key',changed(4,b'{"x":0,"x":1}'))
    negative('source nested duplicate JSON key',changed(4,b'{"x":{"a":0,"a":1}}'))
    negative('otherwise valid duplicate source record',changed(4,DUPLICATE_RECORD))
    negative('otherwise valid duplicate size field',changed(4,DUPLICATE_FIELD))
    array=dict(sources);array[FIRST]={**sources[FIRST],'size':[sources[FIRST]['size']]}
    negative('array injected into otherwise valid source body',changed(4,encoded(array)))
    negative('source invalid UTF8',changed(4,b'{"\xff":0}'))
    negative('source surrogate name',changed(4,b'{"\\ud800":0}'))
    negative('bootstrap true digest',changed(5,encoded({**policy,next(iter(policy)):True})))
    for label,body in [('float',b'{"a":1.0}'),('nonfinite',b'{"a":NaN}'),('large integer',b'{"a":9223372036854775808}'),
                       ('array',b'{"a":[]}'),('syntax',b'{'),('primitive',b'false')]:negative('source JSON '+label,changed(4,body))
    bad=MINI.replace(b'100644 ',b'100755 ',1)
    negative('listing valid mode mismatch',changed(0,bad),gate_calls=1)
    bad=MINI[:12]+b'0'*40+MINI[52:]
    negative('listing valid blob mismatch',changed(0,bad),gate_calls=1)
    for label,bad in [('truncated',MINI[:-1]),('invalid mode',b'000000'+MINI[6:]),('invalid oid',MINI[:12]+b'G'*40+MINI[52:]),
                      ('bad separator',MINI[:52]+b' '+MINI[53:]),('duplicate first',MINI[:MINI.index(b'\n')+1]+MINI),
                      ('dot path',MINI[:53]+b'../x\n'+MINI[MINI.index(b'\n')+1:])]:
        negative('listing '+label,changed(0,bad),gate_calls=1)
    negative('listing missing one non-evidence row',changed(0,MINI[MINI.index(b'\n')+1:]),gate_calls=1,rows=5464)
    case=MINI[:53]+FIRST.swapcase().encode()+MINI[53+len(FIRST.encode()):]
    negative('listing case-swapped path',changed(0,case),gate_calls=1)
    with model(rows=5464) as gate:
        refuse('row count differs from Git result',lambda:m.verify_original(*ARGS));check('row count gate called',gate.call_count==1)
    # I require a gate result with its own exact data-only type and successful flags.
    for label,result in [('foreign result',types.SimpleNamespace(rows=5465)),('wrong root',replace(gate_result,root_oid='0'*40)),
                         ('unchecked result',replace(gate_result,original_commit_checked=False))]:
        with patch.object(g,'verify_original',return_value=result) as gate:
            refuse(label,lambda:m.verify_original(*ARGS));check(label+' gate called',gate.call_count==1)

def parsing_models():
    fixtures=[b'{}',b'{"a":{"b":{"c":{"d":1}}}}',b'{"x":"[]{}\\\"\\\\"}',b'{"x":-9223372036854775808,"y":9223372036854775807}',b'{"x":"'+b'a'*4096+b'"}']
    for number,raw in enumerate(fixtures):check('JSON parser valid'+str(number),m._json(raw)==json.loads(raw))
    failures=[b'{"a":{"b":{"c":{"d":{"e":1}}}}}',b'{"x":"'+b'a'*4097+b'"}',b'{"x":-9223372036854775809}',
              b'{"x":1e300}',b'{"x":Infinity}',b'{"x":-Infinity}',b'{"x":01}',b'{"x":"\\q"}',b'{"x":"unterminated}',b'{"x":"\\ud800"}']
    for number,raw in enumerate(failures):refuse('private JSON parser invalid'+str(number),lambda raw=raw:m._json(raw),(m._Invalid,json.JSONDecodeError,UnicodeError))
    # I isolate the parser before cohort/schema checks can hide a missing guard.
    parser_pairs=[(b'{"a":1}',b'{"a":1,"a":1}'),(b'{"a":{"b":1}}',b'{"a":{"b":1,"b":1}}'),
                  (b'{"a":0}',b'{"a":[]}'),(b'{}',b'NaN'),(b'{"a":0}',b'{"a":NaN}'),
                  (b'{"a":"x"}',b'{"a":"\xff"}')]
    for number,(valid,bad) in enumerate(parser_pairs):
        check('isolated parser paired success'+str(number),m._json(valid)==json.loads(valid))
        refuse('isolated parser refusal'+str(number),lambda bad=bad:m._json(bad),(m._Invalid,json.JSONDecodeError,UnicodeError))
    for constant,exact,over in [('MAX_DEPTH',b'{"x":{}}',b'{"x":{"y":{}}}'),
                               ('MAX_TOKENS',b'{}',b'{"x":1}'),('MAX_STRING',b'{"x":"ab"}',b'{"x":"abc"}')]:
        with patch.object(m,constant,2):
            check('reduced '+constant+' exact',type(m._json(exact)) is dict)
            refuse('reduced '+constant+' over',lambda:m._json(over),m._Invalid)
    with patch.object(m,'MAX_RECORDS',1):
        check('reduced object key exact',m._json(b'{"x":1}')=={'x':1})
        refuse('reduced object key over',lambda:m._json(b'{"x":1,"y":2}'),m._Invalid)
    with patch.object(m,'MAX_DECODED',1):
        check('decoded UTF8 one-byte exact',m._json(b'{"x":"a"}')=={'x':'a'})
        refuse('decoded UTF8 two-byte over',lambda:m._json(b'{"x":"\\u00e9"}'),m._Invalid)
    # My encoded-token cap intentionally refuses this escaped 4096-byte path.
    valid_path='/'.join(['a'*255]*15+['b'*254,'"']);escaped=encoded({valid_path:0})
    check('4096byte escaped valid path exceeds encoded cap',len(valid_path.encode())==4096 and len(g._parts(valid_path.encode()))==17)
    refuse('escaped4096name encoded-token refusal',lambda:m._json(escaped),m._Invalid)
    for constant in ('MAX_JSON','MAX_DEPTH','MAX_TOKENS','MAX_STRING','MAX_DECODED','MAX_RECORDS','MAX_BLOB'):
        for number,bad in enumerate((False,0,-1,1.0,'1')):
            with patch.object(m,constant,bad):
                with model() as gate:
                    refuse('invalid cap '+constant+str(number),lambda:m.verify_original(*ARGS));check('invalid cap no Git '+constant+str(number),gate.call_count==0)

def policy_and_helper_models():
    outsider=next(n for n in sources if n not in policy)
    for label,change in [('extra root',lambda d:d.update(extra=0)),('wrong kind',lambda d:d.update(kind='other')),
                         ('wrong product',lambda d:d.update(product='0'*40)),('wrong tree',lambda d:d.update(tree='0'*40)),
                         ('generated index in catalog',lambda d:d['sources'].__setitem__(m.INDEX_NAME,d['sources'].pop(outsider))),
                         ('excluded evidence in catalog',lambda d:d['sources'].__setitem__('docs/evidence/x',d['sources'].pop(outsider)))]:
        altered=json.loads(CATALOG);change(altered);raw=encoded(altered)
        with model() as gate:check('re-pinned '+label+' paired model',m.verify_original(*ARGS).source_records==5465 and gate.call_count==1)
        with patch.object(m,'CATALOG_SHA',hashlib.sha256(raw).hexdigest()),model() as gate:
            refuse('privately re-pinned catalog '+label,lambda:m.verify_original(*changed(2,raw)));check('re-pinned '+label+' no Git',gate.call_count==0)
    altered=dict(policy);altered[next(n for n in policy if n!=m.INDEX_NAME)]='0'*64;raw=encoded(altered)
    with model() as gate:check('re-pinned subset paired model',m.verify_original(*ARGS).source_records==5465 and gate.call_count==1)
    with patch.object(m,'BOOTSTRAP_SHA',hashlib.sha256(raw).hexdigest()),model() as gate:
        refuse('privately re-pinned subset conflicts with catalog',lambda:m.verify_original(*changed(3,raw)));check('subset conflict no Git',gate.call_count==0)
    # These names are included. Only docs/evidence/ (with slash) is excluded.
    altered=json.loads(CATALOG);outsiders=[n for n in sources if n not in policy][:2]
    for before,after in zip(outsiders,('docs/evidence','docs/evidence-x')):altered['sources'][after]=altered['sources'].pop(before)
    raw=encoded(altered);args=(listing(altered),COMMIT,raw,POLICY,encoded(project(altered)),POLICY,INDEX)
    with patch.object(m,'CATALOG_SHA',hashlib.sha256(raw).hexdigest()),model() as gate:
        check('bare evidence boundary names included',m.verify_original(*args).source_records==5465 and gate.call_count==1)
    extra=(b'docs/evidence/modeled',b'100644 blob '+b'0'*40+b'\tdocs/evidence/modeled\n')
    with model(rows=5466) as gate:
        check('slash evidence child excluded',m.verify_original(*changed(0,listing(catalog,(extra,)))).source_records==5465 and gate.call_count==1)
    extra=(b'modules/index.json',b'100644 blob '+b'0'*40+b'\tmodules/index.json\n')
    negative('generated index cannot enter Git cohort',changed(0,listing(catalog,(extra,))),gate_calls=1,rows=5466)
    for label,name,value in [('decoded helper drift','_decode',lambda raw:(b'foreign',False)),('parts helper drift','_parts',lambda raw:[])]:
        with patch.object(g,name,value),model() as gate:
            refuse(label,lambda:m.verify_original(*ARGS));check(label+' exact external Git count',gate.call_count==(1 if name=='_decode' else 0))
    for constant,cap in [('MAX_ROWS',5464),('MAX_LINE',4)]:
        with patch.object(g,constant,cap),model() as gate:
            refuse('second pass '+constant,lambda:m.verify_original(*ARGS));check('second pass cap after gate '+constant,gate.call_count==1)

def error_and_guard_models():
    secret='SOURCE_PRIVATE_PAYLOAD_NEVER_PRINT'
    with model():
        error=refuse('private payload normalization',lambda:m.verify_original(*changed(4,secret.encode())))
    check('private payload absent from formatted traceback',secret not in ''.join(traceback.format_exception(error)))
    try:raise RuntimeError(secret)
    except RuntimeError:
        with model():error=refuse('caller exception context cleared',lambda:m.verify_original(*changed(4,b'bad')))
    check('caller context cleared explicitly',error.__context__ is None)
    for error in (KeyboardInterrupt(),SystemExit(73)):
        with patch.object(m,'_json',side_effect=error):
            caught=None
            try:m.verify_original(*ARGS)
            except BaseException as value:caught=value
            check('interrupt identity '+type(error).__name__,caught is error)
    with patch.object(m,'_json',side_effect=MemoryError('private')):refuse('best effort memory refusal',lambda:m.verify_original(*ARGS))
    with patch.object(g,'_derive',side_effect=AssertionError('I must not derive a wrong commit.')) as derive,patch.object(g,'verify_original',wraps=g.verify_original) as gate:
        refuse('actual Git wrong commit gate',lambda:m.verify_original(*changed(1,b'x'*282)))
        check('actual Git wrong commit refuses before derivation',gate.call_count==1 and derive.call_count==0)
    with no_io() as spies:
        refuse('negative source path performs no IO',lambda:m.verify_original(*changed(4,b'bad')))
    check('negative source external no IO counts',all(spy.call_count==0 for spy in spies))

    source=(BASE/'reader_source.py').read_text()
    mutations=[('_need(reported==projected)','source digest comparator',4,encoded({**sources,next(iter(sources)):{**sources[next(iter(sources))],'sha256':'0'*64}}),5465),
               ('_need(bootstrap==policy)','bootstrap comparator',5,encoded({**policy,next(iter(policy)):'0'*64}),5465),
               ("_need((row[:6].decode('ascii'),row[12:52].decode('ascii'))==(item['mode'],item['git_blob']))",'mode comparator',0,MINI.replace(b'100644 ',b'100755 ',1),5465),
               ('_need(key not in result)','duplicate source record guard',4,DUPLICATE_RECORD,5465),
               ('_need(key not in result)','duplicate row field guard',4,DUPLICATE_FIELD,5465),
               ('_need(rows==result.rows and selected==len(expected)==5465)','selected completeness guard',0,MINI[MINI.index(b'\n')+1:],5464)]
    for number,(needle,label,position,body,rows) in enumerate(mutations):
        check('single guard mutant '+label,source.count(needle)==1)
        name='authored_reader_source_mutant'+str(number);module=types.ModuleType(name);module.__file__=str(BASE/'reader_source.py');sys.modules[name]=module
        exec(compile(source.replace(needle,'pass'),module.__file__,'exec'),module.__dict__)
        with model(module,rows=rows) as gate:
            check('disabled guard exposes '+label,module.verify_original(*changed(position,body)).source_records==5465 and gate.call_count==1)
    # Arrays still fail public field types. Here I isolate their parser prohibition.
    for number,(needle,replacement,label,raw) in enumerate([
            ('elif char in (91,93):_need(False)','elif char in (91,93):pass','array parser guard',b'{"a":[]}'),
            ('def _not_number(value):_need(False)','def _not_number(value):return float(value)','NaN parser guard',b'{"a":NaN}'),
            ('def _not_number(value):_need(False)','def _not_number(value):return float(value)','float parser guard',b'{"a":1.0}')]):
        check('single parser guard mutant '+label,source.count(needle)==1)
        name='authored_reader_source_parser_mutant'+str(number);module=types.ModuleType(name);module.__file__=str(BASE/'reader_source.py');sys.modules[name]=module
        exec(compile(source.replace(needle,replacement),module.__file__,'exec'),module.__dict__)
        value=module._json(raw)
        check('disabled parser guard exposes '+label,type(value) is dict and 'a' in value)

def real_integration():
    authority=json.loads((BASE/'reader-source-authority.json').read_bytes())
    tree=Path(authority['source_tree_retained_private_path']).read_bytes()
    args=changed(0,tree)
    with no_io() as spies,patch.object(g,'verify_original',wraps=g.verify_original) as gate:
        value=m.verify_original(*args)
    check('actual original gate measured exactly once',gate.call_count==1 and gate.call_args.args==(tree,COMMIT))
    check('actual full tree integration performs no IO',all(spy.call_count==0 for spy in spies))
    check('actual original tree and complete rows',value.root_oid=='b1c806d7b08aae74c908de94859d82bcddac6c2e' and value.tree_rows==678632)
    check('actual full tree input pin',value.tree_sha256=='54a8be6cd022b6267c5bea208c1e3e844612119cadcef13a25015e3a26b58ab4')
    scalar_result(value,'actual tree (reported records modeled)')
    return asdict(value),gate.call_count

public_models();parsing_models();policy_and_helper_models();error_and_guard_models();real,real_gate_calls=real_integration()
print(json.dumps(dict(kind='reported_source_reader_source_data_controls',count=len(controls),controls=controls,
    real_original_tree_result=real,negative_model_git_gate_explicitly_mocked=True,actual_catalog_derived_source_records_modeled=True,
    actual_original_commit_tree_gate_executed_once=real_gate_calls==1,actual_original_commit_tree_gate_calls=real_gate_calls,artifact_source_files_retained=False,
    native_product_or_helper_execution=False,independent_full_reader_checked=False,release_accepted=False),indent=2))
