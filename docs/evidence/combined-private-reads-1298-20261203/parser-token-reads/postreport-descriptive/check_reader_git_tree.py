"""I compare pure Git-tree bytes to independent Git fixtures, never native runs."""
import builtins
import contextlib
import dataclasses
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import re
import subprocess
import traceback
import types
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('reader_git_models',BASE/'reader_git_tree.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ORACLES=json.loads((BASE/'reader-git-oracles.json').read_bytes())['fixtures']
E2E=json.loads((BASE/'reader-git-e2e-oracle.json').read_bytes())
COMMIT=(BASE/'reader-original-product.commit.txt').read_bytes()
SOURCE=(BASE/'reader_git_tree.py').read_text()
OID=b'1'*40
rows=[]


def check(name,value):
    if not value:raise RuntimeError('I fail my Git-tree control: '+name)
    rows.append(dict(name=name,passed=True))


def refuse(name,action,module=m):
    caught=None
    try:action()
    except module.GitTreeRefusal as error:caught=error
    check(name+' fixed refusal',type(caught) is module.GitTreeRefusal and str(caught)=='I refuse my Git tree bytes.')
    check(name+' no context',caught.__context__ is None and caught.__cause__ is None)
    return caught


def line(path,mode=b'100644',oid=OID):return mode+b' blob '+oid+b'\t'+path+b'\n'


def load_mutant(text):
    module=types.ModuleType('deliberate_git_tree_test_mutant');module.__file__=str(BASE/'reader_git_tree.py')
    exec(compile(text,module.__file__,'exec',dont_inherit=True,optimize=0),module.__dict__)
    return module


@contextlib.contextmanager
def no_io(name):
    with contextlib.ExitStack() as stack:
        spies=[stack.enter_context(patch.object(obj,key,wraps=getattr(obj,key))) for obj,key in
            [(builtins,'open'),(io,'open'),(subprocess,'Popen'),*[(os,key) for key in ('open','read','stat','lstat','fstat','scandir')]]]
        yield
    check(name+' zero process/filesystem calls',all(spy.call_count==0 for spy in spies))


def result_contract(result,original=False):
    check('exact frozen result',type(result) is m.Result and dataclasses.is_dataclass(result) and not hasattr(result,'__dict__'))
    for field in dataclasses.fields(result):
        value=getattr(result,field.name)
        check('result type '+field.name,type(value) is field.type)
    check('root hex',re.fullmatch('[0-9a-f]{40}',result.root_oid) is not None)
    check('raw hex',re.fullmatch('[0-9a-f]{64}',result.raw_sha256) is not None)
    check('original flags scoped',result.original_commit_checked is original and result.source_tree_git_correspondence_checked is original)
    check('all acceptance flags false',all(getattr(result,key) is False for key in ('blob_bytes_checked','provider_packet_checked',
        'independent_full_reader_checked','whole_main_approved','native_execution','release_accepted')))
    caught=False
    try:result.rows=999
    except dataclasses.FrozenInstanceError:caught=True
    check('result assignment refuses',caught)


def positives():
    for row in ORACLES:
        raw=bytes.fromhex(row['listing_hex'])
        with no_io('oracle '+row['name']):result=m.derive(raw)
        check('hash-object oracle '+row['name'],result.root_oid==row['expected_tree_oid'])
        check('raw SHA '+row['name'],result.raw_sha256==hashlib.sha256(raw).hexdigest())
    for row in E2E['trees']:
        with no_io('actual ls-tree '+row['name']):result=m.derive(bytes.fromhex(row['listing_hex']))
        check('actual ls-tree root '+row['name'],result.root_oid==row['root_oid'] and result.rows==row['rows'])
        for key in ('directories','quoted_paths','max_depth','max_encoded_path'):check('e2e '+row['name']+' '+key,getattr(result,key)==row[key])
    check('all byte values exercised',E2E['byte_values']==[n for n in range(1,256) if n!=47] and len(E2E['byte_name_hex'])==254)
    result_contract(m.derive(line(b'a')))
    check('public API no limit override',tuple(inspect.signature(m.derive).parameters)==('raw',) and tuple(inspect.signature(m.verify_original).parameters)==('raw','commit_raw'))
    empty=m.derive(b'');check('empty tree ID',empty.root_oid=='4b825dc642cb6eb9a060e54bf8d69288fbee4904' and empty.rows==0 and empty.directories==1)
    with patch.object(m,'_derive',wraps=m._derive) as called:
        refuse('empty listing pinned root',lambda:m.verify_original(b'',COMMIT))
    check('empty tree actually derived before pinned refusal',called.call_count==1)
    modeled=dataclasses.replace(empty,root_oid=m.ORIGINAL_TREE)
    with patch.object(m,'_derive',return_value=modeled):result=m.verify_original(b'explicit model',COMMIT)
    result_contract(result,original=True)


def grammar():
    valid=line(b'a');invalid=[b'\n',valid+b'\n',valid[:-1],valid.replace(b' blob ',b' tree '),valid.replace(b'100644',b'120000'),
        valid.replace(b'100644',b'040000'),valid.replace(b'100644',b'160000'),valid.replace(b'100644',b'100664'),valid.replace(b'100644',b'0100644'),
        valid.replace(OID,b'A'*40),valid.replace(OID,b'1'*39),valid.replace(OID,b'1'*41),valid.replace(b'\ta',b' 1\ta'),valid.replace(b'\t',b' '),valid.replace(b'\n',b'\0')]
    for i,raw in enumerate(invalid):refuse('grammar '+str(i),lambda raw=raw:m.derive(raw))
    for i,raw in enumerate((None,'text',bytearray(valid),memoryview(valid),type('ByteSubclass',(bytes,),{})(valid))):refuse('input type '+str(i),lambda raw=raw:m.derive(raw))
    for path in (b'',b'/a',b'a/',b'a//b',b'.',b'..',b'a/../b',b'a/./b',b'"\\000"',b'\x7f',b'\x1b',b'a\r',b'"a\r"'):
        refuse('path '+path.hex(),lambda path=path:m.derive(line(path)))
    quotes=(b'"a"',b'"\\141"',b'"\\007"',b'"\\x41"',b'"\\u0041"',b'"\\400"',b'"\\777"',b'"\\1"',b'"\\12"',b'"\\8"',
        b'"unterminated',b'"a"tail',b'""',b'"a"b"',b'"\\057a"',b'"\xff"',b'"\\0x0"',b'a"b',b'a\\b')
    for i,path in enumerate(quotes):refuse('quote alias '+str(i),lambda path=path:m.derive(line(path)))
    for name,raw in [('duplicate',line(b'a')*2),('reversed',line(b'b')+line(b'a')),('reopened',line(b'a/x')+line(b'b/y')+line(b'a/z')),
        ('file then directory',line(b'a')+line(b'a/x')),('directory then file',line(b'a/x')+line(b'a'))]:refuse(name,lambda raw=raw:m.derive(raw))


def bounds():
    raw=line(b'a');result=m.derive(raw)
    cases=[('MAX_INPUT',len(raw),raw,raw+b'\n'),('MAX_ROWS',1,raw,raw+line(b'b')),('MAX_DIRS',1,raw,line(b'd/a')),
        ('MAX_LINE',len(raw)-1,raw,line(b'aa')),('MAX_LIVE',result.peak_live_body_bytes,raw,line(b'aa')),
        ('MAX_HASH_WORK',result.hashed_tree_bytes,raw,line(b'aa'))]
    for cap,value,yes,no in cases:
        with patch.object(m,cap,value):
            m.derive(yes);check(cap+' reduced exact',True);refuse(cap+' reduced over',lambda:m.derive(no))
    for cap in ('MAX_INPUT','MAX_ROWS','MAX_DIRS','MAX_DEPTH','MAX_COMPONENT','MAX_PATH','MAX_LINE','MAX_LIVE','MAX_HASH_WORK'):
        for value in (False,0,-1,1.0,'1'):
            with patch.object(m,cap,value):refuse('invalid cap '+cap+repr(value),lambda:m.derive(b''))
    for name,yes,no in [('depth64',b'/'.join([b'd']*63+[b'f']),b'/'.join([b'd']*64+[b'f'])),
        ('component255',b'a'*255,b'a'*256),('path4096',b'/'.join([b'a'*255]*15+[b'b'*254,b'c']),b'/'.join([b'a'*255]*15+[b'b'*254,b'cc']))]:
        m.derive(line(yes));check(name+' production exact',True);refuse(name+' production over',lambda:m.derive(line(no)))
    with patch.object(m,'MAX_LIVE',29):check('child body released before compact parent',m.derive(line(b'd/a')).directories==2)


def original_and_errors():
    for i,commit in enumerate((None,'text',bytearray(COMMIT),COMMIT[:-1],COMMIT+b'\n',b'x'*282)):
        with patch.object(m,'_derive',side_effect=AssertionError('I forbid early large derive.')) as called:
            refuse('wrong commit '+str(i),lambda commit=commit:m.verify_original(line(b'a'),commit))
        check('wrong commit no derive '+str(i),called.call_count==0)
    changed=COMMIT.replace(b'tree b1c8',b'tree a1c8',1)
    replacement=hashlib.sha1(b'commit 282\0'+changed,usedforsecurity=False).hexdigest()
    with patch.object(m,'PRODUCT',replacement),patch.object(m,'_derive',side_effect=AssertionError('I forbid derive before the tree line check.')) as called:
        refuse('isolated commit tree header',lambda:m.verify_original(line(b'a'),changed))
    check('wrong tree line no derive',called.call_count==0)
    original_sha1=m.hashlib.sha1
    with patch.object(m.hashlib,'sha1',wraps=original_sha1) as called:
        refuse('verify wrong root protocol hashing',lambda:m.verify_original(line(b'a'),COMMIT))
    check('all commit and tree hash calls use protocol flag',called.call_count>=2 and all(c.kwargs=={'usedforsecurity':False} for c in called.call_args_list))
    with patch.object(m.hashlib,'sha1',side_effect=ValueError('PRIVATE_SHA_SENTINEL')) as called:
        error=refuse('unavailable SHA1',lambda:m.derive(b''))
    check('SHA1 explicit protocol flag',called.call_args.kwargs=={'usedforsecurity':False})
    check('fixed SHA error traceback','PRIVATE_SHA_SENTINEL' not in ''.join(traceback.format_exception(error)))
    private_path=b'PRIVATE_'+b'PATH_SENTINEL/../a'
    try:raise ValueError('CALLER_PRIVATE_SENTINEL')
    except ValueError:
        error=refuse('caller handler context',lambda:m.derive(line(private_path)))
    check('private paths not in traceback','PRIVATE_PATH_SENTINEL' not in ''.join(traceback.format_exception(error)))
    for error in (KeyboardInterrupt('private'),SystemExit(0)):
        caught=None
        with patch.object(m.hashlib,'sha1',side_effect=error):
            try:m.derive(b'')
            except BaseException as actual:caught=actual
        check('non-Exception propagated '+type(error).__name__,caught is error)
    with patch.object(m.hashlib,'sha1',side_effect=MemoryError('PRIVATE_MEMORY_SENTINEL')):refuse('allocation best effort',lambda:m.derive(b''))


def isolated_ordering():
    reducer=m._Reducer();reducer.append(b'100644',b'b',bytes.fromhex(OID.decode()));caught=False
    try:reducer.append(b'100644',b'a',bytes.fromhex(OID.decode()))
    except m._Invalid:caught=True
    check('private sibling key rejects with no leaf guard',caught)
    without_leaf=SOURCE.replace('_need(previous is None or path>previous)','_need(True)')
    check('leaf guard mutation exact',without_leaf!=SOURCE);one=load_mutant(without_leaf)
    raw=line(b'a/x')+line(b'b/y')+line(b'a/z');refuse('sibling guard rejects reopened without leaf guard',lambda:one.derive(raw),one)
    anchor="_need(name!=frame['last_name'] and (frame['last_key'] is None or key>frame['last_key']))"
    both=load_mutant(without_leaf.replace(anchor,'_need(True)'))
    check('removing both ordering layers exposes invalid listing',both.derive(raw).rows==3)
    without_duplicate=load_mutant(SOURCE.replace("name!=frame['last_name'] and ",''))
    check('duplicate basename mutation exposes prefix conflict',without_duplicate.derive(line(b'a')+line(b'a/x')).rows==2)


if __name__=='__main__':
    positives();grammar();bounds();original_and_errors();isolated_ordering()
    print(json.dumps(dict(kind='git_tree_correspondence_source_data_controls',count=len(rows),controls=rows,
        native_product_or_helper_execution=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False),indent=2))
