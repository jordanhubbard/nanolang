"""I bind reported source subobjects; I read no transported source files or native state.

My separately trusted package pins this module, reader_git_tree and policy bytes.
A mocked Git gate in a test confers no original-root or native evidence.
"""
from dataclasses import dataclass
import hashlib
import json
import re
import reader_git_tree as git_tree

CATALOG_SHA='32d5042253e52b271429289bf7c4cf87cb3e68d567fa7d011edb05c0daefc02a'
BOOTSTRAP_SHA='e405c4d19db345add21f9305fb2861fa7d08e3a364f1dced450a25a6a10ab182'
INDEX_SHA='8c4632b348792b1cf589b8b98fa963fc4ff52e781f91fc692a8907022ccf3145'
INDEX_NAME='modules/index.json'
MAX_JSON=2*1024**2
MAX_DEPTH=4
MAX_TOKENS=100000
MAX_STRING=4096
MAX_DECODED=4096
MAX_RECORDS=6000
MAX_BLOB=64*1024**2
HEX40=re.compile(r'[0-9a-f]{40}')
HEX64=re.compile(r'[0-9a-f]{64}')

class SourceRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class Result:
    root_oid:str
    tree_rows:int
    source_records:int
    bootstrap_git_records:int
    catalog_source_bytes:int
    tree_sha256:str
    catalog_sha256:str
    bootstrap_policy_sha256:str
    source_records_sha256:str
    bootstrap_records_sha256:str
    generated_index_sha256:str
    original_commit_checked:bool=True
    original_tree_checked:bool=True
    reported_sources_match_original:bool=True
    reported_bootstrap_sources_match_original:bool=True
    generated_index_bytes_checked:bool=True
    transported_source_contents_checked:bool=False
    full_producer_documents_checked:bool=False
    provider_packet_checked:bool=False
    trusted_outcome_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(value):
    if not value:raise _Invalid('I refuse my reported source bytes.')

def _sha(raw):return hashlib.sha256(raw).hexdigest()

def _refuse():
    try:raise SourceRefusal('I refuse my reported source bytes.') from None
    except SourceRefusal as error:
        error.__cause__=None;error.__context__=None
        raise

def _scan(raw):
    quoted=False;escaped=False;start=0;depth=0;tokens=0
    for position,char in enumerate(raw):
        if quoted:
            _need(position-start<=MAX_STRING)
            if escaped:escaped=False
            elif char==92:escaped=True
            elif char==34:quoted=False
        elif char==34:quoted=True;start=position+1
        elif char in (91,93):_need(False)
        elif char in (123,125,58,44):
            tokens+=1;_need(tokens<=MAX_TOKENS)
            if char==123:depth+=1;_need(depth<=MAX_DEPTH)
            elif char==125:depth-=1;_need(depth>=0)
    _need(not quoted and depth==0)

def _text(value):
    _need(type(value) is str and len(value.encode('utf-8'))<=MAX_DECODED)

def _pairs(pairs):
    _need(len(pairs)<=MAX_RECORDS);result={}
    for key,value in pairs:
        _text(key);_need(key not in result)
        if type(value) is str:_text(value)
        result[key]=value
    return result

def _integer(value):
    _need(len(value)<=20);result=int(value);_need(-(1<<63)<=result<(1<<63));return result

def _not_number(value):_need(False)

def _json(raw):
    _need(type(raw) is bytes and 0<len(raw)<=MAX_JSON)
    _scan(raw)
    value=json.loads(raw.decode('utf-8'),object_pairs_hook=_pairs,parse_int=_integer,
                     parse_float=_not_number,parse_constant=_not_number)
    _need(type(value) is dict)
    return value

def _name(name):
    _text(name);raw=name.encode('utf-8');parts=git_tree._parts(raw)
    _need(type(parts) is list and bool(parts) and b'/'.join(parts)==raw)
    return raw

def _digest(value,pattern):_need(type(value) is str and pattern.fullmatch(value) is not None)

def _records(value,*,modes):
    keys={'git_blob','sha256','size'}|({'mode'} if modes else set())
    _need(type(value) is dict and len(value)==5465)
    for name,row in value.items():
        path=_name(name);_need(not path.startswith(b'docs/evidence/') and name!=INDEX_NAME)
        _need(type(row) is dict and set(row)==keys)
        _digest(row['git_blob'],HEX40);_digest(row['sha256'],HEX64)
        _need(type(row['size']) is int and 0<=row['size']<=MAX_BLOB)
        if modes:_need(type(row['mode']) is str and row['mode'] in ('100644','100755'))

def _hashes(value):
    _need(type(value) is dict and len(value)==1395 and INDEX_NAME in value)
    for name,digest in value.items():_name(name);_digest(digest,HEX64)

def _listing(raw,catalog,result):
    # I keep the Git reader unchanged and make one defensive pass over the same bytes.
    expected={_name(name):row for name,row in catalog.items()}
    position=0;rows=0;selected=0;previous=None
    while position<len(raw):
        rows+=1;_need(rows<=git_tree.MAX_ROWS)
        end=raw.find(b'\n',position,min(len(raw),position+git_tree.MAX_LINE+1));_need(end>=0)
        row=raw[position:end];position=end+1
        _need(row[:7] in (b'100644 ',b'100755 ') and row[7:12]==b'blob ' and row[52:53]==b'\t'
              and git_tree.HEX.fullmatch(row[12:52]) is not None)
        path,quoted=git_tree._decode(row[53:]);parts=git_tree._parts(path)
        _need(type(path) is bytes and type(parts) is list and bool(parts) and b'/'.join(parts)==path and type(quoted) is bool)
        _need(previous is None or path>previous);previous=path
        if path.startswith(b'docs/evidence/'):continue
        selected+=1;_need(selected<=MAX_RECORDS and path in expected)
        item=expected[path]
        _need((row[:6].decode('ascii'),row[12:52].decode('ascii'))==(item['mode'],item['git_blob']))
    _need(rows==result.rows and selected==len(expected)==5465)

def _original(tree_raw,commit_raw,catalog_raw,bootstrap_policy_raw,source_records_raw,bootstrap_records_raw,generated_index_raw):
    _need(all(type(cap) is int and cap>0 for cap in (MAX_JSON,MAX_DEPTH,MAX_TOKENS,MAX_STRING,MAX_DECODED,MAX_RECORDS,MAX_BLOB)))
    _need(type(tree_raw) is bytes and len(tree_raw)<=git_tree.MAX_INPUT and type(commit_raw) is bytes and len(commit_raw)==282)
    _need(all(type(raw) is bytes and 0<len(raw)<=MAX_JSON for raw in (catalog_raw,bootstrap_policy_raw,source_records_raw,bootstrap_records_raw)))
    _need(type(generated_index_raw) is bytes and len(generated_index_raw)==63328)
    _need(_sha(catalog_raw)==CATALOG_SHA and _sha(bootstrap_policy_raw)==BOOTSTRAP_SHA)
    catalog=_json(catalog_raw);policy=_json(bootstrap_policy_raw)
    _need(set(catalog)=={'kind','product','tree','sources'} and catalog['kind']=='original_product_non_evidence_source_catalog'
          and catalog['product']==git_tree.PRODUCT and catalog['tree']==git_tree.ORIGINAL_TREE)
    original=catalog['sources'];_records(original,modes=True);_hashes(policy)
    _need(INDEX_NAME not in original and set(policy)-set(original)=={INDEX_NAME} and policy[INDEX_NAME]==INDEX_SHA)
    _need(all(policy[name]==original[name]['sha256'] for name in set(policy)&set(original)))
    reported=_json(source_records_raw);bootstrap=_json(bootstrap_records_raw)
    _records(reported,modes=False);_hashes(bootstrap)
    projected={name:{key:item[key] for key in ('git_blob','sha256','size')} for name,item in original.items()}
    _need(reported==projected)
    _need(bootstrap==policy)
    _need(_sha(generated_index_raw)==policy[INDEX_NAME])
    # I call through the trusted module attribute; tests label any mocked gate explicitly.
    tree=git_tree.verify_original(tree_raw,commit_raw)
    _need(type(tree) is git_tree.Result and tree.root_oid==git_tree.ORIGINAL_TREE
          and tree.original_commit_checked is True and tree.source_tree_git_correspondence_checked is True)
    _listing(tree_raw,original,tree)
    return Result(root_oid=tree.root_oid,tree_rows=tree.rows,source_records=len(original),bootstrap_git_records=len(policy)-1,
        catalog_source_bytes=sum(item['size'] for item in original.values()),tree_sha256=_sha(tree_raw),
        catalog_sha256=_sha(catalog_raw),bootstrap_policy_sha256=_sha(bootstrap_policy_raw),
        source_records_sha256=_sha(source_records_raw),bootstrap_records_sha256=_sha(bootstrap_records_raw),generated_index_sha256=_sha(generated_index_raw))

def verify_original(tree_raw,commit_raw,catalog_raw,bootstrap_policy_raw,source_records_raw,bootstrap_records_raw,generated_index_raw):
    ok=False;result=None
    try:result=_original(tree_raw,commit_raw,catalog_raw,bootstrap_policy_raw,source_records_raw,bootstrap_records_raw,generated_index_raw);ok=True
    except Exception:pass
    if not ok:_refuse()
    return result
