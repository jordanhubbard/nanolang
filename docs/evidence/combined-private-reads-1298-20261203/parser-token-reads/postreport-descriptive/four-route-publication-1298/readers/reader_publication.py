"""I bind reported publication bytes; I authenticate no owner, caller or host."""
from dataclasses import dataclass
import hashlib,json,re

OUTPUT='/Users/runner/work/nanolang/nanolang/.test_output/postreport-descriptive-native'
MAX_MANIFEST=32*1024**2
MAX_PROJECTION=4096
STORAGE=('path','published','error','temporary_path','temporary_removed','nlink','bytes','sha256','device','inode')
RECEIPT=('schema','path','bytes','sha256','device','inode','mode','uid','gid','nlink','effective_uid','source_host_identity_checked','caller_bytes_checked','zip_readback_checked')
PENDING=('projection_bytes_to_actual_control_document_binding','capture_protocol_and_full_control_semantics','expected_effective_uid_to_run_host_projection_binding','externally_pinned_successor_package_policy_and_manifest_admission','actual_owner_caller_host_clock_session_full_reader_native_security_platform_release')
class PublicationRefusal(RuntimeError):pass
class _Invalid(RuntimeError):
    def __init__(self,reason):
        self.reason=reason;super().__init__(reason)
@dataclass(frozen=True,slots=True)
class Result:
    control:str
    reference:tuple
    storage_sha256:str
    readback_sha256:str
    source_identity:tuple
    expected_effective_uid:int
    obligations:tuple=PENDING
    reported_publication_relations_match:bool=True
    control_document_projection_bound:bool=False
    capture_semantics_checked:bool=False
    expected_uid_bound_to_host:bool=False
    observer_package_admitted:bool=False
    actual_owner_custody_checked:bool=False
    caller_outcome_authenticated:bool=False
    source_host_authenticated:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(ok,reason='condition'):
    if not ok:raise _Invalid(reason)
def _int(v,low=0,high=2**127-1,reason='integer'):
    _need(type(v) is int and low<=v<=high,reason);return v
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _encode(v):return (json.dumps(v,indent=2,ensure_ascii=True)+'\n').encode('utf-8')
def _pairs(pairs):
    value={}
    for k,v in pairs:_need(k not in value,'json_duplicate');value[k]=v
    return value
def _integer(raw):
    _need(len(raw)<=40,'json_integer');v=int(raw);_int(v,-2**127,reason='json_integer');return v
def _nonnumber(raw):raise _Invalid('json_nonnumber')
def _json(raw,keys,prefix):
    _need(type(raw) is bytes and 0<len(raw)<=MAX_PROJECTION,'projection_bytes')
    quoted=False;escape=False;depth=0;tokens=0
    for c in raw:
        if quoted:
            if escape:escape=False
            elif c==92:escape=True
            elif c==34:quoted=False
        elif c==34:quoted=True
        elif c in (123,125,91,93,58,44):
            tokens+=1;_need(tokens<=128,'json_tokens')
            if c in (123,91):depth+=1;_need(depth<=2,'json_depth')
            elif c in (125,93):depth-=1;_need(depth>=0,'json_shape')
    _need(not quoted and depth==0,'json_shape')
    try:value=json.loads(raw.decode('utf-8'),object_pairs_hook=_pairs,parse_int=_integer,parse_float=_nonnumber,parse_constant=_nonnumber)
    except _Invalid:raise
    except (ValueError,UnicodeError):raise _Invalid('json_syntax') from None
    _need(type(value) is dict and tuple(value)==keys,prefix+'_keys')
    _need(_encode(value)==raw,prefix+'_canonical');return value

def _index(rows):
    _need(type(rows) is tuple and 1<=len(rows)<=16384,'index_type');result={};total=0;previous=''
    for row in rows:
        _need(type(row) is tuple and len(row)==3,'index_row');path,size,digest=row
        _need(type(path) is str and 0<len(path)<=4096 and path.isascii() and re.fullmatch(r'[A-Za-z0-9_.+@/-]+',path) is not None and not path.startswith('/') and all(part not in ('','.','..') for part in path.split('/')),'index_path')
        _need(previous<path,'index_order');_int(size,0,1024**3,'index_size')
        _need(type(digest) is str and re.fullmatch('[0-9a-f]{64}',digest) is not None,'index_digest');total+=size;_need(total<=8*1024**3,'index_total');result[path]=(size,digest);previous=path
    return result

def _verify(control,manifest_raw,storage_raw,readback_raw,index_rows,expected_effective_uid):
    _need(type(control) is str and control in ('live','wrong-parent','nonfatal','alarm','forced','held-writer'),'control');_int(expected_effective_uid,0,2**32-1,'expected_uid')
    _need(type(manifest_raw) is bytes and 0<len(manifest_raw)<=MAX_MANIFEST,'manifest_bytes')
    index=_index(index_rows);relative='controls/'+control+'/manifest.json';absolute=OUTPUT+'/'+relative;length=len(manifest_raw);digest=_sha(manifest_raw)
    _need(index.get(relative)==(length,digest),'index_manifest')
    storage=_json(storage_raw,STORAGE,'storage');receipt=_json(readback_raw,RECEIPT,'receipt')
    for prefix,v in (('storage',storage),('receipt',receipt)):
        _need(type(v['path']) is str and v['path']==absolute,prefix+'_path')
        _need(type(v['sha256']) is str and v['sha256']==digest,prefix+'_sha256')
        _int(v['bytes'],length,length,prefix+'_bytes');_int(v['device'],reason=prefix+'_device');_int(v['inode'],1,reason=prefix+'_inode');_int(v['nlink'],1,1,prefix+'_nlink')
    _need(storage['published'] is True and storage['error'] is None and storage['temporary_removed'] is True,'storage_state')
    _need(type(storage['temporary_path']) is str and re.fullmatch(re.escape(absolute.rsplit('/',1)[0])+r'/\.owned-capture-[A-Za-z0-9_-]{1,128}',storage['temporary_path']) is not None,'storage_temporary_path')
    _need((receipt['device'],receipt['inode'])==(storage['device'],storage['inode']),'source_identity')
    _int(receipt['schema'],1,1,'receipt_schema');_int(receipt['mode'],0o100600,0o100600,'receipt_mode');_int(receipt['uid'],expected_effective_uid,expected_effective_uid,'receipt_uid');_int(receipt['effective_uid'],expected_effective_uid,expected_effective_uid,'receipt_effective_uid');_int(receipt['gid'],0,2**32-1,'receipt_gid')
    _need(receipt['source_host_identity_checked'] is True and receipt['caller_bytes_checked'] is True and receipt['zip_readback_checked'] is False,'receipt_flags')
    return Result(control,(relative,length,digest),_sha(storage_raw),_sha(readback_raw),(receipt['device'],receipt['inode'],receipt['mode'],receipt['uid'],receipt['gid'],receipt['nlink']),expected_effective_uid)

def _refuse():
    try:raise PublicationRefusal('I refuse my reported publication evidence.') from None
    except PublicationRefusal as error:
        error.__cause__=None;error.__context__=None;error.__suppress_context__=True;raise

def verify(control,manifest_raw,storage_raw,readback_raw,index_rows,expected_effective_uid):
    ok=False;value=None
    try:value=_verify(control,manifest_raw,storage_raw,readback_raw,index_rows,expected_effective_uid);ok=True
    except Exception:pass
    if not ok:_refuse()
    return value
