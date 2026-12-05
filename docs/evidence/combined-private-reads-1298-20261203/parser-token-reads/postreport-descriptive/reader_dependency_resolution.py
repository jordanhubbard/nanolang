"""I bind reported dependency tokens; I authenticate no caller or source host."""
from dataclasses import dataclass
import hashlib
import json
import helper_dependencies as words

MAX_JSON=32*1024**2
MAX_ENCODED_STRING=12288
MAX_STRING=4096
MAX_DEPTH=8
MAX_TOKENS=32768
MAX_VALUES=16384
MAX_DEPENDENCIES=512
HELPERS=('query_identity','owned_fixture','owned_held_writer')
STAGES=('preprocess','compile')
KEYS=('kind','version','stage','helper','raw_bytes','raw_sha256','source','allowed_roots','tokens')
PENDING=('same_prepared_bytes_inventory_and_reference_caller_binding','producer_original_caller_publication_and_failure_custody','source_host_alias_resolution_and_snapshot_continuity_authentication','SDK_resource_argv_and_compiler_command_captures','raw_helper_owner_stream_tool_image_and_native_semantics','trusted_package_launch_full_reader_main_and_release')

class ResolutionRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class Result:
    helper:str
    stage:str
    raw_sha256:str
    receipt_sha256:str
    raw_bytes:int
    raw_tokens:int
    unique_dependencies:int
    resolved_paths:tuple
    semantic_obligations:tuple
    reported_token_path_relations_match:bool=True
    prepared_caller_binding_checked:bool=False
    artifact_inventory_checked:bool=False
    source_host_authenticated:bool=False
    alias_resolution_authenticated:bool=False
    publication_caller_outcome_checked:bool=False
    tool_SDK_authenticated:bool=False
    compiler_resource_capture_checked:bool=False
    command_owner_streams_checked:bool=False
    generated_images_checked:bool=False
    full_preparation_semantics_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(value):
    if not value:raise _Invalid('I refuse my reported dependency resolution.')

def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _keys(value,names):_need(type(value) is dict and set(value)==set(names))

def _integer(text):
    _need(len(text)<=40);value=int(text);_need(-(1<<127)<=value<(1<<127));return value

def _nonnumber(text):raise _Invalid('I refuse my reported dependency resolution.')
def _unique(pairs):
    result={}
    for key,value in pairs:
        _need(key not in result);result[key]=value
    return result

def _json(raw):
    caps=(MAX_JSON,MAX_ENCODED_STRING,MAX_STRING,MAX_DEPTH,MAX_TOKENS,MAX_VALUES,MAX_DEPENDENCIES)
    _need(all(type(cap) is int and cap>0 for cap in caps))
    _need(type(raw) is bytes and 0<len(raw)<=MAX_JSON)
    quoted=False;escape=False;start=0;stack=[];tokens=0
    for position,char in enumerate(raw):
        if quoted:
            _need(position-start<=MAX_ENCODED_STRING)
            if escape:escape=False
            elif char==92:escape=True
            elif char==34:quoted=False
        elif char==34:quoted=True;start=position+1
        elif char in (123,125,91,93,58,44):
            tokens+=1;_need(tokens<=MAX_TOKENS)
            if char in (123,91):stack.append(char);_need(len(stack)<=MAX_DEPTH)
            elif char in (125,93):_need(bool(stack) and stack.pop()==(123 if char==125 else 91))
    _need(not quoted and not stack)
    value=json.loads(raw.decode('utf-8',errors='strict'),object_pairs_hook=_unique,parse_int=_integer,parse_float=_nonnumber,parse_constant=_nonnumber)
    pending=[value];count=0
    while pending:
        item=pending.pop();count+=1;_need(count<=MAX_VALUES)
        if type(item) is dict:
            for key,child in item.items():pending.append(key);pending.append(child)
        elif type(item) is list:pending.extend(item)
        elif type(item) is str:_need(len(item.encode('utf-8',errors='strict'))<=MAX_STRING)
        else:_need(item is None or type(item) in (int,bool))
    return value

def _verify(raw_depfile,receipt_raw,expected_helper,expected_stage,expected_source,expected_sdk,expected_resource,expected_dependencies):
    _need(type(expected_helper) is str and expected_helper in HELPERS and type(expected_stage) is str and expected_stage in STAGES)
    for path in (expected_source,expected_sdk,expected_resource):words.canonical_path(path)
    _need(type(expected_dependencies) is tuple and 1<=len(expected_dependencies)<=MAX_DEPENDENCIES)
    for path in expected_dependencies:words.canonical_path(path)
    _need(tuple(sorted(set(expected_dependencies)))==expected_dependencies and expected_source in expected_dependencies)
    tokens=words.tokenize(raw_depfile)
    receipt=_json(receipt_raw);_keys(receipt,KEYS)
    _need(receipt['kind']=='helper_dependency_resolution' and type(receipt['version']) is int and receipt['version']==1)
    _need(receipt['helper']==expected_helper and receipt['stage']==expected_stage and receipt['source']==expected_source)
    _need(type(receipt['raw_bytes']) is int and receipt['raw_bytes']==len(raw_depfile) and receipt['raw_sha256']==_sha(raw_depfile))
    _need(type(receipt['allowed_roots']) is list and receipt['allowed_roots']==[expected_sdk,expected_resource])
    rows=receipt['tokens'];_need(type(rows) is list and len(rows)==len(tokens))
    resolved=[]
    for token,row in zip(tokens,rows):
        words.raw_path(token);_keys(row,('raw','resolved'));_need(row['raw']==token)
        path=words.canonical_path(row['resolved'])
        _need(path==expected_source or words.beneath(path,expected_sdk) or words.beneath(path,expected_resource));resolved.append(path)
    paths=tuple(sorted(set(resolved)));_need(paths==expected_dependencies)
    return Result(expected_helper,expected_stage,_sha(raw_depfile),_sha(receipt_raw),len(raw_depfile),len(tokens),len(paths),paths,PENDING)

def verify(raw_depfile,receipt_raw,expected_helper,expected_stage,expected_source,expected_sdk,expected_resource,expected_dependencies):
    ok=False;value=None
    try:value=_verify(raw_depfile,receipt_raw,expected_helper,expected_stage,expected_source,expected_sdk,expected_resource,expected_dependencies);ok=True
    except Exception:pass
    if not ok:raise ResolutionRefusal('I refuse my reported dependency resolution.')
    return value
