"""I bind reported dependency receipts to one prepared value and inventory."""
from dataclasses import dataclass,fields
import hashlib
import json
import reader_inputs as inputs
import reader_dependency_resolution as resolution

PAIRS=tuple((helper,stage) for helper in ('query_identity','owned_fixture','owned_held_writer') for stage in ('preprocess','compile'))
PENDING=('source_host_alias_and_snapshot_continuity_authentication','original_caller_publication_and_outcome_custody','raw_helper_owner_stream_command_tool_SDK_resource_and_image_semantics','trusted_package_full_reader_main_native_and_release')
class HelperResolutionRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class Result:
    prepared_sha256:str
    inventory_sha256:str
    references:tuple
    validated_resolution_paths:tuple
    resolutions:tuple
    documents:int
    raw_tokens:int
    semantic_obligations:tuple
    reported_relations_match:bool=True
    source_host_authenticated:bool=False
    alias_resolution_authenticated:bool=False
    publication_caller_outcome_checked:bool=False
    command_tool_SDK_resource_images_authenticated:bool=False
    full_preparation_semantics_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(ok):
    if not ok:raise _Invalid('I refuse my helper resolution caller correspondence.')
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _inventory(index):return _sha(json.dumps(tuple(sorted(index)),sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode())
def _typed(value,kind,true_names):
    _need(type(value) is kind)
    for field in fields(kind):
        if field.type is bool:_need(type(getattr(value,field.name)) is bool and getattr(value,field.name) is (field.name in true_names))
    return value

def _verify(prepared_raw,documents,index_entries,policy_raw,intent_raw,resource_raw,helper_resolution_inputs):
    _need(type(helper_resolution_inputs) is tuple and len(helper_resolution_inputs)==6)
    for pair,(helper,stage) in zip(helper_resolution_inputs,PAIRS):
        _need(type(pair) is tuple and len(pair)==3 and type(pair[0]) is str and pair[0]==helper+':'+stage)
        _need(type(pair[1]) is bytes and 0<len(pair[1])<=resolution.words.MAX_RAW)
        _need(type(pair[2]) is bytes and 0<len(pair[2])<=resolution.MAX_JSON)
    admitted=_typed(inputs.verify(prepared_raw,documents,index_entries,policy_raw,intent_raw,resource_raw),inputs.Result,('reported_copy_relations_match',))
    prepared=inputs._json(prepared_raw,inputs.MAX_PREPARED);index=inputs.roots._index(index_entries)
    refs=[];results=[];paths=[]
    def bind(role,path,raw):
        digest=_sha(raw);_need(index.get(path)==(len(raw),digest));refs.append(inputs.roots.Reference(role,path,len(raw),digest))
    for pair,(helper,stage) in zip(helper_resolution_inputs,PAIRS):
        _,raw,receipt=pair;row=prepared['helpers'][helper]
        folder='held-helper' if helper=='owned_held_writer' else 'helpers';suffix='before' if stage=='preprocess' else 'after'
        base='fixed-preparation/'+folder+'/'+helper+'.'+suffix
        bind(stage+'_dep_sha256:'+helper,base+'.d',raw);bind('dependency_resolution:'+helper+':'+stage,base+'.resolution.json',receipt)
        ref=row['dependency_resolution'][stage]
        _need(row[stage+'_dep_sha256']==_sha(raw) and (ref['bytes'],ref['sha256'])==(len(receipt),_sha(receipt)))
        result=_typed(resolution.verify(raw,receipt,helper,stage,row['source']['path'],prepared['tools']['record']['sdk_resolved'],row['compiler_resource_root'],tuple(sorted(row['dependencies']))),resolution.Result,('reported_token_path_relations_match',))
        _need((result.helper,result.stage,result.raw_sha256,result.receipt_sha256)==(helper,stage,_sha(raw),_sha(receipt)))
        results.append(result);paths.append(base+'.resolution.json')
    _need(admitted.prepared_sha256==_sha(prepared_raw) and admitted.dependency_resolution_documents==6 and admitted.dependency_resolution_paths==tuple(sorted(paths)))
    return Result(_sha(prepared_raw),_inventory(index_entries),tuple(refs),tuple(sorted(paths)),tuple(results),len(results),sum(row.raw_tokens for row in results),PENDING)

def verify(prepared_raw,documents,index_entries,restoration_policy_raw,restore_intent_raw,original_resource_raw,helper_resolution_inputs):
    ok=False;result=None
    try:result=_verify(prepared_raw,documents,index_entries,restoration_policy_raw,restore_intent_raw,original_resource_raw,helper_resolution_inputs);ok=True
    except Exception:pass
    if not ok:raise HelperResolutionRefusal('I refuse my helper resolution caller correspondence.')
    return result
