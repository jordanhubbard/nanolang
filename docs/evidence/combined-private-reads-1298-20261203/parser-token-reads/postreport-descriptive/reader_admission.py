"""I bind reported restoration and resource records; I observe no source host."""
from dataclasses import dataclass
import hashlib
import re
import stat
import reader_roots as roots

POLICY_SHA='713d143d7b6fbb55ef66d1d05872e7bad62f79c8e0518f2a06bbb6d81f4ddd59'
SOURCE_ROOT='/Users/runner/work/nanolang/nanolang'
PRODUCT='9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3'
MAX_JSON=1024*1024
MAX_FILE=1024**3
MIN_DISK_FREE=20*1024**3
LABELS=('live','wrong-parent','nonfatal','alarm','forced','held-writer','product')
RECORD_KEYS=('path','device','inode','expected_bytes','expected_sha256','mode','complete','written_bytes','metadata')
METADATA_KEYS=('device','inode','size','links','mode','mtime_ns','ctime_ns','path','sha256')
PAGE_LABELS=('Pages free','Pages inactive','Pages speculative')

class AdmissionRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class RestorationResult:
    records:int
    reported_bytes:int
    policy_sha256:str
    intent_sha256:str
    restored_sha256:str
    reported_policy_relations_match:bool=True
    source_host_contents_checked:bool=False
    source_uid_checked:bool=False
    host_attestation_checked:bool=False
    full_preparation_semantics_checked:bool=False
    full_artifact_reference_closure_checked:bool=False
    trusted_outcome_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

@dataclass(frozen=True,slots=True)
class ResourceResult:
    documents:int
    refreshes:int
    claimed_runner_temp:str
    raw_sha256:tuple
    reported_policy_relations_match:bool=True
    resource_observation_authenticated:bool=False
    memtotal_observation_authenticated:bool=False
    free_inode_observation_checked:bool=False
    host_attestation_checked:bool=False
    full_preparation_semantics_checked:bool=False
    full_artifact_reference_closure_checked:bool=False
    trusted_outcome_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(value):
    if not value:raise _Invalid('I refuse my reported admission records.')

def _sha(raw):return hashlib.sha256(raw).hexdigest()

def _refuse():
    try:raise AdmissionRefusal('I refuse my reported admission records.') from None
    except AdmissionRefusal as error:
        error.__cause__=None;error.__context__=None
        raise

def _safe(action):
    ok=False;value=None
    try:value=action();ok=True
    except Exception:pass
    if not ok:_refuse()
    return value

def _json(raw):
    _need(type(MAX_JSON) is int and 0<MAX_JSON<=roots.MAX_JSON)
    _need(type(raw) is bytes and 0<len(raw)<=MAX_JSON)
    return roots._json(raw)

def _absolute(path):
    _need(type(path) is str and path.isascii() and 1<len(path)<=4096 and path.startswith('/') and not path.endswith('/'))
    _need(not any(ord(c)<32 or ord(c)==127 for c in path))
    _need(all(part not in ('','.','..') for part in path[1:].split('/')))

def _source_path(path,relative):
    _absolute(path);roots._path(relative);_need(path==SOURCE_ROOT+'/'+relative)

def _policy(raw):
    _need(type(raw) is bytes and 0<len(raw)<=MAX_JSON and _sha(raw)==POLICY_SHA)
    value=_json(raw)
    roots._keys(value,('kind','product','source_root','provider_run','provider_job','provider_artifact','provider_zip_bytes','provider_zip_sha256','entries'))
    _need(value['kind']=='original_provider_restoration_plan' and value['product']==PRODUCT and value['source_root']==SOURCE_ROOT)
    for key,number in [('provider_run',47308684183),('provider_job',144958147517),('provider_artifact',15830416017),('provider_zip_bytes',73993603)]:
        roots._int(value[key],1);_need(value[key]==number)
    _need(value['provider_zip_sha256']=='f2b8ca59e9a943d4f28d46808cb66af62fd2fce5ddd9ea76560ebcfd804cdca3')
    plan=value['entries'];_need(type(plan) is list and len(plan)==13);seen=set()
    for number,row in enumerate(plan):
        roots._keys(row,('path','bytes','sha256','mode'));roots._path(row['path']);roots._int(row['bytes'],1,MAX_FILE);roots._hex(row['sha256'])
        _need(row['path'] not in seen);seen.add(row['path']);roots._int(row['mode'])
        _need(row['mode']==(0o700 if number<6 else 0o600))
    _need([row['path'] for row in plan[:6]]==['bin/'+name for name in sorted(('nanoc_c','nano_virt','nano_vm','nvm2c','nanoisa','nano_aot_runtime.o'))])
    _need(plan[-1]['path']=='modules/index.json')
    return plan

def _restore(intent_raw,restored_raw,policy_raw):
    _need(type(MAX_FILE) is int and MAX_FILE>0)
    plan=_policy(policy_raw);intent=_json(intent_raw);restored=_json(restored_raw)
    roots._keys(intent,('root','complete','files','plan'))
    _need(intent['root']==SOURCE_ROOT and intent['complete'] is False and type(intent['files']) is dict and not intent['files'])
    _need(roots._same(intent['plan'],plan))
    roots._keys(restored,('kind','complete','files','source_host_identity_only','native_execution_approved'))
    _need(restored['kind']=='exclusive_restored_file_custody' and restored['complete'] is True and restored['source_host_identity_only'] is True and restored['native_execution_approved'] is False)
    records=restored['files'];roots._keys(records,(row['path'] for row in plan));identities=set()
    for expected in plan:
        name=expected['path'];row=records[name];roots._keys(row,RECORD_KEYS);_source_path(row['path'],name)
        for key in ('device','inode','expected_bytes','mode','written_bytes'):roots._int(row[key])
        _need(row['inode']>0 and row['complete'] is True and row['expected_bytes']==row['written_bytes']==expected['bytes']
              and row['expected_sha256']==expected['sha256'] and row['mode']==expected['mode'])
        metadata=row['metadata'];roots._keys(metadata,METADATA_KEYS);_source_path(metadata['path'],name)
        for key in ('device','inode','size','links','mode'):roots._int(metadata[key])
        for key in ('mtime_ns','ctime_ns'):roots._int(metadata[key],-(1<<127))
        _need((row['device'],row['inode'])==(metadata['device'],metadata['inode']))
        _need(metadata['size']==expected['bytes'] and metadata['sha256']==expected['sha256'] and metadata['links']==1
              and stat.S_ISREG(metadata['mode']) and metadata['mode']==(stat.S_IFREG|expected['mode']))
        identity=(row['device'],row['inode']);_need(identity not in identities);identities.add(identity)
    return RestorationResult(len(plan),sum(row['bytes'] for row in plan),_sha(policy_raw),_sha(intent_raw),_sha(restored_raw))

def verify_restore(intent_raw,restored_raw,policy_raw):
    return _safe(lambda:_restore(intent_raw,restored_raw,policy_raw))

def _vmstat(raw):
    _need(type(raw) is str and raw.isascii() and len(raw)<=4096 and all(ord(c)>=32 or c in ('\n','\t') for c in raw))
    # I reject every extra page-size mention, including one the frozen first-match ignores.
    _need(raw.count('page size of')==1)
    lines=raw.split('\n');_need(bool(lines))
    header=re.fullmatch(r'Mach Virtual Memory Statistics: \(page size of ([1-9][0-9]{0,38}) bytes\)',lines[0])
    _need(header is not None);page=int(header.group(1));roots._int(page,1)
    counters={}
    for line in lines[1:]:
        if line.startswith('Pages '):_need(re.fullmatch(r'Pages [^:\r\n]+:[ \t]+[0-9]{1,39}\.[ \t]*',line) is not None)
        for label in PAGE_LABELS:
            if line.startswith(label+':'):
                match=re.fullmatch(re.escape(label)+r':[ \t]+([0-9]{1,39})\.[ \t]*',line)
                _need(match is not None and label not in counters);count=int(match.group(1));roots._int(count);counters[label]=count
    _need(set(counters)==set(PAGE_LABELS))
    return page,sum(counters.values())*page

def _resource(raw,runner_temp):
    value=_json(raw);roots._keys(value,('disks','memory'));disks=value['disks']
    _need(type(disks) is list and len(disks)==3)
    for row in disks:roots._keys(row,('path','free','total'));_absolute(row['path']);roots._int(row['free']);roots._int(row['total'],1)
    temp=disks[1]['path'];_need(runner_temp is None or temp==runner_temp)
    _need([row['path'] for row in disks]==[SOURCE_ROOT,temp,'/tmp'])
    for row in disks:
        free=row['free'];total=row['total']
        _need(free<=total and free>=MIN_DISK_FREE)
        _need(free*10>=total)
        _need(free/total>=.10)
    memory=value['memory'];roots._keys(memory,('MemTotal','MemAvailable','vm_stat','page_size'))
    roots._int(memory['MemTotal'],1);roots._int(memory['MemAvailable']);roots._int(memory['page_size'],1)
    page,available=_vmstat(memory['vm_stat'])
    _need(memory['page_size']==page and memory['MemAvailable']==available)
    _need(memory['MemAvailable']*10>memory['MemTotal'])
    _need(memory['MemAvailable']/memory['MemTotal']>.10)
    return value,temp

def _resources(original_raw,normalized_raw,refreshes):
    _need(type(MIN_DISK_FREE) is int and MIN_DISK_FREE>0 and type(refreshes) is tuple and len(refreshes)==7)
    original,temp=_resource(original_raw,None);normalized,other=_resource(normalized_raw,temp)
    _need(roots._same(original,normalized))
    for raw in refreshes:_resource(raw,temp)
    return ResourceResult(9,7,temp,tuple(_sha(raw) for raw in (original_raw,normalized_raw,*refreshes)))

def verify_resources(original_raw,normalized_raw,refreshes):
    return _safe(lambda:_resources(original_raw,normalized_raw,refreshes))
