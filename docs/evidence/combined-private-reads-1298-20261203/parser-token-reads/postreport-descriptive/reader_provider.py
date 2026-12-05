"""I validate my fixed original provider data; I authenticate no host or launch."""
from dataclasses import dataclass
from datetime import datetime
import hashlib
import io
import math
import re
import struct
import zipfile
import reader_inputs as inputs

roots=inputs.roots
admission=inputs.admission
PREFIX='nanolang/nanolang/'
PRODUCT=admission.PRODUCT
ROOT=admission.SOURCE_ROOT
RUN=47308684183
JOB=144958147517
ARTIFACT=15830416017
ZIP_BYTES=73993603
ZIP_SHA='f2b8ca59e9a943d4f28d46808cb66af62fd2fce5ddd9ea76560ebcfd804cdca3'
CATALOG_SHA='32d5042253e52b271429289bf7c4cf87cb3e68d567fa7d011edb05c0daefc02a'
FUNCTION_SOURCE_SHA='87787d06b737bec5d52b62fa5ce27b4708c56f1e6e2ce7b637855788b1e391b5'
PRODUCERS={'3.12.3':'1c24cec60a91c2cbac450755e0ccb53a4d235078186393b01cd0d8435b8dbd6c','3.15.2':'5eb41efc2501c41378ce09cd986d2ff57a9beab8836f15c34c23a2bf4f7eb57b'}
MAX_MEMBERS=2048
MAX_MEMBER=128*1024**2
MAX_EXPANDED=512*1024**2
CHUNK=65536
MEMBER_COUNT=1912
EXPANDED_BYTES=404080109
STEP_LABELS=('seed','seed-verify','stage1','stage1-verify','stage1-translate','stage1-native','stage1-hello-compile','stage1-hello-execute','stage2','stage2-verify','stage2-translate','stage2-native','stage2-hello-compile','stage2-hello-execute','seed-final-verify','stage1-final-verify','stage2-final-verify')
ARTIFACT_NAMES=('nanoc_seed.nvm','nanoc_stage1.nvm','nanoc_stage1','nanoc_stage2.nvm','nanoc_stage2')
TOOL_NAMES=('nano_virt','nano_vm','nanoisa','nvm2c','nano_aot_runtime.o')
JOB_STEPS=((1, 'Set up job', 'completed', 'success'), (2, 'Require a hosted worker before provisioning', 'completed', 'success'), (3, 'Run actions/checkout@v4', 'completed', 'skipped'), (4, 'Check out Darwin product and original test inputs', 'completed', 'success'), (5, 'Require storage headroom', 'completed', 'success'), (6, 'Install Linux dependencies', 'completed', 'skipped'), (7, 'Install Darwin dependencies', 'completed', 'success'), (8, 'Select the pinned Darwin compiler and SDK', 'completed', 'success'), (9, 'Install Python dependencies', 'completed', 'success'), (10, 'Select the existing verified Linux capture assembler', 'completed', 'skipped'), (11, 'Record source and tool identities', 'completed', 'success'), (12, 'Build fresh production tools', 'completed', 'success'), (13, 'Check managed STRING publication and exact alias retention', 'completed', 'success'), (14, 'Execute my array repair regression', 'completed', 'skipped'), (15, 'Execute the complete original cache and worker gates', 'completed', 'skipped'), (16, 'Execute the original bootstrap with its default limits', 'completed', 'success'), (17, 'Execute the original native compiler and emitter suites', 'completed', 'failure'), (18, 'Check compiler line boundaries and native length work', 'completed', 'skipped'), (19, 'Localize a refused emitter setup at unchanged limits', 'completed', 'success'), (20, 'Verify source and selected tool guards', 'completed', 'success'), (21, 'Print retained bootstrap failure logs', 'completed', 'success'), (22, 'Retain terminal logs, products and actual host closures', 'completed', 'success'), (44, 'Post Check out Darwin product and original test inputs', 'completed', 'success'), (45, 'Complete job', 'completed', 'success'))
PENDING=('API_origin_and_reported_clock_authentication','complete_original_Git_tree_and_5465_source_composition','full_executable_validation_and_native_tool_SDK_guards','future_controller_Python_policy_selection_before_product','generic_outer_artifact_ZIP_transport','observer_package_and_raw_controls_product_semantics','trusted_outer_launch_outcome_and_full_reader')

class ProviderRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class _Archive:
    rows:tuple
    bodies:dict

@dataclass(frozen=True,slots=True)
class Result:
    members:tuple
    member_table_sha256:str
    expanded_bytes:int
    reported_git_source_hashes:int
    transported_git_source_files:int
    untransported_source_paths:tuple
    bootstrap_step_logs:int
    bootstrap_artifacts:int
    original_images:int
    original_hosts:int
    producer_python_version:str
    original_job_conclusion:str
    semantic_obligations:tuple
    fixed_provider_data_relations_match:bool=True
    fixed_provider_crc_and_hash_streams_checked:bool=True
    provider_fingerprint_relations_checked:bool=True
    reported_Git_source_subset_checked:bool=True
    source_content_transport_checked:bool=False
    provider_API_origin_authenticated:bool=False
    reported_clock_authenticated:bool=False
    complete_original_source_transport_checked:bool=False
    full_executable_validation_checked:bool=False
    outer_artifact_ZIP_transport_checked:bool=False
    trusted_outcome_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(value):
    if not value:raise _Invalid('I refuse my fixed original provider data.')

def _sha(raw):return hashlib.sha256(raw).hexdigest()

def _pin(raw):
    _need(type(raw) is bytes and len(raw)==ZIP_BYTES and _sha(raw)==ZIP_SHA)

def _stamp(value):
    _need(type(value) is str and re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z',value) is not None)
    return datetime.strptime(value,'%Y-%m-%dT%H:%M:%SZ')

def _api(metadata,job):
    roots._keys(metadata,('id','node_id','name','size_in_bytes','url','archive_download_url','expired','digest','created_at','updated_at','expires_at','workflow_run'))
    roots._int(metadata['id'],1);roots._int(metadata['size_in_bytes'],1)
    _need(metadata['id']==ARTIFACT and metadata['size_in_bytes']==ZIP_BYTES and metadata['digest']=='sha256:'+ZIP_SHA and metadata['expired'] is False)
    _need(metadata['name']=='c-repair-original-xcode-27-bootstrap-'+PRODUCT)
    api='https://api.github.com/repos/jordanhubbard/nanolang/actions/'
    _need(metadata['url']==api+'artifacts/'+str(ARTIFACT) and metadata['archive_download_url']==api+'artifacts/'+str(ARTIFACT)+'/zip')
    workflow=metadata['workflow_run'];roots._keys(workflow,('id','repository_id','head_repository_id','head_branch','head_sha'))
    for key in ('id','repository_id','head_repository_id'):roots._int(workflow[key],1)
    _need(workflow['id']==RUN and workflow['repository_id']==workflow['head_repository_id']==1066847926 and workflow['head_sha']==PRODUCT)
    roots._keys(job,('id','run_id','workflow_name','head_branch','run_url','run_attempt','node_id','head_sha','url','html_url','status','conclusion','created_at','started_at','completed_at','name','steps','check_run_url','labels','runner_id','runner_name','runner_group_id','runner_group_name'))
    for key in ('id','run_id','run_attempt','runner_id','runner_group_id'):roots._int(job[key])
    _need(job['id']==JOB and job['run_id']==RUN and job['run_attempt']==1 and job['runner_id']>0)
    _need(job['head_sha']==PRODUCT and job['status']=='completed' and job['conclusion']=='failure')
    _need(job['workflow_name']=='C repair original qualification' and job['name']=='C repair original gates (xcode-27, bootstrap)' and job['labels']==['xcode-27'])
    _need(job['head_branch']==workflow['head_branch'])
    for value in (workflow['head_branch'],metadata['node_id'],job['node_id'],job['runner_name'],job['runner_group_name']):inputs._text(value)
    _need(job['run_url']==api+'runs/'+str(RUN) and job['url']==api+'jobs/'+str(JOB) and job['check_run_url']=='https://api.github.com/repos/jordanhubbard/nanolang/check-runs/'+str(JOB))
    _need(job['html_url']=='https://github.com/jordanhubbard/nanolang/actions/runs/'+str(RUN)+'/job/'+str(JOB))
    created,start,end=(_stamp(job[k]) for k in ('created_at','started_at','completed_at'));_need(created<=start<=end)
    made,updated,expires=(_stamp(metadata[k]) for k in ('created_at','updated_at','expires_at'));_need(start<=made<=updated<=end and made<expires)
    steps=job['steps'];_need(type(steps) is list and len(steps)==len(JOB_STEPS));last=0
    for row,expected in zip(steps,JOB_STEPS):
        roots._keys(row,('name','status','conclusion','number','started_at','completed_at'));roots._int(row['number'],1)
        _need((row['number'],row['name'],row['status'],row['conclusion'])==expected and row['number']>last);last=row['number']
        before,after=_stamp(row['started_at']),_stamp(row['completed_at']);_need(start<=before<=after<=end)

def _catalog(raw):
    _need(type(raw) is bytes and _sha(raw)==CATALOG_SHA)
    value=roots.source._json(raw);roots._keys(value,('kind','product','tree','sources'))
    _need(value['kind']=='original_product_non_evidence_source_catalog' and value['product']==PRODUCT and value['tree']=='b1c806d7b08aae74c908de94859d82bcddac6c2e')
    roots.source._records(value['sources'],modes=True);return value['sources']

def _scan_zip(raw):
    _pin(raw)
    for cap in (MAX_MEMBERS,MAX_MEMBER,MAX_EXPANDED,CHUNK):_need(type(cap) is int and cap>0)
    bodies={};rows=[];read_total=0
    selected={'bin/nanoc_bootstrap.json','.test_output/c-repair-original-gates/images-before.json','.test_output/c-repair-original-gates/images-after.json','.test_output/c-repair-original-gates/revision.txt','bin/nanoc_stage1.nvm','bin/nanoc_stage2.nvm'}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos=archive.infolist();_need(0<len(infos)<=MAX_MEMBERS and len(infos)==MEMBER_COUNT)
        declared=0
        for info in infos:
            name=info.filename;_need(type(name) is str and name==info.orig_filename and name.startswith(PREFIX) and not info.is_dir())
            roots._path(name);_need(info.flag_bits==8 and info.compress_type==zipfile.ZIP_DEFLATED)
            roots._int(info.file_size,0,MAX_MEMBER);declared+=info.file_size;_need(declared<=MAX_EXPANDED)
        roots._index(tuple((info.filename,info.file_size,'0'*64) for info in infos));_need(declared==EXPANDED_BYTES)
        _need(sum(info.filename.endswith('/bin/nanoc_bootstrap.json') for info in infos)==1)
        for info in infos:
            relative=info.filename[len(PREFIX):];digest=hashlib.sha256()
            count=0;head=b'';chunks=[] if relative in selected else None
            with archive.open(info,'r') as stream:
                while True:
                    chunk=stream.read(CHUNK)
                    _need(type(chunk) is bytes and len(chunk)<=CHUNK)
                    if not chunk:break
                    count+=len(chunk);read_total+=len(chunk);_need(count<=info.file_size and count<=MAX_MEMBER and read_total<=MAX_EXPANDED)
                    digest.update(chunk)
                    if len(head)<8:head=(head+chunk)[:8]
                    if chunks is not None:chunks.append(chunk)
            # ZipExtFile stops at declared size. CRC, fixed archive/member hashes and exact totals supply the other bounds.
            _need(count==info.file_size)
            rows.append((info.filename,count,digest.hexdigest(),head))
            if chunks is not None:bodies[relative]=b''.join(chunks)
    _need(read_total==declared==EXPANDED_BYTES)
    return _Archive(tuple(sorted(rows)),bodies)

def _header(raw):_need(type(raw) is bytes and len(raw)==8 and raw[:4]==bytes.fromhex('cffaedfe') and struct.unpack_from('<I',raw,4)[0]==0x0100000c)

def _relations(archive,metadata,job,bootstrap,custody,catalog,plan):
    _api(metadata,job)
    table={row[0][len(PREFIX):]:row for row in archive.rows}
    def member(path,size=None,digest=None):
        _need(path in table);row=table[path]
        _need(size is None or row[1]==size);_need(digest is None or row[2]==digest);return row
    roots._keys(bootstrap,('version','phase','work','root','sources','module_build_cache','tools','compiler','cflags','ldflags','artifacts','steps','stage_timeout_seconds','shadow_timeout_seconds','hosts','raw_stage1_stage2_equal'))
    _need(type(bootstrap['version']) is int and bootstrap['version']==2 and bootstrap['phase']=='stage2' and bootstrap['root']==ROOT and bootstrap['raw_stage1_stage2_equal'] is True)
    _need(type(bootstrap['stage_timeout_seconds']) is int and bootstrap['stage_timeout_seconds']==1800 and type(bootstrap['shadow_timeout_seconds']) is int and bootstrap['shadow_timeout_seconds']==30)
    inputs._absolute(bootstrap['work']);_need(bootstrap['work'].startswith(ROOT+'/obj/bootstrap-nanoisa/run-') and bootstrap['module_build_cache']==ROOT+'/obj/module_cache')
    member('bin/nanoc_bootstrap.json',inputs.BOOTSTRAP_BYTES,inputs.BOOTSTRAP_SHA)
    sources=bootstrap['sources'];_need(type(sources) is dict and len(sources)==1395 and 'modules/index.json' in sources)
    git_count=0
    for name,digest in sources.items():
        roots.source._name(name);roots._hex(digest)
        if name!='modules/index.json':
            _need(name in catalog and name not in table)
            _need(digest==catalog[name]['sha256']);git_count+=1
        else:member(name,digest=digest)
    _need(git_count==1394)
    images=inputs._json(archive.bodies['.test_output/c-repair-original-gates/images-before.json'],1024**2)
    after=inputs._json(archive.bodies['.test_output/c-repair-original-gates/images-after.json'],1024**2);_need(roots._same(images,after));roots._keys(images,(row['path'][4:] for row in plan[:6]))
    for row in plan:
        retained=member(row['path'],row['bytes'],row['sha256'])
        if row['path']!='modules/index.json':_header(retained[3])
    for row in plan[:6]:_need(images[row['path'][4:]]==row['sha256'])
    hosts=bootstrap['hosts'];expected_hosts={ROOT+'/'+row['path']:row['sha256'] for row in plan[6:12]};_need(roots._same(hosts,expected_hosts))
    for path in hosts:
        inputs._absolute(path);relative=path[len(ROOT)+1:];roots._path(relative);_need(path==ROOT+'/'+relative)
        member(relative,digest=hosts[path])
    _need(sources['modules/index.json']==plan[-1]['sha256'])
    member('.test_output/c-repair-original-gates/source-tree.txt',inputs.TREE_BYTES,inputs.TREE_SHA)
    _need(archive.bodies['.test_output/c-repair-original-gates/revision.txt']==PRODUCT.encode()+b'\n')
    roots._keys(bootstrap['tools'],TOOL_NAMES)
    for name,digest in bootstrap['tools'].items():roots._hex(digest);_need(images[name]==digest);member('bin/'+name,digest=digest)
    artifacts=bootstrap['artifacts'];roots._keys(artifacts,ARTIFACT_NAMES)
    for name,digest in artifacts.items():roots._hex(digest);member('bin/'+name,digest=digest)
    _need(archive.bodies['bin/nanoc_stage1.nvm']==archive.bodies['bin/nanoc_stage2.nvm'] and artifacts['nanoc_stage1.nvm']==artifacts['nanoc_stage2.nvm'])
    steps=bootstrap['steps'];_need(type(steps) is list and len(steps)==17)
    for row,label in zip(steps,STEP_LABELS):
        roots._keys(row,('label','argv','log','exit_code','elapsed_seconds','log_sha256'))
        _need(row['label']==label and type(row['exit_code']) is int and row['exit_code']==0 and type(row['elapsed_seconds']) in (int,float) and math.isfinite(row['elapsed_seconds']) and row['elapsed_seconds']>=0)
        argv=row['argv'];_need(type(argv) is list and 1<=len(argv)<=64)
        for argument in argv:inputs._text(argument)
        inputs._absolute(row['log']);_need(row['log'].startswith(bootstrap['work']+'/'));roots._hex(row['log_sha256'])
        member(row['log'][len(ROOT)+1:],digest=row['log_sha256'])
    version=custody['ast_fingerprint_python_version'];_need(version in PRODUCERS and custody['provider_function_ast_sha256']==PRODUCERS[version] and custody['provider_function_source_sha256']==FUNCTION_SOURCE_SHA)
    members=tuple(row[:3] for row in archive.rows);encoded=(inputs.json.dumps(members,separators=(',',':'))+'\n').encode()
    return Result(members,_sha(encoded),sum(row[1] for row in archive.rows),git_count,0,tuple(sorted(name for name in sources if name!='modules/index.json')),17,5,6,6,version,job['conclusion'],PENDING)

def _verify(zip_raw,metadata_raw,job_raw,bootstrap_raw,custody_raw,catalog_raw,policy_raw):
    _pin(zip_raw)
    metadata=inputs._json(metadata_raw,1024**2);job=inputs._json(job_raw,1024**2)
    bootstrap=inputs._json(bootstrap_raw,16*1024**2,pinned_bootstrap=True);_need(bootstrap_raw==inputs._encode(bootstrap))
    custody=inputs._json(custody_raw,1024**2);plan=admission._policy(policy_raw);inputs._custody(custody,admission._json(policy_raw));catalog=_catalog(catalog_raw)
    archive=_scan_zip(zip_raw)
    _need(archive.bodies['bin/nanoc_bootstrap.json']==bootstrap_raw)
    return _relations(archive,metadata,job,bootstrap,custody,catalog,plan)

def verify(zip_raw,metadata_raw,job_raw,bootstrap_raw,custody_raw,catalog_raw,restoration_policy_raw):
    ok=False;result=None
    try:result=_verify(zip_raw,metadata_raw,job_raw,bootstrap_raw,custody_raw,catalog_raw,restoration_policy_raw);ok=True
    except Exception:pass
    if not ok:
        try:raise ProviderRefusal('I refuse my fixed original provider data.') from None
        except ProviderRefusal as error:
            error.__cause__=None;error.__context__=None
            raise
    return result
