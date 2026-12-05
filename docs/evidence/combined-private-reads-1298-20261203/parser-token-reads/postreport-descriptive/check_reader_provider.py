"""I test fixed provider bytes and synthetic decoder limits; I run no native image."""
import ast
import builtins
import copy
from dataclasses import asdict,FrozenInstanceError
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
from unittest.mock import patch
import zipfile
import warnings
import zlib

BASE=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission','reader_inputs','reader_provider'):m=load(name,BASE/(name+'.py'))
t=load('provider_model_tree',BASE/'reader_tree.py');marker=json.loads((BASE/'reader-provider-inputs.json').read_bytes());ROOT=Path(marker['root'])
ZIP=(ROOT/'provider.zip').read_bytes();META=json.loads((ROOT/'metadata.json').read_bytes());JOB=json.loads((ROOT/'job.json').read_bytes());BOOT=json.loads((ROOT/'bootstrap.json').read_bytes());CATALOG=(ROOT/'catalog.json').read_bytes();POLICY=(ROOT/'restoration-policy.json').read_bytes();CAT=m._catalog(CATALOG);PLAN=m.admission._policy(POLICY)
CUST={label:json.loads((ROOT/('custody-'+label+'.json')).read_bytes()) for label in ('315','312')}
controls=[]
def body(value):return (json.dumps(value,indent=2)+'\n').encode()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def check(name,value):
    if not value:raise RuntimeError('I fail my provider reader control: '+name)
    controls.append(dict(name=name,passed=True))
def refuse(name,action,kind=None):
    error=None
    try:action()
    except Exception as caught:error=caught
    check(name+' refusal',error is not None and (kind is None or isinstance(error,kind)))
    if kind is m.ProviderRefusal:check(name+' fixed private error',error.args==('I refuse my fixed original provider data.',) and error.__cause__ is None and error.__context__ is None)
    return error

def args(label='315'):return ZIP,body(META),body(JOB),body(BOOT),body(CUST[label]),CATALOG,POLICY
ARCHIVE=m._scan_zip(ZIP)
def relation(archive=ARCHIVE,metadata=META,job=JOB,bootstrap=BOOT,custody=None,catalog=CAT,plan=PLAN):return m._relations(archive,metadata,job,bootstrap,CUST['315'] if custody is None else custody,catalog,plan)

def public_positive():
    results={}
    for label in ('315','312'):
        with patch.object(builtins,'open',side_effect=RuntimeError('I forbid named IO.')) as one,patch.object(os,'open',side_effect=RuntimeError('I forbid named IO.')) as two,patch.object(Path,'read_bytes',side_effect=RuntimeError('I forbid named IO.')) as three:
            result=m.verify(*args(label));check('kernel named IO zero '+label,one.call_count==two.call_count==three.call_count==0)
        check('original packet counts '+label,(len(result.members),result.expanded_bytes,result.reported_git_source_hashes,result.transported_git_source_files,result.bootstrap_step_logs,result.bootstrap_artifacts,result.original_images,result.original_hosts)==(1912,404080109,1394,0,17,5,6,6))
        check('original failed outcome '+label,result.original_job_conclusion=='failure')
        check('all original reported sources explicitly untransported '+label,len(result.untransported_source_paths)==1394 and result.untransported_source_paths==tuple(sorted(BOOT['sources'].keys()-{'modules/index.json'})))
        for key,value in asdict(result).items():
            if type(value) is bool:check('specific result flag '+label+key,value is (key in ('fixed_provider_data_relations_match','fixed_provider_crc_and_hash_streams_checked','provider_fingerprint_relations_checked','reported_Git_source_subset_checked')))
        check('nonempty pending authority '+label,result.semantic_obligations==m.PENDING and len(result.semantic_obligations)>0)
        error=None
        try:result.expanded_bytes=0
        except FrozenInstanceError as caught:error=caught
        check('frozen result '+label,error is not None and not hasattr(result,'__dict__'))
        results[label]=asdict(result)
    check('cross-producer member table identical',results['315']['members']==results['312']['members'] and results['315']['member_table_sha256']==results['312']['member_table_sha256']=='17f1415a2522ba23e49650d187f900124ec7a08b40cf4bc409cc66ca42465e4a')
    return results

def api_mutations():
    check('API family paired pass',m._api(META,JOB) is None)
    for key,value in (('id',1),('id',True),('expired',0),('digest','sha256:'+'0'*64),('size_in_bytes',1),('url','https://evil.invalid'),('name','other'),('created_at','2026-99-04T00:00:00Z'),('expires_at','2000-01-01T00:00:00Z')):
        bad=copy.deepcopy(META);bad[key]=value;refuse('artifact '+key+str(value),lambda bad=bad:m._api(bad,JOB))
    for key,value in (('id',1),('run_id',1),('run_attempt',True),('status','queued'),('conclusion','success'),('head_sha','0'*40),('html_url','other'),('labels',['linux']),('runner_id',0),('started_at','2026-12-05T00:00:00Z')):
        bad=copy.deepcopy(JOB);bad[key]=value;refuse('job '+key,lambda bad=bad:m._api(META,bad))
    bad=copy.deepcopy(JOB);bad['steps'][0]['number']=True;refuse('step number bool',lambda:m._api(META,bad))
    for pos in (0,15,16,19,22,23):
        for key,value in (('name','other'),('number',1),('status','queued'),('conclusion','failure'),('started_at','2000-01-01T00:00:00Z')):
            # I do not call an unchanged value a mutation.
            if JOB['steps'][pos][key]==value:continue
            bad=copy.deepcopy(JOB);bad['steps'][pos][key]=value;refuse('original job step '+str(pos)+key,lambda bad=bad:m._api(META,bad))
    for key in ('steps','conclusion','url'):
        bad=copy.deepcopy(JOB);bad.pop(key);refuse('job missing '+key,lambda bad=bad:m._api(META,bad))
    bad=copy.deepcopy(JOB);bad['steps'].append(copy.deepcopy(bad['steps'][0]));refuse('duplicate step',lambda:m._api(META,bad))
    bad=copy.deepcopy(META);bad['workflow_run']['head_sha']='0'*40;refuse('provider source SHA mismatch',lambda:m._api(bad,JOB))
    bad=copy.deepcopy(META);bad['workflow_run']['head_branch']='other';refuse('provider branch mismatch',lambda:m._api(bad,JOB))

def change_row(path,index,value):
    rows=list(ARCHIVE.rows);number=next(n for n,row in enumerate(rows) if row[0]==m.PREFIX+path);row=list(rows[number]);row[index]=value;rows[number]=tuple(row);return m._Archive(tuple(rows),dict(ARCHIVE.bodies))

def relation_mutations():
    check('relation family paired pass',relation().fixed_provider_data_relations_match)
    for key,value in (('phase','stage1'),('version',True),('root','/other'),('stage_timeout_seconds',1801),('shadow_timeout_seconds',10),('raw_stage1_stage2_equal',1)):
        bad=copy.deepcopy(BOOT);bad[key]=value;refuse('bootstrap '+key,lambda bad=bad:relation(bootstrap=bad))
    first=next(n for n in BOOT['sources'] if n!='modules/index.json')
    bad=copy.deepcopy(BOOT);bad['sources'][first]='f'*64;refuse('reported source hash vs catalog',lambda:relation(bootstrap=bad))
    bad=copy.deepcopy(BOOT);bad['sources']['not-in-catalog']=bad['sources'].pop(first);refuse('unknown noncatalog source',lambda:relation(bootstrap=bad))
    for key in ('modules/index.json',first):
        bad=copy.deepcopy(BOOT);bad['sources'].pop(key);refuse('missing reported source '+key,lambda bad=bad:relation(bootstrap=bad))
    bad=copy.deepcopy(BOOT);bad['sources']['extra']='f'*64;refuse('reported source count 1396',lambda:relation(bootstrap=bad))
    phantom=list(ARCHIVE.rows);phantom[0]=(m.PREFIX+first,0,'f'*64,b'');refuse('phantom transported Git source',lambda:relation(archive=m._Archive(tuple(phantom),ARCHIVE.bodies)))
    for path,index,value in [('modules/index.json',2,'f'*64),('bin/nanoc_c',2,'f'*64),('bin/nanoc_c',3,b'notmacho'),('bin/nanoc_c',1,1),('bin/nanoc_stage1.nvm',2,'f'*64),('.test_output/c-repair-original-gates/source-tree.txt',2,'f'*64)]:
        bad=change_row(path,index,value);refuse('retained member relation '+path+str(index),lambda bad=bad:relation(archive=bad))
    for row in PLAN[6:12]:
        bad=change_row(row['path'],3,b'notmacho');refuse('host image header '+row['path'],lambda bad=bad:relation(archive=bad))
    bad=copy.deepcopy(BOOT);key=next(iter(bad['hosts']));bad['hosts'][key]='f'*64;refuse('host report hash',lambda:relation(bootstrap=bad))
    bad=copy.deepcopy(BOOT);key=next(iter(bad['hosts']));bad['hosts']['/other/host']=bad['hosts'].pop(key);refuse('host outside original root',lambda:relation(bootstrap=bad))
    bad=copy.deepcopy(BOOT);bad['hosts'].pop(next(iter(bad['hosts'])));refuse('host count five',lambda:relation(bootstrap=bad))
    for pos in (0,8,16):
        bad=copy.deepcopy(BOOT);bad['steps'][pos]['exit_code']=True;refuse('bootstrap exit bool '+str(pos),lambda bad=bad:relation(bootstrap=bad))
        bad=copy.deepcopy(BOOT);bad['steps'][pos]['log_sha256']='f'*64;refuse('bootstrap step log hash '+str(pos),lambda bad=bad:relation(bootstrap=bad))
        bad=copy.deepcopy(BOOT);bad['steps'][pos]['elapsed_seconds']=float('inf');refuse('bootstrap nonfinite step '+str(pos),lambda bad=bad:relation(bootstrap=bad))
    for label in ('315','312'):
        for key,value in (('provider_function_source_sha256','f'*64),('provider_function_ast_sha256','f'*64),('ast_fingerprint_python_version','3.14.0')):
            bad=copy.deepcopy(CUST[label]);bad[key]=value;refuse('custody fingerprint '+label+key,lambda bad=bad:relation(custody=bad))
        bad=copy.deepcopy(CUST[label]);bad['ast_fingerprint_python_version']='3.12.3' if label=='315' else '3.15.2';refuse('cross-version wrong AST pair '+label,lambda bad=bad:relation(custody=bad))
    bad=m._Archive(ARCHIVE.rows,dict(ARCHIVE.bodies));bad.bodies['bin/nanoc_stage2.nvm']=bad.bodies['bin/nanoc_stage2.nvm']+b'bad';refuse('stage1 stage2 actual bytes',lambda:relation(archive=bad))
    for raw in (CATALOG+b'\n',b'{}'):refuse('catalog pin',lambda raw=raw:m._catalog(raw))


def authored_controls():
    source=(BASE/'reader_provider.py').read_text()
    def authored(name,needle,replacement):
        check('single authored guard '+name,source.count(needle)==1);module=types.ModuleType('provider_mutant_'+name);sys.modules[module.__name__]=module
        exec(compile(source.replace(needle,replacement),'<authored-provider-control>','exec'),module.__dict__);return module
    first=next(n for n in BOOT['sources'] if n!='modules/index.json');bad=copy.deepcopy(BOOT);bad['sources'][first]='f'*64
    changed=authored('reported_hash',"_need(digest==catalog[name]['sha256'])","_need(True)");check('disabled catalog hash exposes changed report',changed._relations(ARCHIVE,META,JOB,bad,CUST['315'],CAT,PLAN).fixed_provider_data_relations_match)
    bad=change_row('bin/nanoc_c',3,b'notmacho');changed=authored('native_header',"if row['path']!='modules/index.json':_header(retained[3])","if row['path']!='modules/index.json':pass")
    check('disabled header exposes changed native data',changed._relations(bad,META,JOB,BOOT,CUST['315'],CAT,PLAN).fixed_provider_data_relations_match)
    changed=authored('host_map',"_need(roots._same(hosts,expected_hosts))","_need(True)");bad=copy.deepcopy(BOOT);bad['hosts'].pop(next(iter(bad['hosts'])));check('disabled host map exposes omitted host report',changed._relations(ARCHIVE,META,JOB,bad,CUST['315'],CAT,PLAN).fixed_provider_data_relations_match)
    changed=authored('source_absence',"_need(name in catalog and name not in table)","_need(name in catalog)");rows=list(ARCHIVE.rows);rows[0]=(m.PREFIX+first,0,'f'*64,b'')
    check('disabled absence guard exposes phantom source',changed._relations(m._Archive(tuple(rows),ARCHIVE.bodies),META,JOB,BOOT,CUST['315'],CAT,PLAN).fixed_provider_data_relations_match)
    changed=authored('failed_job',"job['conclusion']=='failure'","job['conclusion'] in ('failure','success')");bad=copy.deepcopy(JOB);bad['conclusion']='success';check('disabled original failed gate exposes success relabel',changed._api(META,bad) is None)


def public_boundaries():
    for raw in (b'',b'PK',bytearray(ZIP),ZIP[:-1],ZIP[:-1]+bytes([ZIP[-1]^1])):
        with patch.object(m.zipfile,'ZipFile',side_effect=RuntimeError('central decoder must not run')) as decoder:
            error=refuse('public original ZIP pin',lambda raw=raw:m.verify(raw,*args()[1:]),m.ProviderRefusal);check('bad ZIP before central decode',decoder.call_count==0)
    for number,raw in ((1,b'{"id":1,"id":2}'),(2,b'{"id":NaN}'),(3,body(BOOT)+b' '),(4,b'{}'),(5,CATALOG+b'\n'),(6,POLICY+b' ')):
        values=list(args());values[number]=raw;refuse('public bad JSON or policy '+str(number),lambda values=values:m.verify(*values),m.ProviderRefusal)
    for error in (KeyboardInterrupt('private'),SystemExit(19)):
        with patch.object(m,'_pin',side_effect=error):
            caught=None
            try:m.verify(*args())
            except BaseException as raised:caught=raised
            check('interrupt identity '+type(error).__name__,caught is error)
    with patch.object(m,'_pin',side_effect=RuntimeError('private source filename')):
        error=refuse('public private error',lambda:m.verify(*args()),m.ProviderRefusal);check('secret payload absent','filename' not in str(error))
    tree=ast.parse((BASE/'reader_provider.py').read_bytes());imports={n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}|{a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names}
    check('static imports',imports=={'dataclasses','datetime','hashlib','io','math','re','struct','zipfile','reader_inputs'})
    check('no source execution or CLI',not any(isinstance(n,ast.Name) and n.id in ('exec','eval','__name__','argparse','open') or isinstance(n,ast.Attribute) and n.attr in ('argv','read_bytes') for n in ast.walk(tree)))

class Unseekable(io.BytesIO):
    def seekable(self):return False
    def seek(self,*args):raise io.UnsupportedOperation('I model an unseekable ZIP writer.')
def synthetic():
    content=b'synthetic provider DATA '+b'x'*65536;out=Unseekable()
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr(m.PREFIX+'bin/nanoc_bootstrap.json',content)
    return out.getvalue(),content

def zip_models():
    raw,content=synthetic()
    with patch.object(m,'_pin',lambda raw:None),patch.object(m,'MEMBER_COUNT',1),patch.object(m,'EXPANDED_BYTES',len(content)):
        archive=m._scan_zip(raw);check('synthetic stream separate from original acceptance',len(archive.rows)==1 and archive.rows[0][1]==len(content) and archive.bodies['bin/nanoc_bootstrap.json']==content)
        corrupt=bytearray(raw);offset=raw.index(b'PK\x01\x02');crc=struct.unpack_from('<I',raw,offset+16)[0];struct.pack_into('<I',corrupt,offset+16,crc^1)
        error=refuse('synthetic CRC refusal',lambda:m._scan_zip(bytes(corrupt)),zipfile.BadZipFile);check('specific CRC error','CRC' in str(error))
        for cap,value in (('MAX_MEMBERS',0),('MAX_MEMBER',len(content)-1),('MAX_EXPANDED',len(content)-1),('CHUNK',True)):
            with patch.object(m,cap,value):refuse('synthetic cap '+cap,lambda:m._scan_zip(raw),(m._Invalid,m.roots._Invalid))
        short=bytearray(raw);struct.pack_into('<I',short,offset+24,len(content)+1)
        with patch.object(m,'EXPANDED_BYTES',len(content)+1):
            error=refuse('synthetic short read',lambda:m._scan_zip(bytes(short)),m._Invalid)
            trace=error.__traceback__;lines=[]
            while trace:
                if trace.tb_frame.f_code.co_name=='_scan_zip':lines.append((BASE/'reader_provider.py').read_text().splitlines()[trace.tb_lineno-1].strip())
                trace=trace.tb_next
            check('short read specific count refusal','_need(count==info.file_size)' in lines)
        over=bytearray(raw);struct.pack_into('<I',over,offset+24,len(content)-1)
        with patch.object(m,'EXPANDED_BYTES',len(content)-1):
            error=refuse('synthetic overlong unadjusted CRC',lambda:m._scan_zip(bytes(over)),zipfile.BadZipFile);check('overlong specific CRC refusal','CRC' in str(error))
            # I retain the stdlib limit: compensated metadata can hide the deflate tail if the fixed pin is removed.
            struct.pack_into('<I',over,offset+16,zlib.crc32(content[:-1]));accepted=m._scan_zip(bytes(over))
            check('ZipExtFile compensated-tail limitation explicit',accepted.bodies['bin/nanoc_bootstrap.json']==content[:-1])
    with patch.object(m.zipfile,'ZipFile',side_effect=RuntimeError('decoder must not run')) as decoder:
        refuse('real pin rejects compensated synthetic archive',lambda:m.verify(bytes(over),*args()[1:]),m.ProviderRefusal);check('compensated archive refused before decoder',decoder.call_count==0)


def namespace_models():
    main=m.PREFIX+'bin/nanoc_bootstrap.json'
    def packed(pairs):
        out=Unseekable()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as stream:
                for name,value in pairs:stream.writestr(name,value)
        return out.getvalue()
    valid=[(main,b'x'),(m.PREFIX+'empty',b'')]
    with patch.object(m,'_pin',lambda raw:None),patch.object(m,'MEMBER_COUNT',2),patch.object(m,'EXPANDED_BYTES',1),patch.object(m,'MAX_MEMBERS',2):
        check('synthetic exact member cap and empty file',len(m._scan_zip(packed(valid)).rows)==2)
        with patch.object(m,'MAX_MEMBERS',1):refuse('synthetic one over member cap',lambda:m._scan_zip(packed(valid)),m._Invalid)
    groups=[[(main,b'x'),(other,b'')] for other in ('other/file','/'+m.PREFIX+'extra',m.PREFIX+'./extra',m.PREFIX+'bin/../extra',m.PREFIX+'.owned-capture-bad',m.PREFIX+'bad\\name',m.PREFIX+'dir/',m.PREFIX+'unicode-\u03bb')]
    groups += [[(main,b'x'),(main,b'')],[(main,b'x'),(m.PREFIX+'Case',b''),(m.PREFIX+'case',b'')],[(main,b'x'),(m.PREFIX+'parent',b''),(m.PREFIX+'parent/child',b'')]]
    for number,pairs in enumerate(groups):
        with patch.object(m,'_pin',lambda raw:None),patch.object(m,'MEMBER_COUNT',len(pairs)),patch.object(m,'EXPANDED_BYTES',sum(len(v) for _,v in pairs)):
            refuse('synthetic namespace '+str(number),lambda pairs=pairs:m._scan_zip(packed(pairs)))
    raw,content=synthetic();offset=raw.index(b'PK\x01\x02')
    for name,position,value in (('encrypted',8,9),('wrong-compression',10,0)):
        changed=bytearray(raw);struct.pack_into('<H',changed,offset+position,value)
        with patch.object(m,'_pin',lambda raw:None),patch.object(m,'MEMBER_COUNT',1),patch.object(m,'EXPANDED_BYTES',len(content)):
            refuse('synthetic central '+name,lambda changed=changed:m._scan_zip(bytes(changed)),m._Invalid)

def fd_models(expected):
    with t.Tree(str(ROOT)) as owner:
        index=owner.index();z=owner.read('provider.zip',m.ZIP_BYTES);metadata=owner.read('metadata.json',1024**2);job=owner.read('job.json',1024**2);bootstrap=owner.read('bootstrap.json',16*1024**2);catalog=owner.read('catalog.json',2*1024**2);policy=owner.read('restoration-policy.json',1024**2)
        actual={label:asdict(m.verify(z,metadata,job,bootstrap,owner.read('custody-'+label+'.json',1024**2),catalog,policy)) for label in ('315','312')};owner.verify()
    check('actual Tree closed before publication',owner._closed and owner._root_fd is None and actual==expected)
    for fault in ('late-mutation','failed-close'):
        with tempfile.TemporaryDirectory(prefix='provider-reader-',dir='/dev/shm') as directory:
            root=Path(directory)/'reader';root.mkdir(mode=0o700);path=root/'packet';path.write_bytes(b'original');path.chmod(0o600);published=[];real_close=t.os.close;real_enter=t.Tree.__enter__;fds=[]
            def action():
                with t.Tree(str(root)) as store:
                    store.index();store.read('packet',8)
                    if fault=='late-mutation':path.write_bytes(b'modified')
                    store.verify()
                published.append(True)
            if fault=='failed-close':
                def enter(instance):value=real_enter(instance);fds.append(instance._root_fd);return value
                def close(fd):
                    if fds and fd==fds[0]:real_close(fd);raise RuntimeError('I fail model close.')
                    return real_close(fd)
                with patch.object(t.Tree,'__enter__',enter),patch.object(t.os,'close',close):refuse('FD '+fault,action,t.TreeRefusal)
            else:refuse('FD '+fault,action,t.TreeRefusal)
            check('no outside result '+fault,not published)

results=public_positive();api_mutations();relation_mutations();authored_controls();public_boundaries();zip_models();namespace_models();fd_models(results)
print(json.dumps(dict(kind='fixed_original_provider_source_data_controls',count=len(controls),controls=controls,results=results,actual_provider_binding_models_used=True,synthetic_ZIP_controls_are_not_original_acceptance=True,API_origin_authenticated=False,native_product_or_helper_execution=False,independent_full_reader_checked=False,release_accepted=False),sort_keys=True))
