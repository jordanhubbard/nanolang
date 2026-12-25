#!/usr/bin/env python3
"""I verify retained checker observations without executing native products."""
import argparse,gzip,hashlib,io,json,os,re,shlex,stat,subprocess,zipfile,zlib
from pathlib import Path,PurePosixPath
if not __debug__:raise SystemExit('I refuse optimized Python verification.')
def native_image(raw):
 assert len(raw)>=64 and raw[:6]==b'\x7fELF\x02\x01'
 assert int.from_bytes(raw[16:18],'little') in (2,3) and int.from_bytes(raw[18:20],'little')==183
 assert int.from_bytes(raw[52:54],'little')==64
 entry=int.from_bytes(raw[24:32],'little');offset=int.from_bytes(raw[32:40],'little')
 width=int.from_bytes(raw[54:56],'little');count=int.from_bytes(raw[56:58],'little')
 assert width==56 and count>0 and offset+count*width<=len(raw)
 executable_entry=False
 for i in range(count):
  p=raw[offset+i*width:offset+(i+1)*width]
  if int.from_bytes(p[:4],'little')!=1:continue
  flags=int.from_bytes(p[4:8],'little')
  fileoff,address,filesz,memsz=(int.from_bytes(p[a:a+8],'little') for a in (8,16,32,40))
  assert fileoff+filesz<=len(raw) and filesz<=memsz
  if flags&1 and address<=entry<address+filesz:executable_entry=True
 assert executable_entry
 section_offset=int.from_bytes(raw[40:48],'little');section_width=int.from_bytes(raw[58:60],'little');sections=int.from_bytes(raw[60:62],'little')
 if sections:assert section_width==64 and section_offset+sections*section_width<=len(raw)
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo',type=Path,required=True);args=parser.parse_args()
ROOT=Path(__file__).resolve().parent
sha=lambda raw:hashlib.sha256(raw).hexdigest()
raw=(ROOT/'manifest.json').read_bytes();assert sha(raw)=='8351270980b064b0e7c14c46b7da066b1bd503bab0e707e4b16b750c408414c8'
m=json.loads(raw);assert m['schema']==2 and m['issue']==1267 and m['run']==46360490066 and m['job']==141654315145 and m['artifact']==15350516017
assert m['product']=='5682123ece687f19f17925b432167e678f3f217f' and m['observer']=='32b052d79093a7a9670df4909edb3e756bda0436'
assert all(m[k] is False for k in ('whole_release','whole_platform_matrix','whole_sanitizer'))
checkpoint=(ROOT/'checkpoint-manifest.json').read_bytes();assert sha(checkpoint)==m['checkpoint_manifest_sha256']=='74a855bd72c145d5c7ee185591930f9846c8b34a577e39ba44fe10e8a29cfe68'
checkpoint=json.loads(checkpoint);assert not checkpoint['component_acceptance_complete'] and not checkpoint['whole_release']
files={}
for table in [checkpoint['files'],m['files']]:
 for name,row in table.items():
  path=PurePosixPath(name);assert not path.is_absolute() and '..' not in path.parts
  key=row['object'];assert re.fullmatch('[a-f0-9]{64}',key)
  packed=(ROOT/'objects'/(key+'.gz')).read_bytes();assert sha(packed)==key and len(packed)==row['gzip_bytes']
  data=gzip.decompress(packed);assert sha(data)==row['sha256'] and len(data)==row['bytes'];assert name not in files;files[name]=data
parts=[]
for row in m['zip_parts']:
 path=PurePosixPath(row['name']);assert not path.is_absolute() and '..' not in path.parts
 raw=(ROOT/row['name']).read_bytes();assert sha(raw)==row['sha256'] and len(raw)==row['bytes'];parts.append(raw)
raw=b''.join(parts);assert len(raw)==m['zip_bytes'] and sha(raw)==m['zip_sha256']
with zipfile.ZipFile(io.BytesIO(raw)) as archive:
 names=archive.namelist();assert len(names)==len(set(names)) and set(names)==set(m['members'])
 for entry in archive.infolist():
  name=entry.filename;path=PurePosixPath(name)
  assert not path.is_absolute() and '..' not in path.parts and '\\' not in name and ':' not in name
  assert stat.S_IFMT(entry.external_attr>>16) in (0,stat.S_IFREG,stat.S_IFDIR)
  data=archive.read(entry);assert dict(bytes=len(data),sha256=sha(data),crc32=zlib.crc32(data))==m['members'][name]
  assert len(data)==entry.file_size and zlib.crc32(data)==entry.CRC
  key=name.removeprefix('evidence/');assert key not in files;files[key]=data
files['current-products/nanoc_c']=files['complete-cohort/current-products/nanoc_c']
load=lambda n:json.loads(files[n])
text=lambda n:files[n].decode()
expected=[('legal-name',False,True),('legal-name',True,True),('orphan-shadow',False,False),('orphan-shadow',True,False),('reserved-with-shadow',False,False),('reserved-without-shadow',False,False)]
methods=['test_legal_renamed_function_executes','test_reserved_declaration_with_and_without_shadow']
def cases(t):
 rows=[json.loads(line) for line in t.splitlines() if line.startswith('{"case":') and '"accepted":' in line]
 assert [(r['case'],r['module'],r['accepted']) for r in rows]==expected

def cli(t):
 for method in methods:assert t.count(f'{method} (tests.test_checker_rejected_declarations.RejectedDeclarations.{method}) ... ok')==1
 summary=re.search(r'^Ran (\d+) tests in ([0-9.]+)s\n\n([^\n]+)',t,re.M)
 assert summary and summary[1]=='2' and summary[3]=='OK'
q=load('complete-cohort/result.json');assert q['passed'] and not q['whole_release'] and q['product_revision']==m['product']
base=['make','-f','Makefile.gnu','-j1','CC=/usr/bin/cc']
normal=load('complete-cohort/normal/result.json');san=load('complete-cohort/sanitized/result.json')
prereq=load('complete-cohort/prerequisites/result.json')
assert q['commands']==[prereq,normal,san]
assert normal['argv']==base+['test-checker-rejected-declarations','test-checker-rejected-declaration-cli','test-checker-owned-contexts','test-eval-builtin-resolution','test-env-string-binding-hint','test-env-symbol-index','test-eval','test-env-scoping']
flags='-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
assert san['argv'][:5]==base and san['argv'][7:]==['CFLAGS='+flags,'LDFLAGS=-lm -fsanitize=address,undefined','test-checker-rejected-declarations','test-checker-owned-contexts']
assert san['argv'][5].startswith('OBJ_DIR=') and san['argv'][5].endswith('/complete-cohort/sanitized-obj')
assert san['argv'][6].startswith('COMPILER_INPUT_ARCHIVE=') and san['argv'][6].endswith('/complete-cohort/sanitized-inputs.a')
assert san['environment']['ASAN_OPTIONS']=='detect_leaks=1'
before=load('complete-cohort/source-before.json');assert len(before)==q['source_guard_count']
assert prereq['argv']==base+['bin/nanoc_c']
for phase,record,limit in [('prerequisites',prereq,600),('normal',normal,900),('sanitized',san,600)]:
 assert record['exit']==0 and record['failure'] is None and record['deadline_seconds']==limit
 assert record['seconds']<limit and record['guards_match'] and record['compiler_before']==record['compiler_after']
 assert load(f'complete-cohort/{phase}/source-after.json')==before
 if phase!='prerequisites':cases(text(f'complete-cohort/{phase}/stdout'))
cli(text('complete-cohort/normal/stderr'))
assert load('complete-cohort/products-before.json')==load('complete-cohort/products-after.json')
assert load('complete-cohort/products-before.json')['bin/nanoc_c']==sha(files['current-products/nanoc_c'])
assert not files['complete-cohort/product-status-before.txt']
head_blobs=load('complete-cohort/materialized-head-blobs.json');assert set(head_blobs)==set(before) and all(head_blobs[n]['sha256']==d for n,d in before.items())
assert not load('complete-cohort/compiler-source-diff.json')['diff_names']
git_env=dict(os.environ,GIT_NO_LAZY_FETCH='1')
run=lambda argv:subprocess.check_output(['git','-C',str(args.repo),*argv],env=git_env)
top=run(['ls-tree','--name-only',m['product']]).decode().splitlines()
listing=run(['ls-tree','-r','-z',m['product'],'--',*[n for n in top if n!='docs']]);entries={}
for line in listing.split(b'\0'):
 if line:
  header,name=line.split(b'\t',1);mode,kind,oid=header.decode().split();entries[name.decode()]=(kind,oid)
requests=[]
for name,row in head_blobs.items():
 assert entries[name]==('blob',row['git_blob']);requests.append(row['git_blob'])
result=subprocess.run(['git','-C',str(args.repo),'cat-file','--batch'],input=('\n'.join(requests)+'\n').encode(),capture_output=True,check=True,env=git_env).stdout
position=0
for name,row in head_blobs.items():
 end=result.index(b'\n',position);oid,kind,size=result[position:end].decode().split();size=int(size)
 data=result[end+1:end+1+size];position=end+size+2
 assert kind=='blob' and oid==row['git_blob'] and sha(data)==before[name]
 assert hashlib.sha1(b'blob '+str(size).encode()+b'\0'+data).hexdigest()==oid
assert position==len(result)
assert not run(['diff','--name-only','4e0d06879c',m['product'],'--','src','src_nano','std','stdlib','modules'])
assert load('complete-cohort/providers.json')['uname'][0]=='Linux'
assert load('complete-cohort/providers.json')['uname'][4]=='aarch64'
native_image(files['current-products/nanoc_c'])
for phase in ['normal','sanitized']:
 for name in ['test_checker_rejected_declarations','test_checker_owned_contexts']:
  raw=files[f'complete-cohort/{phase}/retained-products/{name}']
  native_image(raw)
  if phase=='sanitized':assert b'__asan_init' in raw and b'__ubsan_handle_' in raw
  else:assert b'__asan_init' not in raw and b'__ubsan_handle_' not in raw
  assert files[f'complete-cohort/normal/retained-products/{name}']!=files[f'complete-cohort/sanitized/retained-products/{name}']
parent=files['parent-archives/manifest.json'];assert sha(parent)=='9cdfddadb11c5416691667b91ac0fc90de52498b5069e0295882eeba8bb7535c'
parent=json.loads(parent);hosted=load('hosted-extracted/result.json');assert hosted['product']==parent['product'] and hosted['run']==parent['run']
expected_jobs={'darwin-bootstrap':141553543948,'darwin-cache':141553543639,'linux-bootstrap':141553543865,'linux-cache':141553543930}
assert set(hosted['observations'])==set(expected_jobs)
for label,row in hosted['observations'].items():
 raw=files['hosted-extracted/'+label+'.log'];cases(raw.decode());cli(raw.decode().split('python3 -m unittest -v tests.test_checker_rejected_declarations\n',1)[1])
 job_raw=files['hosted-extracted/'+label+'-job.json'];assert sha(job_raw)==parent['sidecars'][label+'-job.json']['sha256']
 job=json.loads(job_raw);assert job['id']==row['job']==expected_jobs[label] and job['run_id']==parent['run'] and job['head_sha']==parent['product'] and job['conclusion']=='success'
 assert row['archive_sha256']==parent['observations'][label]['sha256']
 assert sha(raw)==row['log_sha256']==parent['observations'][label]['members'][row['log_member']]['sha256']
 assert row['cseed_image']==parent['observations'][label]['members']['nanolang/nanolang/bin/nanoc_c']
for name,row in hosted['sources'].items():
 raw=files['current-source/'+name];assert raw==files['hosted-extracted/source/'+name]
 assert sha(raw)==row['sha256'] and hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==row['git_blob']
 assert before[name]==sha(raw)
assert sha(files['historical/manifest.json'])=='e5dd3aa01cea0fd98153e7aa086b86baada9972014168bf81b8bf3d639274c1a'
assert text('preparation/historical-replay.stdout').startswith('I verified the rejected-declaration fix, original crashes') and not files['preparation/historical-replay.stderr']


assert load('preparation/historical-replay-qualified.json')['exit']==0
assert load('preparation/historical-replay-qualified.json')['manifest_sha256']=='e5dd3aa01cea0fd98153e7aa086b86baada9972014168bf81b8bf3d639274c1a'
assert not files['preparation/historical-replay-qualified.stderr']

run_api=load('api/run.json');job_api=load('api/job.json');artifact_api=load('api/artifact.json')
assert run_api['id']==m['run'] and run_api['status']=='completed' and run_api['conclusion']=='success' and run_api['head_sha']==m['observer']
assert job_api['id']==m['job'] and job_api['run_id']==m['run'] and job_api['head_sha']==m['observer'] and job_api['status']=='completed' and job_api['conclusion']=='success'
assert job_api['labels']==['ubuntu-24.04-arm'] and job_api['runner_group_name']=='GitHub Actions'
assert all(s['status']=='completed' and s['conclusion']=='success' for s in job_api['steps'])
required=['Require my genuine hosted Linux ARM allocation','Check out my independent observer','Check out my pinned product and original test inputs','Admit my exact source, observer and storage','Install my existing Linux dependencies','Execute my unchanged original checker selection','Verify my terminal source and observer guards','Retain my original observations, selected tools and actual checker images']
assert all(sum(s['name']==n for s in job_api['steps'])==1 for n in required)
assert artifact_api['id']==m['artifact'] and artifact_api['workflow_run']['id']==m['run'] and artifact_api['workflow_run']['head_sha']==m['observer']
assert artifact_api['size_in_bytes']==m['zip_bytes'] and artifact_api['digest']=='sha256:'+m['zip_sha256']
admission=load('hosted-admission.json');assert admission['kind']=='github-hosted-linux-arm64' and admission['architecture']=='aarch64' and admission['product_revision']==m['product'] and admission['observer_revision']==m['observer']
assert admission['run_id']==str(m['run']) and admission['job']=='original-checker-arm' and not admission['local_worker_lease'] and not admission['whole_release']
assert q['executor']=='github-hosted-linux-arm64' and q['observer_revision']==m['observer'] and not q['local_worker_lease']
for name,digest in admission['observer_sources'].items():
 assert sha(files[name])==digest
 assert run(['show',m['observer']+':'+name.removeprefix('observer/')])==files[name]
providers=load('complete-cohort/providers.json')['tools'];assert load('complete-cohort/providers-after.json')=={n:v['sha256'] for n,v in providers.items()}
assert all(r['compiler_before']==providers['cc']['sha256'] for r in q['commands'])
assert not any(marker in files['complete-cohort/sanitized/stderr'] for marker in [b'ERROR: AddressSanitizer',b'ERROR: LeakSanitizer',b'runtime error:'])
sanitized_commands=[shlex.split(line) for line in text('complete-cohort/sanitized/stdout').splitlines() if line.startswith('/usr/bin/cc ')]
assert len(sanitized_commands)>50
for command in sanitized_commands:assert '-fsanitize=address,undefined' in command and '-fno-sanitize-recover=all' in command and '-O1' in command and '-DNDEBUG' not in command
links=[c for c in sanitized_commands if '-c' not in c];assert len(links)==2
for command in links:assert san['argv'][6].split('=',1)[1] in command and 'lib/libnano_compiler_inputs.a' not in command
ordinary_commands=[shlex.split(line) for line in text('complete-cohort/normal/stdout').splitlines() if line.startswith('/usr/bin/cc ')]
assert ordinary_commands and all('-DNDEBUG' not in c for c in ordinary_commands)
assert any('-UNDEBUG' in c and 'tests/test_checker_rejected_declarations.c' in c for c in ordinary_commands)
for name,row in hosted['sources'].items():assert files['complete-cohort/current-source/'+name]==files['current-source/'+name]
focused=load('followon/focused-head-verification.json');assert focused['materialized_files_verified_against_git']==focused['selected_guards']==1639 and focused['absence_guards']==0 and focused['all_three_snapshots_equal'] and not focused['expanded_cohort_executed']
assert focused['ordinary_unit_sha256']==sha(files['current-products/test_checker_rejected_declarations'])
assert focused['current_cseed_sha256']=='73f49fa91c8e267bb2a8e6c1454ec64f13dd1871fe6fa45cd0ee9e332efdd4a9'
local_before=load('preparation/source-before.json')
assert local_before==load('preparation/source-after-build.json')==load('preparation/source-after.json')
assert len(local_before)==1639 and all(row['kind']=='file' and before[name]==row['sha256'] for name,row in local_before.items())
local_result=load('preparation/result.json');assert local_result['passed'] and local_result['product_revision']==m['product']
assert local_result['compiler_before_tests']['sha256']==focused['current_cseed_sha256']
cases(text('preparation/original-controls.stdout'));cli(text('preparation/original-controls.stderr'))
admission_controls=load('followon/hosted-admission-controls.json')
assert {r['label'] for r in admission_controls}=={'not-actions','allocator-hint','wrong-product'} and all(r['exit']!=0 and r['admission_refused_before_build'] for r in admission_controls)
print(json.dumps(dict(product=m['product'],observer=m['observer'],run=m['run'],job=m['job'],zip_bytes=m['zip_bytes'],members=len(m['members']),source_guards=len(before),original_normal_targets=8,original_sanitizer_units=2,direct_cases_per_current_build=6,current_cli_methods=2,original_hosted_jobs=4,normal_seconds=normal['seconds'],sanitized_seconds=san['seconds'],whole_release=False),indent=2))
