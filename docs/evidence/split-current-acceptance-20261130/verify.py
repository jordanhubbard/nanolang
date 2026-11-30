#!/usr/bin/env python3
"""I verify my split-lifetime observations without executing native products."""
import argparse,gzip,hashlib,io,json,os,re,shlex,stat,subprocess,zipfile,zlib
from pathlib import Path,PurePosixPath
if not __debug__:raise SystemExit('I refuse optimized verification.')
def native_image(raw):
 assert len(raw)>=64 and raw[:6]==b'\x7fELF\x02\x01'
 assert int.from_bytes(raw[16:18],'little') in (2,3) and int.from_bytes(raw[18:20],'little')==183
 assert int.from_bytes(raw[52:54],'little')==64
 entry=int.from_bytes(raw[24:32],'little');offset=int.from_bytes(raw[32:40],'little');width=int.from_bytes(raw[54:56],'little');count=int.from_bytes(raw[56:58],'little')
 assert width==56 and count>0 and offset+count*width<=len(raw)
 found=False
 for i in range(count):
  p=raw[offset+i*width:offset+(i+1)*width]
  if int.from_bytes(p[:4],'little')!=1:continue
  flags=int.from_bytes(p[4:8],'little');fileoff,address,filesz,memsz=(int.from_bytes(p[a:a+8],'little') for a in (8,16,32,40))
  assert fileoff+filesz<=len(raw) and filesz<=memsz
  if flags&1 and address<=entry<address+filesz:found=True
 assert found
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo',type=Path,required=True);args=parser.parse_args();ROOT=Path(__file__).resolve().parent
sha=lambda raw:hashlib.sha256(raw).hexdigest()
helper_raw=(ROOT/'five_routes.py').read_bytes();assert sha(helper_raw)=='531ee26a4c0b17007ce4188a9960e55b64e50b073e01feeac4ff38afa25966a7'
helper_namespace={'__name__':'frozen_five_route_reader','__file__':str(ROOT/'five_routes.py')};exec(compile(helper_raw,'frozen-five-route-reader','exec'),helper_namespace);verify_five_routes=helper_namespace['verify']
raw=(ROOT/'manifest.json').read_bytes();assert sha(raw)=='a0815a0960e2b3c979792aa73a51cceab069e5dd0dfa7c766a05b0cd5bcd1020';m=json.loads(raw)
assert m['schema']==1 and m['issue']==1269 and m['product']=='5682123ece687f19f17925b432167e678f3f217f' and m['observer']=='80817646f424d0f530bea20036b1846ac8229add'
assert (m['run'],m['job'],m['artifact'])==(46365159487,141669053260,15352875182)
assert all(m[k] is False for k in ['whole_release','whole_platform_matrix','whole_sanitizer'])
files={}
for name,row in m['files'].items():
 key=row['object'];assert re.fullmatch('[a-f0-9]{64}',key);raw=(ROOT/'objects'/(key+'.gz')).read_bytes();assert sha(raw)==key and len(raw)==row['gzip_bytes'];data=gzip.decompress(raw);assert len(data)==row['bytes'] and sha(data)==row['sha256'];files[name]=data
parts=[]
for row in m['parts']:
 p=PurePosixPath(row['name']);assert not p.is_absolute() and '..' not in p.parts
 data=(ROOT/row['name']).read_bytes();assert sha(data)==row['sha256'] and len(data)==row['bytes'];parts.append(data)
zip_raw=b''.join(parts);assert len(zip_raw)==m['zip_bytes'] and sha(zip_raw)==m['zip_sha256']
with zipfile.ZipFile(io.BytesIO(zip_raw)) as z:
 assert len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(m['members'])
 for entry in z.infolist():
  name=entry.filename;p=PurePosixPath(name);assert not p.is_absolute() and '..' not in p.parts and '\\' not in name and ':' not in name
  assert stat.S_IFMT(entry.external_attr>>16) in (0,stat.S_IFREG,stat.S_IFDIR)
  data=z.read(entry);assert dict(bytes=len(data),sha256=sha(data),crc32=zlib.crc32(data))==m['members'][name]
  key=name.removeprefix('evidence/');assert key not in files;files[key]=data
load=lambda n:json.loads(files[n]);text=lambda n:files[n].decode()
q=load('split-lifetime/result.json');assert q['passed'] and not q['whole_release'] and not q['whole_five_route_acceptance'] and q['product_revision']==m['product'] and q['observer_revision']==m['observer']
assert q['source_guard_count']==4773 and q['direct_lifetime_cases_per_build']==9 and q['caller_inputs_and_frame_retired'] and not q['local_worker_lease']
base=['make','-f','Makefile.gnu','-j1','CC=/usr/bin/cc'];prereq=load('split-lifetime/prerequisites/result.json');normal=load('split-lifetime/normal/result.json');san=load('split-lifetime/sanitized/result.json');assert q['commands']==[prereq,normal,san]
assert prereq['argv']==base+['bin/nanoc_c'] and normal['argv']==base+['test-eval-string-split']
flags='-Wall -Wextra -Werror -std=c99 -O1 -g -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-omit-frame-pointer'
assert san['argv'][:5]==base and san['argv'][5].startswith('OBJ_DIR=') and san['argv'][5].endswith('/split-lifetime/sanitized-obj') and san['argv'][6].startswith('COMPILER_INPUT_ARCHIVE=') and san['argv'][6].endswith('/split-lifetime/sanitized-inputs.a')
assert san['argv'][7:]==['CFLAGS='+flags,'LDFLAGS=-lm -lcrypto -lffi -rdynamic -fsanitize=address,undefined','test-eval-string-split'] and san['environment']['ASAN_OPTIONS']=='detect_leaks=1'
before=load('split-lifetime/source-before.json');expected=['empty','plain tail','newline boundaries','multi-byte delimiter','CRLF','UTF8 segments','empty-delimiter bytes','empty input and delimiter','nonoverlapping matches']
for phase,record,limit in [('prerequisites',prereq,600),('normal',normal,900),('sanitized',san,600)]:
 assert record['exit']==0 and record['failure'] is None and record['deadline_seconds']==limit and record['seconds']<limit and record['guards_match'] and record['compiler_before']==record['compiler_after']
 assert load('split-lifetime/'+phase+'/source-after.json')==before
 if phase!='prerequisites':
  assert [s for s in text('split-lifetime/'+phase+'/stdout').splitlines() if s.startswith('I retained ')]==['I retained '+label+' across input and frame retirement.' for label in expected]
  assert not any(bad in text('split-lifetime/'+phase+'/stderr') for bad in ['ERROR: AddressSanitizer','ERROR: LeakSanitizer','runtime error:'])
  raw=files['split-lifetime/'+phase+'/retained-products/test_eval_string_split'];native_image(raw)
  if phase=='normal':assert b'__asan_init' not in raw and b'__ubsan_handle_' not in raw
  else:assert b'__asan_init' in raw and b'__ubsan_handle_' in raw
assert not files['split-lifetime/product-status-before.txt']
assert load('split-lifetime/products-before.json')==load('split-lifetime/products-after.json')
assert sha(files['split-lifetime/current-products/nanoc_c'])==load('split-lifetime/products-before.json')['bin/nanoc_c'];native_image(files['split-lifetime/current-products/nanoc_c'])
providers=load('split-lifetime/providers.json');assert providers['uname'][0]=='Linux' and providers['uname'][4]=='aarch64'
assert load('split-lifetime/providers-after.json')=={n:r['sha256'] for n,r in providers['tools'].items()}
assert all(r['compiler_before']==providers['tools']['cc']['sha256'] for r in q['commands'])
commands=[shlex.split(s) for s in text('split-lifetime/sanitized/stdout').splitlines() if s.startswith('/usr/bin/cc ')];assert len(commands)>50
for command in commands:assert '-fsanitize=address,undefined' in command and '-fno-omit-frame-pointer' in command and '-O1' in command and '-DNDEBUG' not in command
links=[c for c in commands if '-c' not in c];assert len(links)==1 and san['argv'][6].split('=',1)[1] in links[0] and 'lib/libnano_compiler_inputs.a' not in links[0] and '-UNDEBUG' in links[0]
assert '-UNDEBUG' in text('split-lifetime/normal/stdout')
env=dict(os.environ,GIT_NO_LAZY_FETCH='1');git=lambda argv:subprocess.check_output(['git','-C',str(args.repo),*argv],env=env)
source_at=lambda revision,name:git(['show',revision+':'+name])
top=git(['ls-tree','--name-only',m['product']]).decode().splitlines();listing=git(['ls-tree','-r','-z',m['product'],'--',*[n for n in top if n!='docs']]);entries={}
for line in listing.split(b'\0'):
 if line:
  header,name=line.split(b'\t',1);mode,kind,oid=header.decode().split();entries[name.decode()]=(kind,oid)
blobs=load('split-lifetime/materialized-head-blobs.json');assert set(blobs)==set(before)
for name,row in blobs.items():assert entries[name]==('blob',row['git_blob']) and row['sha256']==before[name]
raw=subprocess.run(['git','-C',str(args.repo),'cat-file','--batch'],input=('\n'.join(row['git_blob'] for row in blobs.values())+'\n').encode(),capture_output=True,check=True,env=env).stdout;position=0
for name,row in blobs.items():
 end=raw.index(b'\n',position);oid,kind,size=raw[position:end].decode().split();size=int(size);data=raw[end+1:end+1+size];position=end+size+2
 assert oid==row['git_blob'] and kind=='blob' and sha(data)==before[name] and hashlib.sha1(b'blob '+str(size).encode()+b'\0'+data).hexdigest()==oid
assert position==len(raw)
assert not git(['diff','--name-only','4e0d06879c',m['product'],'--','src','src_nano','std','stdlib','modules'])
for name in ['run','job','artifact']:
 api=load('api/'+name+'.json')
 if name=='run':assert api['id']==m['run'] and api['head_sha']==m['observer'] and api['status']=='completed' and api['conclusion']=='success'
 elif name=='job':
  assert api['id']==m['job'] and api['run_id']==m['run'] and api['head_sha']==m['observer'] and api['labels']==['ubuntu-24.04-arm'] and api['runner_group_name']=='GitHub Actions' and api['status']=='completed' and api['conclusion']=='success'
  assert all(s['status']=='completed' and s['conclusion']=='success' for s in api['steps'])
 else:assert api['id']==m['artifact'] and api['workflow_run']['id']==m['run'] and api['workflow_run']['head_sha']==m['observer'] and api['size_in_bytes']==m['zip_bytes'] and api['digest']=='sha256:'+m['zip_sha256']
admission=load('hosted-admission.json');assert admission['kind']=='github-hosted-linux-arm64' and admission['architecture']=='aarch64' and admission['product_revision']==m['product'] and admission['observer_revision']==m['observer'] and admission['run_id']==str(m['run']) and admission['job']=='original-split-arm' and not admission['local_worker_lease'] and not admission['whole_release']
for name,digest in admission['observer_sources'].items():assert sha(files[name])==digest and files[name]==source_at(m['observer'],name.removeprefix('observer/'))
parent_stem='docs/evidence/current-platform-original-ba3309-20261130/'
def reference(name):
 p=ROOT.parent/'current-platform-original-ba3309-20261130'/name
 return p.read_bytes() if p.is_file() else source_at('5682123ece687f19f17925b432167e678f3f217f',parent_stem+name)
parent_raw=reference('manifest.json');assert sha(parent_raw)=='9cdfddadb11c5416691667b91ac0fc90de52498b5069e0295882eeba8bb7535c';parent=json.loads(parent_raw)
image_source=reference('verify.py');assert sha(image_source)=='2e02bcdb96e6e828bb44a51790e5e543351e308b12e122ce7c7b0148a0ba76b6'
namespace={'__name__':'pinned_parent_reader','__file__':str(ROOT/'.parent-reader.py')};exec(compile(image_source,'pinned-parent-reader','exec'),namespace)
archives={};jobs={}
for label in ['linux-bootstrap','darwin-bootstrap']:
 o=parent['observations'][label];blocks=[]
 for part in o['parts']:
  data=reference(part['name']);assert len(data)==part['bytes'] and sha(data)==part['sha256'];blocks.append(data)
 data=b''.join(blocks);assert len(data)==o['bytes'] and sha(data)==o['sha256'];archives[label]=data;jobs[label]=reference(label+'-job.json')
assert not git(['diff','--name-only',parent['product'],m['product'],'--','src','src_nano','std','stdlib','modules'])
five=verify_five_routes(source_at,parent_raw,archives,jobs,namespace['image']);assert five==load('derived/result.json')
historical_raw=files['historical/manifest.json'];assert sha(historical_raw)=='13a55686c556db8e5c49f64e1506bfe01f8fe92105bbee338a0c1ce4b1d6bb91'
historical=json.loads(historical_raw);old_fixture=next(r for r in historical['files'] if r['path']=='source-and-products/tests/test_eval_string_split.c');assert old_fixture['sha256']==sha(source_at(m['product'],'tests/test_eval_string_split.c'))
assert load('historical/replay.json')['exit']==0 and load('historical/replay.json')['manifest_sha256']=='13a55686c556db8e5c49f64e1506bfe01f8fe92105bbee338a0c1ce4b1d6bb91' and not files['historical/replay.stderr']
assert text('historical/replay.stdout').startswith('I verified my exact prior/five-route/length-work regression, nine normal/sanitized lifetime cases and old-code ASan refusal')
for name in ['tests/test_eval_string_split.c','tests/test_compiler_line_splitting.py','tests/nanolang_translator_routes.py','src_nano/nanoc_v06.nano']:assert files['split-lifetime/current-source/'+name]==source_at(m['product'],name)
print(json.dumps(dict(product=m['product'],observer=m['observer'],run=m['run'],job=m['job'],zip_bytes=m['zip_bytes'],members=len(m['members']),source_guards=len(before),direct_cases_per_build=9,normal_seconds=normal['seconds'],sanitized_seconds=san['seconds'],five_route_platforms={label:{k:o[k] for k in ['command_receipts','algorithm_route_executions','native_products']} for label,o in five['observations'].items()},whole_release=False),indent=2))
