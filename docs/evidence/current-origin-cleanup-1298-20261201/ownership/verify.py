from pathlib import Path
import subprocess,json,hashlib,zipfile,io,posixpath,datetime
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
HEAD='1a1a03fd7c414ed6cc14e01560a94170d8b3bec5';RUN=46672640427
worker=json.loads((Q/'worker.json').read_text());assert worker['lease']['current'] and worker['fence']==182 and datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00'))>datetime.datetime.now(datetime.timezone.utc)
meta=json.loads((Q/'artifacts.json').read_text());assert meta['total_count']==len(meta['artifacts'])==5
expected={'parser-ownership-'+n for n in ['ubuntu-24.04-gcc-normal','ubuntu-24.04-gcc-san','ubuntu-24.04-clang-normal','ubuntu-24.04-clang-san','xcode-27-cc-normal']};assert {a['name'] for a in meta['artifacts']}==expected
p=subprocess.Popen(['/usr/bin/git','cat-file','--batch'],cwd=W,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
cache={}
def blob(name):
 assert '\n' not in name
 p.stdin.write((HEAD+':'+name+'\n').encode());p.stdin.flush();header=p.stdout.readline().decode().split();assert len(header)==3 and header[1]=='blob',(name,header)
 raw=p.stdout.read(int(header[2]));assert p.stdout.read(1)==b'\n';return raw
def canonical(name):
 if name not in cache:
  raw=blob(name);digest=hashlib.sha256(raw).hexdigest();cache[name]=digest
 return cache[name]
def verify(artifact,path,head=HEAD):
 assert artifact['workflow_run']['head_sha']==head and not artifact['expired']
 raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest();assert artifact['digest']=='sha256:'+digest and len(raw)==artifact['size_in_bytes']
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  names=z.namelist();assert len(names)==len(set(names)) and z.testzip() is None
  prefix='.test_output/parser-ownership/'
  assert z.read(prefix+'revision.txt').decode().strip()==head
  before=json.loads(z.read(prefix+'source-before.json'));after=json.loads(z.read(prefix+'source-after.json'));assert before==after
  mismatches=[]
  for name,digest in before.items():
   if canonical(name)!=digest:mismatches.append(name)
  assert not mismatches,mismatches
  images=json.loads(z.read(prefix+'images.json'));assert set(images)=={'bin/nanoc_c','bin/nanoc-ffi','obj/test_parser_spread_ownership','obj/test_eval_record_binding_ownership','obj/test_env_shared_values','obj/test_eval_cross_environment','obj/test_eval_result_lifetime','obj/test_eval_value_journal','obj/test_eval_hashmap_ownership','obj/test_journal_resource_storage','obj/test_eval_fresh_record_returns','obj/test_eval_record_call_origins'}
  san=artifact['name'].endswith('-san')
  for name,info in images.items():
   binary=z.read(name);assert info['bytes']==len(binary) and info['sha256']==hashlib.sha256(binary).hexdigest() and info['magic']==binary[:4].hex()
   assert info['asan']==(b'__asan_init' in binary)==san
   assert info['ubsan']==(b'__ubsan_handle_' in binary)==san
   if artifact['name'].startswith('parser-ownership-xcode'):
    assert binary[:4]==bytes.fromhex('cffaedfe') and int.from_bytes(binary[4:8],'little')==0x0100000c
   else:
    assert binary[:6]==b'\x7fELF\x02\x01' and int.from_bytes(binary[18:20],'little')==62
  fresh=z.read(prefix+'fresh-record-returns.log').decode()
  fresh_rows=[json.loads(x) for x in fresh.splitlines() if x.startswith('{"carrier":')]
  assert [r['carrier'] for r in fresh_rows]==[0,1]
  assert [r['metadata'] for r in fresh_rows]==[296,296]
  assert fresh_rows[0]['remaining_gc_objects']==418 and fresh_rows[0]['remaining_gc_bytes']==20462
  assert fresh_rows[1]['remaining_gc_objects']==fresh_rows[1]['remaining_gc_bytes']==0
  assert [fresh_rows[1][k] for k in ['registered','destroyed','transferred']]==[154,150,4]
  origins=[json.loads(x) for x in fresh.splitlines() if x.startswith('{"origin_case":')]
  assert [(r['origin_case'],r['carrier']) for r in origins]==[(n,c) for c in [0,1] for n in ['shallow-local','forward-through-binding','conditional-return','forward-chain-pressure']]
  assert [r['metadata'] for r in origins]==[4,4,4,259]*2
  assert [r['remaining_gc_objects'] for r in origins]==[7,10,7,399,0,0,0,0]
  for c in [0,1]:assert f'I preserve unregistered C roots, unproven copies and borrowed identity in mode {c}.' in fresh
  assert 'ERROR: AddressSanitizer:' not in fresh and 'runtime error:' not in fresh
  storage=z.read(prefix+'resource-storage.log').decode()
  for marker in ['I reuse retired metadata, preserve spill history and survive both shared clear orders;','I preserve live keys and retired generations across relocation and rehash.','I refuse chunk, spill and shared-metadata allocation failures.']:assert marker in storage
  assert 'ERROR: AddressSanitizer:' not in storage and 'runtime error:' not in storage
  log=z.read(prefix+'interpreter.log').decode();assert log.count('All eval tests passed!')==1 and 'I retire awaited internal records and preserve pending-task/C-return record custody.' in log
  assert 'ERROR: AddressSanitizer:' not in log and 'runtime error:' not in log and 'SUMMARY: AddressSanitizer:' not in log
  import re
  methods=re.findall(r'^  Testing ([^.\n]+)\.\.\.',log,re.M);assert len(methods)==134
  declared=re.findall(r'^[ \t]*TEST\(([^)]+)\);',blob('tests/test_eval.c').decode().split('int main(void) {',1)[1],re.M);assert methods==declared
  assert z.read(prefix+'source-tree.txt')==subprocess.check_output(['git','ls-tree','-r',HEAD,'--','src','tests','Makefile.gnu','.github/workflows/parser-ownership.yml'],cwd=W)
  assert 'All parser tests passed!' in z.read(prefix+'original-parser.log').decode()
  rows=[json.loads(line) for line in z.read(prefix+'spread.log').decode().splitlines() if line.startswith('{"case":')]
  assert [r['case'] for r in rows]==['spread-'+c for c in ['identifier','nested','call','repeat','error']]
  assert [r['iterations'] for r in rows]==[1,1,1,128,1] and [r['rejected'] for r in rows]==[False,False,False,False,True]
  members={n:{'bytes':len(data:=z.read(n)),'sha256':hashlib.sha256(data).hexdigest()} for n in names if not n.endswith('/')}
 return {'id':artifact['id'],'name':artifact['name'],'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'source_files':len(before),'images':images,'members':members}
results=[]
try:
 for a in meta['artifacts']:
  assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00'))
  target=Q/(a['name']+'.zip');assert target.exists()
  result=verify(a,target);results.append(result);print(a['name'],'verified',flush=True)
 (Q/'verification-final.json').write_text(json.dumps({'head':HEAD,'run':RUN,'profiles':results,'total_bytes':sum(r['bytes'] for r in results)},indent=2)+'\n')
 a=next(a for a in meta['artifacts'] if a['name'].endswith('-normal'));target=Q/(a['name']+'.zip');controls=[]
 for label,modified,head in [('wrong-digest',dict(a,digest='sha256:'+'0'*64),HEAD),('wrong-source',a,'0'*40),('wrong-profile',dict(a,name=a['name'].rsplit('-',1)[0]+'-san'),HEAD)]:
  try:verify(modified,target,head)
  except AssertionError:controls.append({'case':label,'refused':True})
  else:raise AssertionError(label+' was accepted')
 (Q/'refusals-final.json').write_text(json.dumps(controls,indent=2)+'\n')
finally:
 p.stdin.close();p.wait()
