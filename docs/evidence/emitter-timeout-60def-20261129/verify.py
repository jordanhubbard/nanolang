"""I read retained failure and diagnostic bytes; I execute no product."""
import argparse,ast,collections,gzip,hashlib,io,json,re,struct,tarfile,tempfile,zipfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive',type=Path,default=Path(__file__).resolve().parent)
p.add_argument('--workspace',type=Path,required=True)
a=p.parse_args()
sha=lambda b:hashlib.sha256(b).hexdigest()
raw=(a.archive/'manifest.json').read_bytes()
assert sha(raw)=='bc29e6063a06d5bb9b74d5041ea973f8cd46e71227254ab900e2874877c444e9'
m=json.loads(raw);assert not m['qualification']and not m['whole_release']
with tempfile.TemporaryDirectory(prefix='emitter-60def-reader-',dir=a.workspace)as directory:
 root=Path(directory);seen=set();used=set()
 for row in m['files']:
  path=Path(row['path']);assert not path.is_absolute()and '..'not in path.parts and str(path)not in seen
  seen.add(str(path));out=root/path;out.parent.mkdir(parents=True,exist_ok=True)
  h=hashlib.sha256();size=0
  with out.open('wb')as f:
   for key in row['chunks']:
    assert re.fullmatch('[a-f0-9]{64}',key)
    packed=(a.archive/'objects'/(key+'.gz')).read_bytes();assert sha(packed)==m['chunks'][key]['gzip_sha256']
    b=gzip.decompress(packed);assert sha(b)==key and len(b)==m['chunks'][key]['bytes']
    h.update(b);size+=len(b);f.write(b);used.add(key)
  assert size==row['bytes']and h.hexdigest()==row['sha256']
 assert used==set(m['chunks'])
 meta=json.loads((root/'artifact-metadata.json').read_text())
 assert meta['id']==15269218761 and meta['workflow_run']['id']==46156089538
 assert meta['workflow_run']['head_sha']=='60def698d74e1538ee8721cda58c1a03e1df0fe4'
 expected='7308524fd3b8f1ea76deedae8c8a524f7bf69bae880d019c43b7d538b3caf547'
 assert meta['digest']=='sha256:'+expected and meta['size_in_bytes']==139831720
 archive=root/'artifact.zip';assert archive.stat().st_size==139831720 and sha(archive.read_bytes())==expected
 with zipfile.ZipFile(archive)as z,tarfile.open(root/'sources.tar')as t:
  assert len(z.infolist())==4066 and z.testzip()is None
  prefix='nanolang/nanolang/';read=lambda n:z.read(prefix+n)
  q=json.loads(read('bin/nanoc_bootstrap.json'))
  assert q['phase']=='stage2'and q['raw_stage1_stage2_equal']
  assert q['root']=='/home/runner/work/nanolang/nanolang'
  assert q['stage_timeout_seconds']==1800 and q['shadow_timeout_seconds']==30
  assert q['compiler']==['cc'] and len(q['steps'])==17
  assert all(s['exit_code']==0 for s in q['steps'])
  assert read('bin/nanoc_stage1.nvm')==read('bin/nanoc_stage2.nvm')
  sources={}
  for e in t:
   path=Path(e.name);assert not path.is_absolute()and '..'not in path.parts
   if e.isfile():assert e.name not in sources;sources[e.name]=t.extractfile(e).read()
  assert len(q['sources'])==1385
  for n,h in q['sources'].items():
   b=read(n)if n=='modules/index.json'else sources[n]
   assert sha(b)==h,n
  assert sha(sources['tests/selfhost_shadow_emitter.nano'])==m['emitter_source_sha256']
  for n,h in {**q['tools'],**q['artifacts']}.items():assert sha(read('bin/'+n))==h,n
  tools=json.loads(read('.test_output/c-repair-original-gates/tools-before.json'))
  assert tools==json.loads(read('.test_output/c-repair-original-gates/tools-after.json'))
  for i,n in enumerate(sorted(tools)):
   assert sha(read('.test_output/c-repair-original-gates/selected-tools/'+str(i)+'-'+Path(n).name))==tools[n],n
  images=json.loads(read('.test_output/c-repair-original-gates/images-before.json'))
  assert images==json.loads(read('.test_output/c-repair-original-gates/images-after.json'))
  for n,h in images.items():assert sha(read('bin/'+n))==h,n
  assert len(q['hosts'])==6
  for n,h in q['hosts'].items():assert sha(read(str(Path(n).relative_to(q['root']))))==h,n
  stage=read('bin/nanoc_stage2');assert len(stage)==21193272
  assert sha(stage)=='a1407c395fbbea80636f591fcec069a687041b04d35442884e2c8c57ba0fa7a9'
  assert stage[:6]==b'\x7fELF\x02\x01'and struct.unpack('<H',stage[18:20])[0]==62
  log=read('.test_output/c-repair-original-gates/native-suites.log').decode()
  assert re.search(r'^Ran 36 tests in ',log,re.M)and re.search(r'^Ran 0 tests in ',log,re.M)
  assert 'nanoc_stage2' in log and 'timed out after 300 seconds'in log
  seed=json.loads(read('.test_output/c-repair-original-gates/emitter-setup-diagnostic.json'))
  assert seed['exit_code']==0 and not seed['command_timeout']and seed['shadow_seconds']==10 and not seed['qualification']
 job=json.loads((root/'job.json').read_text())
 assert job['id']==141012945848 and job['run_id']==46156089538 and job['conclusion']=='failure'
 with tarfile.open(root/'diagnostic-bundle.tar.gz')as t:
  read=lambda n:t.extractfile(n).read()
  load=lambda n:json.loads(read(n))
  d=load('diagnostic/diagnostic.json');r=d['product']
  assert not d['qualification']and d['guards_match']and r==load('diagnostic/command/result.json')
  assert r['terminal']and r['exit_code']==0 and not r['command_timeout']and r['deadline_seconds']==300
  assert 166<=r['elapsed_seconds']<167 and r['output_complete']and r['sampler_stopped']and not r['observer_errors']
  for name in ['stdout','stderr']:assert sha(read('diagnostic/command/'+name))==r[name+'_sha256']
  before=load('diagnostic/identities-before.json');assert before==load('diagnostic/identities-after.json')
  for n,h in q['sources'].items():assert before[n]==h
  for n,h in {**q['tools'],**q['artifacts']}.items():assert before['bin/'+n]==h
  for n,h in q['hosts'].items():assert before[str(Path(n).relative_to(q['root']))]==h
  invocation=load('diagnostic/invocation.json')
  original=ast.literal_eval(re.search(r"^subprocess.TimeoutExpired: Command '(\[.*\])' timed out after 300 seconds$",log,re.M)[1])
  assert invocation['argv']==original and r['argv']==invocation['namespace_prefix']+original
  assert invocation['TMPDIR']==str(Path(original[-1]).parent)
  for mode,status in [('complete',0),('nonzero',23),('timeout',-9)]:
   c=load('diagnostic/controls/'+mode+'/result.json');assert c['terminal']and c['exit_code']==status
   assert c['command_timeout']==(mode=='timeout')and c['output_complete']and c['sampler_stopped']and not c['observer_errors']
  for mode in ['compile','execute']:
   c=load('diagnostic/native-control/'+mode+'/result.json');assert c['terminal']and c['exit_code']==0 and not c['command_timeout']
  journal=load('admission-2/initial-cache-restoration.json')
  assert journal['complete']and len(journal['entries'])==9 and not journal['qualification']
  assert not journal['original_link_metadata_available']
  factory=read('runner-temp/nano-qualification-ha6q54af/nano-native-shadows-eza11w7t/nanoc_stage2')
  assert len(factory)==16023904 and sha(factory)=='92c7141dc68ebf30781cb0634f0339c98c2358e0f96aead2b28416065039f2e8'
  assert factory[:6]==b'\x7fELF\x02\x01'and struct.unpack('<H',factory[18:20])[0]==62
  cpu=load('diagnostic/command/cpu-profile/record.json')
  assert cpu['valid']and cpu['actual_samples']==7708 and cpu['target_pid']!=cpu['group_leader_pid']==r['pid']
  assert cpu['perf_sha256_before']==cpu['perf_sha256_after']and sha(read('diagnostic/command/cpu-profile/perf.data'))==cpu['data_sha256']
  control=load('diagnostic/cpu-control/control.json');assert control['valid']and control['sample_count']>0
  assert 'nano_stage2_sample_control'in read('diagnostic/cpu-control/sample/report.stdout').decode()
  analysis=json.loads((root/'cpu-analysis.json').read_text())
  count=total=0;selfs=collections.Counter();inclusive=collections.Counter()
  for block in read('diagnostic/command/cpu-profile/script.stdout').decode().split('\n\n'):
   lines=block.splitlines()
   if not lines:continue
   match=re.match(r'^.*\b\d+\.\d+:\s+(\d+)\s+cpu-clock:u:',lines[0])
   if not match:continue
   weight=int(match[1]);count+=1;total+=weight;symbols=[]
   for line in lines[1:]:
    match=re.match(r'\s+[a-f0-9]+ (.+?)(?:\+0x[a-f0-9]+)? \((.*)\)$',line)
    if match:symbols.append(match[1])
   if symbols:selfs[symbols[0]]+=weight
   for symbol in set(symbols):inclusive[symbol]+=weight
  assert count==analysis['samples']==7708 and total==analysis['total_sampled_period']==157306120404
  assert dict(selfs.most_common(15))==analysis['self_sampled_period']
  assert all(inclusive[n]==v for n,v in analysis['inclusive_sampled_period'].items())
  assert 100*selfs['nroot_slot']/total==analysis['self_nroot_slot_percent']
 focus=json.loads((root/'root-recovery-focused.json').read_text())
 assert focus['tests']==4 and focus['exit_code']==0 and focus['original_scaling_unchanged']and focus['puck_module_builder_unchanged']
 assert not focus['qualification']and not focus['whole_release']and not focus['temporary_probe_products_retained']
 assert sha((root/'root-recovery-nvm2c').read_bytes())==focus['source_hashes']['bin/nvm2c']
 assert sha((root/'root-recovery-nanoisa').read_bytes())==focus['source_hashes']['bin/nanoisa']
 assert 'Ran 4 tests in 3.886s'in (root/'root-recovery-focused.stderr').read_text()
 print('I verified the failed original60def archive,1385 source hashes/six hosts, exact-image diagnostic terminal,7708 CPU samples, retained factory and four current root-recovery controls. Full qualification remains open.')
