"""I retain a failed CPU receipt and verify only its independent stack window."""
import argparse,collections,hashlib,json,re,struct,subprocess,uuid,zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
sha=lambda x:hashlib.sha256(x).hexdigest();rev='1154eb21e70f6af78114aca5b7d5002bb1eac83d';observer='9b58b5a1f7bdbd1cb9a200762bbc91c216636a79'
meta=json.loads((a.root/'15656199433.json').read_text());raw=(a.root/'15656199433.zip').read_bytes()
assert meta['id']==15656199433 and meta['workflow_run']['id']==46977005906 and meta['workflow_run']['head_sha']==observer
assert len(raw)==meta['size_in_bytes']==8140439 and 'sha256:'+sha(raw)==meta['digest']=='sha256:e7fbc12a0299bf63b603191fc5d4700e1a42519551a5105d7f820b3d53bdc54c'
g='.test_output/shadow-completion-diagnostic/'
with zipfile.ZipFile(a.root/'15656199433.zip') as z:
 names=z.namelist();assert len(names)==len(set(names))==53 and z.testzip() is None
 assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
 load=lambda n:json.loads(z.read(g+n));inv=load('invocation.json');result=load('result.json')
 assert inv['product_revision']==rev and inv['observer_revision']==observer and inv['shadow_seconds']==10 and inv['command_seconds']==300 and inv['run_count']==1
 assert inv['environment']['NANO_SHADOW_PHASE_TRACE']=='1' and inv['environment']['NANO_SHADOW_TRACE'] is None
 assert result['exit_code']==1 and not result['command_timeout'] and not result['qualification']
 assert load('cpu-validation.json')==dict(passed=False,error="RuntimeError('I refuse failed CPU identity reads before child exit.')")
 before=load('identities-before.json');assert before==load('identities-after.json')
 root=inv['cwd']+'/';sources={n[len(root):]:h for n,h in before.items() if n.startswith(root) and not n[len(root):].startswith(('.test_output/','bin/'))}
 request=''.join(rev+':'+n+'\n' for n in sources).encode();data=subprocess.check_output(['git','cat-file','--batch'],cwd=a.repo,input=request);offset=0;checked=0
 for name,expected in sources.items():
  end=data.index(b'\n',offset);header=data[offset:end].split();assert len(header)==3,name
  size=int(header[-1]);blob=data[end+1:end+1+size];offset=end+size+2;assert sha(blob)==expected,name;checked+=1
 assert offset==len(data)
 for name in ['ci_darwin_emitter_cpu.py','cpu-observer.c','cpu-observer','run.py']:
  assert sha(z.read(g+name))==before[root+g+name]
 assert z.read(g+'ci_darwin_emitter_cpu.py')==subprocess.check_output(['git','show',observer+':scripts/ci_darwin_emitter_cpu.py'],cwd=a.repo)
 seed=z.read('bin/nanoc_c');assert sha(seed)==before[root+'bin/nanoc_c']=='5da859501cb8b58fe925e79040f68123a3268f5596e65f5ffa7f73f11a359859'
 assert seed[:4]==bytes.fromhex('cffaedfe') and struct.unpack_from('<I',seed,4)[0]==0x0100000c
 commands=struct.unpack_from('<I',seed,16)[0];position=32;image_uuid=None
 for _ in range(commands):
  cmd,size=struct.unpack_from('<II',seed,position)
  if cmd==0x1b:image_uuid=str(uuid.UUID(bytes=seed[position+8:position+24])).upper()
  position+=size
 assert image_uuid
 text=z.read(g+'command.stderr').decode();decoder=json.JSONDecoder();phases=[];offset=0
 while True:
  pos=text.find('{"event":"cseed-shadow-phase"',offset)
  if pos<0:break
  row,n=decoder.raw_decode(text[pos:]);offset=pos+n;phases.append(row)
 assert [r['phase'] for r in phases]==['dispatch-start','supervisor-status']
 start,end=phases;child=start['pid'];parent=result['parent_pid'];ns=lambda r:r['monotonic_seconds']*10**9+r['monotonic_nanoseconds']
 assert start['clock_ok'] and end['clock_ok'] and end['pid']==parent and end['child_pid']==child and end['reaped'] and end['parent_timeout'] and not end['completed'] and end['signal']==14 and end['deadline_seconds']==10 and not end['clock_failure']
 sampling=load('cpu-sampling.json');workers=load('cpu-workers.json');assert len(sampling)==1
 sample=sampling[0];assert sample['phase']=='dispatch-start' and sample['event']==start and ns(start)<=sample['before_launch_ns']<=sample['after_launch_ns']
 assert all(w['returncode']==0 and not w['forced_stop'] for w in workers)
 worker=next(w for w in workers if w['pid']==sample['sampler_pid']);assert worker['terminal_seen_ns']<ns(end)
 stack=z.read(g+'dispatch-start.sample.txt').decode();assert re.search(r'(?m)^Process:\s+nanoc_c \['+str(child)+r'\]',stack) and re.search(r'(?m)^Parent Process:\s+nanoc_c \['+str(parent)+r'\]',stack)
 assert '<'+image_uuid+'>' in stack and 'Code Type:       ARM64' in stack
 graph=stack.partition('Call graph:\n')[2].partition('Total number in stack')[0];chain=[];copies=collections.Counter()
 for line in graph.splitlines():
  m=re.search(r'(\d+) ([A-Za-z_$][A-Za-z0-9_$:]*)  \(in ([^)]+)\)(?: \+ ([0-9,]+))?',line)
  if not m:continue
  depth=m.start(1)
  while chain and chain[-1][0]>=depth:chain.pop()
  if m[2]=='_platform_memmove':assert chain;copies[chain[-1][1]+'+'+str(chain[-1][2])]+=int(m[1])
  chain.append((depth,m[2],m[4]))
 assert dict(copies)=={'struct_carrier_initialize+168':1,'eval_evaluated_call+12300':1,'create_struct_owned_impl+844':2,'env_define_var_impl+400':2}
 flat=stack.partition('Sort by top of stack, same collapsed (when >= 5):')[2].partition('Binary Images:')[0]
 assert re.search(r'(?m)^\s+struct_carrier_initialize\s+\(in nanoc_c\)\s+120\s*$',flat)
 assert re.search(r'(?m)^\s+_platform_memmove\s+\(in libsystem_platform.dylib\)\s+6\s*$',flat)
 assert re.search(r'(?m)^\s+569 Thread_\d+\s+DispatchQueue_1: com.apple.main-thread',stack)

 cpu=[json.loads(l) for l in z.read(g+'cpu.jsonl').splitlines()];bad=[i for i,r in enumerate(cpu) if r['event']=='sample' and (r['usage_result'] or r['bsd_result']<=0)];exit_indices=[i for i,r in enumerate(cpu) if r['event']=='process-event'];assert bad[0]<exit_indices[0]
 report=dict(run=46977005906,artifact=15656199433,zip_bytes=len(raw),zip_sha256=sha(raw),zip_members=len(names),product_revision=rev,observer_revision=observer,source_hashes_verified=checked,seed_sha256=sha(seed),image_uuid=image_uuid,parent_pid=parent,child_pid=child,product_exit=1,shadow_seconds=10,command_seconds=300,phases=phases,stack_window_ends_before_supervisor=True,stack_memmove_samples_by_immediate_caller=dict(copies),stack_total_thread_samples=569,provider_initializer_leaf_samples=120,cpu_validation_passed=False,first_failed_identity_row=bad[0],exit_event_row=exit_indices[0],qualification=False,original_release_gate_passed=False,limits='I verify the independent perturbed interior stack window only. I retain the failed complete CPU validation and infer no complete CPU interval, cleanup cost, paired speedup or untraced cutoff cause. Selected tool hashes were stable but I do not claim a complete retained SDK/tool closure.')
 a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
