from pathlib import Path
import hashlib,json,os,re,subprocess,tarfile,time
B=Path(__file__).resolve().parent;R=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');REV='374fca371cb2e40deabc4bc1487ce2976ec0d540'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def guard():
 w=json.loads((B/'worker-fixed.json').read_text());assert w['lease']['current'] and w['fence']==116 and w['conservative_expires_ms']/1000>time.time()+20
assert json.loads((B/'final/state.json').read_text())['phase']=='complete'
assert json.loads((B/'claude-final-review.json').read_text())['result']
with tarfile.open(B/'current-source.tar') as t:base={m.name:hashlib.sha256(t.extractfile(m).read()).hexdigest() for m in t if m.isfile()}
p=subprocess.Popen(['/usr/bin/git','cat-file','--batch'],cwd=R,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
for n,h in base.items():
 guard();p.stdin.write((REV+':'+n+'\n').encode());p.stdin.flush();head=p.stdout.readline().split();assert len(head)==3 and head[1]==b'blob';raw=p.stdout.read(int(head[2]));assert p.stdout.read(1)==b'\n' and hashlib.sha256(raw).hexdigest()==h
p.stdin.close();assert p.wait()==0
sources={};overlay=json.loads((B/'final/overlay.json').read_text());assert overlay=={n:sha(R/n) for n in overlay}
for phase,labels in [('candidate',['baseline-san']),('corrected',['baseline-san']),('final',['baseline-san','fixed-normal','fixed-san'])]:
 ov=json.loads((B/phase/'overlay.json').read_text())
 for label in labels:
  expect=dict(base,**{'tests/test_eval_effect_leak_slices.c':sha(B/'slices.c')});expect.update({n:h for n,h in ov.items() if label!='baseline-san' or n!='src/eval.c'})
  before=json.loads((B/phase/(label+'-source-before.json')).read_text());after=json.loads((B/phase/(label+'-source-after.json')).read_text());assert before==after==expect
  sources[phase+'/'+label]={'base':REV,'git_inputs':len(base),'observed_inputs':len(before),'source_and_phase_overlay_verified':True}
a=json.loads((B/'final/baseline-san-source-before.json').read_text());b=json.loads((B/'final/fixed-san-source-before.json').read_text());assert {n for n in a.keys()|b.keys() if a.get(n)!=b.get(n)}=={'src/eval.c'}
old=subprocess.check_output(['/usr/bin/git','show',REV+':tests/test_eval.c'],cwd=R,text=True);new=(R/'tests/test_eval.c').read_text();strings=lambda s:re.findall(r'"(?:\\.|[^"\\])*"',s);assert strings(old)==strings(new);assert re.findall(r'^\s*ASSERT[^\n]*',old,re.M)==re.findall(r'^\s*ASSERT[^\n]*',new,re.M)
save(B/'source-verification.json',sources);save(B/'original-input-preservation.json',{'original_test_source_sha256':hashlib.sha256(old.encode()).hexdigest(),'cleanup_test_source_sha256':sha(R/'tests/test_eval.c'),'all_original_C_string_tokens_equal':True,'all_original_assertion_lines_equal':True,'original_assertion_count':len(re.findall(r'^\s*ASSERT[^\n]*',old,re.M)),'string_tokens_sha256':hashlib.sha256(json.dumps(strings(old)).encode()).hexdigest()})
P=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/literal-call-inputs-1149-20261130');P.mkdir(exist_ok=False);files={}
for p in B.iterdir():
 if p.is_file() and not p.name.startswith('worker-') and not p.name.startswith('seal.') :files['controller/'+p.name]=p
for phase in ['candidate','corrected','final']:
 for p in (B/phase).rglob('*'):
  if p.is_file():files[phase+'/'+str(p.relative_to(B/phase))]=p
for label in ['baseline-san-fixture-refused','baseline-san-type-refused','baseline-san','fixed-normal','fixed-san']:
 for folder in ['obj','bin','tests']:
  for p in (B/(label+'-source')/folder).glob('*'):
   if p.is_file() and not p.is_symlink() and p.suffix not in ['.o','.a'] and os.access(p,os.X_OK):
    with p.open('rb') as f:magic=f.read(4)
    if magic==b'\x7fELF':files['images/'+label+'/'+folder+'/'+p.name]=p
members={};images={}
for n,p in files.items():
 guard();raw=p.read_bytes();members[n]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
 if raw[:4]==b'\x7fELF':images[n]={**members[n],'machine':int.from_bytes(raw[18:20],'little'),'asan':b'__asan_init' in raw,'ubsan':b'__ubsan_handle_' in raw}
archive=P/'observations.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=1) as t:
 for n,p in files.items():guard();t.add(p,arcname=n,recursive=False)
with tarfile.open(archive) as t:
 entries=t.getmembers();assert len(entries)==len(members) and all(m.isfile() for m in entries)
 for m in entries:
  guard();raw=t.extractfile(m).read();assert members[m.name]=={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
manifest={'archive':str(archive),'sha256':sha(archive),'bytes':archive.stat().st_size,'member_count':len(members),'raw_bytes':sum(x['bytes'] for x in members.values()),'members':members,'images':images,'source_verification':sources,'overlay':overlay,'base':REV,'scope':'I qualify ordinary by-value record-literal input retirement and explicit C-owned Point/tuple result cleanup on Linux ARM64. Complete original sanitizer failures remain.'}
save(P/'manifest.json',manifest);save(B/'artifact-manifest.json',manifest);print(json.dumps({k:v for k,v in manifest.items() if k not in ['members','images']},indent=2));print('actual_native_images',len(images))
