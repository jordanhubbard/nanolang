from pathlib import Path
import hashlib,json,os,subprocess,tarfile,time
B=Path(__file__).resolve().parent;R=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');REV='a270463bf105da1975822ebabfe4134775b3ed8d'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def guard():
 w=json.loads((B/'worker-fixed.json').read_text());assert w['lease']['current'] and w['fence']==112 and w['conservative_expires_ms']/1000>time.time()+20
assert json.loads((B/'corrected/state.json').read_text())['phase']=='complete'
for n in ['claude-review.json','claude-corrected-review.json']:assert json.loads((B/n).read_text())['result']
with tarfile.open(B/'current-source.tar') as t:base={m.name:hashlib.sha256(t.extractfile(m).read()).hexdigest() for m in t if m.isfile()}
p=subprocess.Popen(['/usr/bin/git','cat-file','--batch'],cwd=R,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
for name,want in base.items():
 guard();p.stdin.write((REV+':'+name+'\n').encode());p.stdin.flush();h=p.stdout.readline().split();assert len(h)==3 and h[1]==b'blob';raw=p.stdout.read(int(h[2]));assert p.stdout.read(1)==b'\n' and hashlib.sha256(raw).hexdigest()==want
p.stdin.close();assert p.wait()==0
sources={};final_overlay=json.loads((B/'corrected/overlay.json').read_text());assert final_overlay=={n:sha(R/n) for n in final_overlay}
for label in ['baseline-san','fixed-normal','fixed-san']:
 old=json.loads((B/'candidate/overlay.json').read_text());first=dict(base,**{'tests/test_eval_effect_leak_slices.c':sha(B/'slices.c')});first.update({n:h for n,h in old.items() if label!='baseline-san' or n!='src/eval.c'})
 assert first==json.loads((B/'candidate'/(label+'-source-before.json')).read_text())==json.loads((B/'candidate'/(label+'-source-after.json')).read_text())
 expected=dict(base,**{'tests/test_eval_effect_leak_slices.c':sha(B/'slices.c')});expected.update({n:h for n,h in final_overlay.items() if label!='baseline-san' or n!='src/eval.c'})
 actual=json.loads((B/'corrected'/(label+'-source-before.json')).read_text());assert actual==expected==json.loads((B/'corrected'/(label+'-source-after.json')).read_text());assert actual=={n:sha(B/(label+'-source')/n) for n in actual}
 sources[label]={'base':REV,'git_inputs':len(base),'observed_inputs':len(actual),'git_blobs_match':True,'initial_and_corrected_maps_valid':True,'only_fixture_changed_between_runs':True}
a=json.loads((B/'corrected/baseline-san-source-before.json').read_text());b=json.loads((B/'corrected/fixed-san-source-before.json').read_text());assert {n for n in a.keys()|b.keys() if a.get(n)!=b.get(n)}=={'src/eval.c'}
save(B/'source-verification.json',sources)
P=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/constructor-temporaries-1149-20261130');P.mkdir(parents=True,exist_ok=False);files={}
for p in B.iterdir():
 if p.is_file() and not p.name.startswith('worker-') and not p.name.startswith('seal.') and p.name!='full-archive-interrupted.tar':files['controller/'+p.name]=p
for name in ['candidate','corrected','overlay']:
 for p in (B/name).rglob('*'):
  if p.is_file():files[name+'/'+str(p.relative_to(B/name))]=p
for label in ['baseline-san','fixed-normal','fixed-san']:
 root=B/(label+'-source')
 for folder in ['obj','bin','tests']:
  for p in (root/folder).glob('*'):
   if p.is_file() and not p.is_symlink() and p.suffix not in ['.o','.a'] and os.access(p,os.X_OK):
    with p.open('rb') as f:magic=f.read(4)
    if magic==b'\x7fELF':files['images/'+label+'/'+folder+'/'+p.name]=p
members={};images={}
for name,p in files.items():
 guard();raw=p.read_bytes();members[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
 if raw[:4]==b'\x7fELF':images[name]={**members[name],'machine':int.from_bytes(raw[18:20],'little'),'asan':b'__asan_init' in raw,'ubsan':b'__ubsan_handle_' in raw}
archive=P/'observations.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=1) as t:
 for name,p in files.items():guard();t.add(p,arcname=name,recursive=False)
with tarfile.open(archive) as t:
 ms=t.getmembers();assert len(ms)==len(members) and all(m.isfile() for m in ms)
 for m in ms:
  guard();raw=t.extractfile(m).read();assert members[m.name]=={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
manifest={'archive':str(archive),'sha256':sha(archive),'bytes':archive.stat().st_size,'member_count':len(members),'raw_bytes':sum(x['bytes'] for x in members.values()),'members':members,'images':images,'source_verification':sources,'overlay':final_overlay,'base':REV,'scope':'Private Linux ARM64 constructor/match temporary repair; original effect/evaluator sanitizer failures remain. Initial fixture refusal and correction retained. External assembler-capture helper follows original unsanitized flags.'}
save(P/'manifest.json',manifest);save(B/'artifact-manifest.json',manifest);print(json.dumps({k:v for k,v in manifest.items() if k not in ['members','images']},indent=2));print('actual_native_images',len(images))
