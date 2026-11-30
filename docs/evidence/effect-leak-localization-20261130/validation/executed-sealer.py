from pathlib import Path
import hashlib,json,os,subprocess,tarfile,time
B=Path(__file__).resolve().parent;R=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def guard():
 w=json.loads((B/'worker-fixed.json').read_text());assert w['lease']['current'] and w['fence']==111 and w['conservative_expires_ms']/1000>time.time()+20
sources={};bases={}
for label,revision in [('prior','bbff85ada6424ecd4857a9f3548c8f8088c15171'),('current','a8bcc022ae81d4c56e1f276763d84249d762657f')]:
 guard()
 with tarfile.open(B/(label+'-source.tar')) as t:base={m.name:hashlib.sha256(t.extractfile(m).read()).hexdigest() for m in t if m.isfile()}
 bases[label]=base;p=subprocess.Popen(['/usr/bin/git','cat-file','--batch'],cwd=R,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 for name,want in base.items():
  p.stdin.write((revision+':'+name+'\n').encode());p.stdin.flush();h=p.stdout.readline().split();assert len(h)==3 and h[1]==b'blob';raw=p.stdout.read(int(h[2]));assert p.stdout.read(1)==b'\n' and hashlib.sha256(raw).hexdigest()==want
 p.stdin.close();assert p.wait()==0
 expected=dict(base,**{'tests/test_eval_effect_leak_slices.c':sha(B/'slices.c')});before=json.loads((B/'slices'/(label+'-source-before.json')).read_text());assert before==expected==json.loads((B/'slices'/(label+'-source-after.json')).read_text());sources[label]={'revision':revision,'git_inputs':len(base),'observed_inputs':len(before),'git_blobs_match':True,'before_after_equal':True}
overlay=json.loads((B/'candidate/overlay.json').read_text());assert overlay=={n:sha(R/n) for n in overlay}
for label in ['baseline-san','fixed-normal','fixed-san']:
 expected=dict(bases['current'],**{'tests/test_eval_effect_leak_slices.c':sha(B/'slices.c')})
 expected.update({n:h for n,h in overlay.items() if label!='baseline-san' or n!='src/eval.c'})
 before=json.loads((B/'candidate'/(label+'-source-before.json')).read_text());after=json.loads((B/'candidate'/(label+'-source-after.json')).read_text());assert before==after==expected
 sources[label]={'base':'a8bcc022ae81d4c56e1f276763d84249d762657f','inputs':len(before),'before_after_and_overlay_equal':True}
a=json.loads((B/'candidate/baseline-san-source-before.json').read_text());b=json.loads((B/'candidate/fixed-san-source-before.json').read_text());assert {n for n in a.keys()|b.keys() if a.get(n)!=b.get(n)}=={'src/eval.c'}
save(B/'source-verification.json',sources)
P=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/effect-leak-localization-20261130');P.mkdir(parents=True,exist_ok=False);files={}
for p in B.iterdir():
 if p.is_file() and not p.name.startswith('worker-') and not p.name.startswith('seal-repair.') and p.suffix in ['.py','.c','.mk','.json','.md','.stdout','.stderr','.tar']:
  files['controller/'+p.name]=p
for name in ['slices','candidate']:
 for p in (B/name).rglob('*'):
  if p.is_file():files[name+'/'+str(p.relative_to(B/name))]=p
for label in ['prior','current','baseline-san','fixed-normal','fixed-san']:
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
manifest={'archive':str(archive),'sha256':sha(archive),'bytes':archive.stat().st_size,'member_count':len(members),'raw_bytes':sum(x['bytes'] for x in members.values()),'members':members,'images':images,'source_verification':sources,'overlay':overlay,'base':'a8bcc022ae81d4c56e1f276763d84249d762657f','production_change':'Only public call_function constructor ownership changes from NULL to env; return export/context restore unchanged.','scope':'Private Linux ARM64 repair acceptance; broader effect/evaluator leak failures remain.'}
save(P/'manifest.json',manifest);save(B/'artifact-manifest.json',manifest);print(json.dumps({k:v for k,v in manifest.items() if k not in ['members','images']},indent=2));print('actual_native_images',len(images))
