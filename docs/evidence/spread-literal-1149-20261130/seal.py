from pathlib import Path
import hashlib,json,tarfile,time,datetime,shutil
Q=Path(__file__).resolve().parent;W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
P=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/spread-literal-1149-20261130');P.mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def guard():
 w=json.loads((Q/'worker.json').read_text());assert w['lease']['current'] and w['fence']==123
 assert datetime.datetime.fromisoformat(w['expires'][:26]+'+00:00').timestamp()>time.time()+20
for n in ['fixed-state.json','offset-state.json','accepted-baseline/baseline-state.json','offset-baseline/baseline-state.json']:assert json.loads((Q/n).read_text())['phase']=='complete'
for n in ['claude-review.json','claude-offset-review.json']:assert json.loads((Q/n).read_text())['result']
final={}
for n in ['src/eval.c','tests/test_eval_record_binding_ownership.c']:
 p=Q/'final-source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(W/n,p);final[n]=sha(p)
(Q/'final-source.json').write_text(json.dumps(final,indent=2)+'\n')
files=sorted(p for p in Q.rglob('*') if p.is_file() and p.name not in ['seal.stdout','seal.stderr','manifest.json','seal-result.json'])
manifest={str(p.relative_to(Q)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files};guard()
archive=P/'observations.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=6) as t:
 for p in files:
  guard();t.add(p,arcname=str(p.relative_to(Q)),recursive=False)
seen=set();raw=0;images=[]
with tarfile.open(archive,'r:gz') as t:
 for m in t:
  guard();f=t.extractfile(m);h=hashlib.sha256();size=0;prefix=b''
  for b in iter(lambda:f.read(1024*1024),b''):
   if not prefix:prefix=b[:256]
   h.update(b);size+=len(b)
  assert manifest[m.name]=={'bytes':size,'sha256':h.hexdigest()};seen.add(m.name);raw+=size
  if prefix[:4]==b'\x7fELF':images.append({'path':m.name,'elf_type':int.from_bytes(prefix[16:18],'little'),'machine':int.from_bytes(prefix[18:20],'little'),'bytes':size})
assert seen==set(manifest);assert final=={n:sha(W/n) for n in final}
r={'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'members':manifest,'raw_bytes':raw,'elf_images_and_objects':images,'final_source':final,'scope':'I retain the source-b824b2 baseline, two changed physical source files, initial admission refusals, accepted red controls, both fresh positive provider/source profiles and final offset fixture validation. Original full evaluator source remains unchanged and completes134 cases; fullSAN still fails157766/4180, effects2326/67. Three deliberately wrong offset controls produce expected real ASan use-after-free failures, not shipped defects. Final fixture refinements reuse unchanged fresh native providers; full original target source/runtime are unchanged by that refinement.','instrumentation_boundary':'My original Makefile intentionally filters sanitizer flags from the external assembler-capture helper. I do not call that helper sanitized, and distinguish it from strictSAN common/runtime/test objects and the real FFI image.'}
for p in [Q,P]:(p/'manifest.json').write_text(json.dumps(r,indent=2)+'\n')
s={'verified':True,'bytes':r['bytes'],'sha256':r['sha256'],'members':len(manifest),'raw_bytes':raw,'elf_images_and_objects':len(images)};(Q/'seal-result.json').write_text(json.dumps(s,indent=2)+'\n');print(json.dumps(s,indent=2))
