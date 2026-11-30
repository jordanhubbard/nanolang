from pathlib import Path
import json,tarfile,hashlib,datetime,time,shutil
Q=Path(__file__).resolve().parent
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
P=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/c-list-return-1149-20261130');P.mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def guard():
 w=json.loads((Q/'worker.json').read_text());assert w['lease']['current'] and w['fence']==126
 assert datetime.datetime.fromisoformat(w['expires'][:26]+'+00:00').timestamp()>time.time()+20
assert json.loads((Q/'isolated/state.json').read_text())['phase']=='complete';assert json.loads((Q/'claude-review.json').read_text())['result']
shutil.copyfile(W/'tests/test_eval.c',Q/'corrected-test_eval.c');source_sha=sha(Q/'corrected-test_eval.c');files=[]
for p in Q.rglob('*'):
 if not p.is_file() or p.name in ['seal.stdout','seal.stderr','manifest.json','seal-result.json','source.tar']:continue
 parts=p.relative_to(Q).parts
 if 'normal-source' in parts or 'san-source' in parts:
  pos=next(i for i,v in enumerate(parts) if v in ['normal-source','san-source']);rel='/'.join(parts[pos+1:])
  if rel not in ['tests/test_eval.c','tests/returned_box_slice.c','tests/list_return_slice.c','tests/test_eval_match_miss_child']:continue
 files.append(p)
files.sort();manifest={str(p.relative_to(Q)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files};guard();archive=P/'observations.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=6) as t:
 for p in files:guard();t.add(p,arcname=str(p.relative_to(Q)),recursive=False)
seen=set();raw=0;images=[]
with tarfile.open(archive,'r:gz') as t:
 for m in t:
  guard();h=hashlib.sha256();size=0;prefix=b'';f=t.extractfile(m)
  for b in iter(lambda:f.read(1024*1024),b''):
   if not prefix:prefix=b[:256]
   h.update(b);size+=len(b)
  assert manifest[m.name]=={'bytes':size,'sha256':h.hexdigest()};seen.add(m.name);raw+=size
  if prefix[:4]==b'\x7fELF':images.append({'path':m.name,'elf_type':int.from_bytes(prefix[16:18],'little'),'machine':int.from_bytes(prefix[18:20],'little'),'bytes':size})
assert seen==set(manifest);assert source_sha==sha(W/'tests/test_eval.c')
r={'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'members':manifest,'raw_bytes':raw,'elf_images':images,'source_sha256':source_sha,'provider_archive':'27423bf45da4b6b1ae653a3d13577dd60bae607ebf81e7fea8acd5303c7bdf4e','scope':'I qualify one additional C-owned raw-list-held Item after all original alias/survival assertions. Both corrected independent profile trees complete the original134-method suite; fullSAN remains127337/3377. Original scalar/record/string/provider sources and native objects are unchanged. The prior100Box contribution is30300/800; this one Item adds129/3. Both managed-label object/exact-byte controls pass.','launcher_failure':'The first list controller shared source inodes and overwrote one generated observer source, which its after-guard refused. I preserve its actual changed source, restore exact bytes from the verified archive and confirm all old source/provider maps. The independently copied corrected trees use a unique observer path. Only corrected isolated/state complete qualifies the final source.'}
for p in [Q,P]:(p/'manifest.json').write_text(json.dumps(r,indent=2)+'\n')
s={'verified':True,'bytes':r['bytes'],'sha256':r['sha256'],'members':len(manifest),'raw_bytes':raw,'elf_images':len(images)};(Q/'seal-result.json').write_text(json.dumps(s,indent=2)+'\n');print(json.dumps(s,indent=2))
