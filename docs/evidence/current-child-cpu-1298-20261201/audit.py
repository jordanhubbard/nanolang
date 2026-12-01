from pathlib import Path
import os,json,hashlib,subprocess,re,shutil
q=Path(__file__).resolve().parent;root=q/'source';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();save=lambda p,a:p.write_text(json.dumps(a,indent=2)+'\n')
head=json.loads((q/'setup.json').read_text())['source'];raw=subprocess.check_output(['git','ls-tree','-rz',head],cwd='/home/jkh/Src/nanolang');canonical={};missing=[]
for row in raw.split(b'\0'):
 if not row:continue
 meta,name=row.split(b'\t',1);name=os.fsdecode(name)
 if name.startswith('docs/'):continue
 p=root/name;mode,kind,oid=meta.decode().split();assert kind=='blob'
 if not p.exists() and not p.is_symlink():missing.append(name);continue
 data=os.fsencode(os.readlink(p)) if mode=='120000' else p.read_bytes()
 assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==oid,name
 canonical[name]=sha(p)
assert not missing;save(q/'canonical-inputs.json',canonical)
prior=q.parent/'cleanup-final-only-notrace-1298-20261201';prior_result=json.loads((prior/'reference/result.json').read_text());assert prior_result['image_sha256']==sha(root/'bin/nanoc_c')
assert prior_result['image_sha256']==sha(prior/'reference/nanoc_c')
shutil.copyfile(prior/'readback.json',q/'prior-cold-reference-readback.json');shutil.copyfile(prior/'build-reference/command.stdout',q/'prior-cold-build.stdout');shutil.copyfile(prior/'build-reference/command.stderr',q/'prior-cold-build.stderr')
child=json.loads((q/'child-analysis.json').read_text())['child_pid'];blocks=(q/'diagnostic/command/cpu-profile/script.stdout').read_text().split('\n\n');dsos=set()
for b in blocks:
 if re.match(r'^\S+\s+'+str(child)+r'\s+',b):dsos.update(re.findall(r'\((/[^)]+)\)',b))
images=q/'sampled-child-images';images.mkdir(exist_ok=True);identities={}
for i,name in enumerate(sorted(dsos)):
 p=Path(name)
 if p.is_file():
  out=images/(str(i)+'-'+p.name);shutil.copyfile(p,out);assert sha(out)==sha(p);identities[name]={'sha256':sha(out),'bytes':out.stat().st_size,'copy':str(out.relative_to(q))}
save(q/'sampled-child-images.json',identities)
save(q/'audit.json',{'qualification':False,'all_canonical_inputs_present':True,'canonical_inputs':len(canonical),'all_Git_blobs_verified':True,'current_image_matches_actual_prior_cold_reference_and_result':True,'actual_selected_child_image_copies':len(identities),'before_after_guard_equal':json.loads((q/'guard.json').read_text())['equal'],'limitations':['Before/after guards do not capture obj/cache changes during module preparation','Full root-inherited product environment not snapshotted; only Make exports/explicit overrides recorded','No direct child UID/capability receipt; compiler UID1000 recorded and child inherits via ordinary fork','PMU1-only samples may omit execution on other CPU type; no affinity was pinned','Source export plus reused provider directories is diagnostic, not cold qualification']})
print((q/'audit.json').read_text())
