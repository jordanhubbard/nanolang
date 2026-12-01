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
prior=q.parent/'journal-reuse-singlelookup-1298-20261201';prior_result=json.loads((prior/'emitter/result.json').read_text());assert prior_result['image_sha256']==sha(root/'bin/nanoc_c')
assert prior_result['image_sha256']==sha(prior/'source/bin/nanoc_c')
for name in ['source-before.json','source-after.json','state.json']:
 shutil.copyfile(prior/name,q/('candidate-origin-'+name))
save(q/'candidate-origin.json',{'image_sha256':sha(root/'bin/nanoc_c'),'retained_original_candidate_emitter_result':prior_result,'incremental_normal_origin_not_cold':True,'compiler_build_log_sha256':sha(prior/'build/command.stdout')})
child=json.loads((q/'child-analysis.json').read_text())['child_pid'];blocks=(q/'diagnostic/command/cpu-profile/script.stdout').read_text().split('\n\n');dsos=set()
for b in blocks:
 if re.match(r'^\S+\s+'+str(child)+r'\s+',b):dsos.update(re.findall(r'\((/[^)]+)\)',b))
images=q/'sampled-child-images';images.mkdir(exist_ok=True);identities={}
for i,name in enumerate(sorted(dsos)):
 p=Path(name)
 if p.is_file():
  out=images/(str(i)+'-'+p.name);shutil.copyfile(p,out);assert sha(out)==sha(p);identities[name]={'sha256':sha(out),'bytes':out.stat().st_size,'copy':str(out.relative_to(q))}
save(q/'sampled-child-images.json',identities)
save(q/'sampled-image-copy-scope.json',{'sampled_absolute_paths':sorted(dsos),'absolute_path_count':len(dsos),'copied_count':len(identities),'missing_absolute_paths':sorted(set(dsos)-set(identities)),'note':'Only sampled absolute DSO paths are copied; unresolved/nonabsolute frames are not closed by this inventory.'})
save(q/'audit.json',{'qualification':False,'producer_script_sha256':sha(Path(__file__)),'all_canonical_inputs_present':True,'canonical_inputs':len(canonical),'all_non_docs_Git_blobs_verified':True,'current_image_matches_actual_candidate_result_and_retained_image':True,'actual_selected_child_image_copies':len(identities),'before_after_guard_equal':json.loads((q/'guard.json').read_text())['equal'],'limitations':['Byte-content guards exclude docs, modes and untracked extras outside bin/lib; obj/cache changes during module preparation are not closed','Controlled full product environment is recorded; the outer env-i launch command is a separately retained post-execution tool receipt','Compiler UID1000 and zero permitted/effective/ambient capabilities recorded; supervised child inherits via ordinary fork, without a separate child credential receipt','PMU1-only samples may omit execution on other CPU type; no affinity was pinned','Fresh source export with retained exact bin/lib and empty initial obj/cache is diagnostic, not cold qualification']})
print((q/'audit.json').read_text())
