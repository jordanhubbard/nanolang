from pathlib import Path
import json,hashlib,zipfile,io,subprocess,sys,re,struct
q=Path(__file__).parent;w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');head='ee02fcfa84b40f506fa3dae6e9ddceb983e1bf40';base='faeddf3e1baa6804102c7fce94421ad8d021808c';sha=lambda v:hashlib.sha256(v).hexdigest();blob=lambda n,rev=head:subprocess.check_output(['git','show',rev+':'+n],cwd=w)
a=json.loads((q/'artifacts.json').read_text())['artifacts'][0];run=json.loads((q/'run-final.json').read_text());jobs=json.loads((q/'jobs-final.json').read_text())['jobs'];assert a['id']==15463049107 and a['workflow_run']['id']==46600684810 and a['workflow_run']['head_sha']==head and not a['expired'];assert run['head_sha']==head and run['status']=='completed' and run['conclusion']=='success' and run['run_attempt']==1;assert len(jobs)==1 and jobs[0]['id']==142480841930 and jobs[0]['conclusion']=='success' and all(s['conclusion']=='success' for s in jobs[0]['steps'])
path=q/'diagnostic.zip';assert path.stat().st_size==a['size_in_bytes'] and 'sha256:'+sha(path.read_bytes())==a['digest'];sys.path.insert(0,str(w/'scripts'));import ci_current_shadow_cleanup as observer
assert (w/'scripts/ci_current_shadow_cleanup.py').read_bytes()==blob('scripts/ci_current_shadow_cleanup.py')
with zipfile.ZipFile(path) as z:
 prefix=json.loads((q/'prefix.json').read_text())['prefix'];load=lambda n:json.loads(z.read(prefix+n));read=lambda n:z.read(prefix+n)
 nested=read('original-artifact.zip');assert len(nested)==72817275 and sha(nested)=='398f7824b7487d673c2ed71d6fdd089cff821ae0a470bf18adc756e4cb302c77'
 with zipfile.ZipFile(io.BytesIO(nested)) as original:
  pre='nanolang/nanolang/';receipt=json.loads(original.read(pre+'bin/nanoc_bootstrap.json'));root=receipt['root'];guard=pre+'.test_output/c-repair-original-gates/';assert original.read(guard+'revision.txt').decode().strip()==base
  expected={root+'/'+n:h for n,h in receipt['sources'].items()};expected.update({root+'/bin/'+n:h for n,h in receipt['tools'].items()});expected.update({root+'/bin/'+n:h for n,h in receipt['artifacts'].items()});expected.update(receipt['hosts']);expected.update(json.loads(original.read(guard+'tools-before.json')));expected.update({root+'/bin/'+n:h for n,h in json.loads(original.read(guard+'images-before.json')).items()});assert len(receipt['hosts'])==6 and load('original-identities.json')==expected
  assert load('selected-toolchain-before-restore.json')==json.loads(original.read(pre+'.test_output/retirement/capture-toolchain.json'))
  assert read('nanoc_c-reference-not-executed')==original.read(pre+'bin/nanoc_c')
 before=load('original-identities.json');observed=load('observed-before.json');after=load('observed-after.json');assert observed==after
 originals={n:read('observation-sources/'+Path(n).name+'.original') for n in ['src/env.c','src/main.c']};original_journal=read('observation-sources/value_journal.inc.original');assert original_journal==blob('src/eval/value_journal.inc',base)
 for n,data in originals.items():assert data==blob(n,base)
 derived={n:read('observation-sources/'+Path(n).name) for n in originals};assert {n:sha(data) for n,data in derived.items()}==observer.EXPECTED_DERIVATIVE
 assert observer.audit_clones(originals['src/env.c'].decode(),original_journal.decode(),derived['src/env.c'].decode(),original_journal.decode())==load('computed-source-proof.json')
 changed={p for p in before if observed[p]!=before[p]};assert changed=={root+'/src/env.c',root+'/src/main.c',root+'/bin/nanoc_c'}
 for n,data in derived.items():assert observed[root+'/'+n]==sha(data)
 tree=load('product-tree-guard.json');assert tree['baseline']==base and tree['observer']==head and set(tree['excluded_observer_files'])==observer.OBSERVERS
 for n,digest in load('observer-inputs.json').items():assert sha(blob(n))==digest,n
 images={}
 for n,kind in [('nanoc_c',2),('env.o',1),('main.o',1)]:
  data=read(n);assert data[:4]==bytes.fromhex('cffaedfe') and struct.unpack_from('<I',data,4)[0]==0x0100000c and struct.unpack_from('<I',data,12)[0]==kind;images[n]={'bytes':len(data),'sha256':sha(data),'MachO64_ARM64':True};assert load('build.json')['images'][{'nanoc_c':'bin/nanoc_c','env.o':'obj/env.o','main.o':'obj/main.o'}[n]]==sha(data)
 assert images['nanoc_c']['sha256']==observed[root+'/bin/nanoc_c']
 restored=load('cache-alias-restoration.json');assert len(restored)==6 and len({r['cache'] for r in restored})==6;preserved=0
 for r in restored:
  assert r['unique_content_match']
  for rel,entry in r['entries'].items():
   if entry.get('directory'):continue
   data=read(r['preserved_mirror']+'/'+rel);assert len(data)==entry['bytes'] and sha(data)==entry['sha256'];preserved+=1
 assert 'cache-before-calibrations.json' in {n.removeprefix(prefix) for n in z.namelist()} and load('cache-before-emitter.json')
 raw=q/'raw-readback';raw.mkdir();calibrations={}
 for label in ['array','record']:
  p=raw/(label+'.stderr');p.write_bytes(read(label+'/command.stderr'));r=observer.phase_readback(p,calibration=True);assert r==load(label+'/verified.json');calibrations[label]={'completed':True,'phases':len(r['phases']),'gc_rows':r['gc_rows']}
 rb=load('emitter/readback.json');p=raw/'emitter.stderr';p.write_bytes(read('emitter/compiler.stderr'));replayed=observer.phase_readback(p,rb['pid']);assert replayed==rb['matching_child_readback'];assert rb['exit_code']==1 and rb['leader_exit']==1 and rb['terminal'] and rb['shadow_seconds']==10 and rb['command_timeout_seconds']==300 and rb['image_sha256']==images['nanoc_c']['sha256'];assert [r['phase'] for r in replayed['phases']]==['dispatch-start'] and replayed['gc_rows']==[];assert replayed['supervisor']['signal']==14 and replayed['supervisor']['parent_timeout'] and not replayed['supervisor']['completed'];assert not any(n.endswith('emitter/emitter-diagnostic') for n in z.namelist())
 original_log=(w.parent.parent/'evidence/original-faeddf-20261201/darwin-bootstrap.job.log').read_text();observed_log=read('build-observed.stdout').decode();flags={}
 for name in ['env','main']:
  pattern=r'\bcc -Wall[^\n]+ -c src/'+name+r'\.c -o obj/'+name+r'\.o';old=re.findall(pattern,original_log);new=re.findall(pattern,observed_log);assert len(old)==len(new)==1 and old==new;flags[name]=old[0]
 for n in ['artifact-metadata.stdout','build.json','computed-source-proof.json','product-tree-guard.json','emitter/readback.json','emitter/result.json','observer-inputs.json']:(raw/Path(n).name).write_bytes(read(n))
 result={'source':base,'head':head,'run':run['id'],'artifact':a['id'],'zip_bytes':path.stat().st_size,'zip_sha256':a['digest'][7:],'members':len(z.namelist()),'whole_zip_crc_and_member_sha_verified':True,'baseline_zip_sha_verified':True,'recorded_before_after_identities':len(before),'only_expected_three_identity_changes':True,'selected_toolchain_matches_original':True,'source_clones_and_pins_verified':True,'preserved_cache_files_verified':preserved,'actual_images':images,'calibrations':calibrations,'compiler_commands_match_original':flags,'original_command_exit':1,'original_command_seconds':300,'shadow_seconds':10,'large_supervisor':replayed['supervisor'],'large_phases':['dispatch-start'],'large_gc_rows':[],'large_cleanup_duration_known':False,'completed_body_count_known':False,'whole_release':False,'limits':['observer changes timing/codegen','cache context is restored and calibration-warmed','recorded guards/API origin are not bit-reproducible object or full SDK/kernel proof','supervisor reap time is not kill time']}
 (q/'verified.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
