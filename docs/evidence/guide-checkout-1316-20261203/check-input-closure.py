"""I verify my proposed sparse inputs as data without executing a compiler."""
import hashlib,json,posixpath,subprocess,sys
from pathlib import Path
import yaml
root=Path(__file__).resolve().parents[3];out=Path(__file__).resolve().parent
sha=lambda raw:hashlib.sha256(raw).hexdigest()
workflow=(root/'.github/workflows/userguide_pages.yml').read_text();before=(out/'workflow-before.yml').read_text()
original=yaml.load(before,Loader=yaml.BaseLoader);current=yaml.load(workflow,Loader=yaml.BaseLoader)
steps=current['jobs']['build']['steps'];added=[s for s in steps if s.get('name')=='I retain my guide qualification evidence'];assert len(added)==1 and added[0]['if']=='always()'
assert added[0]['with']['path'].splitlines()==['.test_output/userguide-ci/','build/userguide/html/']
steps.remove(added[0]);checkout=steps[0];assert checkout['name']=='Checkout';patterns=checkout.pop('with');assert patterns['sparse-checkout-cone-mode']=='false'
roots=['docs/evidence/'+name+'/'for name in ['capture-complete-hosted-20261122', 'gas246-identified-x86-20261121', 'gas246-regression-20261121', 'capture-diagnostic-checkpoint-20261121', 'capture-hosted-20261122', 'capture-reap-polling-20261122', 'response-native-fixture-20261122', 'capture-darwin-20261121']]
assert patterns['sparse-checkout'].splitlines()==['/*','!/docs/evidence/*']+['/'+name for name in roots]
assert current==original
actual_patterns=subprocess.check_output(['git','sparse-checkout','list'],cwd=root,text=True,timeout=30).splitlines();assert actual_patterns==patterns['sparse-checkout'].splitlines()
checkout_name='      - name: Checkout';cache_name='      - name: Cache module objects';upload_name='      - name: I retain my guide qualification evidence';failure_name='      - name: I retain failed user guide capture evidence'
new_checkout=workflow[workflow.index(checkout_name):workflow.index(cache_name)];old_checkout=before[before.index(checkout_name):before.index(cache_name)];upload=workflow[workflow.index(upload_name):workflow.index(failure_name)]
assert workflow.replace(new_checkout,old_checkout,1).replace(upload,'',1)==before
for step in steps:
 if 'run' in step:subprocess.run(['bash','-n'],input=step['run'].encode(),check=True)
raw=subprocess.check_output(['git','ls-tree','-rz','HEAD'],cwd=root,timeout=60);selected={};excluded_count=0;excluded_digest=hashlib.sha256()
for row in raw.split(b'\0'):
 if not row:continue
 info,name=row.split(b'\t',1);name=name.decode();mode,kind,oid=info.decode().split();assert kind=='blob'
 if not name.startswith('docs/evidence/') or any(name.startswith(prefix)for prefix in roots):selected[name]=dict(mode=mode,parent_git_blob=oid,working_bytes=(root/name).lstat().st_size)
 else:excluded_count+=1;excluded_digest.update(row+b'\0')
flags=subprocess.check_output(['git','ls-files','-t','-z'],cwd=root,timeout=60).split(b'\0');present={row[2:].decode()for row in flags if row and row[:2]==b'H '};assert present==set(selected)
assert all((root/name).is_file() or (root/name).is_symlink() for name in selected)
manifest_path=root/roots[0]/'manifest.json';manifest_raw=manifest_path.read_bytes();assert sha(manifest_raw)=='1e9c5d0da4b187f976607d487fcf8c6cdec203516060ac4d88c7817a6878c489'
artifacts={}
for entry in json.loads(manifest_raw)['files']:
 relative=posixpath.normpath(roots[0]+entry['artifact']);assert relative in selected and any(relative.startswith(prefix)for prefix in roots)
 path=root/relative;assert not path.is_symlink();packed=path.read_bytes();assert len(packed)==entry['compressed_bytes'] and sha(packed)==entry['compressed_sha256']
 artifacts[relative]=dict(bytes=len(packed),sha256=sha(packed))
(out/'selected-inputs.json').write_text(json.dumps(selected,indent=2)+'\n')
report=dict(control_interpreter=sys.executable,checker_sha256=sha(Path(__file__).read_bytes()),checkout_workflow_sha256=sha(workflow.encode()),before_workflow_sha256=sha(before.encode()),parent=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),selected_files=len(selected),selected_bytes=sum(row['working_bytes']for row in selected.values()),excluded_files=excluded_count,excluded_identities_sha256=excluded_digest.hexdigest(),selected_manifest_sha256=sha((out/'selected-inputs.json').read_bytes()),capture_manifest_sha256=sha(manifest_raw),capture_manifest_entries=len(json.loads(manifest_raw)['files']),capture_artifacts=artifacts,all_non_evidence_inputs_preserved=True,actual_sparse_patterns=actual_patterns,all_original_workflow_bytes_recovered=True,actual_sparse_index_matches_proposal=True,all_capture_manifest_artifacts_preserved=True,all_original_workflow_steps_conditions_permissions_and_commands_preserved=True,additive_evidence_step_only=True,shell_syntax_passed=True,native_product_execution=False,guide_pipeline_accepted=False,release_accepted=False)
(out/'input-closure-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items()if k!='capture_artifacts'}))
