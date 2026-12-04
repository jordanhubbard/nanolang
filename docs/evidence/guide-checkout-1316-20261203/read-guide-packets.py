"""I bind my guide outputs to their exact proposed tree without release acceptance."""
import argparse,gzip,hashlib,json,posixpath,re,stat,struct,subprocess,zipfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for name in ['root','repo','out']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();assert not a.out.exists()and not a.out.is_symlink()
HEAD='3c194c5d595f1e6b680751df3b4e94e9deef0719';SOURCE='8631b7b6e73ed56d8abdb4aaf1c702d0b9788d98';RUN=47240680497
sha=lambda raw:hashlib.sha256(raw).hexdigest();load=lambda name:json.loads((a.root/name).read_text());git=lambda *v:subprocess.check_output(['git',*v],cwd=a.repo)
run=load('run.json');assert (run['id'],run['head_sha'],run['run_attempt'],run['event'],run['status'],run['conclusion'])==(RUN,HEAD,1,'pull_request','completed','success')
assert git('rev-parse',HEAD+'^{tree}')==git('rev-parse',SOURCE+'^{tree}')
assert git('rev-parse',SOURCE+'^1').decode().strip()=='dc25038ca2c07f38bc514f1ea78998b95d7f409b'and git('rev-parse',SOURCE+'^2').decode().strip()==HEAD
workflow=git('show',SOURCE+':.github/workflows/userguide_pages.yml');assert sha(workflow)=='a282c440e6a029b019e7882440057add6b761faaf2eb1229f15e79cb2dace656'
jobs=load('jobs.json');assert jobs['total_count']==len(jobs['jobs'])==2
assert {(j['name'],j['status'],j['conclusion'])for j in jobs['jobs']}=={('build','completed','success'),('deploy','completed','skipped')}
assert all(j['run_id']==RUN and j['head_sha']==HEAD and j['run_attempt']==1 for j in jobs['jobs'])
metadata=load('artifacts.json');assert metadata['total_count']==len(metadata['artifacts'])==2
assert {(m['id'],m['name'])for m in metadata['artifacts']}=={(15791367791,'userguide-qualification-47240680497-1'),(15790962590,'capture-assembler-build-Linux-X64-70abd905b768')}
packets={};receipts=[]
for m in metadata['artifacts']:
 assert not m['expired']and m['workflow_run']['id']==RUN and m['workflow_run']['head_sha']==HEAD
 raw=(a.root/(str(m['id'])+'.zip')).read_bytes();assert len(raw)==m['size_in_bytes']and 'sha256:'+sha(raw)==m['digest']
 with zipfile.ZipFile(a.root/(str(m['id'])+'.zip'))as z:
  names=z.namelist();assert len(names)==len(set(names))and z.testzip()is None
  assert all(not Path(n).is_absolute()and '..'not in Path(n).parts and '\\'not in n for n in names)
  assert all(not i.is_dir()and stat.S_IFMT(i.external_attr>>16)in [0,stat.S_IFREG]for i in z.infolist())
  files={n:z.read(n)for n in names}
 manifest={n:dict(bytes=len(raw),sha256=sha(raw))for n,raw in files.items()};assert manifest==load(str(m['id'])+'-members.json')
 packets[m['id']]=files;receipts.append(dict(artifact=m['id'],zip_bytes=len(raw),zip_sha256=sha(raw),members=len(files)))
q=packets[15791367791];c=packets[15790962590];toolchain=json.loads(q['.test_output/userguide-ci/toolchain.json']);queries={x['label']:x for x in toolchain['queries']}
expected=['revision','system','compiler-version','compiler-selects-as','compiler-as-version','path-as-version','compiler-selects-ld','compiler-ld-version','path-ld-version','make-version'];assert len(queries)==len(toolchain['queries'])==10 and set(queries)==set(expected)
assert all(x.get('returncode')==0 and 'error'not in x and not x.get('stderr')for x in queries.values());assert queries['revision']['stdout'].strip()==SOURCE
log=q['.test_output/userguide-ci/validation.log'].decode();assert re.findall(r'^userguide-check: (\d+) snippet\(s\) passed$',log,re.M)==['40']
html={n:raw for n,raw in q.items()if n.endswith('.html')};assert len(html)==78 and 'build/userguide/html/index.html'in html
assert all(b'<!doctype html>'in raw.lower()and b'<html'in raw.lower()for raw in html.values())
result=json.loads(c['.test_output/capture-assembler-ci/result.json']);identity=json.loads(c['.test_output/capture-assembler-checks/identity.json']);profile=json.loads(c['.test_output/capture-assembler-ci/validated-profile.json'])
assert identity==dict(artifact_name='capture-assembler-build-Linux-X64-70abd905b768',event_sha=SOURCE)
assert result['settings_unchanged']and result['compiler_before']==result['compiler_after'];assert result['compiler_before']['sha256']==queries['compiler-version']['executable_sha256']=='864711037b900acdb7a449cf48d912cefa935b527fb60c767ccb956779e66136'
assert result['capture_source_sha256']==sha(git('show',SOURCE+':src/module_builder.c'))=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc'
assert sha(c['obj/test_module_generation_probe'])==result['probe_sha256'];assert sha(c['.test_output/capture-assembler-ci/selected-as'])==result['selected_assembler']['sha256']==queries['compiler-as-version']['executable_sha256']=='7e9edb4b7fc0c7ce97fbcdd4ecb63e3eb1c1663e2452cd32ce0249110b253bf5'
for name in ['obj/test_module_generation_probe','bin/nano_as_capture.so','.test_output/capture-assembler-ci/selected-as']:
 raw=c[name];assert raw[:6]==b'\x7fELF\x02\x01'and struct.unpack_from('<H',raw,18)[0]==62
controls=c['.test_output/capture-assembler-checks/controls.log'].decode();assert re.search(r'^Ran 8 tests in [^\n]+\n\nOK(?:\n|$)',controls,re.M)
base='docs/evidence/capture-complete-hosted-20261122/';manifest_raw=git('show',SOURCE+':'+base+'manifest.json');assert sha(manifest_raw)==result['profile_origin']['manifest_sha256']=='1e9c5d0da4b187f976607d487fcf8c6cdec203516060ac4d88c7817a6878c489'
entry,=[x for x in json.loads(manifest_raw)['files']if x['path']=='observer/hosted-fixed-45009129801/fixed-as246/build.json'];packed=git('show',SOURCE+':'+posixpath.normpath(base+entry['artifact']));assert len(packed)==entry['compressed_bytes']and sha(packed)==entry['compressed_sha256'];raw=gzip.decompress(packed);assert len(raw)==entry['bytes']and sha(raw)==entry['sha256'];assert json.loads(raw)==profile
report=dict(run=RUN,pr_head=HEAD,actual_checkout=SOURCE,identical_trees=True,workflow_sha256=sha(workflow),packets=receipts,complete_zip_bytes=sum(x['zip_bytes']for x in receipts),members=sum(x['members']for x in receipts),snippet_cases=40,html_pages=78,capture_control_methods=8,actual_elf_x64_images=3,retained_profile_metadata_matches_immutable_manifest=True,reused_gas_cases=profile['gas_cases'],gas_rerun=False,deploy_job_skipped=True,api_step_receipts_available=all(bool(j['steps'])for j in jobs['jobs']),step_outcomes_invented=False,acceptance_basis='I verify successful build/skipped deploy job metadata and actual functional outputs; the job API omits individual step records.',ci_checkout_file_count_or_seconds_accepted=False,complete_tool_or_sdk_closure=False,full_platform_accepted=False,release_accepted=False,reader_native_product_execution=False,guide_pipeline_outputs_accepted=True)
with a.out.open('x')as output:output.write(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
