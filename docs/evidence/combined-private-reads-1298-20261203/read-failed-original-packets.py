"""I retain failed original gates without admitting them as passing cohorts."""
from pathlib import Path
import hashlib,json,subprocess,sys,zipfile,re,struct
import argparse
parser=argparse.ArgumentParser(description=__doc__)
for name in ['repo','root','out']:parser.add_argument('--'+name,type=Path,required=True)
args=parser.parse_args()
repo=args.repo.resolve();base=args.root.resolve();out=args.out.resolve()
assert out.is_dir()
product='6da08eace402a19ebac72a3ea5d5fe3260b1d6a4'
sha=lambda b:hashlib.sha256(b).hexdigest()
sys.path.insert(0,str(repo/'scripts'))
import ci_selfhosted_compound_audit as guard
assert sha((repo/'scripts/ci_selfhosted_compound_audit.py').read_bytes())=='889be5cbbe7fcbdfd05a40dac7076f6f88413f5c253c3f5e205d41972391259b'
snap=sorted(base.glob('snapshot-*'))[-1]
artifacts=json.loads((snap/'artifacts.json').read_text())['artifacts']
source_tree=subprocess.check_output(['git','ls-tree','-r',product],cwd=repo)
source_ids={}
for row in source_tree.splitlines():
 meta,name=row.split(b'\t',1);source_ids[name.decode()]=meta.split()[2].decode()
with zipfile.ZipFile(base/'15812373275.zip') as first:
 receipt_names=set(json.loads(first.read('nanolang/nanolang/bin/nanoc_bootstrap.json'))['sources'])
source_ids={n:oid for n,oid in source_ids.items() if n in receipt_names}
assert len(source_ids)==1394
ids=list(dict.fromkeys(source_ids.values()))
p=subprocess.run(['git','cat-file','--batch'],input=('\n'.join(ids)+'\n').encode(),stdout=subprocess.PIPE,check=True,cwd=repo)
blobs={};offset=0
for oid in ids:
 e=p.stdout.index(b'\n',offset);head=p.stdout[offset:e].split();assert head[:2]==[oid.encode(),b'blob'];n=int(head[2]);body=p.stdout[e+1:e+1+n];assert len(body)==n and p.stdout[e+1+n:e+2+n]==b'\n';offset=e+2+n;blobs[oid]=sha(body)
assert offset==len(p.stdout)
sources={name:blobs[oid] for name,oid in source_ids.items()}
reports=[]
for cohort,jobid,aid,darwin in [('darwin-bootstrap',144832280349,15812373275,True),('linux-bootstrap',144832279869,15814280195,False)]:
 a=next(x for x in artifacts if x['id']==aid);job=json.loads((snap/(str(jobid)+'-job.json')).read_text())
 assert not a['expired'] and a['name']=='c-repair-original-'+('xcode-27' if darwin else 'ubuntu-latest')+'-bootstrap-'+product
 assert a['workflow_run']['id']==job['run_id']==47270684471
 assert a['workflow_run']['head_sha']==job['head_sha']==product
 assert job['id']==jobid and job['status']=='completed' and job['conclusion']=='failure'
 steps={x['name']:x['conclusion'] for x in job['steps']}
 assert steps['Execute the original bootstrap with its default limits']=='success'
 assert steps['Execute the original native compiler and emitter suites']=='failure'
 assert steps['Verify source and selected tool guards']=='success'
 assert steps['Check compiler line boundaries and native length work']=='skipped'
 archive=base/(str(aid)+'.zip');raw=archive.read_bytes();assert len(raw)==a['size_in_bytes'] and 'sha256:'+sha(raw)==a['digest']
 with zipfile.ZipFile(archive) as z:
  infos=z.infolist();names=[x.filename for x in infos];assert len(names)==len(set(names)) and z.testzip() is None
  assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
  manifest=[dict(name=n.filename,bytes=n.file_size,sha256=sha(z.read(n))) for n in infos]
  markers=[n for n in names if n.endswith('/bin/nanoc_bootstrap.json')];assert len(markers)==1
  pre=markers[0][:-len('bin/nanoc_bootstrap.json')];g=pre+'.test_output/c-repair-original-gates/'
  q=json.loads(z.read(markers[0]));assert q['phase']=='stage2' and q['raw_stage1_stage2_equal']
  assert q['stage_timeout_seconds']==1800 and q['shadow_timeout_seconds']==30
  assert len(q['steps'])==17 and all(r['exit_code']==0 for r in q['steps'])
  originalroot=Path(q['root'])
  for r in q['steps']:
   name=Path(r['log']).relative_to(originalroot);assert sha(z.read(pre+str(name)))==r['log_sha256']
  assert len(q['sources'])==1395
  for n,d in q['sources'].items():
   if n in sources:assert sources[n]==d
   else:assert n=='modules/index.json' and sha(z.read(pre+n))==d
  assert z.read(g+'source-tree.txt')==source_tree and z.read(g+'revision.txt').decode().strip()==product
  assert z.read(pre+'bin/nanoc_stage1.nvm')==z.read(pre+'bin/nanoc_stage2.nvm')
  for n,d in q['artifacts'].items():
   b=z.read(pre+'bin/'+n);assert sha(b)==d
   if not n.endswith('.nvm'):guard.native_image(b,darwin)
  assert len(q['hosts'])==6
  for n,d in q['hosts'].items():
   rel=guard.host_relative(originalroot,q,n,darwin);b=z.read(pre+str(rel));assert sha(b)==d;guard.native_image(b,darwin)
  images=json.loads(z.read(g+'images-before.json'));assert images==json.loads(z.read(g+'images-after.json'))
  required={'nanoc_c','nano_virt','nano_vm','nvm2c','nanoisa','nano_aot_runtime.o'};assert required<=images.keys() and images.keys()<=required|{'nano_as_capture.so'}
  for n,d in images.items():
   b=z.read(pre+'bin/'+n);assert sha(b)==d;guard.native_image(b,darwin)
  tools=json.loads(z.read(g+'tools-before.json'));assert tools==json.loads(z.read(g+'tools-after.json'))
  for i,n in enumerate(sorted(tools)):
   assert sha(z.read(g+'selected-tools/'+str(i)+'-'+Path(n).name))==tools[n]
  log=z.read(g+'native-suites.log').decode();assert len(re.findall(r'^Ran 36 tests in [^\n]+\n\nOK(?:\n|$)',log,re.M))==1
  em=re.findall(r'^Ran 0 tests in ([0-9.]+)s$',log,re.M);assert len(em)==1 and 'ERROR: setUpClass (__main__.NativeShadowEmitter)' in log
  assert 'I stopped shadow execution after 10 seconds.' in log and 'nanoc_c exited 1:' in log
  diagnostic=json.loads(z.read(g+'emitter-setup-diagnostic.json'));assert diagnostic['exit_code']==1 and not diagnostic['qualification'] and not diagnostic['command_timeout'] and diagnostic['shadow_seconds']==10
  report=dict(cohort=cohort,run=47270684471,job=jobid,artifact=aid,product=product,zip_bytes=len(raw),zip_sha256=sha(raw),members=len(names),complete_crc_and_all_member_hashes=True,git_source_comparisons=len(q['sources'])-1,generated_module_index_verified=True,all17_step_log_hashes_verified=True,stage1_stage2_raw_equal=True,bootstrap_artifacts_verified=len(q['artifacts']),retained_hosts_verified=6,production_images_verified=len(images),selected_tool_copies_verified=len(tools),native_methods_passed=36,emitter_methods_ran=0,emitter_factory_exit=1,shadow_limit_seconds=10,containing_unittest_seconds=float(em[0]),containing_elapsed_is_not_child_duration=True,frozen_diagnostic=diagnostic,full_original_cohort_accepted=False,paired_measurement_accepted=False,adopted=False,reader_kind='supplemental failed-packet custody and bootstrap subcomponent readback; not replacement of frozen platform acceptance reader')
 (out/(cohort+'-members.json')).write_text(json.dumps(manifest,indent=2)+'\n')
 (out/(cohort+'-artifact.json')).write_text(json.dumps(a,indent=2)+'\n')
 (out/(cohort+'-job.json')).write_text(json.dumps(job,indent=2)+'\n')
 (out/(cohort+'-failure-readback.json')).write_text(json.dumps(report,indent=2)+'\n')
 reports.append(report);print(json.dumps(report),flush=True)
(out/'failed-provider-readbacks.json').write_text(json.dumps(reports,indent=2)+'\n')
