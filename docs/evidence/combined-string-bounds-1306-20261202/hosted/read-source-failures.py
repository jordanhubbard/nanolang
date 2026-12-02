"""I verify terminal factory failures without rerunning product code."""
from pathlib import Path
import hashlib,json,zipfile,subprocess,re,struct,sys
b=Path(__file__).resolve().parent;repo=Path(sys.argv[1]);meta=json.loads((b/'artifacts-terminal.json').read_text())['artifacts'];rev='30996ea94e04c442c24dacbaf59fd5d668a5c790';root='/home/runner/work/nanolang/nanolang/';rows=[]
API_SHA256={'artifacts-terminal.json': '3c24b58e43c50df70324c5100f185d0a9d99dee1fcd17d91c98125737336afd5', 'gcc-job.json': '65ab94e4b94125836794741ebe39ddd2829325efaea04d48f17d447084a2eafb', 'clang-job.json': 'c4d42861e9d2ba44b29f16a5789bf93513671148f15c9706e5a6de7e58166524', 'source-run.json': 'f71b7e1156456b5d02906918bd4c6270cc8a00e1328d84af73a7a57f053f55da'}
for name,want in API_SHA256.items():assert hashlib.sha256((b/name).read_bytes()).hexdigest()==want,name
run=json.loads((b/'source-run.json').read_text());assert run['id']==46797054289 and run['head_sha']==rev and run['conclusion']=='failure'
for label,ident,jobfile in [('gcc',15564807269,'gcc-job.json'),('clang',15566150107,'clang-job.json')]:
 artifact=next(r for r in meta if r['id']==ident);path=b/(label+'.zip');h=hashlib.sha256()
 with path.open('rb') as stream:
  for chunk in iter(lambda:stream.read(2**20),b''):h.update(chunk)
 assert path.stat().st_size==artifact['size_in_bytes'] and 'sha256:'+h.hexdigest()==artifact['digest'] and artifact['workflow_run']['head_sha']==rev
 job=json.loads((b/jobfile).read_text());assert job['head_sha']==rev and job['status']=='completed' and job['conclusion']=='failure'
 steps={s['name']:s['conclusion'] for s in job['steps']};assert steps['Execute my source bounds and unchanged raw-read controls']=='success' and steps['Preserve my existing allocation and local metadata checks']=='success' and steps['Preserve my original C-seed emitter-fixture factory deadline']=='failure'
 with zipfile.ZipFile(path) as z:
  names=z.namelist();assert len(names)==len(set(names)) and z.testzip() is None;assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
  records={}
  for n in names:
   with z.open(n) as stream:
    hn=hashlib.sha256()
    for chunk in iter(lambda:stream.read(2**20),b''):hn.update(chunk)
   records[n]={'bytes':z.getinfo(n).file_size,'sha256':hn.hexdigest()}
  (b/(label+'-members.json')).write_text(json.dumps(records,indent=2)+'\n')
  p='.test_output/source-array-bounds-qualification/';q=json.loads(z.read(p+'original-factory.json'));assert q['terminal'] and q['component_only'] and not q['factory_command_passed'] and not q['native_emitter_suite_accepted'] and not q['release_accepted'] and q['guards_equal'] and q['inputs_before']==q['inputs_after']
  assert q['exit_code']==1 and q['timeout_seconds']==300 and q['ordinary_seconds']==10 and q['seconds']<300
  assert 'I stopped shadow execution after 10 seconds.' in z.read(p+'original-factory.stderr').decode()
  assert q['argv'][:3]==[root+'bin/nanoc_c',root+'tests/selfhost_shadow_emitter.nano','-o'] and Path(q['argv'][3]).name=='nanoc_c' and Path(q['argv'][3]).parent.name.startswith('nano-native-shadows-')
  for name,want in q['inputs_before'].items():
   rel=name.removeprefix(root);raw=z.read(rel) if rel.startswith('bin/') else subprocess.check_output(['git','-C',str(repo),'show',rev+':'+rel]);assert hashlib.sha256(raw).hexdigest()==want
  assert q['inputs_before'][root+'src_nano/typecheck.nano']=='48a9d27349c0860fb5c74dca6b512904332d60a4f8c1052f912a9110f4751c2f'
  assert z.read(p+'source-tree.txt')==subprocess.check_output(['git','-C',str(repo),'ls-tree','-r',rev])
  log=z.read(p+'tests.log').decode();assert re.search(r'^Ran 25 tests in [^\n]+\n\nOK(?:\n|$)',log,re.M)
  for line in z.read(p+'providers.sha256').decode().splitlines():
   expected,name=line.split();raw=z.read(name);assert hashlib.sha256(raw).hexdigest()==expected and raw[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',raw,18)[0]==62
  row={'compiler':label,'artifact':ident,'bytes':path.stat().st_size,'sha256':h.hexdigest(),'members':len(names),'factory_exit':1,'shadow_deadline':10,'command_deadline':300,'factory_seconds':q['seconds'],'factory_passed':False,'source_guards':True,'preceding_c_control_methods':25,'nanolang_source_suite_executed':False,'release_accepted':False};rows.append(row)
(b/'factory-failure-readback.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
