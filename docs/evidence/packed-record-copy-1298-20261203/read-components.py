"""I accept complete paired archives only after checking their retained bytes."""
import argparse,ast,hashlib,json,re,struct,subprocess,zipfile,importlib.util
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--compiler',choices=['gcc','clang'],required=True);p.add_argument('--profile',choices=['normal','san'],required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
HEAD='bbf6c08a4fcf22a5f8f217490aa28b2beba6b3f4';BASE='5cc975383194a87e8c5ffd660c1195cf45b29121';RUN=47012220241
spec=importlib.util.spec_from_file_location('portable_image_reader',Path(__file__).resolve().parent.parent/'compound-list-portable-1322-20261202/readback.py')
image_reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(image_reader)
sha=lambda b:hashlib.sha256(b).hexdigest()
def git(path,revision=HEAD):return subprocess.check_output(['git','show',revision+':'+path],cwd=a.repo)
def targets(path,revision=HEAD):
 tree=ast.parse(git(path,revision));return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TARGETS' for t in n.targets))
expected=targets('scripts/qualify_short_record_names.py',BASE)+['test-record-name-copy'];assert targets('scripts/qualify_short_record_names.py')+['test-record-name-copy']==expected
m=json.loads(a.metadata.read_text());digest=hashlib.file_digest(a.archive.open('rb'),'sha256').hexdigest()
assert m['workflow_run']['id']==RUN and m['workflow_run']['head_sha']==HEAD
assert m['name']==f'packed-record-copy-{a.compiler}-{a.profile}-{HEAD}' and not m['expired']
assert a.archive.stat().st_size==m['size_in_bytes'] and 'sha256:'+digest==m['digest']
with zipfile.ZipFile(a.archive) as z:
 names=z.namelist();assert len(names)==len(set(names)) and all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names) and z.testzip() is None
 load=lambda n:json.loads(z.read(n));before=load('sources-before.json');assert before==load('sources-after.json')
 overlay=load('overlay.json');result=load('result.json');assert overlay['baseline']==result['baseline']==BASE and overlay['candidate']==result['head']==HEAD
 assert result['compiler']==a.compiler and result['profile']==a.profile and not result['release_accepted'] and result['original_component_targets']==expected
 assert overlay['original_tests_unchanged'] and overlay['public_header_unchanged'] and overlay['targets']==expected
 make=git('Makefile.gnu');old_make=git('Makefile.gnu',BASE);marker=b'# I validate private packed clones while retaining every public name-copy test.'
 assert make.split(marker,1)[0]==old_make+b'\n'
 assert overlay['baseline_make_original_sha256']==sha(old_make) and overlay['baseline_make_overlay_sha256']==sha(make) and overlay['fixture_sha256']==sha(git('tests/test_packed_record_copy.c'))
 commands=load('commands.json');roles=['baseline','candidate','disabled'];phases=['build-control','control','original-components']
 assert [(r['role'],r['phase']) for r in commands]==[(role,phase) for role in roles for phase in phases]
 source_checked=0
 for role in roles:
  rows=[r for r in commands if r['role']==role];root=Path(rows[0]['cwd']);assert all(r['cwd']==str(root) for r in rows)
  assert all(r['terminal'] and r['exit_code']==0 and not r.get('timed_out') and not r['diagnostic'] for r in rows)
  assert [r['timeout_seconds'] for r in rows]==[600,60,600]
  assert rows[2]['argv'][-len(expected):]==expected and 'CC='+a.compiler in rows[0]['argv']
  assert ('-fsanitize=address,undefined' in ' '.join(rows[0]['argv']))==(a.profile=='san')
  assert rows[0]['argv'][-1]=='obj/test_packed_record_copy'
  revision=BASE if role=='baseline' else HEAD
  requests=[];wanted=[]
  for name,h in before[role].items():
   rel=str(Path(name).relative_to(root))
   if rel=='.short-record-disabled.mk':assert role=='disabled' and h==sha(b'override CFLAGS += -DNANO_DISABLE_PACKED_RECORD_COPY\n');continue
   if role=='baseline' and rel in ['Makefile.gnu','tests/test_packed_record_copy.c']:assert h==sha(git(rel));source_checked+=1;continue
   requests.append(revision+':'+rel+'\n');wanted.append((rel,h))
  data=subprocess.check_output(['git','cat-file','--batch'],cwd=a.repo,input=''.join(requests).encode());offset=0
  for rel,h in wanted:
   end=data.index(b'\n',offset);header=data[offset:end].split();assert len(header)==3,(role,rel)
   size=int(header[-1]);assert sha(data[end+1:end+1+size])==h,(role,rel);offset=end+size+2;source_checked+=1
  assert offset==len(data)
  control=z.read(role+'-control.stdout').decode();actual=[json.loads(l) for l in control.splitlines() if l.startswith('{')]
  assert actual==[dict(layout_case=i,canonical=i in (0,1,4),single_copy=int(role=='candidate' and i in (0,1,4))) for i in range(8)]+[dict(empty_and_oversized=2),dict(protected_packed_spans=16),dict(packed_record_copy=int(role=='candidate'))]
  assert 'I preserve independent packed record metadata and every fallback.' in control
  assert load('outcomes.json')[roles.index(role)]==dict(role=role,rows=actual,control_passed=True)
  images=load('images.json')[role]
  for image,key in [('test_packed_record_copy','sha256'),('env.o','env_object_sha256'),('test_env_record_storage','original_storage_control_sha256')]:
   raw=z.read('images/'+role+'/'+image);assert sha(raw)==images[key]
   assert raw[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',raw,18)[0]==62
   assert image_reader.image(raw,False)==(a.profile=='san')
  nm=z.read(role+'-control.nm');assert (b'__asan_init' in nm)==(a.profile=='san')
  log=z.read(role+'-original-components.stdout').decode()+z.read(role+'-original-components.stderr').decode()
  assert 'I complete my binding storage controls.' in log
  assert 'ERROR: LeakSanitizer' not in log and 'runtime error:' not in log
  cases=re.findall(r'^    TEST\((\w+)\);',git('tests/test_eval.c').decode(),re.M)
  assert len(cases)==134
  positions=[log.index('  Testing '+name+'...') for name in cases]
  assert positions==sorted(positions) and 'All eval tests passed!' in log
  assert all(' ✓' in log[start:end] for start,end in zip(positions,positions[1:]+[log.index('All eval tests passed!')]))

  if a.profile=='san':assert 'use-after-poison' in z.read(role+'-expected-poison.stderr').decode()
 tools=load('selected-tools-before.json');after=load('selected-tools-after.json');assert set(tools)=={a.compiler,'make','nm'}
 for name,row in tools.items():assert sha(z.read('selected-tools/'+name))==row['sha256']==after[name] and row['version']
 report=dict(run=RUN,artifact=m['id'],head=HEAD,baseline=BASE,compiler=a.compiler,profile=a.profile,zip_bytes=a.archive.stat().st_size,zip_sha256=digest,zip_members=len(names),source_hash_comparisons=source_checked,original_targets=expected,terminal_commands=9,retained_elf_x64_images=6,retained_elf_x64_objects=3,packed_copy_controls_per_role=8+2+16,accepted_component=True,release_accepted=False,limits='I verify this paired packed metadata-copy component. I retain controls, env objects and three selected tool drivers; other original cohort executions are supported by source-bound logs, not a complete retained executable/SDK closure. I infer no elapsed speedup or original emitter/platform acceptance.')
 a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
