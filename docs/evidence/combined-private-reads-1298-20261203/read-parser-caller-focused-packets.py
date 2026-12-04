"""I verify my combined experiment matrix without accepting adoption."""
import argparse,ast,hashlib,json,re,shlex,struct,subprocess,types,zipfile,stat,os
os.environ['GIT_NO_REPLACE_OBJECTS']='1'
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
for name in ['root','repo','out']:p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--expected-head',required=True);p.add_argument('--expected-run',type=int,required=True)
a=p.parse_args();assert re.fullmatch('[0-9a-f]{40}',a.expected_head) and a.expected_run>0
assert a.out.parent.is_dir()
assert not a.out.exists() and not a.out.is_symlink(),('I refuse READER_GUARD_ba3ea2ec14a5.', 'I require an unused report path.');HEAD=a.expected_head;BASE='95e13b7962f7daf619a637ac060d21f222baa65c';RUN=a.expected_run
assert HEAD=='766c9c6534ece8baae4f1a6ea03940c74be142eb' and RUN==47309771804, 'I refuse COMBINED_EXPECTED_IDENTITY.'
sha=lambda b:hashlib.sha256(b).hexdigest();load=lambda n:json.loads((a.root/n).read_text());git=lambda *v:subprocess.check_output(['git',*v],cwd=a.repo)
run=load('run.json');jobs=load('jobs.json')['jobs'];metadata=[m for m in load('artifacts.json')['artifacts'] if m['name'].startswith('combined-private-reads-')]
assert run['id']==RUN and run['head_sha']==HEAD and run['run_attempt']==1 and run['status']=='completed' and run['conclusion']=='success', 'I refuse READER_GUARD_f436d6c5414f.'
assert run['path']=='.github/workflows/combined-private-reads.yml' and run['repository']['full_name']=='jordanhubbard/nanolang' and run['head_repository']['full_name']=='jordanhubbard/nanolang' and run['event']=='push', 'I refuse COMBINED_WORKFLOW_BINDING.'
assert len(jobs)==6 and len(metadata)==6, 'I refuse READER_GUARD_d2e05ad5ef96.'
job_document=load('jobs.json');artifact_document=load('artifacts.json')
assert job_document['total_count']==len(jobs) and artifact_document['total_count']==len(artifact_document['artifacts']), 'I refuse READER_GUARD_9f3fe4604e3b.'
assert len({row['id'] for row in artifact_document['artifacts']})==len(artifact_document['artifacts'])
assert len({row['name'] for row in artifact_document['artifacts']})==len(artifact_document['artifacts'])
assert len({row['name'] for row in metadata})==6, 'I refuse READER_GUARD_976e016afb2a.'
assert len({j['id'] for j in jobs})==6, 'I refuse READER_GUARD_5092c454ed59.'
EXPECTED_PROFILES={('ubuntu-latest',c,m) for c in ['gcc','clang'] for m in ['normal','san']}|{('xcode-27','cc','normal'),('xcode-27','llvm','san')}
assert {j['name'] for j in jobs}=={f'My combined records ({os_name}, {compiler}, {mode})' for os_name,compiler,mode in EXPECTED_PROFILES}, 'I refuse READER_GUARD_c3e210d54f6d.'
FIXTURES={'tests/'+name+'.c' for name in ['test_private_value_copy','test_builtin_array_operation_filter','test_prebound_record_read','test_prebound_record_product','test_private_value_copy_supplement','test_private_value_product','test_prebound_record_supplement','test_combined_record_callbacks']}
GATES=['NANO_DISABLE_PRIVATE_VALUE_COPY','NANO_DISABLE_ARRAY_OPERATION_FILTER','NANO_DISABLE_PREBOUND_RECORD_READ']
ENABLED={'baseline':(False,False,False),'candidate':(True,True,True),'disabled':(False,False,False),'private_only':(True,False,False),'filter_only':(False,True,False),'receiver_only':(False,False,True)}
EXPECTED_STDERR=b"Error: Cannot access field on non-struct value\nError: Undefined variable or function 'not_declared'\nError: Cannot access field on non-struct value\n"
REUSED={'plain-number','null-owner','symbol-vector-growth','new-shadow-binding','receiver-flags','owned-string-field','copied-callable-field','record-field','nested-projection'}
FLAVORS={'semantic':27,'counts':27,'trace':45,'trace_counts':45}
golden_path=Path(__file__).with_name('baseline-direct-golden.json');golden_raw=golden_path.read_bytes()
assert sha(golden_raw)=='8b3a8bd5ebb9c7c3c3121563df205585aea7e5c55c22010840e57908a15d497b', 'I refuse READER_GUARD_79befa68791c.'
golden=json.loads(golden_raw);assert sha(git('show',HEAD+':tests/test_prebound_record_read.c'))==golden['source_fixture_sha256'], 'I refuse READER_GUARD_9ebf4bff9952.';golden=golden['baseline_direct_fixtures']
STRICT='-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
MARKER=b'# I qualify my combined private record experiment without changing existing recipes.'
PINNED_INPUTS={'scripts/ci_combined_private_reads.py':'3ad9a4ae81dac29ce2898ce304108fbb871e9d6b5e7aac1e98249aaaaeff8f3a','scripts/ci_selfhosted_compound_audit.py':'889be5cbbe7fcbdfd05a40dac7076f6f88413f5c253c3f5e205d41972391259b','.github/workflows/combined-private-reads.yml':'941ca52293cd9d7c2cc139dfcd8624ad633e4ddd6878128fdb069a2ddfffabca','Makefile.gnu':'2e369204816cda278bf1dfe0c95e7bdb592e5c9ed1f31fe54557f2e2fe1116c5'}
for name,digest in PINNED_INPUTS.items():assert sha(git('show',HEAD+':'+name))==digest, 'I refuse COMBINED_PINNED_INPUT.'

PARENT='0904da6ee6e0d81f8e49a5d15c2754f89f5a60c5'
SOURCE_PRODUCT='9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3'
PARSER='src_nano/parser.nano'
WRAPPER='docs/evidence/combined-private-reads-1298-20261203/parser-token-reads/qualify-callers.py'
assert git('rev-parse',HEAD+'^').decode().strip()==SOURCE_PRODUCT
assert git('rev-parse',SOURCE_PRODUCT+'^').decode().strip()==PARENT
assert git('rev-list','--parents','-n1',HEAD).decode().split()==[HEAD,SOURCE_PRODUCT]
assert git('rev-list','--parents','-n1',SOURCE_PRODUCT).decode().split()==[SOURCE_PRODUCT,PARENT]
wrapper=git('show',HEAD+':'+WRAPPER)
assert sha(wrapper)=='24ca5f490332714bb52e8ec062e3f5e93d4da8ec3e0a3000f32f77130cdeada4'
wrapper_tree=ast.parse(wrapper)
names={'sha','function','recover_parser','AdmitParser','controller_tree','admit_changes'}
constants={'PARENT','SOURCE_PRODUCT','PARSER','BEFORE','AFTER','CONTROLLER','EVIDENCE','WORKFLOW','SELF','HEADERS'}
selected=[n for n in wrapper_tree.body if (isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names) or (isinstance(n,ast.Assign) and all(isinstance(t,ast.Name) and t.id in constants for t in n.targets))]
assert {n.name for n in selected if isinstance(n,(ast.FunctionDef,ast.ClassDef))}==names
class PinnedEvidencePath:
 def __init__(self,path=''):self.path=path
 def __truediv__(self,part):return PinnedEvidencePath(self.path+('/' if self.path else '')+str(part).strip('/'))
 def read_bytes(self):
  assert self.path=='docs/evidence/combined-private-reads-1298-20261203/parser-token-reads/parser-query-inverse-dry-run.json', 'I refuse CALLER_MANIFEST_PATH.'
  return git('show',HEAD+':'+self.path)
admission_scope={'ast':ast,'hashlib':hashlib,'json':json,'Path':types.SimpleNamespace(cwd=lambda:PinnedEvidencePath())}
exec(compile(ast.Module(body=selected,type_ignores=[]),'pinned-parser-source-reader','exec'),admission_scope)
assert constants<={t.id for n in selected if isinstance(n,ast.Assign) for t in n.targets}
assert all(admission_scope[k]==globals()[k] for k in ['PARENT','SOURCE_PRODUCT','PARSER'])
proof=admission_scope['recover_parser'](git('show',PARENT+':'+PARSER),git('show',HEAD+':'+PARSER))
source_changes=git('diff','--name-only',PARENT,HEAD).decode().splitlines()
observer_changes=git('diff','--name-only',SOURCE_PRODUCT,HEAD).decode().splitlines()
admission_scope['admit_changes'](source_changes,observer_changes)
_,frozen_count=admission_scope['controller_tree'](git('show',HEAD+':scripts/ci_combined_private_reads.py'))
assert frozen_count==125
expected_admission=dict(proof,product=HEAD,source_product=SOURCE_PRODUCT,parent=PARENT,only_extra_product_path=PARSER,controller_sha256=admission_scope['CONTROLLER'],wrapper_sha256=sha(wrapper),frozen_assertions_preserved=frozen_count,only_one_literal_allowed_path_added=True,all_existing_runtime_fixture_make_guards_unchanged=True,source_changes=source_changes,observer_only_changes=observer_changes,native_tests_not_yet_run=True,adopted=False)

controller_tree=ast.parse(git('show',HEAD+':scripts/ci_combined_private_reads.py').decode())
leak_assign,=[node for node in controller_tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='LEAK_SOURCE' for t in node.targets)]
LEAK_SOURCE=ast.literal_eval(leak_assign.value).encode();assert b'malloc(1337)' in LEAK_SOURCE and b'pthread_join' in LEAK_SOURCE
make_raw=git('show',HEAD+':Makefile.gnu');base_make=git('show',BASE+':Makefile.gnu');make_old,make_addon=make_raw.split(MARKER);assert make_old==base_make+b'\n', 'I refuse READER_GUARD_dc012f4de64d.'
trees={}
for revision in [BASE,HEAD]:
 entries=git('ls-tree','-rz',revision).split(b'\0')
 trees[revision]={entry.split(b'\t',1)[1].decode():entry.split(b'\t',1)[0].decode().split() for entry in entries if entry}
expected_keys={rev:{name for name,row in tree.items() if row[1]=='blob' and not name.startswith('docs/evidence/')}|FIXTURES for rev,tree in trees.items()}
changed=sorted(name for name in trees[BASE].keys()|trees[HEAD].keys() if trees[BASE].get(name)!=trees[HEAD].get(name))
ALLOWED_PATHS=frozenset(FIXTURES|{'src_nano/parser.nano','src/env.c','src/builtins_registry.c','src/eval.c','scripts/ci_combined_private_reads.py','scripts/capture_private_value_shell.py','Makefile.gnu','docs/ROADMAP.md','.github/workflows/combined-private-reads.yml'})
assert all(name in ALLOWED_PATHS or name.startswith('docs/evidence/combined-private-reads-1298-20261203/') for name in changed), 'I refuse READER_GUARD_acb86fa84eab.'
SELECTED_RUNTIME={'src/env.c':'24e2235c1165586ac924341c3959b550db53802362e667feae3e217e61582bb2','src/builtins_registry.c':'f24341226d10b33610399967adc0860384ba8e538b2faff5cc38a6051c25dfdd','src/eval.c':'559826bd6e9acfbe65242da00c1e846c9e44a54b6bbe5a92084f9437d59d3245'}
assert {name for name in changed if name.startswith('src/')}==set(SELECTED_RUNTIME)
for name,digest in SELECTED_RUNTIME.items():assert sha(git('show',HEAD+':'+name))==digest
assert git('show',HEAD+':src/module_builder.c')==git('show',BASE+':src/module_builder.c')
TARGETS=['test-journal-resource-storage','test-env-borrowed-values','test-eval-record-binding-ownership','test-eval-value-journal','test-eval-hashmap-ownership','test-env-shared-values','test-eval-result-lifetime','test-eval-cross-environment-lifetime','test-eval-fresh-record-returns','test-eval-record-call-origins','test-eval-fresh-record-arguments','test-eval-callable-lifetimes','test-eval-callable-record-escape','test-eval-callable-expression-ownership','test-eval-assignment-tracing','test-env-string-binding-hint','test-checker-owned-contexts','test-eval','test-parser-spread-ownership','test-module-rejection-rollback','test-eval-carrier-collection-scratch','test-env-record-storage','test-record-name-copy','test-packed-record-copy','test-env-symbol-index','test-eval-builtin-resolution','bin/nanoc_c','nano_virt','nano_vm']
def normalized(raw):
 lines=[]
 for line in raw.decode().splitlines():
  if line.startswith('{"lookup_case":'):continue
  if line.startswith('[TRACE] '):
   assert re.match(r'^\[TRACE\] \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2} VAR_READ ',line),('I refuse READER_GUARD_01ac591a3a15.', line)
   line=re.sub(r'^\[TRACE\] \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2} VAR_READ ','[TRACE] CLOCK VAR_READ ',line)
  lines.append(line)
 return '\n'.join(lines)
# My verified capture-assembler action can also upload one control capsule per Linux profile.
# I admit its exact observed namespace, never a seventh qualification packet.
extras=[row for row in artifact_document['artifacts'] if row not in metadata]
assert len(extras)<=4 and all(re.fullmatch('capture-assembler-names-Linux-X64-[0-9a-f]{12}',row['name']) for row in extras), 'I refuse COMBINED_EXTRA_ARTIFACT_NAMESPACE.'
extra_archives=[]
for meta in extras:
 assert meta['workflow_run']['id']==RUN and meta['workflow_run']['head_sha']==HEAD and not meta['expired']
 path=a.root/(str(meta['id'])+'.zip');raw=path.read_bytes()
 assert len(raw)==meta['size_in_bytes'] and 'sha256:'+sha(raw)==meta['digest']
 with zipfile.ZipFile(path) as archive:
  assert archive.testzip() is None and len(archive.namelist())==len(set(archive.namelist()))
  assert all(not Path(n).is_absolute() and '..' not in Path(n).parts and '\\' not in n for n in archive.namelist())
  assert all(not info.is_dir() and stat.S_IFMT(info.external_attr>>16) in [0,stat.S_IFREG] for info in archive.infolist())
  members={name:dict(size=len(archive.read(name)),sha256=sha(archive.read(name))) for name in archive.namelist()}
 extra_archives.append(dict(id=meta['id'],name=meta['name'],zip_bytes=len(raw),sha256=sha(raw),members=members))
packets=[];source_keys=set();seen=set()
for meta in metadata:
 assert meta['workflow_run']['id']==RUN and meta['workflow_run']['head_sha']==HEAD and not meta['expired'], 'I refuse READER_GUARD_9266212d5c18.'
 profile=meta['name'].removeprefix('combined-private-reads-').removesuffix('-'+HEAD);os_name,compiler,mode=profile.rsplit('-',2)
 assert (os_name,compiler,mode) in {('ubuntu-latest',c,m) for c in ['gcc','clang'] for m in ['normal','san']}|{('xcode-27','cc','normal'),('xcode-27','llvm','san')}, 'I refuse READER_GUARD_98cace9eda1f.'
 assert profile not in seen, 'I refuse READER_GUARD_4fb6e8144e99.';seen.add(profile)
 job,=[j for j in jobs if j['name']==f'My combined records ({os_name}, {compiler}, {mode})']
 assert job['head_sha']==HEAD and job['run_id']==RUN and job['run_attempt']==1 and job['status']=='completed' and job['conclusion']=='success', 'I refuse READER_GUARD_44f0b9567555.'
 assert job['steps'] and all(step['status']=='completed' and step['conclusion'] in ['success','skipped'] for step in job['steps'])
 qualification_step,=[step for step in job['steps'] if step['name']=='Qualify my combined gates and original cohorts']
 assert qualification_step['conclusion']=='success'
 upload_step,=[step for step in job['steps'] if step['name']=='Retain my complete controls and any refusal']
 assert upload_step['conclusion']=='success'
 path=a.root/(str(meta['id'])+'.zip');raw=path.read_bytes();assert len(raw)==meta['size_in_bytes'] and 'sha256:'+sha(raw)==meta['digest'], 'I refuse READER_GUARD_4365c2cc5971.'
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None, 'I refuse READER_GUARD_5991aefe3bc4.';assert len(z.namelist())==len(set(z.namelist())), 'I refuse READER_GUARD_bae0e77423f6.';assert all(not Path(n).is_absolute() and '..' not in Path(n).parts and '\\' not in n for n in z.namelist()), 'I refuse READER_GUARD_dcfb4830e0bc.';assert all(not info.is_dir() and stat.S_IFMT(info.external_attr>>16) in [0,stat.S_IFREG] for info in z.infolist()), 'I refuse READER_GUARD_c28ae459021e.';files={n:z.read(n) for n in z.namelist()}
 data=lambda n:json.loads(files[n]);manifest=data('artifacts.json');assert set(manifest)==set(files)-{'artifacts.json'}, 'I refuse READER_GUARD_e8ad1e983e09.'
 for name,row in manifest.items():assert row==dict(size=len(files[name]),sha256=sha(files[name])), 'I refuse READER_GUARD_d6ef23b9b21c.'
 assert files['parser-admission-wrapper.py']==wrapper, 'I refuse PARSER_WRAPPER_BYTES.'
 assert data('parser-admission.json')==expected_admission, 'I refuse PARSER_SOURCE_ADMISSION.'
 result=data('result.json');assert result['product']==HEAD and result['baseline']==BASE and result['terminal'] and result['passed'] and result['profile']==mode, 'I refuse READER_GUARD_fbf3287be326.'
 assert not any(result[n] for n in ['qualification','release_accepted','measured_benefit_accepted','adopted','complete_spawned_tool_or_sdk_closure']), 'I refuse READER_GUARD_c6df36f7791a.'
 terminal=data('controller-terminal.json');assert terminal['passed'] and terminal['terminal'] and result['guard_errors']==[] and 'error' not in result, 'I refuse READER_GUARD_0a3e42109998.'
 for kind in ['sources','tools','images']:assert result[kind+'_match'] and data(kind+'-before.json')==data(kind+'-after.json'), 'I refuse READER_GUARD_c4cf53e46a4d.'
 boundary=data('source-boundary.json');assert boundary['baseline']==BASE and boundary['candidate']==HEAD and boundary['changed']==changed and boundary['allowed']==sorted(ALLOWED_PATHS), 'I refuse READER_GUARD_e7bdd9d0409b.'
 sources=data('sources-before.json')
 roles_names=['baseline','candidate','disabled']+(['private_only','filter_only','receiver_only'] if (os_name,compiler,mode)==('ubuntu-latest','gcc','normal') else [])
 assert set(sources)==set(roles_names)
 assert files['fixture.mk']==MARKER+make_addon
 for role in roles_names:
  if role=='baseline':continue
  assert files[role+'.mk']==('override CFLAGS += '+' '.join('-D'+g for g,on in zip(GATES,ENABLED[role]) if not on)+'\n').encode()
 repair=data('symbol-index-fixture-cleanup.json');old_index=git('show',BASE+':tests/test_env_symbol_index.c')
 assert git('show',HEAD+':tests/test_env_symbol_index.c')==old_index
 assert repair==dict(baseline_already_repaired=True,no_overlay=True,sha256=sha(old_index))
 commands=data('commands.json');original_command,=[c for c in commands if c['label']=='original-resolution-and-evaluator'];root=Path(original_command['cwd']);assert root.is_absolute() and root.name=='nanolang'
 out=root/'.test_output/combined-private-reads';roles={r:root if r=='candidate' else root/('.test_output/combined-'+r) for r in roles_names}
 # The baseline checkout has a stable spelling independent of role formatting.
 roles['baseline']=root/'.test_output/combined-baseline';roles['disabled']=root/'.test_output/combined-disabled'
 tools=data('tools-before.json');required_tools={'make','python3','nm','as','ld','compiler','disassembler'}
 if os_name=='ubuntu-latest':required_tools.add('capture-provider')
 else:required_tools|={'sdk-settings','capture-clang','capture-as'}
 if os_name=='xcode-27' and mode=='san':required_tools.add('asan-runtime')
 advertised=data('advertised-driver-tools.json');assert set(advertised)=={'cc1','as','ld','collect2'}, 'I refuse READER_GUARD_ed8a805df614.'
 for name,row in advertised.items():
  assert row['argv']==[result['compiler'],'-print-prog-name='+name], 'I refuse READER_GUARD_89c1d36056af.'
  if row['exit_code']==0 and row['resolved'] is not None:
   key='advertised-'+name;required_tools.add(key);assert Path(row['resolved']).is_absolute() and Path(tools[key]['path']).is_absolute(), 'I refuse READER_GUARD_68ab8275d37d.'
   advertised_value=row['stdout'].strip()
   assert row['resolved']==advertised_value if Path(advertised_value).is_absolute() else Path(row['resolved']).name==advertised_value, 'I refuse READER_GUARD_af0c17dff579.'
   assert tools[key]['path']==row['resolved'] or (name in ['as','ld'] and tools[key]['path']==tools[name]['path'] and tools[key]['sha256']==tools[name]['sha256'] and tools[key]['size']==tools[name]['size']), 'I refuse READER_GUARD_aaf514dc6631.'
 assert set(tools)==required_tools and {n.removeprefix('selected-tools/') for n in files if n.startswith('selected-tools/')}==required_tools, 'I refuse READER_GUARD_8f4a55a4b420.'
 assert tools['compiler']['path']==result['compiler'], 'I refuse READER_GUARD_b8c38a7bff78.'
 recipe=data('recipe-python.json');assert recipe==dict(link=str(out/'recipe-tools/python3'),target=tools['python3']['path'],sha256=tools['python3']['sha256']), 'I refuse READER_GUARD_3a2c74bbc173.'
 environment=data('environment.json');assert environment['CC']==result['compiler'] and environment['NANO_SHADOW_TIMEOUT_SECONDS'] in [None,'10'] and environment['NANO_SHADOW_ROOT_ONLY'] is None, 'I refuse READER_GUARD_69c68c8cb1fa.'
 for name,value in {'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1:abort_on_error=1','LSAN_OPTIONS':'detect_leaks=1:exitcode=23','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}.items():assert environment[name]==(value if mode=='san' else None), 'I refuse READER_GUARD_782c70cbd1a5.'
 version=files['compiler-version.stdout'].decode();compiler_name=Path(result['compiler']).name
 if os_name=='ubuntu-latest':
  assert ('gcc' in compiler_name and 'gcc' in version.lower()) if compiler=='gcc' else ('clang' in compiler_name and 'clang version' in version.lower()), 'I refuse READER_GUARD_2851ff269331.'
  assert files['selected-tools/compiler'][:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',files['selected-tools/compiler'],18)[0]==62, 'I refuse READER_GUARD_4b54475f2b30.'
 else:
  capture=data('capture-provisioning.json');assert environment['SDKROOT']==capture['sdk_root'] and environment['DEVELOPER_DIR']==capture['developer_dir'], 'I refuse READER_GUARD_30ab25cebb7a.'
  for name in ['clang','as']:assert tools['capture-'+name]['sha256']==capture['tools'][name]['sha256'] and tools['capture-'+name]['path']==capture['tools'][name]['path'], 'I refuse READER_GUARD_8a1a9d8fb945.'
  assert tools['sdk-settings']['path']==str(Path(capture['sdk_root'])/'SDKSettings.json') and json.loads(files['selected-tools/sdk-settings'])['Version']=='27.2', 'I refuse READER_GUARD_fcd73ade754a.'
  assert (compiler_name=='cc' and version==capture['version']) if compiler=='cc' else ('clang' in compiler_name and 'clang version' in version.lower() and 'Homebrew' in version), 'I refuse READER_GUARD_cbdede5d8907.'
 image_paths={}
 suffixes={'semantic':'','counts':'_counts','trace':'_trace','trace_counts':'_trace_counts'}
 for role,source in roles.items():
  for unit in ['env','builtins_registry','eval']:image_paths[str(source/'obj'/(unit+'.o'))]='images/'+role+'/'+unit+'.o'
  for name in ['test_private_value_copy','test_private_value_copy_supplement','test_private_value_product','test_builtin_array_operation_filter','test_combined_record_callbacks']:
   image_paths[str(source/'obj'/name)]='images/'+role+'/'+name
  for suffix in suffixes.values():
   name='test_prebound_record_supplement'+suffix;image_paths[str(source/'obj'/name)]='images/'+role+'/'+name
  for flavor,suffix in suffixes.items():image_paths[str(source/('obj/test_prebound_record_read'+suffix))]='images/'+role+'/fixture-'+flavor
  image_paths[str(source/'obj/test_prebound_record_product')]='images/'+role+'/production-linked-semantic'
 for original,label in [(out/'eval-capture/test_eval','actual-test-eval'),(root/'obj/test_eval_builtin_resolution','builtin-resolution'),*[(root/('bin/'+name),name) for name in ['nanoc_c','nano_virt','nano_vm']]]:image_paths[str(original)]='images/candidate/'+label
 if mode=='san':image_paths[str(out/'positive-leak')]='images/probe/positive-leak'
 image_rows=data('images-before.json');assert set(image_rows)==set(image_paths), 'I refuse READER_GUARD_1a15ce1b2d77.'
 assert {name:row['retained'] for name,row in image_rows.items()}==image_paths and len(set(image_paths.values()))==len(image_paths), 'I refuse READER_GUARD_9111a3c1ebb9.'
 assert {n for n in files if n.startswith('images/')}==set(image_paths.values()), 'I refuse READER_GUARD_790d16a41079.'
 for role,rows in sources.items():
  revision=BASE if role=='baseline' else HEAD
  assert set(rows)==expected_keys[revision], 'I refuse READER_GUARD_20122bd61d85.'
  for name in rows:source_keys.add((HEAD if name in FIXTURES else revision,name))
 overlays=data('fixture-overlays.json');assert overlays['baseline_originals_absent'] and overlays['exclusive_creation'] and set(overlays['fixtures'])==FIXTURES, 'I refuse READER_GUARD_da43f173777e.'
 for name,row in overlays['fixtures'].items():assert sources['baseline'][name]==row, 'I refuse READER_GUARD_cd4ade25ddec.'
 for name,row in data('tools-before.json').items():assert row['size']==len(files['selected-tools/'+name]) and row['sha256']==sha(files['selected-tools/'+name]), 'I refuse READER_GUARD_a585f381145f.'
 for row in data('images-before.json').values():assert sha(files[row['retained']])==row['sha256'], 'I refuse READER_GUARD_d8dfc04eb2f0.'
 cold=data('cold-build-admission.json');assert cold['no_product_objects_reused'], 'I refuse READER_GUARD_8e46189761f1.'
 if os_name=='ubuntu-latest':
  provision=cold['retained_provisioning'];assert set(provision)=={'candidate'}, 'I refuse READER_GUARD_f34529d8036d.';rows=provision['candidate']['objects']
  required={'cJSON.o','utf8.o','runtime/module_build_dir.o','runtime/ffi_loader.o','test_module_generation_probe','build_bootstrap/schema.stamp'};provision_allowed=required|{n[:-2]+'.d' for n in required if n.endswith('.o')}|{'test_module_generation_probe.d'}
  assert required<=rows.keys()<=provision_allowed, 'I refuse READER_GUARD_31ae71627868.'
  assert files['provisioned-obj/build_bootstrap/schema.stamp']==b'', 'I refuse READER_GUARD_d8337aab6f5a.'
  inventory=data('cold-filesystem-before.json');assert set(inventory)=={'candidate'}, 'I refuse READER_GUARD_0205a25a4887.'
  entries=inventory['candidate'];assert {n for n,kind in entries.items() if kind=='file'}==set(rows), 'I refuse READER_GUARD_abee009cf877.'
  assert {n for n,kind in entries.items() if kind=='directory'}<={'runtime','eval','build_bootstrap'} and set(entries.values())<={'file','directory'}, 'I refuse READER_GUARD_88cd15e85e2d.'
  assert {n.removeprefix('provisioned-obj/') for n in files if n.startswith('provisioned-obj/')}==set(rows), 'I refuse READER_GUARD_4cb66bf101a0.'
  for name,row in rows.items():body=files['provisioned-obj/'+name];assert row==dict(size=len(body),sha256=sha(body)), 'I refuse READER_GUARD_6534317d2ab8.'
  assert provision['candidate']['provider']=={k:v for k,v in data('tools-before.json')['capture-provider'].items() if k!='path'}, 'I refuse READER_GUARD_da024a38086f.'
 else:assert cold['retained_provisioning']=={}, 'I refuse READER_GUARD_b29d3dda3e04.'
 commands=data('commands.json');assert len({c['label'] for c in commands})==len(commands), 'I refuse READER_GUARD_4cdbbe948a68.'
 assert all(c['terminal'] and not c['timed_out'] for c in commands), 'I refuse READER_GUARD_41a52d3d3b08.'
 assert all(c['exit_code']==0 for c in commands if c['label']!='positive-leak-run'), 'I refuse READER_GUARD_15a575b26737.'
 expected_commands={'compiler-version':([result['compiler'],'--version'],root,30)}
 def make(role):
  argv=[tools['make']['path'],'-f','Makefile.gnu','-j2','CC='+result['compiler']]
  if role=='baseline':argv+=['-f',str(out/'fixture.mk')]
  if role!='baseline':argv+=['-f',str(out/(role+'.mk'))]
  if mode=='san':argv+=['CFLAGS='+STRICT,'LDFLAGS=-fsanitize=address,undefined -lm -lcrypto']
  return argv
 for role,source in roles.items():
  expected_commands[role+'-fixture-build']=(make(role)+['obj/test_prebound_record_read'+suffixes[f] for f in FLAVORS]+['obj/test_prebound_record_product','obj/test_private_value_copy','obj/test_builtin_array_operation_filter','obj/test_private_value_copy_supplement','obj/test_private_value_product','obj/test_combined_record_callbacks']+['obj/test_prebound_record_supplement'+suffixes[f] for f in FLAVORS],source,600)
  for flavor,suffix in suffixes.items():
   binary=str(source/('obj/test_prebound_record_read'+suffix));expected_commands[role+'-fixture-'+flavor]=([binary],source,60);expected_commands[role+'-symbols-'+flavor]=([tools['nm']['path'],binary],source,30)
  expected_commands[role+'-production-linked-semantic']=([str(source/'obj/test_prebound_record_product')],source,60)
  assembly=[tools['disassembler']['path'],'-tvV',str(source/'obj/eval.o')] if os_name=='xcode-27' else [tools['disassembler']['path'],'-dr','--disassemble=eval_expression_impl',str(source/'obj/eval.o')]
  expected_commands[role+'-evaluator-assembly']=(assembly,source,30);expected_commands[role+'-production-symbols']=([tools['nm']['path'],'-u',str(source/'obj/eval.o')],source,30)
  for name in ['test_private_value_copy','test_private_value_copy_supplement','test_private_value_product','test_builtin_array_operation_filter','test_combined_record_callbacks']+['test_prebound_record_supplement'+suffix for suffix in suffixes.values()]:
   path=str(source/'obj'/name);label=role+'-'+name
   expected_commands[label]=([path],source,60);expected_commands[label+'-symbols']=([tools['nm']['path'],path],source,30)
  for unit in ['env','builtins_registry','eval']:
   path=str(source/'obj'/(unit+'.o'))
   expected_commands[role+'-'+unit+'-assembly']=([tools['disassembler']['path'],'-tvV',path] if os_name=='xcode-27' else [tools['disassembler']['path'],'-dr',path],source,30)
   expected_commands[role+'-'+unit+'-symbols']=([tools['nm']['path'],'-u',path],source,30)
 expected_commands['original-resolution-and-evaluator']=(make('candidate')+['SHELL='+str(root/'scripts/capture_private_value_shell.py')]+TARGETS,root,600)
 for route in ['source-native','bytecode']:expected_commands['original-alias-priority-'+route]=([tools['python3']['path'],'-m','unittest','tests.test_array_builtin_aliases','tests.test_array_declaration_priority','-v'],root,600)
 if mode=='san':
  expected_commands['positive-leak-build']=([result['compiler'],'-std=c99','-O0','-g','-pthread','-fsanitize=address,undefined','-fno-sanitize-recover=all',str(out/'positive-leak.c'),'-o',str(out/'positive-leak')],root,60);expected_commands['positive-leak-run']=([str(out/'positive-leak')],root,60)
 assert {c['label'] for c in commands}==set(expected_commands), 'I refuse READER_GUARD_344e6afcc764.'
 runner_temps=set()
 for row in commands:
  argv,cwd,timeout=expected_commands[row['label']];assert row['argv']==argv and row['cwd']==str(cwd) and row['timeout_seconds']==timeout, 'I refuse READER_GUARD_63579b263505.'
  admission=data(row['label']+'-admission/admission.json');assert len(admission['disks'])==3 and admission['disks'][0]['path']==str(cwd) and admission['disks'][-1]['path']=='/tmp', 'I refuse READER_GUARD_cc3af74589ac.'
  assert admission['disks'][1]['path'] and Path(admission['disks'][1]['path']).is_absolute(), 'I refuse READER_GUARD_8f43abc9d434.';runner_temps.add(admission['disks'][1]['path'])
  assert all(disk['free']>=20*1024**3 and disk['free']/disk['total']>=.10 for disk in admission['disks']) and admission['memory']['MemAvailable']/admission['memory']['MemTotal']>.10, 'I refuse READER_GUARD_3edd7c23babb.'
 assert len(runner_temps)==1, 'I refuse READER_GUARD_429a69cb51b6.'
 expected_members={'parser-admission.json','parser-admission-wrapper.py','symbol-index-fixture-cleanup.json','source-boundary.json','fixture-overlays.json','sources-before.json','sources-after.json','fixture.mk','capture-shell-admission.json','three-gate-code-controls.json','supplemental-results.json','cold-build-admission.json','advertised-driver-tools.json','tools-before.json','tools-after.json','recipe-python.json','environment.json','commands.json','images-before.json','images-after.json','production-object-controls.json','fixture-results.json','validated-eval-capture.json','result.json','controller-terminal.json','artifacts.json','eval-capture/capture.json','eval-capture/test_eval'}
 expected_members|={'selected-tools/'+name for name in tools}|set(image_paths.values())|{role+'-evaluator.bytes' for role in roles}|{role+'.mk' for role in roles if role!='baseline'}|{role+'-'+unit+'.code' for role in roles for unit in ['env','builtins_registry','eval']}
 for label in expected_commands:expected_members|={label+'.stdout',label+'.stderr',label+'-admission/admission.json'}
 if os_name=='ubuntu-latest':expected_members|={'cold-filesystem-before.json'}|{'provisioned-obj/'+name for name in cold['retained_provisioning']['candidate']['objects']}
 else:expected_members.add('capture-provisioning.json')
 if mode=='san':expected_members|={'positive-leak','positive-leak.c'}
 if os_name=='xcode-27' and mode=='san':expected_members|={'positive-leak.dSYM/Contents/Info.plist','positive-leak.dSYM/Contents/Resources/DWARF/positive-leak','positive-leak.dSYM/Contents/Resources/Relocations/aarch64/positive-leak.yml'}
 assert set(files)==expected_members,('I refuse READER_GUARD_2bb7f605fa8e.', (sorted(set(files)-expected_members),sorted(expected_members-set(files))))
 def command(label,seconds):
  row,=[c for c in commands if c['label']==label];assert row['timeout_seconds']==seconds and row['terminal'] and not row['timed_out'], 'I refuse READER_GUARD_f9100510c20e.';return row
 if mode=='san':
  assert result['positive_leak_detected'], 'I refuse READER_GUARD_5833f2df0880.';assert command('positive-leak-run',60)['exit_code'] in [1,23,-6], 'I refuse READER_GUARD_16d3aede6a6b.'
  assert files['positive-leak.c']==LEAK_SOURCE, 'I refuse COMBINED_LEAK_SOURCE.'
  assert b'LeakSanitizer: detected memory leaks' in files['positive-leak-run.stderr'] and b'Direct leak of 1337 byte(s)' in files['positive-leak-run.stderr'], 'I refuse READER_GUARD_1c7d38a9d30b.'
 parsed={};controls=data('production-object-controls.json');assert controls['candidate_differs_from_disabled'] and controls['production_object_sanitizer_symbols_checked'] and controls['unrelocated_function_bytes_only'] and controls['baseline_byte_equality_required'] is False, 'I refuse READER_GUARD_a48097ea0ab3.'
 assert files['candidate-evaluator.bytes']!=files['disabled-evaluator.bytes'], 'I refuse READER_GUARD_56f30eb977c9.'
 for role in roles:
  command(role+'-fixture-build',600);parsed[role]={}
  for flavor,total in FLAVORS.items():
   command(role+'-fixture-'+flavor,60);stdout=files[role+'-fixture-'+flavor+'.stdout'];stderr=files[role+'-fixture-'+flavor+'.stderr'];assert stderr==EXPECTED_STDERR, 'I refuse READER_GUARD_7ea2a50c6e65.'
   lines=stdout.decode().splitlines();assert lines[-1]=='I preserve my prebound receiver values, flags, traces and wrapper state.', 'I refuse READER_GUARD_57c611e32752.'
   assert normalized(stdout)==golden[flavor]['normalized_stdout'] and sha(stderr)==golden[flavor]['stderr_sha256'], 'I refuse READER_GUARD_4a484cb52faf.'
   assert sum(line.startswith('[TRACE]') for line in stdout.decode().splitlines())==golden[flavor]['trace_lines']==(41 if flavor.startswith('trace') else 0), 'I refuse READER_GUARD_190ebe48d3c4.'
   rows=[json.loads(line) for line in lines if line.startswith('{')];cases=[r for r in rows if 'case' in r];counts=[r for r in rows if 'lookup_case' in r];assert len(cases)==total and cases==golden[flavor]['cases'] and len(rows)==len(cases)+len(counts), 'I refuse READER_GUARD_d7d3e9bad38d.'
   if 'counts' in flavor:
    assert len(counts)==total and [r['lookup_case'] for r in counts]==[r['case'] for r in cases] and REUSED<={r['lookup_case'] for r in counts}, 'I refuse READER_GUARD_d6d13d6df72c.'
    expected_counts=[dict(row,reuse_enabled=int(ENABLED[role][2]),lookups=1 if ENABLED[role][2] and row['lookup_case'] in REUSED else row['lookups']) for row in golden[flavor]['counts']];assert counts==expected_counts, 'I refuse READER_GUARD_9440bf7d31c0.'
    for row in counts:
     assert row['reuse_enabled']==int(ENABLED[role][2]), 'I refuse READER_GUARD_13bee690a6b6.'
     if row['lookup_case'] in REUSED:assert row['lookups']==(1 if ENABLED[role][2] else 2) and row['reads']==1, 'I refuse READER_GUARD_73a15a772207.'
   else:assert counts==[], 'I refuse READER_GUARD_e436ec5e1b7f.'
   symbols=files[role+'-symbols-'+flavor+'.stdout'];assert (b'__asan_init' in symbols)==(mode=='san') and (b'__ubsan_' in symbols)==(mode=='san'), 'I refuse READER_GUARD_151eef05d2cb.'
   if flavor=='semantic':assert b'counted_lookup' not in symbols and b'observed_trace' not in symbols, 'I refuse READER_GUARD_88ea183e4de6.'
   parsed[role][flavor]=dict(cases=cases,counts=counts,normalized_stdout=normalized(stdout),stderr_sha256=sha(stderr))
  assert parsed[role]['semantic']['normalized_stdout']==parsed[role]['counts']['normalized_stdout'], 'I refuse READER_GUARD_64b13078a82d.'
  assert parsed[role]['trace']['normalized_stdout']==parsed[role]['trace_counts']['normalized_stdout'], 'I refuse READER_GUARD_2ead3f181cd8.'
  command(role+'-production-linked-semantic',60);assert files[role+'-production-linked-semantic.stdout'].decode().splitlines()[-1]=='I preserve checked record reads and ordinary copies through production eval.o.', 'I refuse READER_GUARD_3cea5a2aae64.'
  assert files[role+'-production-linked-semantic.stderr']==b'', 'I refuse READER_GUARD_94e48013289e.'
  assert sha(files[role+'-evaluator.bytes'])==controls['function_sha256'][role], 'I refuse READER_GUARD_d69c652a598e.'
  symbols=files[role+'-production-symbols.stdout'];assert (b'__asan_' in symbols)==(mode=='san') and (b'__ubsan_' in symbols)==(mode=='san'), 'I refuse READER_GUARD_be07f310c1c5.'
  flags={};production={}
  for line in files[role+'-fixture-build.stdout'].decode().splitlines():
   if not line.startswith(result['compiler']+' '):continue
   tokens=shlex.split(line)
   if '-c' in tokens and tokens[tokens.index('-c')+1] in ['src/env.c','src/builtins_registry.c','src/eval.c']:
    unit=tokens[tokens.index('-c')+1];assert unit not in production;production[unit]=tokens[1:tokens.index('-c')]
   if any(name in tokens for name in FIXTURES) and '-c' not in tokens:
    name=Path(tokens[tokens.index('-o')+1]).name;assert name not in flags;flags[name]=tokens[1:tokens.index('-o')]
  assert len(flags)==14 and set(production)=={'src/env.c','src/builtins_registry.c','src/eval.c'}
  assert controls['compile_flags'][role]==dict(production=production,fixtures=flags,enabled=list(ENABLED[role]))
  for prefix in ['test_prebound_record_read','test_prebound_record_supplement']:
   for flavor,suffix in suffixes.items():
    values=flags[prefix+suffix];assert '-UNDEBUG' in values and ('-DNANO_INTERPRETER' in values)==flavor.startswith('trace') and ('-DNANO_PREBOUND_DIAGNOSTIC' in values)==('counts' in flavor)
  assert all('-UNDEBUG' in values for values in flags.values())
  normal=lambda values:[v for v in values if v not in ['-MMD','-MP','-UNDEBUG','-DNANO_INTERPRETER','-DNANO_PREBOUND_DIAGNOSTIC','-ffp-contract=off','-fno-fast-math']]
  assert all(normal(v)==normal(production['src/eval.c']) for v in list(flags.values())+list(production.values()))
  for values in production.values():
   expected_disabled=set() if role=='baseline' else {'-D'+gate for gate,on in zip(GATES,ENABLED[role]) if not on}
   assert {v for v in values if v.startswith('-DNANO_DISABLE_')}==expected_disabled
   assert ('-O1' in values)==(mode=='san') and ('-O3' in values)==(mode=='normal')
   assert ('-fsanitize=address,undefined' in values)==(mode=='san')
 for flavor in FLAVORS:
  assert len({parsed[role][flavor]['normalized_stdout'] for role in parsed})==1, 'I refuse READER_GUARD_bb2d8f118b8e.'
  if 'counts' in flavor:
   baseline_counts=parsed['baseline'][flavor]['counts'];disabled_counts=parsed['disabled'][flavor]['counts'];assert baseline_counts==disabled_counts, 'I refuse READER_GUARD_3da90ab439bc.'
   for baseline,candidate in zip(baseline_counts,parsed['candidate'][flavor]['counts']):
    expected=dict(baseline,reuse_enabled=1)
    if candidate['lookup_case'] in REUSED:expected['lookups']=1
    assert candidate==expected, 'I refuse READER_GUARD_e9397aa8e69f.'
 assert data('fixture-results.json')==parsed and result['fixture_case_counts']=={role:FLAVORS for role in parsed}, 'I refuse READER_GUARD_ba001b8740a4.'
 shell_admission=data('capture-shell-admission.json');assert shell_admission==dict(path=str(root/'scripts/capture_private_value_shell.py'),sha256='54db2e475fb74970cc16d10e55a0a94e14c6d72d26410745f9f9ae36b67ef5f7',admitted_before_execution=True,not_symlink=True)
 original=command('original-resolution-and-evaluator',600);assert original['argv'][-len(TARGETS):]==TARGETS, 'I refuse READER_GUARD_5a85e6880c60.'
 output=files['original-resolution-and-evaluator.stdout'].decode();assert 'All eval tests passed!' in output, 'I refuse READER_GUARD_fb3172bff5dc.'
 names=re.findall(r'^\s+TEST\((\w+)\);',git('show',HEAD+':tests/test_eval.c').decode(),re.M);assert len(names)==134 and all('  Testing '+name+'...' in output for name in names), 'I refuse READER_GUARD_9301db7f8fe8.'
 capture=data('eval-capture/capture.json');validated=data('validated-eval-capture.json');assert capture==validated['capture'] and capture['schema']==1 and capture['captured_before_execution'] and capture['shell_argv'][-1]=='./tests/test_eval', 'I refuse READER_GUARD_94dc7b011440.'
 assert validated['shell_sha256']==sha(git('show',HEAD+':scripts/capture_private_value_shell.py'))=='54db2e475fb74970cc16d10e55a0a94e14c6d72d26410745f9f9ae36b67ef5f7', 'I refuse READER_GUARD_5aa6410f5136.'
 assert capture['retained']==str(out/'eval-capture/test_eval')
 assert capture['sha256']==sha(files['eval-capture/test_eval'])==sha(files['images/candidate/actual-test-eval']) and capture['bytes']==len(files['eval-capture/test_eval']) and capture['source']==original['cwd']+'/tests/test_eval', 'I refuse READER_GUARD_45c270a42956.'
 for route in ['source-native','bytecode']:
  c=command('original-alias-priority-'+route,600);assert c['argv'][-5:]==['-m','unittest','tests.test_array_builtin_aliases','tests.test_array_declaration_priority','-v'], 'I refuse READER_GUARD_9fcbbf25dc61.'
  assert re.search(r'Ran 11 tests in [^\n]+\n\nOK\s*$',files['original-alias-priority-'+route+'.stderr'].decode()), 'I refuse READER_GUARD_fe046ee0aa2a.'
 supplemental={};code_controls=data('three-gate-code-controls.json')
 assert code_controls['all_three_candidate_objects_differ_from_disabled'] and code_controls['executable_sections_only'] and code_controls['relocations_not_applied']
 assert code_controls['baseline_byte_equality_required'] is False and code_controls['gcc_single_gate_attribution_checked']==('private_only' in roles)
 for role in roles:
  supplemental[role]={}
  for name in ['test_private_value_copy','test_private_value_copy_supplement','test_private_value_product','test_builtin_array_operation_filter','test_combined_record_callbacks']:
   label=role+'-'+name;output=files[label+'.stdout'].decode();error=files[label+'.stderr'];assert error==b''
   rows=[json.loads(line) for line in output.splitlines() if line.startswith('{')]
   if name=='test_private_value_copy':
    on=int(ENABLED[role][0]);assert rows==[dict(raw_flag_cases=16,value_copy_calls=16*on),dict(managed_alias_export_cases=1,value_copy_calls=on),dict(public_zero_large_carrier_cases=5,value_copy_calls=0),dict(nested_fallback_cases=2,outer_copy_calls=on,inner_copy_calls=on),dict(protected_value_spans=16,value_copy_calls=16*on),dict(heap_exact_spans=16,value_copy_calls=16*on),dict(private_value_copy=on)]
    assert output.splitlines()[-1]=='I preserve private Value snapshots and all managed ownership boundaries.'
   elif name=='test_private_value_copy_supplement':
    assert rows==[dict(mixed_same_arena_cases=2,unpublished_nested_per_case=1,bulk_per_case=int(ENABLED[role][0]))]
   elif name=='test_builtin_array_operation_filter':
    assert len(rows)==1 and rows[0]['filtered']==int(ENABLED[role][1]) and rows[0]['rejected_initials']==252
    assert rows[0]['cases']>1000000 and rows[0]['boundary_cases']>12000 and rows[0]['registry_names']>0
    assert output.splitlines()[-1]=='I preserve all six array spellings and canonical pointer boundaries.'
   elif name=='test_private_value_product':assert output.splitlines()[-1]=='I preserve mixed same-arena snapshots through production env.o.'
   else:assert output.splitlines()[-1]=='I compose scalar callbacks and managed record reads through production objects.'
   stable=[]
   for line in output.splitlines():
    if line.startswith('{'):
     row=json.loads(line);row={k:v for k,v in row.items() if k not in {'value_copy_calls','outer_copy_calls','inner_copy_calls','private_value_copy','bulk_per_case','filtered'}};stable.append(json.dumps(row,sort_keys=True))
    else:stable.append(line)
   supplemental[role][name]=dict(rows=rows,normalized_stdout='\n'.join(stable),stderr_sha256=sha(error))
   symbols=files[label+'-symbols.stdout'];assert (b'__asan_init' in symbols)==(mode=='san') and (b'__ubsan_' in symbols)==(mode=='san')
  for flavor,suffix in suffixes.items():
   label=role+'-test_prebound_record_supplement'+suffix;output=files[label+'.stdout'];error=files[label+'.stderr']
   assert error==b'Error: Cannot access field on non-struct value\n'*(16 if flavor.startswith('trace') else 8)
   rows=[json.loads(line) for line in output.decode().splitlines() if line.startswith('{')];cases=[r for r in rows if 'case' in r];counts=[r for r in rows if 'lookup_case' in r]
   assert len(cases)==(32 if flavor.startswith('trace') else 16)
   assert sum(line.startswith('[TRACE] ') for line in output.decode().splitlines())==(32 if flavor.startswith('trace') else 0), 'I refuse COMBINED_SUPPLEMENT_TRACE.'
   assert output.decode().splitlines()[-1]=='I preserve my VOID, declared-name and checked-global carrier boundaries.'
   expected_names=['local-void','local-nonstruct','checked-global-void','checked-global-nonstruct','global-void','global-nonstruct','checked-global-void','checked-global-nonstruct','array-push-no-declaration','array-push-matching-module','array-push-other-module','array-push-extern','checked-no-carrier','checked-outer-carrier','checked-session-carrier','checked-both-carriers']
   assert [r['case'] for r in cases]==expected_names*(2 if flavor.startswith('trace') else 1)
   assert all(r['return']==r['break']==r['continue']==0 for r in cases)
   if 'counts' in flavor:
    assert [r['lookup_case'] for r in counts]==[r['case'] for r in cases]
    assert all(r['reuse_enabled']==int(ENABLED[role][2]) and r['reads']==1 and r['lookups']==(0 if r['lookup_case'].startswith('checked-') else 2) for r in counts)
   else:assert counts==[]
   symbols=files[label+'-symbols.stdout'];assert (b'__asan_init' in symbols)==(mode=='san') and (b'__ubsan_' in symbols)==(mode=='san')
   if flavor in ['semantic','trace']:assert b'counted_lookup' not in symbols and b'observed_trace' not in symbols
   supplemental[role]['receiver-'+flavor]=dict(cases=cases,counts=counts,normalized_stdout=normalized(output),stderr_sha256=sha(error))
  for unit in ['env','builtins_registry','eval']:
   assert sha(files[role+'-'+unit+'.code'])==code_controls['code_sha256'][role][unit], 'I refuse COMBINED_CODE_DIGEST.'
   symbols=files[role+'-'+unit+'-symbols.stdout'];assert (b'__asan_' in symbols)==(mode=='san') and (b'__ubsan_' in symbols)==(mode=='san')
   assert b'counted_lookup' not in symbols and b'observed_trace' not in symbols
 for name in supplemental['candidate']:
  assert len({supplemental[r][name]['normalized_stdout'] for r in roles})==1
  assert len({supplemental[r][name]['stderr_sha256'] for r in roles})==1
 assert data('supplemental-results.json')==supplemental
 for unit in ['env','builtins_registry','eval']:assert files['candidate-'+unit+'.code']!=files['disabled-'+unit+'.code'], 'I refuse COMBINED_ALL_GATE.'
 if 'private_only' in roles:
  for role,selected_unit in [('private_only','env'),('filter_only','builtins_registry'),('receiver_only','eval')]:
   for unit in ['env','builtins_registry','eval']:assert files[role+'-'+unit+'.code']==files[('candidate' if unit==selected_unit else 'disabled')+'-'+unit+'.code'], 'I refuse COMBINED_SINGLE_GATE.'
 packets.append(dict(meta=meta,profile=profile,files=files,job=job['id'],source_rows=sources))
# I compare declared source bytes with exact Git objects, never executing retained images.
keys=sorted(source_keys);assert keys, 'I refuse READER_GUARD_48a53f0774c8.';raw=subprocess.check_output(['git','cat-file','--batch'],cwd=a.repo,input=''.join(rev+':'+name+'\n' for rev,name in keys).encode())
position=0;cache={}
for key in keys:
 end=raw.index(b'\n',position);header=raw[position:end].split();assert len(header)==3 and header[1]==b'blob', 'I refuse READER_GUARD_a95e3049d67c.';size=int(header[2]);body=raw[end+1:end+1+size];position=end+size+2
 assert hashlib.sha1(b'blob '+str(size).encode()+b'\0'+body).hexdigest()==header[0].decode(), 'I refuse READER_GUARD_f61ffac92718.';cache[key]=dict(size=size,sha256=sha(body),git_blob=header[0].decode())
assert position==len(raw), 'I refuse READER_GUARD_88e12960fc1b.'
guard_tree=ast.parse(git('show',HEAD+':scripts/ci_selfhosted_compound_audit.py').decode());native=next(n for n in guard_tree.body if isinstance(n,ast.FunctionDef) and n.name=='native_image');scope={'struct':struct};exec(compile(ast.Module(body=[native],type_ignores=[]),'native-data-reader','exec'),scope)
tree=ast.parse(git('show',HEAD+':scripts/ci_combined_private_reads.py').decode());functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['function_bytes','executable_code']];assert len(functions)==2;namespace={'guard':types.SimpleNamespace(native_image=scope['native_image']),'struct':struct};exec(compile(ast.Module(body=functions,type_ignores=[]),'symbol-data-reader','exec'),namespace)
comparisons=0;reports=[]
for packet in packets:
 files=packet['files'];darwin=packet['profile'].startswith('xcode-27-')
 for row in json.loads(files['images-before.json']).values():
  try:scope['native_image'](files[row['retained']],darwin)
  except (AssertionError,struct.error) as error:raise AssertionError('I refuse READER_NATIVE_HEADER.') from error
 for role in packet['source_rows']:assert namespace['function_bytes'](files['images/'+role+'/eval.o'],darwin)==files[role+'-evaluator.bytes'], 'I refuse READER_GUARD_660622dcc89f.'
 for role in packet['source_rows']:
  for unit in ['env','builtins_registry','eval']:
   assert namespace['executable_code'](files['images/'+role+'/'+unit+'.o'],darwin)==files[role+'-'+unit+'.code'], 'I refuse COMBINED_CODE_REPLAY.'
 for role,rows in packet['source_rows'].items():
  for name,row in rows.items():
   expected=cache[(HEAD if name in FIXTURES or role!='baseline' else BASE,name)]
   assert row==({k:v for k,v in expected.items() if k!='git_blob'} if name in FIXTURES else expected), 'I refuse READER_GUARD_368620bc40c4.';comparisons+=1
 reports.append(dict(profile=packet['profile'],artifact=packet['meta']['id'],job=packet['job'],zip_bytes=packet['meta']['size_in_bytes'],zip_sha256=packet['meta']['digest'].removeprefix('sha256:'),members=len(files),direct_case_counts_per_role=FLAVORS,comparison_roles=len(packet['source_rows']),production_linked_receiver_invocations=len(packet['source_rows']),original_eval_methods=134,original_alias_methods_per_route=11,reader_checks_passed=True,original_full_platform_accepted=False))
report=dict(run=RUN,head=HEAD,baseline=BASE,pinned_reader_inputs=PINNED_INPUTS,extra_capture_archives=extra_archives,extra_capture_archive_bytes=sum(row['zip_bytes'] for row in extra_archives),route_environment_binding='My pinned reviewed controller sets the two distinct route environments; commands.json does not separately retain child environment values.',packets=reports,complete_zip_bytes=sum(r['zip_bytes'] for r in reports),git_source_comparisons=comparisons,full_six_profile_reader_checks_passed=len(reports)==6,partial_receipts=False,runner_path_check_scope="internal consistency of recorded paths, not external runner-layout attestation",job_to_artifact_binding="same run/head/attempt and unique profile name; artifact API supplies no job id",advertised_query_scope="A failed/unresolved query has no advertised member; as/ld aliases can match guarded PATH tool bytes without remote symlink attestation",native_parser_check_kind="pinned-Git data replay; not an independently implemented native parser",complete_spawned_tool_or_sdk_closure=False,source_diff_content_scope="exact Git file identities and allowed names; Make prefix/append invariant also checked; runtime semantics require separate tests",successful_original_receiver_invocations=sum(len(p['source_rows'])*4 for p in packets),production_linked_receiver_invocations=sum(len(p['source_rows']) for p in packets),successful_supplemental_invocations=sum(len(p['source_rows'])*9 for p in packets),paired_speedup_accepted=False,adopted=False,release_accepted=False,native_product_execution=False)
report.update(parser_admission=expected_admission,wrapper_sha256=sha(wrapper),frozen_assertions_preserved=frozen_count,parser_admission_verified_in_packets=len(packets),source_diff_content_scope='I bind my parser source and metadata observer to their exact single parents, recover my original parser bytes and shadows, and check complete BASE..HEAD ls-tree identities. My retained wrapper diffs use default rename display; the full ls-tree boundary is authoritative. My Make prefix and all original runtime/source controls remain required; runtime semantics require separate tests.')
with a.out.open('x') as output:output.write(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='packets'}))
