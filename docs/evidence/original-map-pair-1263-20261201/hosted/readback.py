"""I independently read original map-pair artifacts without executing products."""
from pathlib import Path
import argparse,hashlib,json,subprocess,zipfile,struct,sys,types,re
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);a=p.parse_args();d=a.directory
sha=lambda raw:hashlib.sha256(raw).hexdigest()
reader_before=sha(Path(__file__).read_bytes())
rev='4af19ab21555cb86dbd5d578a2cf13522c9629a3';run_id=46776319623;job_id=143102638895
run=json.loads((d/'run.json').read_text());job=json.loads((d/'job.json').read_text());metadata=json.loads((d/'artifacts.json').read_text())['artifacts']
assert run['id']==run_id and run['head_sha']==rev and run['status']=='completed'
assert job['id']==job_id and job['run_id']==run_id and job['head_sha']==rev and job['status']=='completed'
artifact=next(r for r in metadata if r['name']=='original-map-pair-gcc-'+rev)
assert artifact['workflow_run']['id']==run_id and artifact['workflow_run']['head_sha']==rev and not artifact['expired']
assembler_artifact=next(r for r in metadata if r['id']==15554851726)
assert {r['id'] for r in metadata}=={15557736810,15554851726}
assembler_archive=d/'capture-assembler.zip';assembler_raw=assembler_archive.read_bytes()
assert len(assembler_raw)==assembler_artifact['size_in_bytes'] and 'sha256:'+sha(assembler_raw)==assembler_artifact['digest']
with zipfile.ZipFile(assembler_archive) as az:
 anames=az.namelist();assert len(anames)==len(set(anames))==20 and all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in anames) and az.testzip() is None
 amembers={n:dict(bytes=len(az.read(n)),sha256=sha(az.read(n))) for n in anames}
 (d/'assembler-members.json').write_text(json.dumps(amembers,indent=2)+'\n')
 selection=json.loads(az.read('.test_output/capture-assembler-ci/result.json'))
 assert 'error' not in selection and selection['settings_unchanged'] and selection['environment_changed']
 assert selection['compiler_before']==selection['compiler_after'] and selection['compiler_before']['configured']=='gcc'
 assert selection['capture_source_sha256']==sha(subprocess.check_output(['git','-C',str(a.repo),'show',rev+':src/module_builder.c']))
 assert sha(az.read('obj/test_module_generation_probe'))==selection['probe_sha256']
 assert sha(az.read('.test_output/capture-assembler-ci/selected-as'))==selection['selected_assembler']['sha256']=='7e9edb4b7fc0c7ce97fbcdd4ecb63e3eb1c1663e2452cd32ce0249110b253bf5'
 profile=json.loads(az.read('.test_output/capture-assembler-ci/validated-profile.json'))
 assert profile['assembler_sha256']==selection['selected_assembler']['sha256'] and selection['selected_assembler']['gas_cases']==2095 and selection['selected_assembler']['gas_expected_passes']==2091
 assert re.search(r'^Ran 8 tests in [^\n]+\n\nOK(?:\n|$)',az.read('.test_output/capture-assembler-checks/controls.log').decode(),re.M)
 for name in ['obj/test_module_generation_probe','bin/nano_as_capture.so','.test_output/capture-assembler-ci/selected-as']:
  raw=az.read(name);assert raw[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',raw,18)[0]==62
assembler_result=dict(artifact=assembler_artifact['id'],bytes=len(assembler_raw),sha256=sha(assembler_raw),members=20,actual_selected_assembler_verified=True,fresh_selection_controls=8,reused_gas_cases=2095,gas_suite_rerun=False)
(d/'assembler-readback.json').write_text(json.dumps(assembler_result,indent=2)+'\n')
archive=d/'original-map-pair.zip';h=hashlib.sha256()
with archive.open('rb') as stream:
 for block in iter(lambda:stream.read(2*1024*1024),b''):h.update(block)
assert archive.stat().st_size==artifact['size_in_bytes'] and 'sha256:'+h.hexdigest()==artifact['digest']
git=lambda name:subprocess.check_output(['git','-C',str(a.repo),'show',rev+':'+name])
with zipfile.ZipFile(archive) as z:
 names=z.namelist();assert len(names)==len(set(names));assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names);assert z.testzip() is None
 markers=[n for n in names if n.endswith('.test_output/original-map-pair/result.json')];assert len(markers)==1
 prefix=markers[0][:-len('.test_output/original-map-pair/result.json')]
 root=prefix+'.test_output/original-map-pair/';prepared=prefix+'.test_output/original-map-pair-prepared/'
 members={}
 for member in z.infolist():
  if member.is_dir():continue
  h2=hashlib.sha256()
  with z.open(member) as stream:
   for block in iter(lambda:stream.read(2*1024*1024),b''):h2.update(block)
  members[member.filename]=dict(bytes=member.file_size,sha256=h2.hexdigest())
 (d/'members.json').write_text(json.dumps(members,indent=2)+'\n')
 q=json.loads(z.read(root+'result.json'));meta=json.loads(z.read(prepared+'prepared.json'))
 assert q['terminal'] and q['consumer_revision']==rev and q['producer_revision']=='5be26e7477bbca021c9d37b459a835bf267773c5'
 assert q['build_seconds']==600 and q['run_seconds']==60 and q['ordinary_seconds']==10
 assert q['release_accepted'] is False and q['current_producer_accepted'] is False and q['new_bootstrap'] is False and q['producer_emitter_accepted'] is False
 assert q['inputs_after']==q['inputs_before'] and q['all_guards_match']
 assert meta==json.loads(git('docs/evidence/original-map-pair-1263-20261201/prepared-inputs.json'))
 original_root=meta['producer_root']
 tracked=set(subprocess.check_output(['git','-C',str(a.repo),'ls-tree','-r','--name-only',rev],text=True).splitlines())
 source_names=[k[len(original_root)+1:] for k in q['inputs_before'] if k[len(original_root)+1:] in tracked if k.startswith(original_root+'/') and not k.startswith(original_root+'/.test_output/') and not k.startswith(original_root+'/bin/') and not k.startswith(original_root+'/obj/') and k!=original_root+'/modules/index.json']
 request=''.join(rev+':'+n+'\n' for n in source_names).encode();blobs=subprocess.check_output(['git','-C',str(a.repo),'cat-file','--batch'],input=request);offset=0
 source_values={}
 for name in source_names:
  end=blobs.index(b'\n',offset);head=blobs[offset:end].split();assert len(head)==3 and head[1]==b'blob';size=int(head[-1]);raw=blobs[end+1:end+1+size];offset=end+2+size
  assert sha(raw)==q['inputs_before'][original_root+'/'+name],name;source_values[name]=sha(raw)
 assert offset==len(blobs)
 assert 'src_nano/typecheck.nano' in source_values
 for role in ['baseline','candidate']:
  for name,expected in source_values.items():
   member=root+role+'/source/'+name
   assert member in members,(role,name)
   if name=='src_nano/typecheck.nano':assert z.read(member)==z.read(prepared+'original/'+role+'.nano')
   else:assert members[member]['sha256']==expected,(role,name)

 for name,record in meta['files'].items():
  raw=z.read(prepared+name);assert len(raw)==record['bytes'] and sha(raw)==record['sha256'],name
 corpus=json.loads(z.read(prepared+'original/cases.json'))['cases'];assert len(corpus)==24
 assert sha(z.read(prepared+'original/cases.json'))=='82f8fdf7ff42e6229b2970e43ae48c8c7614022d495b9a1452ccf0b7e6d597e5'
 assert q['producer_sha256']==sha(z.read(prepared+'producer/nanoc_stage2'))=='04a44db81c65c3052ddb7e836a7633de8a92007684c3ae63d5df5b642bbb57f1'
 helper=types.ModuleType('paired_native_hosts')
 # I load my immutable Git reader, never code from the artifact.
 exec(compile(git('scripts/install_host_artifacts.py'),'pinned-install-host-artifacts.py','exec'),helper.__dict__)
 assert set(q.get('product_hosts',{}))=={original_root+'/.test_output/original-map-pair/'+role+'/products/'+image for role in ['baseline','candidate'] for image in ['c-seed-native','c-producer.native','nanolang-producer.native']}
 for image,records in q['product_hosts'].items():
  member=prefix+str(Path(image).relative_to(original_root));binary=z.read(member)
  assert binary[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',binary,18)[0]==62
  declarations=helper.declared_artifacts(binary)
  actual={name:digest for digest,paths in declarations.items() for name in paths}
  assert sum(len(paths) for paths in declarations.values())==len(actual)
  assert actual=={name:record['sha256'] for name,record in records.items()}
  if image.endswith('.native'):assert b'__asan_init' in binary and b'__ubsan_handle' in binary
 EXPECTED_TOOLS={'/usr/bin/x86_64-linux-gnu-gcc-15': '864711037b900acdb7a449cf48d912cefa935b527fb60c767ccb956779e66136', '/home/runner/work/_temp/nanolang-capture-selected-r1/as': '7e9edb4b7fc0c7ce97fbcdd4ecb63e3eb1c1663e2452cd32ce0249110b253bf5', '/usr/bin/x86_64-linux-gnu-ld.bfd': 'a3c0f23d411b268e79022a1601a070a9e4734f51f9fdc87e481d767705faff37', '/usr/libexec/gcc/x86_64-linux-gnu/15/cc1': '6fd98844a0914c3372829b512fefc6d35171d53cd2169cb29e0221922e317344', '/usr/libexec/gcc/x86_64-linux-gnu/15/collect2': '587940f4c645c0db8228c235a6121f1605d55ab6dfe3b016cc309a1b182b56a0', '/usr/bin/make': '59588d6a017dc48b12d525ddfd14dea52f214d81e89645de3d782eb3c684b698', '/usr/bin/python3.14': 'be9a2a5eada8c89c1c399fdfb8397179e877c20d8db0739c802f726d4d0e69fd'}
 assert set(q['selected_tools'])==set(EXPECTED_TOOLS)
 assert q['compiler_tool_queries']==[{'argv': ['gcc', '-print-prog-name=as'], 'stdout': '/home/runner/work/_temp/nanolang-capture-selected-r1/as', 'timeout': 60}, {'argv': ['gcc', '-print-prog-name=ld'], 'stdout': '/usr/bin/x86_64-linux-gnu-ld', 'timeout': 60}, {'argv': ['gcc', '-print-prog-name=cc1'], 'stdout': '/usr/libexec/gcc/x86_64-linux-gnu/15/cc1', 'timeout': 60}, {'argv': ['gcc', '-print-prog-name=collect2'], 'stdout': '/usr/libexec/gcc/x86_64-linux-gnu/15/collect2', 'timeout': 60}]
 for name,value in EXPECTED_TOOLS.items():assert q['selected_tools'][name]['sha256']==value
 external={}
 def bind_external(name,retained,expected):
  assert members[retained]['sha256']==expected==q['inputs_before'][name]
  if name in external:assert members[external[name]]['sha256']==expected
  external[name]=retained
 for name,record in q['selected_tools'].items():
  retained=root+record['retained'];assert members[retained]['sha256']==record['sha256']==q['inputs_before'][name];bind_external(name,retained,record['sha256'])
 for name,expected in meta['producer_hosts'].items():
  retained=prepared+'hosts/'+str(Path(name).relative_to(original_root));assert members[retained]['sha256']==expected;bind_external(name,retained,expected)
 for image,records in q.get('product_hosts',{}).items():
  for name,record in records.items():
   retained=root+record['retained'];assert members[retained]['sha256']==record['sha256']==q['inputs_before'][name];bind_external(name,retained,record['sha256'])
 index_member=root+'baseline/source/modules/index.json'
 index_expected=q['inputs_before'][original_root+'/modules/index.json']
 assert members[index_member]['sha256']==index_expected==members[root+'candidate/source/modules/index.json']['sha256']
 bind_external(original_root+'/modules/index.json',index_member,index_expected)
 unresolved=[]
 for name,expected in q['inputs_before'].items():
  if name.startswith(original_root+'/'):
   relative=name[len(original_root)+1:];member=prefix+relative
   if member in members:assert members[member]['sha256']==expected,(name,member)
   elif relative in source_values:assert source_values[relative]==expected
   elif name in external:assert members[external[name]]['sha256']==expected
   else:unresolved.append(name)
  elif name in external:assert members[external[name]]['sha256']==expected
  else:unresolved.append(name)
 assert not unresolved,unresolved
 routes=['c-seed-native','c-producer-nanoisa-vm','c-producer-sanitized-native','nanolang-producer-nanoisa-vm','nanolang-producer-sanitized-native']
 by_number={r['number']:r for r in q['commands']};assert list(by_number)==list(range(1,len(by_number)+1))
 assert q['compiler']==['gcc']
 by_label={r['label']:r for r in q['commands']};assert len(by_label)==len(by_number)
 for role in ['baseline','candidate']:
  base=original_root+'/.test_output/original-map-pair/'+role;consumer=base+'/source';product=base+'/products/';fixture=base+'/fixture.nano'
  nvm=product+'c-producer.nvm';source_nvm=product+'nanolang-producer.nvm'
  specs={
   'c-seed-build':([consumer+'/bin/nanoc_c',fixture,'-o',product+'c-seed-native'],600),
   'c-producer-build':([consumer+'/bin/nano_virt',fixture,'--emit-nvm','-o',nvm],600),
   'c-producer-verify':([consumer+'/bin/nano_vm','--verify-only',nvm],60),
   'nanolang-producer-build':([original_root+'/.test_output/original-map-pair-prepared/producer/nanoc_stage2',fixture,'--emit-nvm','-o',source_nvm],600),
   'nanolang-producer-verify':([consumer+'/bin/nano_vm','--verify-only',source_nvm],60)}
  for label,module in [('c-producer',nvm),('nanolang-producer',source_nvm)]:
   source=product+label+'.c';binary=product+label+'.native'
   specs[label+'-translation']=([consumer+'/bin/nvm2c',module,'-o',source],600)
   specs[label+'-sanitized-build']=(['gcc','-std=c11','-O1','-g','-fsanitize=address,undefined','-fno-sanitize-recover=all',source,consumer+'/bin/nano_aot_runtime.o','-lm','-ldl','-Wl,--export-dynamic','-o',binary],600)
  for label,(argv,budget) in specs.items():
   row=by_label[role+'-'+label];assert row['argv']==argv and row['cwd']==consumer and row['timeout']==budget,(role,label)
  route_prefixes={'c-seed-native':[product+'c-seed-native'],'c-producer-nanoisa-vm':[consumer+'/bin/nano_vm',nvm,'--'],'c-producer-sanitized-native':[product+'c-producer.native'],'nanolang-producer-nanoisa-vm':[consumer+'/bin/nano_vm',source_nvm,'--'],'nanolang-producer-sanitized-native':[product+'nanolang-producer.native']}
  for route,argv in route_prefixes.items():
   assert by_label[role+'-'+route+'-controls']['argv']==argv
   for index in range(24):assert by_label[role+'-'+route+'-report-%02d'%index]['argv']==argv+[base+'/case-%02d.nano'%index]
 admissions=[n for n in names if n.startswith(root+'admission-') and n.endswith('.json')];assert set(admissions)=={root+'admission-'+label+'.json' for label in [*by_label,'baseline-setup','candidate-setup']}
 for name in admissions:
  report=json.loads(z.read(name));assert len(report['disks'])==4;assert all(r['free']>=20*1024**3 and r['free']/r['total']>=.10 for r in report['disks']);assert report['memory']['MemAvailable']/report['memory']['MemTotal']>.10

 for number,row in by_number.items():
  assert row['cwd']==original_root+'/.test_output/original-map-pair/'+row['label'].split('-',1)[0]+'/source'
  for stream in ['stdout','stderr']:assert sha(z.read(root+('command-%03d.'%number)+stream))==row[stream+'_sha256']
  assert row['timeout'] in [60,600]
  if row.get('exit')==0:assert not row.get('interrupted_or_timed_out') and not row['cleanup']['records'] and row['cleanup']['remaining']==[]
 reports=0;controls=0
 for role,record in q['roles'].items():
  fixture=z.read(root+role+'/fixture.nano');overlay=z.read(prepared+'original/'+role+'.nano');harness=z.read(prepared+'original/harness.nano')
  assert fixture==overlay+harness and sha(fixture)==record['fixture_sha256'] and sha(overlay)==record['typechecker_sha256']
  assert record['native_link_flags']==[]
  for r in record['controls']:
   command=by_number[r['command']];assert command['label']==role+'-'+r['route']+'-controls' and command['exit']==0 and command['timeout']==60
   assert z.read(root+('command-%03d.stdout'%r['command']))==b'SCOPE-COPY-OK\n';controls+=1
  for r in record['reports']:
   case=corpus[r['index']];command=by_number[r['command']];assert command['label']==role+'-'+r['route']+'-report-%02d'%r['index'] and command['exit']==0 and command['timeout']==60
   source=z.read(root+role+'/case-%02d.nano'%r['index']);out=z.read(root+('command-%03d.stdout'%r['command']))
   assert source==bytes.fromhex(case['source_hex']) and out==case['expected'].encode() and sha(source)==r['source_sha256'] and sha(out)==r['report_sha256'];reports+=1
  if record['accepted']:
   assert [r['route'] for r in record['controls']]==routes
   assert [(r['index'],r['route']) for r in record['reports']]==[(i,route) for i in range(24) for route in routes]
 if q['paired_five_routes_accepted']:
  assert run['conclusion']==job['conclusion']=='success' and len(q['commands'])==268 and controls==10 and reports==240
  assert all(r['exit']==0 and not r.get('interrupted_or_timed_out') for r in q['commands'])
  assert set(q['roles'])=={'baseline','candidate'} and all(r['accepted'] for r in q['roles'].values())
  assert sum(r['timeout']==600 for r in q['commands'])==14
  assert q['owned_cleanup']['remaining']==[] and q['owned_cleanup']['records']==[]
 else:assert q.get('exception')
 elf_count=0
 for name,record in members.items():
  with z.open(name) as stream:head=stream.read(64)
  if head[:6]==b'\x7fELF\x02\x01':assert struct.unpack_from('<H',head,18)[0]==62;elf_count+=1
 assert sha(Path(__file__).read_bytes())==reader_before
 nonempty_runtime_stderr=sum(bool(z.read(root+('command-%03d.stderr'%r['number']))) for r in q['commands'] if r['timeout']==60)
 result=dict(nonempty_runtime_stderr=nonempty_runtime_stderr,reader_sha256=reader_before,run=run_id,revision=rev,artifact=artifact['id'],artifact_bytes=archive.stat().st_size,artifact_sha256=h.hexdigest(),members=len(members),elf64_x86_64_images_or_objects=elf_count,guarded_inputs=len(q['inputs_before']),commands=len(q['commands']),controls=controls,reports=reports,paired_five_routes_accepted=q['paired_five_routes_accepted'],exception=q.get('exception'),release_accepted=False)
 (d/'readback.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
