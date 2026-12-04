"""I exercise the real full-six reader on pristine repacking and inner corruptions."""
import argparse,ast,copy,hashlib,json,subprocess,sys,tempfile,time,traceback,zipfile
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['root','repo','out']:p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--case',action='append');a=p.parse_args();assert not a.out.exists() and not a.out.is_symlink(),'I require an unused harness report path.';assert a.out.parent.is_dir();reader=Path(__file__).with_name('read-focused-packets.py').resolve();sha=lambda b:hashlib.sha256(b).hexdigest();documents={n:json.loads((a.root/(n+'.json')).read_text()) for n in ['run','jobs','artifacts']}
assert documents['run']['status']=='completed' and documents['run']['conclusion']=='success'
metadata=[m for m in documents['artifacts']['artifacts'] if m['name'].startswith('prebound-record-read-')];assert len(metadata)==6
normal=next(m for m in metadata if 'ubuntu-latest-clang-normal-'in m['name']);san=next(m for m in metadata if 'ubuntu-latest-clang-san-'in m['name']);cache={}
def members(meta):
 if meta['id']not in cache:
  with zipfile.ZipFile(a.root/(str(meta['id'])+'.zip'))as z:assert z.testzip()is None;cache[meta['id']]={n:z.read(n)for n in z.namelist()}
 return dict(cache[meta['id']])
def change_json(files,name,callback):
 data=json.loads(files[name]);callback(data);files[name]=(json.dumps(data,indent=2)+'\n').encode()
def row_value(files,name,field,value):change_json(files,name,lambda data:data.__setitem__(field,value))
CASES=['pristine-repack','zip-byte','member-byte','missing-member','extra-member','source-key','source-sha','tool-byte','tool-missing','image-byte','image-alias','advertised-tool','recipe-python','environment','command-argv','command-cwd','command-timeout','admission','trace-empty','trace-format','case-sequence','lookup-count','stderr','fixture-make','disabled-make','leak-missing','function-byte','function-hash','function-equality','run-head','run-attempt','run-conclusion','missing-profile','duplicate-job','failed-profile','baseline','result-passed','release-flag','before-after','cleanup-receipt','source-extra','source-blob','elf-header','macho-header','compile-flag','disabled-flag','sanitizer-flag','golden-sha','pagination','duplicate-artifact','missing-total-count','jobs-total-count','advertised-unresolved','advertised-exit','advertised-path']
requested=a.case or CASES;assert all(case in CASES for case in requested);selected=list(dict.fromkeys(['pristine-repack',*requested]))
reader_identity=sha(reader.read_bytes());harness_identity=sha(Path(__file__).read_bytes())
reports=[]
reader_tree=ast.parse(reader.read_bytes())
def guard(*parts):
 matches=[]
 for node in ast.walk(reader_tree):
  if isinstance(node,ast.Assert) and all(part in ast.unparse(node.test) for part in parts):
   marker='READER_GUARD_'+sha(ast.unparse(node.test).encode())[:12]
   assert any(isinstance(n,ast.Constant) and isinstance(n.value,str) and marker in n.value for n in ast.walk(node.msg)),marker
   matches.append(marker)
 assert len(matches)==1,(parts,matches)
 return matches[0]
expected_markers={
 'zip-byte':guard("meta['digest']"),
 'member-byte':guard('row == dict(size=len(files[name])'),
 'missing-member':guard('set(files) == expected_members'),'extra-member':guard('set(files) == expected_members'),
 'source-key':guard('set(rows) == expected_keys[revision]'),'source-extra':guard('set(rows) == expected_keys[revision]'),
 'source-sha':guard('row ==','expected.items()'),'source-blob':guard('row ==','expected.items()'),
 'tool-byte':guard("files['selected-tools/' + name]","row['size']"),
 'tool-missing':guard('set(tools) == required_tools'),
 'image-byte':guard("sha(files[row['retained']])"),
 'image-alias':guard('image_paths',"row['retained']"),
 'advertised-tool':guard("row['argv'] == [result['compiler']"),
 'advertised-unresolved':guard('set(tools) == required_tools'),'advertised-exit':guard('set(tools) == required_tools'),
 'advertised-path':guard("tools[key]['path'] == row['resolved']"),
 'recipe-python':guard('recipe =='),
 'environment':guard('environment[name] =='),
 'command-argv':guard("row['argv'] == argv"),'command-cwd':guard("row['argv'] == argv"),'command-timeout':guard("row['argv'] == argv"),
 'admission':guard("admission['disks'][1]['path']"),
 'trace-empty':guard('normalized(stdout)','golden[flavor]'),
 'trace-format':guard('re.match('),
 'case-sequence':guard('normalized(stdout)','golden[flavor]'),
 'lookup-count':guard('counts == expected_counts'),
 'stderr':guard('stderr == EXPECTED_STDERR'),
 'fixture-make':guard("files['fixture.mk'] =="),'disabled-make':guard("files['fixture.mk'] =="),
 'leak-missing':guard("files['positive-leak-run.stderr']"),
 'function-byte':guard("namespace['function_bytes']"),
 'function-hash':guard("controls['function_sha256'][role]"),
 'function-equality':guard("files['candidate-evaluator.bytes'] !="),
 'run-head':guard("run['id'] == RUN"),'run-attempt':guard("run['id'] == RUN"),'run-conclusion':guard("run['id'] == RUN"),
 'missing-profile':guard('len(jobs) == 6 and len(metadata) == 6'),
 'duplicate-job':guard("len({j['id'] for j in jobs}) == 6"),
 'failed-profile':guard("job['conclusion'] == 'success'"),
 'baseline':guard("result['product'] == HEAD"),'result-passed':guard("result['product'] == HEAD"),
 'release-flag':guard('any(',"'release_accepted'"),
 'before-after':guard("result[kind + '_match']"),
 'cleanup-receipt':guard('repair =='),
 'elf-header':'READER_NATIVE_HEADER','macho-header':'READER_NATIVE_HEADER',
 'compile-flag':guard("'-O1' in flags['production']"),
 'disabled-flag':guard("'-DNANO_DISABLE_PREBOUND_RECORD_READ' in flags['production']"),
 'sanitizer-flag':guard("'-fsanitize=address,undefined' in flags['production']"),
 'golden-sha':guard('sha(golden_raw) =='),
 'pagination':guard("job_document['total_count']"),'jobs-total-count':guard("job_document['total_count']"),
 'missing-total-count':"KeyError: 'total_count'",
 'duplicate-artifact':guard("len({row['name'] for row in metadata}) == 6"),
}
assert set(expected_markers)==set(CASES)-{'pristine-repack'}
def exercise(case,record):
 assert sha(reader.read_bytes())==reader_identity and sha(Path(__file__).read_bytes())==harness_identity
 start=time.monotonic();meta=(next(m for m in metadata if 'xcode-27-cc-normal-'in m['name']) if case in ['macho-header','advertised-path'] else san if case in ['environment','leak-missing','sanitizer-flag']else normal);pristine=members(meta);files=dict(pristine);docs=copy.deepcopy(documents);rebuild=case not in {'run-head','run-attempt','run-conclusion','missing-profile','duplicate-job','failed-profile','zip-byte','golden-sha','pagination','duplicate-artifact','missing-total-count','jobs-total-count'}
 if case in ['zip-byte','golden-sha']:pass
 elif case=='member-byte':files['baseline-fixture-semantic.stdout']+=b'!'
 elif case=='missing-member':del files['baseline-fixture-semantic.stdout']
 elif case=='extra-member':files['unclaimed-member.txt']=b'I must refuse this member.\n'
 elif case=='source-key':
  for n in ['sources-before.json','sources-after.json']:change_json(files,n,lambda d:d['candidate'].pop('src/eval.c'))
 elif case=='source-sha':
  for n in ['sources-before.json','sources-after.json']:change_json(files,n,lambda d:d['candidate']['src/eval.c'].__setitem__('sha256','0'*64))
 elif case=='source-extra':
  for n in ['sources-before.json','sources-after.json']:change_json(files,n,lambda d:d['candidate'].__setitem__('src/not-tracked.c',dict(d['candidate']['src/eval.c'])))
 elif case=='source-blob':
  for n in ['sources-before.json','sources-after.json']:change_json(files,n,lambda d:d['candidate']['src/eval.c'].__setitem__('git_blob','0'*40))
 elif case in ['elf-header','macho-header']:
  image='images/candidate/eval.o';data=bytearray(files[image]);data[0]^=1;files[image]=bytes(data)
  for n in ['images-before.json','images-after.json']:
   def header(d):
    row=next(row for row in d.values()if row['retained']==image);row['sha256']=sha(bytes(data))
   change_json(files,n,header)
 elif case in ['compile-flag','disabled-flag','sanitizer-flag']:
  role='disabled'if case=='disabled-flag'else'candidate';old=b'-O3'if case=='compile-flag'else b'-DNANO_DISABLE_PREBOUND_RECORD_READ'if case=='disabled-flag'else b'-fsanitize=address,undefined';new=b'-O0'if case=='compile-flag'else b''
  files[role+'-fixture-build.stdout']=files[role+'-fixture-build.stdout'].replace(old,new)
  def flags(d):
   for name,values in d['compile_flags'][role].items():d['compile_flags'][role][name]=[new.decode()if v==old.decode()else v for v in values if new or v!=old.decode()]
  change_json(files,'production-object-controls.json',flags)
 elif case=='missing-total-count':docs['artifacts'].pop('total_count')
 elif case=='jobs-total-count':docs['jobs']['total_count']+=1
 elif case in ['advertised-unresolved','advertised-exit','advertised-path']:
  def query(d):
   assert d['as']['exit_code']==0 and d['as']['resolved'] is not None
   if case=='advertised-unresolved':d['as']['resolved']=None
   elif case=='advertised-exit':d['as']['exit_code']=1
   else:d['as']['resolved']='/not-the-guarded-tool/as';d['as']['stdout']='/not-the-guarded-tool/as\n'
  change_json(files,'advertised-driver-tools.json',query)
 elif case=='pagination':docs['artifacts']['total_count']+=1
 elif case=='duplicate-artifact':
  indexes=[i for i,m in enumerate(docs['artifacts']['artifacts'])if m['name'].startswith('prebound-record-read-')];docs['artifacts']['artifacts'][indexes[0]]=copy.deepcopy(docs['artifacts']['artifacts'][indexes[1]])
 elif case=='tool-byte':files['selected-tools/nm']+=b'!'
 elif case=='tool-missing':
  for n in ['tools-before.json','tools-after.json']:change_json(files,n,lambda d:d.pop('nm'))
  del files['selected-tools/nm']
 elif case=='image-byte':files['images/candidate/eval.o']+=b'!'
 elif case=='image-alias':
  for n in ['images-before.json','images-after.json']:
   def alias(d):
    keys=[k for k,v in d.items()if v['retained']in ['images/candidate/eval.o','images/disabled/eval.o']];assert len(keys)==2;d[keys[0]]['retained']=d[keys[1]]['retained']
   change_json(files,n,alias)
 elif case=='advertised-tool':change_json(files,'advertised-driver-tools.json',lambda d:d['as'].__setitem__('argv',['I am not the recorded compiler']))
 elif case=='recipe-python':row_value(files,'recipe-python.json','sha256','0'*64)
 elif case=='environment':row_value(files,'environment.json','ASAN_OPTIONS','detect_leaks=0')
 elif case in ['command-argv','command-cwd','command-timeout']:
  def command(d):
   row=next(r for r in d if r['label']=='baseline-fixture-semantic')
   if case=='command-argv':row['argv'][0]+='-wrong'
   if case=='command-cwd':row['cwd']+='/wrong'
   if case=='command-timeout':row['timeout_seconds']=61
  change_json(files,'commands.json',command)
 elif case=='admission':change_json(files,'baseline-fixture-semantic-admission/admission.json',lambda d:d['disks'][1].__setitem__('path','relative-temp'))
 elif case=='trace-empty':files['baseline-fixture-trace.stdout']=b'\n'.join(line for line in files['baseline-fixture-trace.stdout'].split(b'\n')if not line.startswith(b'[TRACE]'))
 elif case=='trace-format':files['baseline-fixture-trace.stdout']=files['baseline-fixture-trace.stdout'].replace(b'[TRACE] ',b'[TRACE] invalid-clock ',1)
 elif case=='case-sequence':files['baseline-fixture-semantic.stdout']=files['baseline-fixture-semantic.stdout'].replace(b'plain-number',b'altered-case',1)
 elif case=='lookup-count':files['baseline-fixture-counts.stdout']=files['baseline-fixture-counts.stdout'].replace(b'"lookups":2',b'"lookups":1',1)
 elif case=='stderr':files['baseline-fixture-semantic.stderr']+=b'!'
 elif case=='fixture-make':files['fixture.mk']+=b'\nI changed the overlay.\n'
 elif case=='disabled-make':files['disabled.mk']=b'override CFLAGS += -DNANO_WRONG_MACRO\n'
 elif case=='leak-missing':files['positive-leak-run.stderr']=b'I did not detect the positive leak.\n'
 elif case=='function-byte':
  data=bytearray(files['candidate-evaluator.bytes']);data[0]^=1;files['candidate-evaluator.bytes']=bytes(data);change_json(files,'production-object-controls.json',lambda d:d['function_sha256'].__setitem__('candidate',sha(bytes(data))))
 elif case=='function-hash':change_json(files,'production-object-controls.json',lambda d:d['function_sha256'].__setitem__('candidate','0'*64))
 elif case=='function-equality':files['candidate-evaluator.bytes']=files['disabled-evaluator.bytes']
 elif case=='run-head':docs['run']['head_sha']='0'*40
 elif case=='run-attempt':docs['run']['run_attempt']=2
 elif case=='run-conclusion':docs['run']['conclusion']='failure'
 elif case=='missing-profile':docs['artifacts']['artifacts']=[m for m in docs['artifacts']['artifacts']if m['id']!=meta['id']];docs['artifacts']['total_count']=len(docs['artifacts']['artifacts'])
 elif case=='duplicate-job':docs['jobs']['jobs'][0]=copy.deepcopy(docs['jobs']['jobs'][1])
 elif case=='failed-profile':next(j for j in docs['jobs']['jobs']if 'clang, normal' in j['name'])['conclusion']='failure'
 elif case=='baseline':row_value(files,'result.json','baseline','0'*40)
 elif case=='result-passed':row_value(files,'result.json','passed',False)
 elif case=='release-flag':row_value(files,'result.json','release_accepted',True)
 elif case=='before-after':change_json(files,'tools-after.json',lambda d:d['nm'].__setitem__('sha256','0'*64))
 elif case=='cleanup-receipt':row_value(files,'symbol-index-fixture-cleanup.json','all_original_assertions_preserved',False)
 elif case!='pristine-repack':raise AssertionError(case)
 assert rebuild or files==pristine,'I must deliver every changed member in a rebuilt ZIP.'
 if case!='pristine-repack' and case not in ['zip-byte','golden-sha']:assert files!=pristine or docs!=documents,'My mutation must change its targeted bytes or JSON.'
 record['targeted_data_changed']=files!=pristine or docs!=documents
 with tempfile.TemporaryDirectory(prefix='receiver-corruption-',dir=a.out.parent)as directory:
  root=Path(directory)
  for m in metadata:(root/(str(m['id'])+'.zip')).symlink_to((a.root/(str(m['id'])+'.zip')).resolve())
  mutated=root/(str(meta['id'])+'.zip')
  if rebuild:
   if case!='member-byte':files['artifacts.json']=(json.dumps({n:dict(size=len(body),sha256=sha(body))for n,body in files.items()if n!='artifacts.json'},indent=2)+'\n').encode()
   mutated.unlink()
   with zipfile.ZipFile(mutated,'w',compression=zipfile.ZIP_STORED,allowZip64=True)as z:
    for n,body in files.items():z.writestr(n,body)
   new=next(m for m in docs['artifacts']['artifacts']if m['id']==meta['id']);new.update(size_in_bytes=mutated.stat().st_size,digest='sha256:'+sha(mutated.read_bytes()));assert new['digest']!=meta['digest'];record['archive_encoding_changed']=True
  elif case=='zip-byte':
   raw=bytearray(mutated.read_bytes());mutated.unlink();raw[len(raw)//2]^=1;mutated.write_bytes(raw);assert sha(raw)!=meta['digest'].removeprefix('sha256:');record['targeted_data_changed']=True
  if rebuild:
   with zipfile.ZipFile(mutated) as delivered:
    assert set(delivered.namelist())==set(files)
    changed_names=[name for name,body in files.items() if pristine.get(name)!=body]
    assert case=='pristine-repack' or changed_names or set(pristine)-set(files)
    for name in changed_names:assert delivered.read(name)==files[name]
    record['delivered_members_verified']=changed_names
   record['delivered_data_changed']=True
  # I put the mutated packet first without dropping any other profile.
  docs['artifacts']['artifacts'].sort(key=lambda row:row['id']!=meta['id'])
  for n,data in docs.items():(root/(n+'.json')).write_text(json.dumps(data)+'\n')
  invoked_reader=reader
  if case=='golden-sha':
   invoked_reader=root/'reader-copy.py';invoked_reader.write_bytes(reader.read_bytes());(root/'baseline-direct-golden.json').write_bytes(reader.with_name('baseline-direct-golden.json').read_bytes()+b' \n');assert sha(invoked_reader.read_bytes())==reader_identity;assert (root/'baseline-direct-golden.json').read_bytes()!=reader.with_name('baseline-direct-golden.json').read_bytes();record['targeted_data_changed']=True
  output=root/'reader-output.json';argv=[sys.executable,'-I',str(invoked_reader),'--root',str(root),'--repo',str(a.repo),'--out',str(output)];done=subprocess.run(argv,capture_output=True,timeout=240)
  assert sha(reader.read_bytes())==reader_identity and sha(Path(__file__).read_bytes())==harness_identity
  positive=case=='pristine-repack';last_line=done.stderr.decode().splitlines()[-1] if done.stderr else ''
  marker=expected_markers.get(case)
  observed=(done.returncode==0 and output.exists() and json.loads(output.read_text())['full_six_profile_reader_checks_passed']) if positive else (done.returncode==1 and not output.exists() and marker is not None and marker in last_line)
  record.update(exit_code=done.returncode,positive_control=positive,expected_outcome_observed=bool(observed),output_absent=not output.exists(),seconds=time.monotonic()-start,metadata_manifest_recomputed=rebuild and case!='member-byte',expected_refusal_marker=marker,refusal_line=last_line,stderr=done.stderr.decode(),stdout=done.stdout.decode())
  assert observed,(case,done.returncode,last_line,marker)
  print(case,'passes' if positive else 'refuses at '+marker,flush=True)

report_handle=a.out.open('x')
def emit(active_case=None,stage='running'):
 all_passed=len(reports)==len(selected) and all(row['expected_outcome_observed'] for row in reports)
 report=dict(controls=reports,reader_sha256=reader_identity,harness_sha256=harness_identity,selected_cases=selected,controls_completed=len(reports),all_selected_controls_passed=all_passed,complete_default_suite_passed=selected==CASES and all_passed,coverage_scope='I cover only the listed cases, not every reader guard.',checks_not_negatively_exercised=['CRC-only corruption with recomputed API digest','nonregular or symlink ZIP entries','absolute/traversal/backslash/duplicate ZIP names','expired artifact','API size mismatch independent of digest','wrong run id','native machine-field-only corruption'],pristine_repack_positive_control_passed=bool(reports and reports[0]['case']=='pristine-repack' and reports[0]['expected_outcome_observed']),active_case=active_case,stage=stage,native_product_execution=False,qualification_report=False)
 report_handle.seek(0);report_handle.truncate();report_handle.write(json.dumps(report,indent=2)+'\n');report_handle.flush()
try:
 emit()
 for case in selected:
  record=dict(case=case,expected_outcome_observed=False,exit_code=None,stderr='',stdout='')
  emit(case)
  try:exercise(case,record)
  except BaseException as error:
   record.update(harness_error=repr(error),harness_traceback=traceback.format_exc());reports.append(record);emit(case,'failed');raise
  reports.append(record);emit(None if len(reports)==len(selected) else case,'complete' if len(reports)==len(selected) else 'running')
finally:report_handle.close()
