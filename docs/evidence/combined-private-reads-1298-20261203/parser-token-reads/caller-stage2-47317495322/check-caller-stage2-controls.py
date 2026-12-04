from pathlib import Path
import ast,copy,hashlib,json,os,re,subprocess,sys,tempfile,zipfile
repo=Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204');base=repo/'docs/evidence/combined-private-reads-1298-20261203';root=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/parser-caller-stage2-run-47317495322');reader=base/'read-parser-caller-stage2-packet.py';frozen=base/'frozen-stage2-reader.py';helper=repo/'docs/evidence/compound-list-portable-1322-20261202/readback.py';provider=root.parent/'parser-caller-original-run-47308684183/15830416017.zip'
assert hashlib.sha256(reader.read_bytes()).hexdigest()=='520f1a565986f0a22395b4897b4a55efef4799458d30f4d6216e95b7fd8a7f8d'
assert json.loads((root/'four-reader-results.json').read_bytes())['all_four_passed']
scratch=Path(tempfile.mkdtemp(prefix='parser-stage2-controls-',dir=root));rows=[];meta=json.loads((root/'darwin-raw.metadata.json').read_bytes());archive=root/'15832380419.zip'
with zipfile.ZipFile(archive) as z:originals={n:z.read(n) for n in z.namelist()}
def lineno(path,fragment):
 values=[i for i,s in enumerate(path.read_text().splitlines(),1) if fragment in s];assert len(values)==1,(fragment,values);return values[0]
def run(label,*,option=None,mutate=None,fragment=None,frame_path=None):
 folder=scratch/label;folder.mkdir();out=folder/'reader.json';metadata=copy.deepcopy(meta);packed=archive;derived=None
 if mutate:
  files=dict(originals);mutate(files);index=json.loads(files['artifacts.json'])
  for name in index:index[name]=dict(size=len(files[name]),sha256=hashlib.sha256(files[name]).hexdigest())
  files['artifacts.json']=(json.dumps(index,indent=2)+'\n').encode();packed=folder/'coherent.zip'
  with zipfile.ZipFile(packed,'w',compression=zipfile.ZIP_STORED) as z:
   for name,body in files.items():z.writestr(name,body)
  raw=packed.read_bytes();metadata.update(size_in_bytes=len(raw),digest='sha256:'+hashlib.sha256(raw).hexdigest());derived=dict(bytes=len(raw),sha256=metadata['digest'])
 (folder/'metadata.json').write_text(json.dumps(metadata))
 arguments={'archive':packed,'metadata':folder/'metadata.json','job':root/'darwin-raw.job.json','repo':repo,'out':out,'head':'ab51da055c437ef059caf240b34d09029a7ac925','run':47317495322,'role':'raw','stage2-product':'9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3','platform':'darwin','provider-run':47308684183,'provider-job':144958147517,'provider-archive':provider}
 argv=[sys.executable,'-E',str(reader)]+[s for key,value in arguments.items() for s in ['--'+key,str(value)]]
 if option=='extra-abbrev-output':argv += ['--ou',str(folder/'unexpected')]
 if option=='abbrev-platform':argv[argv.index('--platform')]='--plat'
 if option=='equals':i=argv.index('--out');argv[i:i+2]=['--out='+str(out)]
 if option=='duplicate':argv += ['--out',str(folder/'unexpected')]
 if option=='unknown':argv += ['--unknown','value']
 if option=='existing':out.write_text('I preserve my existing report.\n')
 if option=='dangling':out.symlink_to(folder/'absent')
 if option:
  fragment='assert not os.path.lexists' if option in ['existing','dangling'] else 'assert len(sys.argv)==';frame_path=reader
 env=dict(os.environ,GIT_NO_REPLACE_OBJECTS='1',PYTHON_COLORS='0',NO_COLOR='1');env.pop('PYTHONOPTIMIZE',None);env.pop('FORCE_COLOR',None)
 proc=subprocess.run(argv,capture_output=True,text=True,env=env,timeout=300);(folder/'stdout').write_text(proc.stdout);(folder/'stderr').write_text(proc.stderr)
 wanted=lineno(frame_path,fragment);frames=[int(n) for n in re.findall(r'File "'+re.escape(str(frame_path))+r'", line (\d+)',proc.stderr)];tail=proc.stderr.rstrip().splitlines()[-1] if proc.stderr.rstrip() else ''
 preserved=out.read_text()=='I preserve my existing report.\n' if option=='existing' else (out.is_symlink() and not (folder/'absent').exists() if option=='dangling' else not os.path.lexists(out))
 row=dict(case=label,reader_exit=proc.returncode,expected_guard=fragment,expected_frame=wanted,actual_frames=frames,report_absent_or_original_preserved=preserved,passed=proc.returncode!=0 and bool(frames) and frames[-1]==wanted and tail.startswith('AssertionError') and preserved)
 if derived:row['derived_archive']=derived
 rows.append(row);print(json.dumps(row),flush=True);assert row['passed'],label
 if derived:packed.unlink()
for option in ['extra-abbrev-output','abbrev-platform','equals','duplicate','unknown','existing','dangling']:run(option,option=option)
function,=[n for n in ast.parse(reader.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='publish_exclusive'];namespace={};exec(compile(ast.Module(body=[function],type_ignores=[]),'exact-exclusive-publisher','exec'),namespace);publish=namespace['publish_exclusive']
for kind in ['late-existing','late-dangling','single-publication']:
 folder=scratch/kind;folder.mkdir();out=folder/'report.json';assert not os.path.lexists(out)
 if kind=='late-dangling':out.symlink_to(folder/'absent')
 elif kind=='late-existing':out.write_text('I retain my original.\n')
 else:publish(out,'I retain my original.\n')
 try:publish(out,'I refuse this overwrite.\n')
 except FileExistsError:pass
 else:raise AssertionError('I require exclusive publication.')
 assert out.is_symlink() if kind=='late-dangling' else out.read_text()=='I retain my original.\n'
 rows.append(dict(case=kind,exclusive_publication_refused_overwrite=True,passed=True))
def edit(name,change):
 def f(files):
  j=json.loads(files[name]);change(j);files[name]=(json.dumps(j,indent=2)+'\n').encode()
 return f
run('provider-job',mutate=edit('predecessor-job.json',lambda j:j.__setitem__('id',1)),fragment="provider['id'] == args.provider_job",frame_path=frozen)
run('stage1-byte',mutate=lambda f:f.__setitem__('compiler-stage1.nvm',bytes([f['compiler-stage1.nvm'][0]^1])+f['compiler-stage1.nvm'][1:]),fragment="files['compiler.nvm'] == files['compiler-stage1.nvm']",frame_path=frozen)
run('source-digest',mutate=edit('original-bootstrap.json',lambda j:j['sources'].__setitem__(next(iter(j['sources'])),'0'*64)),fragment="archive.read(markers[0]) == files['original-bootstrap.json']",frame_path=frozen)
run('late-machine',mutate=lambda f:f.__setitem__('case-38/program',f['case-38/program'][:4]+b'\0'*4+f['case-38/program'][8:]),fragment="struct.unpack_from('<I', data, 4)[0] == 0x0100000c",frame_path=helper)
assert len(rows)==14 and all(r['passed'] for r in rows)
(root/'stage2-controls.json').write_text(json.dumps(dict(all_14_specific_controls_pass=True,controls=rows,scratch=str(scratch),reader_sha256=hashlib.sha256(reader.read_bytes()).hexdigest(),harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),native_execution=False,full_platform_accepted=False),indent=2)+'\n')
