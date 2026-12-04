from pathlib import Path
import ast,copy,hashlib,json,os,re,subprocess,sys,tempfile,zipfile
repo=Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204');base=repo/'docs/evidence/combined-private-reads-1298-20261203';root=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/parser-cpu-run-47292514764');reader=base/'read-parser-cpu-refusal.py';provider=root.parent/'parser-original-run-47286700403/15820490186.zip'
assert hashlib.sha256(reader.read_bytes()).hexdigest()=='b4eacd92ccbae0397835b32024dc9cffe8e37715db12545076c6644985645267'
module=ast.parse(reader.read_bytes());assigns={t.id:ast.literal_eval(n.value) for n in module.body if isinstance(n,ast.Assign) for t in n.targets if isinstance(t,ast.Name) and t.id in ['REPLACEMENTS','COUNTS']}
frozen=(base/'frozen-cpu-body-reader.py').read_text();text=frozen
for before,after in assigns['REPLACEMENTS'].items():assert text.count(before)==assigns['COUNTS'][before];text=text.replace(before,after)
assert len([n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Assert)])==81
metadata=json.loads((root/'metadata.json').read_bytes());job=json.loads((root/'job.json').read_bytes());archive=root/'15820990496.zip';scratch=Path(tempfile.mkdtemp(prefix='refusal-controls-',dir=root));rows=[]
def line(fragment,source):
 found=[i for i,s in enumerate(source.splitlines(),1) if fragment in s];assert len(found)==1,(fragment,found);return found[0]
def run(label,fragment,*,option=None,kind=None,packet_mutation=None,optimized=False,expected_exception='AssertionError'):
 folder=scratch/label;folder.mkdir();meta=copy.deepcopy(metadata);j=copy.deepcopy(job);packed=archive;parent=provider;target=folder/'report.json';changed=[]
 if kind=='meta':meta['workflow_run']['head_sha']='0'*40
 if kind=='job':j['head_sha']='0'*40
 if kind in ['archive','provider']:
  original=archive if kind=='archive' else provider;p=folder/'corrupted.zip';data=bytearray(original.read_bytes());data[0]^=1;p.write_bytes(data);changed.append(p)
  if kind=='archive':packed=p
  else:parent=p
 if packet_mutation:
  with zipfile.ZipFile(archive) as z:files={n:z.read(n) for n in z.namelist()}
  packet_mutation(files);index=json.loads(files['artifacts.json'])
  for name in index:index[name]=dict(size=len(files[name]),sha256=hashlib.sha256(files[name]).hexdigest())
  files['artifacts.json']=(json.dumps(index,indent=2)+'\n').encode();packed=folder/'coherent.zip'
  with zipfile.ZipFile(packed,'w',compression=zipfile.ZIP_STORED) as z:
   for name,body in files.items():z.writestr(name,body)
  changed.append(packed);raw=packed.read_bytes();meta.update(size_in_bytes=len(raw),digest='sha256:'+hashlib.sha256(raw).hexdigest())
 (folder/'metadata.json').write_text(json.dumps(meta));(folder/'job.json').write_text(json.dumps(j))
 argv=[sys.executable,'-E']+(['-O'] if optimized else [])+[str(reader),'--archive',str(packed),'--metadata',str(folder/'metadata.json'),'--job',str(folder/'job.json'),'--provider-archive',str(parent),'--repo',str(repo),'--out',str(target),'--refused-window']
 if option=='omit':argv.remove('--refused-window')
 if option=='twice':argv.append('--refused-window')
 if option in ['--observer','--run','--job-id']:argv += [option,'0']
 if option=='equals':i=argv.index('--out');argv[i:i+2]=['--out='+str(target)]
 if option=='abbreviated':argv[argv.index('--archive')]='--arch'
 if option=='existing':target.write_text('I retain my existing report.\n')
 if option=='dangling':target.symlink_to(folder/'absent-target')
 environment=dict(os.environ,GIT_NO_REPLACE_OBJECTS='1',PYTHON_COLORS='0',NO_COLOR='1');environment.pop('PYTHONOPTIMIZE',None);environment.pop('FORCE_COLOR',None)
 proc=subprocess.run(argv,capture_output=True,text=True,env=environment,timeout=300);(folder/'stdout').write_text(proc.stdout);(folder/'stderr').write_text(proc.stderr)
 source=reader.read_text() if option or optimized else text;filename=str(reader) if option or optimized else 'frozen-parser-cpu-refusal-reader';wanted=line(fragment,source)
 frames=[int(x) for x in re.findall(r'File "'+re.escape(filename)+r'", line (\d+)',proc.stderr)];tail=proc.stderr.rstrip().splitlines()[-1] if proc.stderr.rstrip() else ''
 preserved=target.read_text()=='I retain my existing report.\n' if option=='existing' else (target.is_symlink() and not (folder/'absent-target').exists() if option=='dangling' else not os.path.lexists(target))
 row=dict(case=label,reader_exit=proc.returncode,expected_reader_line=wanted,actual_frames=frames,expected_exception=expected_exception,report_absent_or_existing_output_preserved=preserved,passed=proc.returncode!=0 and bool(frames) and frames[-1]==wanted and (tail==expected_exception or tail.startswith(expected_exception+':')) and preserved)
 for p in changed:row.setdefault('derived_archives',[]).append(dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 rows.append(row);(scratch/'progress.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(row),flush=True);assert row['passed'],label
 for p in changed:p.unlink()
for label,option in [('omitted-mode','omit'),('duplicate-mode','twice')]:run(label,"assert values.count('--refused-window')==1",option=option)
for label,option in [('observer-override','--observer'),('run-override','--run'),('job-override','--job-id'),('equals-option','equals'),('abbreviated-option','abbreviated')]:run(label,'assert len(values)==12',option=option)
for label,option in [('existing-output','existing'),('dangling-output','dangling')]:run(label,'assert not os.path.lexists(out)',option=option)
run('optimized-python','if sys.flags.optimize:',optimized=True,expected_exception='RuntimeError')
run('archive-byte','assert len(raw) == meta',kind='archive')
for kind in ['meta','job']:run('wrong-'+kind,"assert meta['workflow_run']['head_sha']",kind=kind)
run('provider-byte','assert sha(packed) ==',kind='provider')
def edit(name,change):
 def apply(files):
  value=json.loads(files[name]);change(value);files[name]=(json.dumps(value,indent=2)+'\n').encode()
 return apply
run('provider-job-success',"assert provider_job['id'] ==",packet_mutation=edit('provider-job.json',lambda d:d.__setitem__('conclusion','success')))
run('wrong-refusal-class',"assert result['error'] ==",packet_mutation=edit('result.json',lambda d:d.__setitem__('error',"RuntimeError('I refuse failed CPU identity reads before child exit.')")))
def remove_window_crossing(files):
 events=[]
 for raw in files['command.stderr'].decode().splitlines():
  try:v=json.loads(raw)
  except ValueError:continue
  if v.get('event')=='cseed-shadow-phase' and v.get('phase')=='report-start':events.append(v)
 event,=events;end=event['monotonic_seconds']*10**9+event['monotonic_nanoseconds'];workers=json.loads(files['cpu-workers.json'])
 worker,=[w for w in workers if w['kind']=='dispatch-start'];worker['terminal_seen_ns']=end-1;files['cpu-workers.json']=(json.dumps(workers,indent=2)+'\n').encode()
run('must-reproduce-window-refusal','raise AssertionError(\'I require the preserved identity refusal.\')',packet_mutation=remove_window_crossing)
assert len(rows)==17
(root/'refusal-reader-controls.json').write_text(json.dumps(dict(controls=rows,all_specific_refusals_pass=True,reader_sha256=hashlib.sha256(reader.read_bytes()).hexdigest(),harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scratch=str(scratch),native_execution=False,accepted_cpu_observation=False),indent=2)+'\n')
