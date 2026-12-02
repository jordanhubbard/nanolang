"""I read retained hosted census bytes; I run no native product."""
import argparse,hashlib,json,struct,subprocess,zipfile
from pathlib import Path,PurePosixPath
p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('metadata',type=Path);p.add_argument('--repository',type=Path,required=True);a=p.parse_args()
meta=json.loads(a.metadata.read_text());raw=a.archive.read_bytes()
assert len(raw)==meta['size_in_bytes'] and 'sha256:'+hashlib.sha256(raw).hexdigest()==meta['digest']
with zipfile.ZipFile(a.archive) as z:
 names=z.namelist();assert len(names)==len(set(names))
 assert all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n in names)
 assert z.testzip() is None
 def get(name):
  matches=[n for n in names if n==name or n.endswith('/'+name)];assert len(matches)==1,(name,matches)
  return z.read(matches[0])
 def j(name):return json.loads(get(name))
 before=j('identities-before.json');assert before==j('identities-after.json')
 invocation=j('invocation.json');result=j('result.json');revision=j('revision.json');reported=j('census-readback.json')
 assert revision['head']==meta['workflow_run']['head_sha']
 assert revision['qualification'] is False and revision['optimization_enabled'] is False
 assert result['exit_code']==0 and result['command_timeout'] is False
 assert invocation['original_shadow_seconds']==10 and invocation['shadow_seconds']==60 and invocation['command_seconds']==300
 assert invocation['qualification'] is False and invocation['optimization_enabled'] is False
 stderr=get('command.stderr').decode();events=[];decoder=json.JSONDecoder()
 for line in stderr.splitlines():
  start=line.find('{"event":')
  if start>=0:
   row,used=decoder.raw_decode(line[start:]);events.append(row)
 phases=[e for e in events if e['event']=='cseed-shadow-phase']
 expected=['dispatch-start','report-start','report-returned','dispatch-returned','completion-written','flush-start','flush-end','supervisor-status']
 assert [e['phase'] for e in phases]==expected
 supervisor=phases[-1];child=supervisor['child_pid'];parent=result['parent_pid']
 assert supervisor['pid']==parent and supervisor['completed'] and supervisor['reaped'] and supervisor['parent_start_clock_ok']
 assert supervisor['exit_code']==supervisor['signal']==0 and not supervisor['parent_timeout'] and not supervisor['clock_failure']
 assert supervisor['deadline_seconds']==60 and all(e['clock_ok'] for e in phases)
 clocks=[r['monotonic_seconds']*1000000000+r['monotonic_nanoseconds'] for r in phases]
 assert all(0<=r['monotonic_nanoseconds']<1000000000 for r in phases)
 assert clocks==sorted(clocks)
 parent_start=supervisor['parent_start_seconds']*1000000000+supervisor['parent_start_nanoseconds']
 assert parent_start<=clocks[0] and clocks[-1]-parent_start<60*1000000000
 assert supervisor['wait_result']==child and supervisor['wait_status']==0
 assert phases[0]['value']==60 and all(phases[i]['value']==1 for i in [2,3,4])
 assert all(e['pid']==child for e in phases[:-1]) and phases[1]['value']==1139
 census=[e for e in events if e['event']=='readonly-record-census' and e['pid']==child];assert len(census)==1;c=census[0]
 assert c['parent_pid']==parent and not any(c[k] for k in ['overflow','optimization_enabled','tracing_compiled'])
 assert c==reported['census'] and phases==reported['phases']
 assert c['eligible_bindings']+sum(c['refusals'].values())==c['remaining_record_bindings']
 for key,total in [('calls','remaining_record_bindings'),('eligible','eligible_bindings'),('cells','direct_field_cells'),('eligible_cells','eligible_direct_field_cells')]:assert sum(row[key] for row in c['rows'])==c[total]
 for row in c['rows']:assert 0<=row['eligible']<=row['calls'] and 0<=row['eligible_cells']<=row['cells']
 controls=[]
 for line in get('controls.log').decode().splitlines():
  if line.startswith('{"census_control":'):controls.append(json.loads(line))
 assert len(controls)==34 and len({(r['census_control'],r['carrier']) for r in controls})==34
 positive={'number','string','operator','array-length','array-get','list-length','list-capacity','list-get','same-object'}
 negative={'formal-call-collision','whole-root','nested-record','nested-read','array-setter','ordinary-call','computed-call','false-site'}
 assert {r['census_control'] for r in controls}==positive|negative
 for r in controls:
  assert r['carrier'] in (0,1)
  assert r['calls']==(2 if r['census_control']=='same-object' else 1)
  assert r['eligible']==(r['calls'] if r['carrier']==0 and r['census_control'] in positive else 0)
 assert all(r['optimization_enabled'] is False and (r['carrier']==0 or r['eligible']==0) for r in controls)
 root=invocation['cwd'].rstrip('/')+'/'
 images=[]
 for name in ['nanoc_c','nano_virt','nano_vm','nvm2c','nanoisa','nano_aot_runtime.o']:
  body=get('bin/'+name);assert body[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',body,18)[0]==62
  assert hashlib.sha256(body).hexdigest()==before[root+'bin/'+name];images.append(name)
 source_names=[name[len(root):] for name in before if name.startswith(root) and name[len(root):] not in {'bin/'+n for n in images}]
 assert all('\n' not in n for n in source_names)
 requests=''.join(revision['head']+':'+n+'\n' for n in source_names).encode()
 data=subprocess.check_output(['git','cat-file','--batch'],input=requests,cwd=a.repository);offset=0
 for name in source_names:
  end=data.index(b'\n',offset);header=data[offset:end].split();assert len(header)==3 and header[1]==b'blob',(name,header)
  size=int(header[2]);body=data[end+1:end+1+size];assert hashlib.sha256(body).hexdigest()==before[root+name],name
  offset=end+size+2
 assert offset==len(data)
 fraction=c['eligible_direct_field_cells']/max(1,c['direct_field_cells']);go=c['eligible_bindings']>=1000 and fraction>=.25
 assert go==reported['go_to_implementation'] and fraction==reported['eligible_direct_cells_fraction']
 print(json.dumps(dict(artifact_sha256=hashlib.sha256(raw).hexdigest(),archive_members=len(names),head=revision['head'],git_sources_verified=len(source_names),actual_elf_x64_images=images,controls=len(controls),selected_shadows=1139,remaining_record_bindings=c['remaining_record_bindings'],eligible_bindings=c['eligible_bindings'],direct_field_cells=c['direct_field_cells'],eligible_direct_field_cells=c['eligible_direct_field_cells'],eligible_fraction=fraction,refusals=c['refusals'],go_to_implementation=go,optimization_enabled=False,release_qualification=False,limits='I verify a diagnostic opportunity count, not speedup, original10 acceptance, native memory safety or complete platform/release acceptance. External tool hashes have no retained tool bytes.'),indent=2))
