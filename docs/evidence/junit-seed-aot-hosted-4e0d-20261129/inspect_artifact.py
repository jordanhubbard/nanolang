"""I inspect complete retained hosted observations without executing product code."""
import argparse,base64,gzip,hashlib,io,json,struct,tarfile,zipfile,zlib
from pathlib import Path
from xml.etree import ElementTree as ET
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--artifact',type=Path,required=True);p.add_argument('--job',type=Path,required=True);p.add_argument('--census',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
sha=lambda raw:hashlib.sha256(raw).hexdigest()
artifact=json.loads(a.artifact.read_text());job=json.loads(a.job.read_text());raw=a.archive.read_bytes()
assert len(raw)==artifact['size_in_bytes']and 'sha256:'+sha(raw)==artifact['digest']
assert artifact['workflow_run']['id']==46262338685 and job['run_id']==46262338685
observer='a6af0bcd868c0dfe436573a3c9ee8ac8303bddb6';product='4e0d06879c4d22534fbc672868a42b3fca9b266e'
assert artifact['workflow_run']['head_sha']==job['head_sha']==observer
assert job['status']=='completed'and job['conclusion']=='success'
if artifact['name']=='original237-cseed-native-aot-Linux-X64':
 expected={'format':'ELF64','architecture':'x86_64'};assert job['name']=='Original237 native corpus (ubuntu-latest)'
elif artifact['name']=='original237-cseed-native-aot-macOS-ARM64':
 expected={'format':'Mach-O64','architecture':'arm64'};assert job['name']=='Original237 native corpus (xcode-27)'
else:raise AssertionError('I require an established platform artifact.')
for name in ['Require the established hosted worker profiles','Record my source and observer identity','Build my current C producer and production publisher tools','Prepare actual Python bridge environments before corpus timers','Check my additional audit protocol and real native publisher','Execute all237 original sources with original per-case deadlines','Preserve my complete observations after success or refusal']:
 step,=[s for s in job['steps']if s['name']==name];assert step['status']=='completed'and step['conclusion']=='success'
census_raw=(a.census/'source-census-manifest.json').read_bytes();assert sha(census_raw)=='b888a6999e3b1298ce0bd6b8ca06096b29cfa98ea33aed203016fc947521f5b9';census=json.loads(census_raw)
def canonical(name,label):
 row,=[r for r in census['files']if r['path']==name];packed=(a.census/label).read_bytes();assert sha(packed)==row['compressed_sha256'];raw=gzip.decompress(packed);assert sha(raw)==row['sha256']and len(raw)==row['bytes'];return json.loads(raw)
inventory=canonical('preparation/inventory.json','source-census-inventory.json.gz');sources={r['source']:r['sha256']for r in inventory['junit_selection']};assert len(sources)==237
originals=canonical('preparation/junit-original-source-identity.json','source-census-original-identities.json.gz');assert sources=={r['source']:r['sha256']for r in originals['files']}
keys={('nanolang.'+r['category']+'.'+Path(r['source']).stem,Path(r['source']).stem)for r in inventory['junit_selection']}
def image(raw):
 if expected['format']=='ELF64':assert raw[:6]==b'\x7fELF\x02\x01'and int.from_bytes(raw[18:20],'little')==62
 else:assert raw[:4]==b'\xcf\xfa\xed\xfe'and int.from_bytes(raw[4:8],'little')==0x0100000c
with zipfile.ZipFile(a.archive)as z:
 names=z.namelist();assert len(names)==len(set(names));assert all(not Path(n).is_absolute()and '..'not in Path(n).parts for n in names)
 def read(name):return z.read(name)
 def report(name):return json.loads(read(name))
 prefix='junit-seed-aot/'
 assert read('junit-seed-aot-provision/revision.txt').decode().strip()==observer
 assert read('junit-seed-aot-provision/product-source.txt').decode().strip()==product
 r=report(prefix+'result.json');admission=report(prefix+'admission.json')
 assert r['declared_product_revision']==admission['declared_product_revision']==product
 assert admission['source_revision']==admission['observer_revision']==observer
 assert admission['compile_timeout_seconds']==120 and admission['run_timeout_seconds']==60
 assert r['qualification']is False and r['whole_release']is False
 assert r['exit_code']==0 and r['guards_match']and r['before']==r['after']
 assert r['all_original_sources_passed']and r['retention_complete']
 assert r['retention']=={'native_programs':237,'artifact_paths':8}
 assert {k:v for k,v in r['report'].items()if k!='cases'}=={'total':237,'passed':237,'failure':0,'error':0,'skipped':0}
 assert len(r['report']['cases'])==237 and {(v['class'],v['name'])for v in r['report']['cases']}==keys
 xml=list(ET.fromstring(read(prefix+'results.xml')).iter('testcase'));assert len(xml)==237
 assert {(n.attrib['classname'],n.attrib['name'])for n in xml}==keys
 assert all(all(n.find(k)is None for k in ['failure','error','skipped'])for n in xml)
 inputs=report(prefix+'selected-inputs.json');assert set(inputs)==set(r['before'])
 for name,row in inputs.items():assert sha(read(prefix+row['retained']))==row['sha256']==r['before'][name]
 for name,digest in sources.items():
  row,=[row for path,row in inputs.items()if path.endswith('/'+name)];assert row['sha256']==digest
 for sidecar in inventory['runtime_sidecars']:
  row,=[row for path,row in inputs.items()if path.endswith('/'+sidecar['contract'])];assert row['sha256']==sidecar['sha256']
 hosts=report(prefix+'selected-hosts.json');assert len(hosts['artifacts'])==8 and len(hosts['programs'])==237
 for path,row in hosts['artifacts'].items():
  raw=read(prefix+row['retained']);assert len(raw)==row['bytes']and sha(raw)==row['sha256'];assert row['image']==expected;image(raw)
 seen=set();programs=[]
 for row in r['compiler_receipts']:
  source,=[s for s in sources if row['source'].endswith('/'+s)];assert source not in seen;seen.add(source)
  assert row==report(prefix+row['receipt'])|{'receipt':row['receipt']}
  assert row['terminal']and row['published']and row['exit_code']==0 and row['budget_seconds']==120
  assert row['before']==row['after']and row['before'][row['source']]==sources[source]
  assert row['native_image']==expected
  assert [c['phase']for c in row['commands']]==['producer','verify','publisher']and all(c['exit_code']==0 for c in row['commands'])
  packed_name=prefix+str(Path(row['receipt']).parent/'products.tar.gz');packed=read(packed_name);assert sha(packed)==row['archive_sha256']
  index=report(packed_name+'.json');assert index['archive_sha256']==sha(packed);actual={};members=set()
  with tarfile.open(fileobj=io.BytesIO(packed),mode='r:gz')as t:
   for item in t:
    assert item.name not in members;members.add(item.name);assert not Path(item.name).is_absolute()and '..'not in Path(item.name).parts
    entry=index['entries'][item.name]
    if item.isdir():assert entry['kind']=='directory';continue
    assert item.isfile()and entry['kind']=='file';data=t.extractfile(item).read();assert len(data)==entry['size']and sha(data)==entry['sha256'];actual[item.name]=data
  assert members==set(index['entries'])
  assert sha(actual['source.nano'])==sources[source]and sha(actual['program.nvm'])==row['module_sha256']
  assert sha(actual['program'])==row['program_sha256'];image(actual['program'])
  retained,=[p for p in hosts['programs']if p['source']==row['source']];assert retained['program_sha256']==row['program_sha256']
  assert set(retained['artifact_hashes'])<={p['sha256']for p in hosts['artifacts'].values()}
  if source=='tests/test_stdlib_arrays.nano':
   assert retained['artifact_hashes']==[];code,=[v for k,v in actual.items()if k.endswith('/program.c')];assert b'nano_host_import_'not in code and b'nhost_walk_'not in code
  programs.append({'source':source,'sha256':row['program_sha256'],'module_sha256':row['module_sha256'],'native_image':expected})
 assert len(programs)==len(seen)==237
 prep=report('junit-seed-aot-provision/python/result.json');assert prep['prepared']and prep['before']==prep['after']and prep['build_exit_code']==0
 provider='junit-seed-aot-provision/python/'+('provider.dylib'if expected['format']=='Mach-O64'else'provider.so')
 assert sha(read(provider))==prep['provider']['sha256'];image(read(provider))
 environment=read('junit-seed-aot-provision/python/python-environments.tar.gz')
 assert len(environment)==prep['environments_archive']['bytes']and sha(environment)==prep['environments_archive']['sha256']
 assert [s['requirements_json']for s in prep['sessions']]==['[]','["matplotlib"]']
 for session in prep['sessions']:
  assert session['prepared']and session['privileged']is False
  python=session['python'];assert '/.nanolang/python/venvs/'in python['executable']
  assert sha(read('junit-seed-aot-provision/python/'+python['retained']))==python['sha256']
  responses={v['operation']:v['response']for v in session['responses']}
  denial=responses['eval']['error'];assert denial['code']==-32602 and denial['message']=='Eval requires privileged mode'
 png=read('junit-seed-aot-provision/python/actual-plot.png');assert sha(png)==prep['sessions'][-1]['png']['sha256']
 assert png[:8]==b'\x89PNG\r\n\x1a\n';at=8;chunks=[]
 while at<len(png):
  n=struct.unpack('>I',png[at:at+4])[0];kind=png[at+4:at+8];end=at+8+n;assert end+4<=len(png)
  assert zlib.crc32(png[at+4:end])&0xffffffff==struct.unpack('>I',png[end:end+4])[0];chunks.append(kind);at=end+4
 assert at==len(png)and chunks[0]==b'IHDR'and b'IDAT'in chunks and chunks[-1]==b'IEND'
 fixture=report('junit-seed-aot-provision/native-control/fixture.json');assert fixture['native']==expected
 assert sha(read('junit-seed-aot-provision/native-control/true'))==fixture['image_sha256'];image(read('junit-seed-aot-provision/native-control/true'))
 files={n:{'bytes':z.getinfo(n).file_size,'sha256':sha(read(n))}for n in names if not n.endswith('/')}
result={'qualification':False,'whole_release':False,'product':product,'observer':observer,'run_id':46262338685,'job_id':job['id'],'artifact_id':artifact['id'],'archive_sha256':artifact['digest'],'native_image':expected,'original_sources_passed':237,'terminal_compiler_receipts':237,'original_compile_seconds':120,'original_run_seconds':60,'guards_match':True,'retention_complete':True,'selected_inputs':len(inputs),'host_images':8,'real_python_preparation':True,'png_crc_valid':True,'programs':programs,'files':files}
a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items()if k not in ('files','programs')}))
