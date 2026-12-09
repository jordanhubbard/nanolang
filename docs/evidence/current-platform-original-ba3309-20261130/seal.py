from pathlib import Path
import argparse, hashlib, importlib.util, io, json, os, shutil, subprocess, sys, tempfile, zipfile

if not __debug__:
    raise SystemExit('I require enabled sealing checks; optimized Python is refused.')

parser=argparse.ArgumentParser(description='I seal existing original-platform artifacts without running products.')
parser.add_argument('--repo',type=Path,required=True)
parser.add_argument('--input',type=Path,required=True)
args=parser.parse_args()
repo=args.repo.resolve()
source=args.input.resolve()
out=repo/'docs/evidence/current-platform-original-ba3309-20261130'
verifier_before=(out/'verify.py').read_bytes()
procedure_before=Path(__file__).read_bytes()
loader = importlib.util.spec_from_file_location('platform_receipt', out/'verify.py')
v = importlib.util.module_from_spec(loader); loader.loader.exec_module(v)
assert v.MANIFEST_SHA256 == 'TO_BE_SEALED', 'I never overwrite an accepted capsule.'
api_rows = json.loads((source/'artifacts.json').read_text())['artifacts']
api = {row['id']: row for row in api_rows}
observations, opened = {}, {}
for name, (job, artifact, platform, kind) in v.EXPECTED.items():
    data = (source/(name+'.zip')).read_bytes()
    assert len(data) == api[artifact]['size_in_bytes']
    assert 'sha256:'+v.sha(data) == api[artifact]['digest']
    metadata = subprocess.check_output(['gh','api',f'repos/jordanhubbard/nanolang/actions/artifacts/{artifact}'])
    fresh=json.loads(metadata)
    assert fresh['id']==artifact and fresh['size_in_bytes']==len(data)
    assert fresh['digest']==api[artifact]['digest'] and fresh['expired'] is False
    (out/(name+'-artifact.json')).write_bytes(metadata)
    shutil.copyfile(source/(name+'-job.json'),out/(name+'-job.json'))
    parts=[]
    for index, offset in enumerate(range(0,len(data),4*1024*1024)):
        raw=data[offset:offset+4*1024*1024]
        filename=f'{name}-{index:03}.zip.part'
        (out/filename).write_bytes(raw); parts.append(dict(name=filename,**v.hashed(raw)))
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        members={}
        for info in archive.infolist():
            v.safe_name(info.filename); assert not info.is_dir()
            digest,size=hashlib.sha256(),0
            with archive.open(info) as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):
                    digest.update(block); size+=len(block)
            assert size == info.file_size
            members[info.filename]=dict(bytes=size,sha256=digest.hexdigest(),crc32=info.CRC)
    spec=dict(**v.hashed(data),parts=parts,members=members,result={})
    observations[name]=spec;opened[name]=v.Archive(spec,check_members=False)
    print('I admit complete archive',name,'bytes',len(data),'members',len(members),flush=True)

# I supplement only source-text records already declared by the real build,
# using exact committed blobs whose SHA256 must match that build's guards.
trees=[a.read(a.gate+'source-tree.txt') for a in opened.values()]
assert len({v.sha(tree) for tree in trees})==1
tree=v.tree_entries(trees[0])
needed={}
for name,a in opened.items():
    if v.EXPECTED[name][3] != 'bootstrap': continue
    boot=a.record('bin/nanoc_bootstrap.json')
    for filename, expected in boot['sources'].items():
        if a.prefix+filename in a.zip.namelist(): continue
        assert '\n' not in filename
        if filename in needed: assert needed[filename] == expected
        needed[filename]=expected
names=sorted(needed)
requests=''.join(v.PRODUCT+':'+name+'\n' for name in names).encode()
data=subprocess.check_output(['git','cat-file','--batch'],input=requests,cwd=repo)
stream=io.BytesIO(data); common_records={};origins={}
with zipfile.ZipFile(out/'matching-sources.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in names:
        header=stream.readline().decode().strip().split()
        assert len(header)==3 and header[1]=='blob',(name,header)
        content=stream.read(int(header[2])); assert stream.read(1)==b'\n'
        assert v.sha(content)==needed[name],name
        v.source_text(name,content,tree)
        info=zipfile.ZipInfo(name,date_time=(2026,11,30,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,content)
        common_records[name]=v.hashed(content)
        origins[name]=dict(product=v.PRODUCT,path=name,git_blob=header[0])
assert not stream.read()
(out/'matching-source-origins.json').write_text(json.dumps(origins,indent=2)+'\n')
with zipfile.ZipFile(out/'matching-sources.zip') as common:
    for name,a in opened.items():
        _,_,platform,kind=v.EXPECTED[name]
        result=v.check_bootstrap(a,platform,common) if kind=='bootstrap' else v.check_cache(a,platform)
        result['temporary_storage']=v.nested_storage(a,kind)
        observations[name]['result']=result
        print(name,json.dumps(result),flush=True)
shutil.copyfile(source/'run.json',out/'run.json')
for filename,original in v.SOURCE_FILES.items():
    raw=subprocess.check_output(['git','show',v.PRODUCT+':'+original],cwd=repo)
    assert v.git_blob(raw)==tree[original][2]
    (out/filename).write_bytes(raw)
# The sealing procedure itself is retained as evidence, never product code.
assert Path(__file__).read_bytes()==procedure_before
if Path(__file__).resolve() != (out/'seal.py').resolve():
    shutil.copyfile(Path(__file__),out/'seal.py')
import gzip
for name in v.EXPECTED:
    (out/(name+'-job.log.gz')).write_bytes(gzip.compress((source/(name+'-job.log')).read_bytes(),mtime=0))
sidecars={name:v.hashed((out/name).read_bytes()) for name in v.SOURCE_FILES}
for pattern in ('*-job.json','*-artifact.json','*-job.log.gz','run.json','matching-sources.zip','matching-source-origins.json','seal.py'):
    for path in out.glob(pattern): sidecars[path.name]=v.hashed(path.read_bytes())
m=dict(schema=1,product=v.PRODUCT,run=v.RUN,whole_release=False,whole_platform_matrix=False,
       observations=observations,sidecars=sidecars,matching_sources=common_records,
       source_supplement_substitutes_execution_prerequisites=False,source_tree_sha256=v.sha(trees[0]))
raw=(json.dumps(m,indent=2,sort_keys=True)+'\n').encode();(out/'manifest.json').write_bytes(raw)
path=out/'verify.py';assert path.read_bytes()==verifier_before
text=path.read_text(encoding='utf-8');assert text.count("MANIFEST_SHA256 = 'TO_BE_SEALED'") == 1
candidate_text=text.replace("MANIFEST_SHA256 = 'TO_BE_SEALED'",f"MANIFEST_SHA256 = '{v.sha(raw)}'")
# I replay a separate candidate in the same directory before atomically
# publishing its pin. An interrupt cannot publish an unreplayed verifier.
fd,candidate_name=tempfile.mkstemp(prefix='.verify-candidate-',suffix='.py',dir=out)
candidate=Path(candidate_name)
try:
    with os.fdopen(fd,'w',encoding='utf-8') as stream:
        stream.write(candidate_text);stream.flush();os.fsync(stream.fileno())
    os.chmod(candidate,path.stat().st_mode & 0o777)
    subprocess.run([sys.executable,'-I',str(candidate),'--repo',str(repo)],check=True)
    assert path.read_bytes()==verifier_before
    candidate.replace(path)
except BaseException:
    rejected=candidate.with_suffix('.rejected.txt')
    if candidate.exists():candidate.replace(rejected)
    failure=candidate.with_suffix('.failure.json')
    failure.write_text(json.dumps(dict(sealed=False,release_ready=False,
                                      candidate=rejected.name))+'\n',encoding='utf-8')
    raise
print('I publish the replayed manifest',v.sha(raw),'verifier',v.sha(path.read_bytes()),'source supplements',len(common_records),flush=True)
