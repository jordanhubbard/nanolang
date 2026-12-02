"""I read the terminal original cache receipt; I execute no retained product."""
from pathlib import Path
import collections,hashlib,json,os,re,subprocess,sys,zipfile

PRODUCT='7eb2fbafa4354ac5466ba01811ec0974f711bb55'
API_PINS={'original-terminal-run-api.json': '6dd8bc6823d9251d6940bfdf6dc4c1d6feac6fd6983d8c24ea2f4b0233c9a81f', 'original-terminal-jobs-api.json': '3edd943d0c9304728d578e3934b902fea54e550bd1bffd28219f4fc3ddb29452', 'original-terminal-artifacts-api.json': '06505f30808f4cda5074e922fd64d119851642e9b6bc2750f9d86c4e6129ab0c'}

def read(repo,data):
    def api(n):
        name='original-terminal-'+n+'-api.json';raw=(data/name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==API_PINS[name]
        return json.loads(raw)
    run,jobs,artifacts=[api(n) for n in ['run','jobs','artifacts']]
    assert run['id']==46828912086 and run['head_sha']==PRODUCT and run['status']=='completed' and run['conclusion']=='failure'
    assert run['run_attempt']==1
    job=next(j for j in jobs['jobs'] if j['id']==143280826277)
    assert job['status']=='completed' and job['conclusion']=='success' and job['head_sha']==PRODUCT
    artifact=next(a for a in artifacts['artifacts'] if a['id']==15587475219)
    assert artifact['workflow_run']['id']==run['id'] and artifact['workflow_run']['head_sha']==PRODUCT
    assert artifact['name']=='c-repair-original-xcode-27-cache-'+PRODUCT
    path=data/'darwin-cache-15587475219.zip';raw=path.read_bytes();sha=lambda b:hashlib.sha256(b).hexdigest()
    assert len(raw)==artifact['size_in_bytes']==38138823
    assert 'sha256:'+sha(raw)==artifact['digest']=='sha256:5389649706d2be47ced6567b3abb9dc6a4484483f80eeba0e7634d0090f228f3'
    base='nanolang/nanolang/';prefix=base+'.test_output/c-repair-original-gates/'
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist())==len(set(z.namelist()))==164 and z.testzip() is None
        load=lambda n:json.loads(z.read(prefix+n))
        assert z.read(prefix+'revision.txt').decode().strip()==PRODUCT
        tree=subprocess.check_output(['git','-C',str(repo),'ls-tree','-r',PRODUCT],env=dict(os.environ,GIT_NO_LAZY_FETCH='1',GIT_NO_REPLACE_OBJECTS='1'))
        assert z.read(prefix+'source-tree.txt')==tree
        images=load('images-before.json');assert images==load('images-after.json') and len(images)==6
        for name,digest in images.items():
            image=z.read(base+'bin/'+name);assert sha(image)==digest
            assert image[:4]==bytes.fromhex('cffaedfe') and int.from_bytes(image[4:8],'little')==0x0100000c
        tools=load('tools-before.json');assert tools==load('tools-after.json') and len(tools)==7
        copies=[n for n in z.namelist() if n.startswith(prefix+'selected-tools/') and not n.endswith('/')]
        assert collections.Counter(sha(z.read(n)) for n in copies)==collections.Counter(tools.values())
        log=z.read(prefix+'cache-workers.log').decode();counts=[int(n) for n in re.findall(r'(?m)^Ran (\d+) tests',log)]
        outcomes=re.findall(r'(?m)^OK(?: \(skipped=\d+\))?$',log)
        assert counts==[42,57,4,132,20,16,13,3] and len(outcomes)==8
        assert not re.search(r'(?m)^FAILED|^ERROR:|^FAIL:',log)
        skips=sum(map(int,re.findall(r'(?m)^OK \(skipped=(\d+)\)$',log)));assert skips==26
        array=z.read(prefix+'array-regression.log').decode();assert re.findall(r'(?m)^Ran (\d+) tests',array)==['6'] and re.search(r'(?m)^OK$',array)
        return dict(run=run['id'],run_conclusion=run['conclusion'],job=job['id'],job_conclusion=job['conclusion'],artifact=artifact['id'],product_revision=PRODUCT,
                    archive_bytes=len(raw),archive_sha256=sha(raw),outer_members=164,git_tree_manifest_bound=True,
                    actual_macho_arm64_images=len(images),actual_copied_tools=len(copies),cache_methods=sum(counts[:-1]),original_skips=skips,worker_methods=3,array_methods=6,
                    full_platform_accepted=False,release_accepted=False,limits='I bind the retained Git tree manifest, provider/tool bytes and raw completion groups. I replay no native product or nested cache capsule, bind no per-case skip reasons and infer no Linux/Darwin equivalence. This cache leg passes while the other Darwin emitter leg fails original10.')

if __name__=='__main__':print(json.dumps(read(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
