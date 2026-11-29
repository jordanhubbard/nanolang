#!/usr/bin/env python3
"""I replay my retained hosted corpus without executing native product code."""
import argparse,gzip,hashlib,json,subprocess,sys,tempfile,zipfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check-current-source',action='store_true');a=p.parse_args()
here=Path(__file__).resolve().parent;root=here.parents[2];platform=here/'linux'
sha=lambda raw:hashlib.sha256(raw).hexdigest()
raw=(platform/'manifest.json').read_bytes();assert sha(raw)=='1f08d3f64ad05f9985b9ff3d83130743ec9cfade4d8b16d99fe39a4141b80305'
m=json.loads(raw);assert m['platform']=='Linux-X64'and m['qualification']is False and m['whole_release']is False
shared={'inspect_artifact.py','source-census-manifest.json','source-census-inventory.json.gz','source-census-original-identities.json.gz'}
for name,row in m['files'].items():
    assert not Path(name).is_absolute()and '..'not in Path(name).parts
    if name.startswith('shared/'):
        label=name.removeprefix('shared/');assert label in shared;path=here/label
    else:assert len(Path(name).parts)==1;path=platform/name
    raw=path.read_bytes();assert len(raw)==row['bytes']and sha(raw)==row['sha256']
    if 'uncompressed_sha256'in row:
        decoded=gzip.decompress(raw);assert len(decoded)==row['uncompressed_bytes']and sha(decoded)==row['uncompressed_sha256']
assert {name.removeprefix('shared/')for name in m['files']if name.startswith('shared/')}==shared
# My large temporary reconstruction stays beside the volume-backed worktree.
work=root/'.test_output';work.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix='hosted237-inspection-',dir=work)as temp:
    temp=Path(temp);archive=temp/'artifact.zip';digest=hashlib.sha256();size=0
    with archive.open('wb')as target:
        for i,row in enumerate(m['parts']):
            assert row['name']==f'hosted-artifact-{i:03d}.zip.part'
            raw=(platform/row['name']).read_bytes();assert len(raw)==row['bytes']and sha(raw)==row['sha256']
            target.write(raw);digest.update(raw);size+=len(raw)
    assert size==m['archive_bytes']==144408475 and digest.hexdigest()==m['archive_sha256']=='b50e0a9d9857f09aabcdaf8d1fdc651663b13c523e310e5cc7546c8db8c93fda'
    actual=temp/'replay.json'
    subprocess.run([sys.executable,str(here/'inspect_artifact.py'),'--archive',str(archive),
                    '--artifact',str(platform/'artifact.json'),'--job',str(platform/'job.json'),
                    '--census',str(here),'--output',str(actual)],check=True,stdout=subprocess.PIPE)
    assert json.loads(actual.read_text())==json.loads((platform/'replay.json').read_text())
    with zipfile.ZipFile(archive)as z:
        def product_tree(raw):
            rows={}
            for line in raw.decode().splitlines():
                record,name=line.split('\t',1)
                if name=='Makefile.gnu'or any(name.startswith(prefix+'/')for prefix in ['src','src_nano','modules','std','stdlib']):rows[name]=record
            return rows
        tree=(platform/'product-tree.txt').read_bytes()
        assert product_tree(z.read('junit-seed-aot-provision/source-tree.txt'))==product_tree(tree)
        if a.check_current_source:
            product='4e0d06879c4d22534fbc672868a42b3fca9b266e'
            paths=['src','src_nano','modules','std','stdlib','Makefile.gnu','scripts/install_host_artifacts.py']
            subprocess.run(['git','diff','--exit-code',product,'--',*paths],cwd=root,check=True,stdout=subprocess.PIPE)
            inventory=json.loads(gzip.decompress((here/'source-census-inventory.json.gz').read_bytes()))
            for row in inventory['junit_selection']:assert sha((root/row['source']).read_bytes())==row['sha256']
            for row in inventory['runtime_sidecars']:assert sha((root/row['contract']).read_bytes())==row['sha256']
print('I verify all237 original hosted Linux X64 native passes,actual native/NanoISA/C products,eight host images,guarded inputs and real Python/PNG preparation. Darwin and whole-release acceptance remain open.')
