#!/usr/bin/env python3
"""I inspect both retained hosted source corpora without running native products."""
import argparse,gzip,hashlib,json,subprocess,sys,tempfile,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sha=lambda raw:hashlib.sha256(raw).hexdigest()
PINS=[('linux','Linux-X64','1f08d3f64ad05f9985b9ff3d83130743ec9cfade4d8b16d99fe39a4141b80305',144408475,'b50e0a9d9857f09aabcdaf8d1fdc651663b13c523e310e5cc7546c8db8c93fda'),('darwin','macOS-ARM64','870fe73eae7e75c54e73133341900d69f87c91126cef1d7019cf91061d556f9b',93025806,'7139dba1d74e318f5f6079e94eb11c99521d0f98eb26e382d6c31d8924cdd4b5')]
SHARED={'inspect_artifact.py','source-census-manifest.json','source-census-inventory.json.gz','source-census-original-identities.json.gz'}
def product_tree(raw):
    rows={}
    for line in raw.decode().splitlines():
        record,name=line.split('\t',1)
        if name=='Makefile.gnu'or any(name.startswith(prefix+'/')for prefix in ['src','src_nano','modules','std','stdlib']):rows[name]=record
    return rows

def verify_host(pin,temp):
    label,profile,identity,size_expected,archive_identity=pin;platform=HERE/label
    raw=(platform/'manifest.json').read_bytes();assert sha(raw)==identity;m=json.loads(raw)
    assert m['platform']==profile and m['qualification']is False and m['whole_release']is False
    for name,row in m['files'].items():
        assert not Path(name).is_absolute()and '..'not in Path(name).parts
        if name.startswith('shared/'):
            logical=name.removeprefix('shared/');assert logical in SHARED;path=HERE/logical
        else:assert len(Path(name).parts)==1;path=platform/name
        raw=path.read_bytes();assert len(raw)==row['bytes']and sha(raw)==row['sha256']
        if 'uncompressed_sha256'in row:
            decoded=gzip.decompress(raw);assert len(decoded)==row['uncompressed_bytes']and sha(decoded)==row['uncompressed_sha256']
    assert {name.removeprefix('shared/')for name in m['files']if name.startswith('shared/')}==SHARED
    archive=temp/(label+'.zip');digest=hashlib.sha256();size=0
    with archive.open('wb')as target:
        for i,row in enumerate(m['parts']):
            assert row['name']==f'hosted-artifact-{i:03d}.zip.part'
            raw=(platform/row['name']).read_bytes();assert len(raw)==row['bytes']and sha(raw)==row['sha256']
            target.write(raw);digest.update(raw);size+=len(raw)
    assert size==m['archive_bytes']==size_expected and digest.hexdigest()==m['archive_sha256']==archive_identity
    actual=temp/(label+'-replay.json')
    subprocess.run([sys.executable,str(HERE/'inspect_artifact.py'),'--archive',str(archive),
                    '--artifact',str(platform/'artifact.json'),'--job',str(platform/'job.json'),
                    '--census',str(HERE),'--output',str(actual)],check=True,stdout=subprocess.PIPE)
    replay=json.loads(actual.read_text());assert replay==json.loads((platform/'replay.json').read_text())
    assert replay['original_sources_passed']==237 and replay['terminal_compiler_receipts']==237
    with zipfile.ZipFile(archive)as z:
        assert product_tree(z.read('junit-seed-aot-provision/source-tree.txt'))==product_tree((platform/'product-tree.txt').read_bytes())
    return replay

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-current-source',action='store_true');a=parser.parse_args()
    work=ROOT/'.test_output';work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='hosted237-paired-inspection-',dir=work)as temp:
        results=[verify_host(pin,Path(temp))for pin in PINS]
    assert results[0]['product']==results[1]['product']=='4e0d06879c4d22534fbc672868a42b3fca9b266e'
    assert results[0]['observer']==results[1]['observer']=='a6af0bcd868c0dfe436573a3c9ee8ac8303bddb6'
    assert results[0]['native_image']=={'format':'ELF64','architecture':'x86_64'}
    assert results[1]['native_image']=={'format':'Mach-O64','architecture':'arm64'}
    if a.check_current_source:
        paths=['src','src_nano','modules','std','stdlib','Makefile.gnu','scripts/install_host_artifacts.py']
        subprocess.run(['git','diff','--exit-code',results[0]['product'],'--',*paths],cwd=ROOT,check=True,stdout=subprocess.PIPE)
        inventory=json.loads(gzip.decompress((HERE/'source-census-inventory.json.gz').read_bytes()))
        for row in inventory['junit_selection']:assert sha((ROOT/row['source']).read_bytes())==row['sha256']
        for row in inventory['runtime_sidecars']:assert sha((ROOT/row['contract']).read_bytes())==row['sha256']
    print('I verify237/237 original sources on each hosted Linux X64 and Darwin ARM64 profile,all native/NanoISA/C products,eight exact hosts per profile,249 guarded inputs per profile and real Python/PNG preparation. Original four-route,current-stage/sanitizer/integration and whole-release acceptance remain open.')

if __name__=='__main__':main()
