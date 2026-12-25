from pathlib import Path
import ast,hashlib,json,os,shutil,subprocess,tempfile,zipfile
R=Path('/var/tmp/nanolang-darwin-publication-qkk55gi3').resolve();D=R/'docs/evidence/checker-current-acceptance-20261130';B=Path(__file__).resolve().parent
source=(D/'verify.py').read_text();m=json.loads((D/'manifest.json').read_text());records=[]
def run(label,d):
 p=subprocess.run(['python3',str(d/'verify.py'),'--repo',str(R)],capture_output=True,timeout=60)
 assert p.returncode!=0 and b'AssertionError' in p.stderr and b'No such file' not in p.stderr,(label,p.stderr)
 (B/(label+'.stdout')).write_bytes(p.stdout);(B/(label+'.stderr')).write_bytes(p.stderr);records.append(dict(label=label,exit=p.returncode,caught=True,native_execution=False))
with tempfile.TemporaryDirectory(prefix='checker-current-manifest-refusal-',dir=B) as temp:
 d=Path(temp);(d/'verify.py').write_text(source);(d/'manifest.json').write_bytes((D/'manifest.json').read_bytes()+b' ');run('current-altered-manifest',d)
with tempfile.TemporaryDirectory(prefix='checker-current-part-refusal-',dir=B) as temp:
 d=Path(temp)/'receipt';shutil.copytree(D,d,copy_function=os.link)
 p=d/m['zip_parts'][0]['name'];raw=bytearray(p.read_bytes());raw[len(raw)//2]^=1;p.unlink();p.write_bytes(raw)
 run('current-altered-real-part',d)
module=ast.parse(source);function=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='native_image');namespace={}
exec(compile(ast.Module(body=[function],type_ignores=[]),'retained-native_image-function','exec'),namespace)
with zipfile.ZipFile(B/'hosted-current-46360490066/artifact.zip') as z:current=z.read('evidence/complete-cohort/current-products/nanoc_c')
namespace['native_image'](current)
with zipfile.ZipFile(B.parent/'platform-original-ba3309-20261130/linux-bootstrap.zip') as z:wrong=z.read('nanolang/nanolang/bin/nanoc_c')
try:namespace['native_image'](wrong)
except AssertionError:pass
else:raise AssertionError('I failed to refuse the real X64 image for my ARM64 profile.')
records.append(dict(label='real-x64-cseed-refused-for-arm64',caught=True,source_sha256=hashlib.sha256(source.encode()).hexdigest(),image_sha256=hashlib.sha256(wrong).hexdigest(),native_execution=False))
(B/'current-receipt-control-results.json').write_text(json.dumps(records,indent=2)+'\n');print(json.dumps(records,indent=2))
