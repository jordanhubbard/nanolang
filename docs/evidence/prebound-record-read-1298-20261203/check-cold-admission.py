"""I exercise only my filesystem admission helper with synthetic files."""
import argparse,ast,hashlib,json,tempfile,types
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
r=Path.cwd();source=r/'scripts/ci_prebound_record_read.py';tree=ast.parse(source.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare_cold_sources')
namespace={'os':__import__('os'),'guard':types.SimpleNamespace(sha=lambda b:hashlib.sha256(b).hexdigest(),save=lambda p,v:p.write_text(json.dumps(v)))}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
check=namespace['prepare_cold_sources'];rows=[]
for scenario in ['linux','darwin','eval-object','unknown-object','object-symlink','provider-symlink','unknown-binary','baseline-binary','disabled-object','stale-build','stale-cache','retained-destination','missing-probe','linux-observed-empty-directories','unknown-directory','nonempty-schema-marker','missing-schema-marker','schema-marker-symlink']:
 with tempfile.TemporaryDirectory(prefix='prebound-cold-',dir=a.out.parent) as d:
  root=Path(d);out=root/'out';out.mkdir();roles={n:root/n for n in ['baseline','candidate','disabled']}
  for path in roles.values():path.mkdir()
  candidate=roles['candidate'];darwin=scenario=='darwin'
  if not darwin:
   (candidate/'obj/runtime').mkdir(parents=True);(candidate/'obj/build_bootstrap').mkdir(exist_ok=True);(candidate/'obj/build_bootstrap/schema.stamp').write_bytes(b'');(candidate/'bin').mkdir()
   for name in ['cJSON.o','utf8.o','runtime/module_build_dir.o','runtime/ffi_loader.o','test_module_generation_probe','cJSON.d','test_module_generation_probe.d']:(candidate/'obj'/name).write_bytes(name.encode())
   (candidate/'bin/nano_as_capture.so').write_bytes(b'provider')
  if scenario=='linux-observed-empty-directories':
   (candidate/'obj/eval').mkdir();(candidate/'obj/build_bootstrap').mkdir(exist_ok=True)
  if scenario=='unknown-directory':(candidate/'obj/unknown').mkdir()
  if scenario=='nonempty-schema-marker':(candidate/'obj/build_bootstrap/schema.stamp').write_bytes(b'not empty')
  if scenario=='missing-schema-marker':(candidate/'obj/build_bootstrap/schema.stamp').unlink()
  if scenario=='schema-marker-symlink':(candidate/'obj/build_bootstrap/schema.stamp').unlink();(candidate/'obj/build_bootstrap/schema.stamp').symlink_to(candidate/'obj/utf8.o')
  if scenario=='eval-object':(candidate/'obj/eval.o').write_bytes(b'stale')
  if scenario=='unknown-object':(candidate/'obj/unknown').write_bytes(b'stale')
  if scenario=='object-symlink':(candidate/'obj/cJSON.o').unlink();(candidate/'obj/cJSON.o').symlink_to(candidate/'obj/utf8.o')
  if scenario=='provider-symlink':(candidate/'bin/nano_as_capture.so').unlink();(candidate/'bin/nano_as_capture.so').symlink_to(candidate/'obj/utf8.o')
  if scenario=='unknown-binary':(candidate/'bin/nanoc_c').write_bytes(b'stale')
  if scenario=='baseline-binary':(roles['baseline']/'bin').mkdir()
  if scenario=='disabled-object':(roles['disabled']/'obj').mkdir()
  if scenario=='stale-build':(candidate/'build').mkdir()
  if scenario=='stale-cache':(candidate/'.nanoc_cache').mkdir()
  if scenario=='retained-destination':(out/'provisioned-obj').mkdir()
  if scenario=='missing-probe':(candidate/'obj/test_module_generation_probe').unlink()
  refused=False
  try:result=check(roles,out,darwin)
  except AssertionError:refused=True
  assert refused==(scenario not in ['linux','darwin','linux-observed-empty-directories']),scenario
  if not refused:
   assert all(not (path/'obj').exists() for path in roles.values())
   if not darwin:
    assert len(result['candidate']['objects'])==8
    assert (out/'provisioned-obj/test_module_generation_probe').read_bytes()==b'test_module_generation_probe'
    assert (candidate/'bin/nano_as_capture.so').read_bytes()==b'provider'
  rows.append({'scenario':scenario,'refused':refused})
a.out.write_text(json.dumps({'controls':rows,'native_product_execution':False,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()},indent=2)+'\n');print(len(rows),'filesystem controls passed')
