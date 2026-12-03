"""I parse retained images as data; I execute no native product."""
import argparse,ast,hashlib,json,struct,types,zipfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for n in ['repo','private-root','out']:p.add_argument('--'+n,type=Path,required=True)
a=p.parse_args();scope={'struct':struct}
for path,name in [('scripts/ci_selfhosted_compound_audit.py','native_image'),('scripts/ci_prebound_record_read.py','function_bytes')]:
 tree=ast.parse((a.repo/path).read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
 exec(compile(ast.Module(body=[node],type_ignores=[]),path,'exec'),scope)
 if name=='native_image':scope['guard']=types.SimpleNamespace(native_image=scope[name])
sha=lambda raw:hashlib.sha256(raw).hexdigest()
inputs=[]
for filename,expected,member,darwin in [('cpu-run-47181098539/15760994531.zip','8d2e84c4b476a9c0cdec245c408608f9aa566a9c84d67ee86a1193e5b4f2b9fb','images/nanoc_c',True),('array-original-run-47205039571/15778055008.zip','ffe90c93ecd831dd33cc43b42302026eb53690611e968a34f069a078039381b5','nanolang/nanolang/bin/nanoc_c',False)]:
 archive=a.private_root/filename;assert sha(archive.read_bytes())==expected
 with zipfile.ZipFile(archive) as z:raw=z.read(member)
 function=scope['function_bytes'](raw,darwin);assert len(function)>1000
 controls=[]
 try:scope['function_bytes'](raw,darwin,'never_a_real_evaluator_symbol');raise RuntimeError('I accepted a missing function.')
 except AssertionError:controls.append('missing-symbol-refused')
 mutated=bytearray(raw);position=4 if darwin else 18;width=4 if darwin else 2;mutated[position:position+width]=bytes(width)
 try:scope['function_bytes'](bytes(mutated),darwin);raise RuntimeError('I accepted a wrong machine.')
 except AssertionError:controls.append('wrong-machine-refused')
 inputs.append(dict(archive=filename,archive_sha256=expected,member=member,image_sha256=sha(raw),darwin=darwin,function_bytes=len(function),function_sha256=sha(function),controls=controls))
report=dict(inputs=inputs,actual_retained_images=2,negative_controls=4,native_product_execution=False,limits='I exercise executable image section/symbol parsing. The hosted run must still retain and read its actual relocatable production objects.')
a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
