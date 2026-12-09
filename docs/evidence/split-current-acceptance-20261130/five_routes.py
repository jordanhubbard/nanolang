"""I inspect the original five-route source/program/command evidence without executing it."""
import ast,hashlib,io,json,re,zipfile,zlib
from pathlib import PurePosixPath

def verify(source_at,parent_raw,archives,jobs,image):
 sha=lambda raw:hashlib.sha256(raw).hexdigest()
 assert sha(parent_raw)=='9cdfddadb11c5416691667b91ac0fc90de52498b5069e0295882eeba8bb7535c'
 m=json.loads(parent_raw);PIN='5682123ece687f19f17925b432167e678f3f217f'
 source_names=['tests/test_eval_string_split.c','tests/test_compiler_line_splitting.py','tests/nanolang_translator_routes.py','tests/native_process.py','tests/fixtures/compiler_line_splitting_prior.nano','src_nano/nanoc_v06.nano']
 sources={};raw_sources={}
 for name in source_names:
  raw=source_at(PIN,name);assert raw==source_at(m['product'],name)
  raw_sources[name]=raw;sources[name]=dict(sha256=sha(raw),bytes=len(raw))
 test=raw_sources['tests/test_compiler_line_splitting.py'].decode();nodes=[n for n in ast.parse(test).body if isinstance(n,ast.FunctionDef) and n.name in ['unit','inputs','program']];assert len(nodes)==3
 ns={'json':json};exec(compile(ast.Module(body=nodes,type_ignores=[]),'original-source-only-fixture-functions','exec'),ns)
 prior=ns['unit'](raw_sources['tests/fixtures/compiler_line_splitting_prior.nano'].decode());current=ns['unit'](raw_sources['src_nano/nanoc_v06.nano'].decode());assert sha(prior.encode())=='79c1d70587c7d78d8787bebd41b6cc7c765e9fad8c630af74d8bf63c98945176'
 expected_programs={label:ns['program'](body).encode() for label,body in [('prior',prior),('current',current)]}
 instrumentation=next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(test)) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='instrumentation' for t in n.targets))
 result=dict(product=PIN,parent_product=m['product'],parent_manifest_sha256=sha(parent_raw),run=m['run'],sources=sources,observations={},whole_release=False)
 for label in ['linux-bootstrap','darwin-bootstrap']:
  o=m['observations'][label];packed=archives[label];assert len(packed)==o['bytes'] and sha(packed)==o['sha256']
  platform='linux' if label.startswith('linux') else 'darwin'
  with zipfile.ZipFile(io.BytesIO(packed)) as z:
   selected=[n for n in z.namelist() if '/.test_output/compiler-line-splitting/' in n]
   prefixes={n.split('/command-',1)[0]+'/' for n in selected if '/command-' in n and n.endswith('.json')};assert len(prefixes)==1;prefix=prefixes.pop()
   files={}
   for name in selected:
    assert name.startswith(prefix);key=name.removeprefix(prefix);path=PurePosixPath(key);assert not path.is_absolute() and '..' not in path.parts
    raw=z.read(name);assert dict(bytes=len(raw),sha256=sha(raw),crc32=zlib.crc32(raw))==o['members'][name]
    files[key]=raw
   numbers=sorted(int(re.fullmatch(r'command-(\d+)\.json',n)[1]) for n in files if re.fullmatch(r'command-(\d+)\.json',n));assert numbers==list(range(32))
   commands=[json.loads(files[f'command-{i:03d}.json']) for i in range(32)];assert all(c['exit']==0 for c in commands)
   root=commands[0]['argv'][1].removesuffix('/prior/lines.nano');assert root.endswith('/'+prefix.rstrip('/').rsplit('/',1)[1]);product_root=root.split('/.test_output/compiler-line-splitting/',1)[0]
   at=lambda name:root+'/'+name;tool=lambda name:product_root+'/bin/'+name
   compiler=o['result']['compiler'];ldflags=o['result']['ldflags'];rt=tool('nano_aot_runtime.o')
   def compile_argv(src,out,measured=False):
    flags=['-std=c11','-O1','-g']+(['-Wall','-Wextra','-Werror'] if measured else [])+['-fsanitize=address,undefined','-fno-sanitize-recover=all']
    return compiler+flags+[at(src),rt,'-lm']+(['-ldl','-Wl,--export-dynamic'] if platform=='linux' and not measured else [])+ldflags+['-o',at(out)]
   expected=[];native=[];modules=[];executions=[]
   for algorithm in ['prior','current']:
    assert files[algorithm+'/lines.nano']==expected_programs[algorithm] and files['work-'+algorithm+'/lines.nano']==expected_programs[algorithm]
    src=algorithm+'/lines.nano';nv=algorithm+'/decoder.nvm';generated=algorithm+'/decoder.c';aot=algorithm+'/decoder-aot';source_nv=algorithm+'/source-decoder.nvm';source_c=algorithm+'/source-decoder.c';source_aot=algorithm+'/source-decoder-aot';plain=algorithm+'/decoder-native'
    expected.extend([[tool('nanoc_c'),at(src),'-o',at(plain)],[tool('nano_virt'),at(src),'-o',at(nv)],[tool('nvm2c'),at(nv),'-o',at(generated)],compile_argv(generated,aot),[tool('nanoc_stage2'),at(src),'--emit-nvm','-o',at(source_nv)],[tool('nvm2c'),at(source_nv),'-o',at(source_c)],compile_argv(source_c,source_aot),[at(plain)],[tool('nano_vm'),at(nv),'--'],[at(aot)],[tool('nano_vm'),at(source_nv),'--'],[at(source_aot)]])
    native.extend([plain,aot,source_aot]);modules.extend([nv,source_nv]);base=0 if algorithm=='prior' else 12;executions.extend(range(base+7,base+12))
   for algorithm in ['prior','current']:
    work='work-'+algorithm;expected.extend([[tool('nano_virt'),at(work+'/lines.nano'),'--emit-nvm','-o',at(work+'/lines.nvm')],[tool('nvm2c'),at(work+'/lines.nvm'),'-o',at(work+'/lines.c')],compile_argv(work+'/measured.c',work+'/measured',True),[at(work+'/measured')]])
    native.append(work+'/measured');modules.append(work+'/lines.nvm')
    generated=files[work+'/lines.c'].decode();assert generated.count('#include <string.h>\n')>=1
    assert files[work+'/measured.c']==generated.replace('#include <string.h>\n','#include <string.h>\n'+instrumentation,1).encode()
   assert [c['argv'] for c in commands]==expected
   for i,c in enumerate(commands):assert 0<=c['seconds']<(60 if i in set(executions)|{27,31} else 600)
   for i in executions:
    assert files[f'command-{i:03d}.stdout']==b'I preserved compiler line boundaries.\n'
    assert not any(marker in files[f'command-{i:03d}.stderr'] for marker in [b'ERROR: AddressSanitizer',b'ERROR: LeakSanitizer',b'runtime error:'])
   metrics=json.loads(files['length-work.json']);assert metrics['input_bytes']==sum(len(s.encode()) for s in ns['inputs']())==5955
   for i,algorithm in [(27,'prior'),(31,'current')]:
    assert files[f'command-{i:03d}.stdout']==b'I preserved compiler line boundaries.\n'
    lines=files[f'command-{i:03d}.stderr'].decode().splitlines();assert len(lines)==1 and lines[0].startswith('NANO_LINE_WORK ');assert json.loads(lines[0].removeprefix('NANO_LINE_WORK '))==metrics['observed'][algorithm]
   prior_work=metrics['observed']['prior'];current_work=metrics['observed']['current'];assert current_work['requested_bytes']<64*5955+65536 and prior_work['requested_bytes']>10*current_work['requested_bytes'] and prior_work['calls']>5*current_work['calls']
   for name in native:image(files[name],platform,'executable')
   assert len(native)==8 and len(modules)==6 and all(len(files[name])>64 for name in modules)
   images={}
   for name in ['nanoc_c','nano_virt','nano_vm','nvm2c','nanoc_stage2','nano_aot_runtime.o']:
    member='nanolang/nanolang/bin/'+name;raw=z.read(member);assert dict(bytes=len(raw),sha256=sha(raw),crc32=zlib.crc32(raw))==o['members'][member]
    image(raw,platform,'object' if name.endswith('.o') else 'executable');images[name]=o['members'][member]
   logname='nanolang/nanolang/.test_output/c-repair-original-gates/compiler-line-splitting.log';log=z.read(logname);assert dict(bytes=len(log),sha256=sha(log),crc32=zlib.crc32(log))==o['members'][logname]
   for name in ['test_boundaries_through_all_five_routes','test_native_length_work_against_prior_algorithm']:assert log.decode().count(name+' (tests.test_compiler_line_splitting.CompilerLineSplitting.'+name+') ... ok')==1
   assert re.search(r'^Ran 2 tests in [0-9.]+s\n\nOK\n',log.decode(),re.M)
  ordinary_member='nanolang/nanolang/.test_output/c-repair-original-gates/string-binding-regression.log'
  with zipfile.ZipFile(io.BytesIO(packed)) as z:ordinary=z.read(ordinary_member)
  assert dict(bytes=len(ordinary),sha256=sha(ordinary),crc32=zlib.crc32(ordinary))==o['members'][ordinary_member]
  labels=['empty','plain tail','newline boundaries','multi-byte delimiter','CRLF','UTF8 segments','empty-delimiter bytes','empty input and delimiter','nonoverlapping matches']
  observed=[line for line in ordinary.decode().splitlines() if line.startswith('I retained ') and line.endswith(' across input and frame retirement.')]
  assert observed==['I retained '+label+' across input and frame retirement.' for label in labels]
  jobraw=jobs[label];assert dict(bytes=len(jobraw),sha256=sha(jobraw))==m['sidecars'][label+'-job.json'];job=json.loads(jobraw);assert job['head_sha']==m['product'] and job['run_id']==m['run'] and job['conclusion']=='success'
  result['observations'][label]=dict(job=job['id'],zip_sha256=o['sha256'],member_prefix=prefix,retained_members=len(files),command_receipts=32,algorithm_route_executions=10,measurement_executions=2,native_products=8,module_products=6,metrics=metrics,own_images=images)
 return result
