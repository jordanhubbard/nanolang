from pathlib import Path
import hashlib,json,subprocess,shlex,os,signal,time
q=Path(__file__).resolve().parent;w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');f=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-call-record-origin-1298-20261201/fresh-normal');cc,flags,inputs,ldflags=json.loads((q/'make-link.json').read_text());flags=shlex.split(flags);objects=[q/'file_cli.o' if x=='obj/nanoisa/file_cli.o' else f/x for x in shlex.split(inputs)];rows=[];cases=[];out=q/'scalar-controls';out.mkdir(exist_ok=False);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def run(label,argv,expected=None):
 started=time.monotonic();p=subprocess.Popen(list(map(str,argv)),cwd=w,env={'PATH':'/usr/bin:/bin','HOME':'/home/jkh','LC_ALL':'C','TMPDIR':str(q)},stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True);timeout=False
 try:stdout,stderr=p.communicate(timeout=60)
 except subprocess.TimeoutExpired:
  timeout=True;os.killpg(p.pid,signal.SIGKILL);stdout,stderr=p.communicate(timeout=5)
 (out/(label+'.stdout')).write_bytes(stdout);(out/(label+'.stderr')).write_bytes(stderr);row={'label':label,'argv':list(map(str,argv)),'exit_code':p.returncode,'timeout':timeout,'seconds':time.monotonic()-started,'limit':60};rows.append(row);(q/'scalar-controls-result.json').write_text(json.dumps({'commands':rows,'cases':cases,'qualification':False,'native_execution':False,'vm_execution':False},indent=2)+'\n');assert not timeout
 if expected is not None:assert p.returncode==expected,(label,stderr.decode()[-1000:])
 return p.returncode
assert run('assembler-compile',['/usr/bin/cc',*flags,'-Isrc/nanoisa','-Imodules/nanoisa','-c','modules/nanoisa/dump_main.c','-o',q/'dump_main.o'],0)==0
assert run('assembler-link',['/usr/bin/cc',*flags,'-o',q/'nanoisa',q/'dump_main.o',*objects,*shlex.split(ldflags)],0)==0
header='.entry main\n.string key "key"\n.string value "value"\n'
for key in (1,5):
 for value in (1,5):
  k='PUSH_I64 73\n' if key==1 else 'PUSH_STR key\n';v='PUSH_I64 91\n' if value==1 else 'PUSH_STR value\n';name=f'pair-{key}-{value}'
  body=f'HM_NEW {key} {value}\nSTORE_LOCAL 0\nLOAD_LOCAL 0\n'+k+v+'HM_SET\nPOP\nLOAD_LOCAL 0\n'+k+'HM_HAS\nASSERT\nLOAD_LOCAL 0\n'+k+'HM_GET\n'+v+'EQ\nASSERT\nLOAD_LOCAL 0\n'+k+'HM_DELETE\nPOP\nLOAD_LOCAL 0\nHM_LEN\nPUSH_I64 0\nEQ\nASSERT\nPUSH_I64 0\nRET\n'
  src=out/(name+'.nasm');module=out/(name+'.nvm');src.write_text(header+'.function main 0 1 0 int 1\n'+body+'.end\n');run(name+'-assemble',[q/'nanoisa','asm',src,'-o',module],0);outputs=[]
  for role,binary in [('baseline',q/'nvm2c'),('candidate',q/'candidate/nvm2c')]:
   dest=out/(name+'-'+role+'.c');run(name+'-'+role,[binary,module,'-o',dest],0);outputs.append(sha(dest))
  assert outputs[0]==outputs[1];cases.append({'case':name,'module_sha256':sha(module),'both_translate':True,'generated_c_byte_equal':True,'c_sha256':outputs[0]})
for name,key,value,bad in [('string-map-int-key',5,1,'PUSH_I64 73\nHM_HAS\n'),('int-map-string-key',1,1,'PUSH_STR key\nHM_HAS\n'),('int-map-string-value',1,1,'PUSH_I64 73\nPUSH_STR value\nHM_SET\n'),('string-value-int-value',5,5,'PUSH_STR key\nPUSH_I64 91\nHM_SET\n')]:
 src=out/(name+'.nasm');module=out/(name+'.nvm');src.write_text(header+'.function main 0 0 0 int 1\n'+f'HM_NEW {key} {value}\n'+bad+'POP\nPUSH_I64 0\nRET\n.end\n');run(name+'-assemble',[q/'nanoisa','asm',src,'-o',module],0)
 for role,binary in [('baseline',q/'nvm2c'),('candidate',q/'candidate/nvm2c')]:
  dest=out/(name+'-'+role+'.c');dest.write_text('I retain my prior output.\n');code=run(name+'-'+role,[binary,module,'-o',dest]);assert code>0 and dest.read_text()=='I retain my prior output.\n'
 cases.append({'case':name,'module_sha256':sha(module),'both_refuse':True,'both_prior_outputs_preserved':True})
(q/'scalar-controls-result.json').write_text(json.dumps({'commands':rows,'cases':cases,'qualification':False,'native_execution':False,'vm_execution':False,'assembler_sha256':sha(q/'nanoisa'),'product_source_unchanged':True},indent=2)+'\n');print(json.dumps(cases,indent=2))
