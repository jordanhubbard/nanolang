from pathlib import Path
import subprocess,json,hashlib,time
q=Path(__file__).resolve().parent;r=q.parent/'current-symbol-prefix-refusal-1263-20261201';out=q/'unknown-controls';out.mkdir(exist_ok=False);rows=[];cases=[];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
fixtures={
 'unused-key-parameter':'.entry main\n.function probe 1 1 0 int 1\nHM_NEW 5 1\nLOAD_LOCAL 0\nHM_HAS\nPOP\nPUSH_I64 0\nRET\n.end\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n',
 'uninitialized-global-key':'.entry main\n.function main 0 0 0 int 1\nHM_NEW 5 1\nLOAD_GLOBAL 0\nHM_HAS\nPOP\nPUSH_I64 0\nRET\n.end\n',
 'unused-record-field-key':'.types 1 0 0\n.entry main\n.function probe 1 1 0 int 1\nHM_NEW 5 1\nLOAD_LOCAL 0\nAGG_GET 0\nHM_HAS\nPOP\nPUSH_I64 0\nRET\n.end\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n'}
def run(label,argv):
 t=time.monotonic();done=subprocess.run(list(map(str,argv)),cwd=out,capture_output=True,timeout=60,env={'PATH':'/usr/bin:/bin','HOME':'/home/jkh','LC_ALL':'C','TMPDIR':str(out)});(out/(label+'.stdout')).write_bytes(done.stdout);(out/(label+'.stderr')).write_bytes(done.stderr);rows.append({'label':label,'argv':list(map(str,argv)),'exit_code':done.returncode,'seconds':time.monotonic()-t,'limit':60});return done.returncode
for name,text in fixtures.items():
 src=out/(name+'.nasm');module=out/(name+'.nvm');src.write_text(text);assert run(name+'-assemble',[r/'nanoisa','asm',src,'-o',module])==0;codes=[];outputs=[]
 for role,tool in [('baseline',r/'nvm2c'),('candidate',r/'candidate/nvm2c')]:
  dest=out/(name+'-'+role+'.c');dest.write_text('I retain prior output.\n');code=run(name+'-'+role,[tool,module,'-o',dest]);codes.append(code);outputs.append(dest.read_bytes())
 assert (codes[0]==0)==(codes[1]==0) and outputs[0]==outputs[1]
 cases.append({'case':name,'module_sha256':sha(module),'baseline_exit':codes[0],'candidate_exit':codes[1],'output_byte_equal':True,'prior_output_preserved_if_refused':codes[0]==0 or outputs[0]==b'I retain prior output.\n'})
(q/'unknown-result.json').write_text(json.dumps({'commands':rows,'cases':cases,'qualification':False,'paths_executed':False},indent=2)+'\n');print(json.dumps(cases,indent=2))
