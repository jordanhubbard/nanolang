from pathlib import Path
import json,hashlib,subprocess,os,signal,resource,time
q=Path(__file__).resolve().parent;r=q.parent/'current-symbol-prefix-refusal-1263-20261201';out=q/'runtime-controls';out.mkdir(exist_ok=False);rows=[];cases=[];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();resource.setrlimit(resource.RLIMIT_CORE,(0,0))
images={str(p):sha(p) for p in [q/'nano_vm',r/'nanoisa',r/'nvm2c',r/'candidate/nvm2c']}
def save():
 (q/'runtime-result.json').write_text(json.dumps({'commands':rows,'cases':cases,'images_before':images,'images_unchanged':all(sha(Path(n))==h for n,h in images.items()),'qualification':False,'full_original_corpus':False},indent=2)+'\n')
def run(label,argv,expected=None):
 t=time.monotonic();p=subprocess.Popen(list(map(str,argv)),cwd=out,env={'PATH':'/usr/bin:/bin','HOME':'/home/jkh','LC_ALL':'C','TMPDIR':str(out),'ASAN_OPTIONS':'detect_leaks=1:abort_on_error=1','UBSAN_OPTIONS':'halt_on_error=1'},stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True);timeout=False
 try:stdout,stderr=p.communicate(timeout=60)
 except subprocess.TimeoutExpired:
  timeout=True;os.killpg(p.pid,signal.SIGKILL);stdout,stderr=p.communicate(timeout=5)
 (out/(label+'.stdout')).write_bytes(stdout);(out/(label+'.stderr')).write_bytes(stderr);rows.append({'label':label,'argv':list(map(str,argv)),'exit_code':p.returncode,'timeout':timeout,'seconds':time.monotonic()-t,'limit':60});save();assert not timeout
 if expected is not None:assert p.returncode==expected,(label,p.returncode,stderr.decode(errors='replace')[-1000:])
 return p.returncode,stdout,stderr
header='.entry main\n.string key "key"\n'
for tag in (1,5):
 key='PUSH_I64 73\n' if tag==1 else 'PUSH_STR key\n'
 for missing in (0,1):
  for operation in ('SET','GET','HAS','DELETE'):
   name=f'key-{tag}-missing-{missing}-{operation.lower()}'
   body=f'HM_NEW {tag} 1\nSTORE_LOCAL 0\nLOAD_LOCAL 0\n'+key+'PUSH_I64 7\nHM_SET\nPOP\nLOAD_LOCAL 0\n'+key+f'ARR_LITERAL {tag} 1\nPUSH_I64 {missing}\nARR_GET\n'
   if operation=='SET':body+='PUSH_I64 9\nHM_SET\nPOP\n'
   elif operation=='GET':body+='HM_GET\n'+('TYPE_CHECK 0\nASSERT\n' if missing else 'PUSH_I64 7\nEQ\nASSERT\n')
   elif operation=='HAS':body+='HM_HAS\nPUSH_BOOL '+('0' if missing else '1')+'\nEQ\nASSERT\n'
   else:body+='HM_DELETE\nPOP\nLOAD_LOCAL 0\nHM_LEN\nPUSH_I64 '+('1' if missing else '0')+'\nEQ\nASSERT\n'
   body+='PUSH_I64 0\nRET\n';src=out/(name+'.nasm');module=out/(name+'.nvm');src.write_text(header+'.function main 0 1 0 int 1\n'+body+'.end\n');run(name+'-assemble',[r/'nanoisa','asm',src,'-o',module],0);run(name+'-verify',[q/'nano_vm','--verify-only',module],0)
   vm_code,_,vm_err=run(name+'-vm',[q/'nano_vm',module]);assert vm_code>=0
   translations=[]
   for role,tool in [('baseline',r/'nvm2c'),('candidate',r/'candidate/nvm2c')]:
    dest=out/(name+'-'+role+'.c');run(name+'-'+role+'-translate',[tool,module,'-o',dest],0);translations.append(dest)
   assert translations[0].read_bytes()==translations[1].read_bytes()
   binary=out/(name+'-native');run(name+'-native-build',['/usr/bin/cc','-std=c11','-O1','-g','-Wall','-Wextra','-Werror','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer',translations[1],'-o',binary,'-lm'],0)
   native_code,_,native_err=run(name+'-native',[binary]);assert b'ERROR: AddressSanitizer' not in native_err and b'runtime error:' not in native_err
   if not missing:assert vm_code==native_code==0
   else:assert native_code==-signal.SIGABRT and (b'nvalue_require_int' in native_err or b'nvalue_require_string' in native_err)
   cases.append({'case':name,'key_tag':tag,'missing':bool(missing),'operation':operation,'module_sha256':sha(module),'c_sha256':sha(translations[0]),'generated_c_byte_equal':True,'vm_exit':vm_code,'native_exit':native_code,'same_acceptance':(vm_code==0)==(native_code==0),'no_asan_ubsan_report':True});save()
for tag in (1,5):
 for value in (1,5):
  name=f'pair-{tag}-{value}';module=r/'scalar-controls'/(name+'.nvm');source=r/'scalar-controls'/(name+'-candidate.c');run(name+'-verify',[q/'nano_vm','--verify-only',module],0);run(name+'-vm',[q/'nano_vm',module],0);binary=out/(name+'-native');run(name+'-native-build',['/usr/bin/cc','-std=c11','-O1','-g','-Wall','-Wextra','-Werror','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer',source,'-o',binary,'-lm'],0);run(name+'-native',[binary],0);cases.append({'case':name,'static_key_value_pair':True,'vm_exit':0,'native_exit':0,'same_acceptance':True});save()
assert all(sha(Path(n))==h for n,h in images.items());save();print(json.dumps(cases,indent=2))
