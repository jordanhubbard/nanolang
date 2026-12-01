from pathlib import Path
import subprocess,hashlib,json,time,os,signal,resource,re
q=Path(__file__).resolve().parent;r=q.parent/'current-symbol-prefix-refusal-1263-20261201';out=q/'static-field-controls-final';out.mkdir(exist_ok=False);rows=[];cases=[];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();resource.setrlimit(resource.RLIMIT_CORE,(0,0))
def save():
 (q/'static-field-final-result.json').write_text(json.dumps({'commands':rows,'cases':cases,'qualification':False,'full_original_corpus':False},indent=2)+'\n')
def run(label,argv,expected=None):
 t=time.monotonic();p=subprocess.Popen(list(map(str,argv)),cwd=out,env={'PATH':'/usr/bin:/bin','HOME':'/home/jkh','LC_ALL':'C','TMPDIR':str(out),'ASAN_OPTIONS':'detect_leaks=1:abort_on_error=1','UBSAN_OPTIONS':'halt_on_error=1'},stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True);timeout=False
 try:stdout,stderr=p.communicate(timeout=60)
 except subprocess.TimeoutExpired:
  timeout=True;os.killpg(p.pid,signal.SIGKILL);stdout,stderr=p.communicate(timeout=5)
 (out/(label+'.stdout')).write_bytes(stdout);(out/(label+'.stderr')).write_bytes(stderr);rows.append({'label':label,'argv':list(map(str,argv)),'exit_code':p.returncode,'timeout':timeout,'seconds':time.monotonic()-t,'limit':60});save();assert not timeout
 if expected is not None:assert p.returncode==expected,(label,p.returncode,stderr.decode(errors='replace')[-1200:])
 return p.returncode,stderr
for tag in [1,5]:
 name=f'field-{tag}';key='PUSH_I64 73\n' if tag==1 else 'PUSH_STR key\n';assembly=out/(name+'.nasm');module=out/(name+'.nvm')
 assembly.write_text('.types 1 0 0\n.entry main\n.string key "key"\n.function usekey 1 1 0 int 1\n'+f'HM_NEW {tag} 1\nLOAD_LOCAL 0\nAGG_GET 0\nPUSH_I64 7\nHM_SET\nLOAD_LOCAL 0\nAGG_GET 0\nHM_GET\nPUSH_I64 7\nEQ\nASSERT\nPUSH_I64 0\nRET\n.end\n.function main 0 0 0 int 1\n'+key+'AGG_PACK 0 0 0 1\nCALL usekey\nRET\n.end\n')
 run(name+'-asm',[r/'nanoisa','asm',assembly,'-o',module],0);run(name+'-verify',[q/'nano_vm','--verify-only',module],0);run(name+'-vm',[q/'nano_vm',module],0)
 outputs=[]
 for role,tool in [('baseline',r/'nvm2c'),('candidate',r/'candidate/nvm2c')]:
  source=out/(name+'-'+role+'.c');run(name+'-'+role+'-translate',[tool,module,'-o',source],0);outputs.append(source)
 assert outputs[0].read_bytes()==outputs[1].read_bytes();text=outputs[1].read_text();signature=re.search(r'^static int64_t nl_usekey\([^\n]+\) \{',text,re.M);assert signature and 'const nrec_t *' in signature[0]
 driver=out/(name+'-guard.c');driver.write_text('static int retained_entry(int,char **) __attribute__((unused));\n#define main retained_entry\n#include "'+outputs[1].name+'"\n#undef main\n#include <assert.h>\nint main(int argc,char **argv){\n assert(argc==2); nrec_t key={0}; key.n=1; key.k[0]='+('0' if tag==1 else '1')+'; key.f[0]=73; key.s[0]="key"; int refused=0;\n if(!strcmp(argv[1],"boxed")){key.k[0]=8; key.vk[0]='+str(tag)+';}\n else if(!strcmp(argv[1],"absent")){key.k[0]=8; key.vk[0]=0;key.s[0]=NULL;refused=1;}\n else if(!strcmp(argv[1],"wrong")){key.k[0]=8;key.vk[0]='+('5' if tag==1 else '1')+';refused=1;}\n else assert(!strcmp(argv[1],"direct"));\n assert(nl_usekey(&key)==0); if(refused)return 65; nrec_release_snapshots();nmap_release_owned();nrarr_release_owned();nsarr_release_owned();narr_release_owned();nstr_release_owned();return 0;\n}\n')
 cleanup_names=['nrec_release_snapshots','nmap_release_owned','nrarr_release_owned','nsarr_release_owned','narr_release_owned','nstr_release_owned']
 driver_text=driver.read_text()
 for cleanup in cleanup_names:
  if not re.search(r'\bstatic[^\n]*\b'+cleanup+r'\(',text):driver_text=driver_text.replace(cleanup+'();','')
 signature_args=re.search(r'^int main\(([^)]*)\)',text,re.M).group(1)
 driver_text=driver_text.replace('static int retained_entry(int,char **)', 'static int retained_entry('+signature_args+')')
 driver.write_text(driver_text)
 binary=out/(name+'-guard');run(name+'-guard-build',['/usr/bin/cc','-std=c11','-O1','-g','-Wall','-Wextra','-Werror','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer',driver,'-o',binary,'-lm'],0)
 states=[]
 for state in ['direct','boxed','absent','wrong']:
  expected=-signal.SIGABRT if state in ['absent','wrong'] else 0;code,stderr=run(name+'-'+state,[binary,state],expected);assert b'ERROR: AddressSanitizer' not in stderr and b'runtime error:' not in stderr
  if expected:assert b'nl_usekey' in stderr
  states.append({'case':state,'exit_code':code,'no_asan_ubsan_report':True})
 cases.append({'case':name,'module_sha256':sha(module),'generated_c_byte_equal':True,'c_sha256':sha(outputs[1]),'vm_positive_passed':True,'guarded_static_field_states':states,'guard_harness_calls_original_emitted_function':True,'invalid_harness_states_are_not_vm_inputs':True});save()
print(json.dumps(cases,indent=2))
