from pathlib import Path
import os,json,subprocess,hashlib,time
w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');q=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-call-record-origin-1298-20261201');root=q/'fresh-san';root.mkdir(exist_ok=True)
for name in ['obj','bin','lib','.test_output']:
 t=root/name;t.mkdir(exist_ok=True);p=w/name;assert p.is_symlink() and p.resolve()==q/'fresh-normal'/name;p.unlink();p.symlink_to(t,target_is_directory=True)
for n in ['tmp','cache']:(root/n).mkdir(exist_ok=True)
env=dict(os.environ);env['TMPDIR']=str(root/'tmp');env['NANO_BUILD_CACHE']=str(root/'cache')
for n in ['CFLAGS','LDFLAGS','ASAN_OPTIONS','UBSAN_OPTIONS']:env.pop(n,None)
ns=subprocess.check_output(['git','ls-files','-z'],cwd=w).decode().split('\0');ns += ['src/eval/evaluated_binding.h','tests/test_eval_record_call_origins.c'];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();before={n:sha(w/n) for n in set(ns) if n and not n.startswith('docs/evidence/') and (w/n).is_file()};(root/'source-before.json').write_text(json.dumps(before,indent=2)+'\n')
targets=['test-parser','test-parser-spread-ownership','test-eval-record-binding-ownership','test-env-shared-values','test-eval-cross-environment-lifetime','test-eval-result-lifetime','test-eval-value-journal','test-eval-hashmap-ownership','stage1','test-shadow-array-ownership','test-eval-public-temporary-arrays','test-eval-scalar-projection-ownership','test-eval-carrier-string-scopes','test-eval-effect-metadata-ownership','test-eval','test-journal-resource-storage','test-eval-fresh-record-returns','test-eval-record-call-origins','test-eval-carrier-active-roots','test-eval-string-reference-mode','test-eval-legacy-record-lists','test-record-list-iteration','test-eval-enum-list-values','test-eval-carrier-collection-scratch','test-eval-carrier-root-selection','test-eval-carrier-field-walk','test-eval-carrier-pressure','test-eval-carrier-native-bytes','test-eval-tuple-vector-guards','test-eval-legacy-list-free']
env['ASAN_OPTIONS']='detect_leaks=1'
cmd=['make','-f','Makefile.gnu','-j2','CC=/usr/bin/cc','CFLAGS=-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer','LDFLAGS=-fsanitize=address,undefined -lm -lcrypto']+targets;start=time.monotonic()
with (root/'stdout').open('wb') as so,(root/'stderr').open('wb') as se:r=subprocess.run(cmd,cwd=w,env=env,stdout=so,stderr=se,timeout=600)
after={n:sha(w/n) for n in before};(root/'source-after.json').write_text(json.dumps(after,indent=2)+'\n');assert before==after
(root/'result.json').write_text(json.dumps({'command':cmd,'exit_code':r.returncode,'elapsed_seconds':time.monotonic()-start,'fresh_all_dependencies':True,'source_before_after_equal':True,'profile':'san'},indent=2)+'\n');print('Fresh strictSAN components',r.returncode,flush=True);assert r.returncode==0
