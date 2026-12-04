"""I check source boundaries and syntax without building or executing my product."""
import argparse,ast,hashlib,json,subprocess
from pathlib import Path
import yaml
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path.cwd());p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=a.repo.resolve()
BASE='92311175f86b78a3c20f1a53af992f15e09556fb'
git=lambda path:subprocess.check_output(['git','show',BASE+':'+path],cwd=r)
old=git('src/eval.c').decode();new=(r/'src/eval.c').read_text()
start=new.index('\n#ifndef NANO_DISABLE_PREBOUND_RECORD_READ\n#define NANO_PREBOUND_RECORD_READ')
end=new.index('\n#endif\n',new.index('    return value;',start))+len('\n#endif\n')
recovered=new[:start]+new[end:]
selection='''            Value obj;
#ifndef NANO_DISABLE_PREBOUND_RECORD_READ
            if (live_record && !env_carrier_scopes_enabled(env) && !g_carrier_environment &&
                strcmp(receiver->as.identifier, "array_push") != 0)
                obj = eval_prebound_record_receiver(receiver, env, binding);
            else
#endif
                obj = eval_expression(expr->as.field_access.object, env);'''
assert recovered.count(selection)==1
recovered=recovered.replace(selection,'            Value obj = eval_expression(expr->as.field_access.object, env);')
assert recovered==old
make=(r/'Makefile.gnu').read_bytes();assert make.startswith(git('Makefile.gnu')+b'\n')
for path in ['src/env.c','src/nanolang.h','src/module_builder.c']:assert (r/path).read_bytes()==git(path)
old_index=git('tests/test_env_symbol_index.c');new_index=(r/'tests/test_env_symbol_index.c').read_bytes()
old_release=b'    env_release_array(&reclaim, array.as.array_val);\n    free(reclaim.freed);'
new_release=b'    env_release_array(&reclaim, array.as.array_val);\n    free(reclaim.pending);\n    free(reclaim.freed);'
assert old_index.count(old_release)==1 and new_index==old_index.replace(old_release,new_release)
old_workflow=subprocess.check_output(['git','show','37511bf203d5fafde4c3c85f7defccea054c0d4e:.github/workflows/prebound-record-read.yml'],cwd=r)
workflow_bytes=(r/'.github/workflows/prebound-record-read.yml').read_bytes();trigger=b'      - tests/test_env_symbol_index.c\n';assert workflow_bytes.count(trigger)==1 and workflow_bytes.replace(trigger,b'')==old_workflow
for path in ['scripts/ci_prebound_record_read.py','scripts/capture_private_value_shell.py']:ast.parse((r/path).read_text())
workflow=yaml.safe_load((r/'.github/workflows/prebound-record-read.yml').read_text());matrix=workflow['jobs']['names']['strategy']['matrix']['include']
assert {(x['os'],x['compiler'],x['profile']) for x in matrix}=={('ubuntu-latest',c,f) for c in ['gcc','clang'] for f in ['normal','san']}|{('xcode-27','cc','normal'),('xcode-27','llvm','san')}
shells=0
for step in workflow['jobs']['names']['steps']:
 if 'run' in step:subprocess.run(['bash','-n'],input=step['run'].encode(),check=True);shells+=1
product=(r/'tests/test_prebound_record_product.c').read_text();assert '../src/eval.c' not in product
assert not __import__('re').search(r'\bprivate\b',make.decode().split('# I compare actual receiver reads with counters absent and in separate observers.')[1])
assert '$(CC) $(CFLAGS) $(PREBOUND_FIXTURE_FLAGS) -UNDEBUG -o $@ $< $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)' in make.decode()
paths=['tests/test_env_symbol_index.c','src/eval.c','src/env.c','src/nanolang.h','src/module_builder.c','Makefile.gnu','tests/test_prebound_record_read.c','tests/test_prebound_record_product.c','scripts/ci_prebound_record_read.py','.github/workflows/prebound-record-read.yml']
report=dict(base=BASE,original_eval_recovered_exactly=True,original_make_prefix_preserved=True,original_symbol_index_fixture_recovered_after_only_pending_free=True,workflow_only_adds_symbol_index_path=True,env_header_puck_module_unchanged=True,python_ast_valid=True,workflow_profiles=len(matrix),shell_blocks_parsed=shells,semantic_fixture_links_production_object=True,sha256={x:hashlib.sha256((r/x).read_bytes()).hexdigest() for x in paths},native_product_execution=False,original_shadow_seconds=10,original_factory_seconds=300)
a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='sha256'}))
