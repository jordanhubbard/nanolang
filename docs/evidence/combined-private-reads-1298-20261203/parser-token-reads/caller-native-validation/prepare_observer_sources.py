"""I prepare exact diagnostic source copies; I never compile or execute them."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
if not __debug__: raise RuntimeError("I refuse optimized observer admission.")
PRODUCT='9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3'
PINS={'src/typechecker.c':'cc41255f4174113980f661c243563e520693122d53ac4fc6a260109c00dcc5ef','src/main.c':'b8591f236f4b1a5ebb8d43446a9ec22176bd586df9b2d8f297f02e040d32a760'}
PATCHES={
 'src/typechecker.c':[
  ('            Symbol *sym = env_get_var_visible_at(env, expr->as.identifier, expr->line, expr->column);\n            expr->checked_global', '            Symbol *sym = env_get_var_visible_at(env, expr->as.identifier, expr->line, expr->column);\n            nq_identifier(expr, env, sym);\n            expr->checked_global'),
  ('                    }\n                    return sdef->field_types[i];\n                }\n            }\n\n            /* Field not found */','                    }\n                    nq_field(expr, env, struct_name, sdef, i);\n                    return sdef->field_types[i];\n                }\n            }\n\n            /* Field not found */')],
 'src/main.c':[
  ('    if (opts->verbose) printf("✓ Type checking complete\\n");','    nq_complete();\n    if (opts->verbose) printf("✓ Type checking complete\\n");')]
}
def sha(raw):return hashlib.sha256(raw).hexdigest()
def prepare(originals):
 result={};report={}
 for path,pin in PINS.items():
  before=originals[path];assert sha(before)==pin,('I refuse a source hash.',path)
  text=before.decode();patches=PATCHES[path]
  for old,new in patches:
   assert text.count(old)==1,('I refuse a nonunique observer hook anchor.',path,old)
   text=text.replace(old,new,1)
  after=text.encode();restored=text
  for old,new in reversed(patches):
   assert restored.count(new)==1;restored=restored.replace(new,old,1)
  assert restored.encode()==before
  if path.endswith('typechecker.c'):
   assert after.count(b'Type check_expression(ASTNode *expr, Environment *env) {')==1
   start=text.index('static Type check_expression_impl(ASTNode *expr, Environment *env) {');stop=text.index('static bool global_union_value_matches(',start)
   assert start<text.index('nq_identifier(expr, env, sym);')<stop
   field_case=text.index('        case AST_FIELD_ACCESS: {',start)
   assert field_case<text.index('nq_field(expr, env, struct_name, sdef, i);')<stop
   assert after.count(b'nq_identifier(expr, env, sym);')==after.count(b'nq_field(expr, env, struct_name, sdef, i);')==1
  else:
   marker=after.index(b'nq_complete();');assert after.index(b'if (!typecheck_success)')<marker<after.index(b'if (opts->pgo_profile)')
  result[path]=after;report[path]=dict(before_sha256=sha(before),after_sha256=sha(after),insertions=len(patches),exact_inverse=True)
 return result,report

def check_plain_link(objects,flags,symbols,coverage_files):
 assert isinstance(objects,list) and objects and all(isinstance(v,str) and v for v in objects)
 assert isinstance(flags,list) and all(isinstance(v,str) and v and not any(c.isspace() for c in v) for v in flags), "I refuse unparsed original link flags."
 assert objects.count('obj/main.o')==objects.count('obj/typechecker.o')==1
 assert len(objects)==len(set(objects)), 'I refuse duplicate original link inputs.'
 tails=['lib/libnano_socket_runtime.a','lib/libnano_services_runtime.a','lib/libnano_websocket_runtime.a']
 assert all(objects.count(v)==1 for v in tails)
 assert [objects.index(v) for v in tails]==sorted(objects.index(v) for v in tails)
 assert all(not any(v in item for v in ['sanitize','coverage','profile','gcov','clang_rt']) and item not in ['-p','-pg'] for item in flags), 'I refuse instrumented original link flags.'
 assert isinstance(symbols,list) and all(isinstance(name,str) and name for name in symbols)
 assert all(not any(token in name for token in ['__asan','__ubsan','__tsan','__msan','__gcov','__llvm_profile']) for name in symbols), 'I refuse instrumented original objects.'
 assert not coverage_files, 'I refuse coverage side products.'
 answer=[{'obj/main.o':'observed_main.o','obj/typechecker.o':'observed_typechecker.o'}.get(v,v) for v in objects]+['observer_log.o']
 assert len(answer)==len(objects)+1
 assert [(a,b) for a,b in zip(objects,answer) if a!=b]==[(v,{'obj/main.o':'observed_main.o','obj/typechecker.o':'observed_typechecker.o'}[v]) for v in objects if v in ['obj/main.o','obj/typechecker.o']]
 return answer

def observer_compile_flags(original,header,unit):
 assert isinstance(original,list) and all(isinstance(v,str) for v in original)
 header=Path(header);assert header.is_absolute() and header.name=='observer_log.h'
 if unit in ['observed_main','observed_typechecker']:delta=['-include',str(header)]
 elif unit=='observer_log':delta=['-I'+str(header.parent)]
 elif unit=='observer_main':delta=[]
 else:raise AssertionError('I refuse an unknown observer translation unit.')
 return list(original)+delta

def main():
 ap=argparse.ArgumentParser(allow_abbrev=False);ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
 assert not args.out.exists() and not args.out.is_symlink()
 originals={path:subprocess.check_output(['git','show',PRODUCT+':'+path],cwd=args.repo) for path in PINS};prepared,report=prepare(originals)
 args.out.mkdir()
 for path,raw in prepared.items():(args.out/('observed_'+Path(path).name)).write_bytes(raw)
 (args.out/'source-copy-receipt.json').write_text(json.dumps(dict(product=PRODUCT,files=report,source_recovery=True,product_sources_written=False,native_execution=False),indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
