"""I check recipe operands with echo-only GNU Make and a Make3.81 source boundary."""
import argparse,hashlib,json,re,shlex,subprocess,tempfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();make=Path('Makefile.gnu').read_text();addon=make.split('# I compare actual receiver reads with counters absent and in separate observers.')[1]
production,=re.findall(r'^\$\(OBJ_DIR\)/eval.o: CFLAGS \+= (.+)$',make,re.M)
fixture,=re.findall(r'^PREBOUND_FIXTURE_FLAGS = (.+)$',addon,re.M)
assert production==fixture=='-ffp-contract=off -fno-fast-math'
assert not re.search(r'\bprivate\b',addon)
assert not re.search(r':\s*(?:override\s+)?CFLAGS\s*[:+?]?=',addon)
recipes=re.findall(r'^\$\(OBJ_DIR\)/(test_prebound_record_\w+):[^\n]*\n\t([^\n]+)',addon,re.M);assert len(recipes)==5 and len({name for name,_ in recipes})==5
assert all(recipe.startswith('$(CC) $(CFLAGS) $(PREBOUND_FIXTURE_FLAGS) -UNDEBUG ') for _,recipe in recipes)
assert 'override CFLAGS += $(LIBFFI_CFLAGS)' in make and '$(OBJ_DIR)/%.o: override CFLAGS += $(DEPFLAGS)' in make
rows=[]
with tempfile.TemporaryDirectory(prefix='prebound-make-flags-',dir=a.out.parent) as d:
 root=Path(d);path=root/'Makefile'
 text='CC = echo\nCFLAGS = -O3\nLIBFFI_CFLAGS = -Iffi\noverride CFLAGS += $(LIBFFI_CFLAGS)\nDEPFLAGS = -MMD -MP\nobj/%.o: override CFLAGS += $(DEPFLAGS)\nobj/eval.o: CFLAGS += '+production+'\nPREBOUND_FIXTURE_FLAGS = '+fixture+'\nobj/eval.o: common.o\n\t$(CC) $(CFLAGS) -c src/eval.c -o $@\ncommon.o:\n\t@echo COMMON $(CFLAGS)\n'
 for name,recipe in recipes:text+=name+': common.o\n\t'+recipe+'\n'
 path.write_text(text)
 for override in [[],['CFLAGS=-O1 -fsanitize=address,undefined']]:
  values={}
  for target in ['obj/eval.o',*[name for name,_ in recipes]]:
   argv=['make','-n','-rR','-f',str(path),target,*override];done=subprocess.run(argv,cwd=root,capture_output=True,text=True,timeout=15,check=True)
   lines=done.stdout.splitlines();assert len(lines)==2 and lines[0].startswith('echo COMMON ');values[target]=lines
  prod=shlex.split(values['obj/eval.o'][-1]);expected=[v for v in prod[1:prod.index('-c')] if v not in ['-MMD','-MP']]
  for name,_ in recipes:
   tokens=shlex.split(values[name][-1]);actual=[v for v in tokens[1:tokens.index('-o')] if v not in ['-UNDEBUG','-DNANO_INTERPRETER','-DNANO_PREBOUND_DIAGNOSTIC']]
   assert actual==expected and '-ffp-contract=off' in actual and '-fno-fast-math' in actual
   assert values[name][0]==('echo COMMON -O1 -fsanitize=address,undefined -Iffi' if override else 'echo COMMON -O3 -Iffi')
  rows.append(dict(command_line_override=bool(override),production=values['obj/eval.o'],fixtures={name:values[name] for name,_ in recipes},matching_translation_flags=True,fixture_prerequisite_flags_unchanged=True))
report=dict(controls=rows,fixture_flag_comparisons=10,makefile_sha256=hashlib.sha256(Path('Makefile.gnu').read_bytes()).hexdigest(),gnu_make_381_boundary='I use a plain variable and recipe expansion only; no private or target-specific CFLAGS assignment appears in the added block. I do not claim local Make3.81 execution.',native_product_execution=False,product_make_invoked=False)
a.out.write_text(json.dumps(report,indent=2)+'\n');print('Ten default/strict recipe flag comparisons pass; no product Make invocation')
