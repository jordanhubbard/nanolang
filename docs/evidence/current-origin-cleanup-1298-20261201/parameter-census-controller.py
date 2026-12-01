from pathlib import Path
import os,json,subprocess,shlex,time,hashlib,shutil
B=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp');P=B/'origin-clear-phases-corrected-1298-20261201';Q=B/'origin-parameter-census-1298-20261201';Q.mkdir();R=Q/'source';R.mkdir();N=B/'fresh-call-record-origin-1298-20261201/fresh-normal';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();save=lambda n,v:(Q/n).write_text(json.dumps(v,indent=2)+'\n')
for p in (P/'source').iterdir():
 if p.name in ['src','bin','obj']:continue
 (R/p.name).symlink_to(p,target_is_directory=p.is_dir())
(R/'src').mkdir();(R/'bin').mkdir()
for p in (P/'source/src').iterdir():
 t=R/'src'/p.name
 if p.name in ['env.c','main.c','eval.c']:shutil.copyfile(p,t)
 else:t.symlink_to(p,target_is_directory=p.is_dir())
for p in (P/'source/bin').glob('*.so'):shutil.copyfile(p,R/'bin'/p.name)
original={n:sha(R/n) for n in ['src/eval.c','src/env.c','src/main.c']}
def replace(s,a,b):assert s.count(a)==1,a;return s.replace(a,b)
p=R/'src/env.c';s=p.read_text();s+='\nsize_t origin_parameter_journal_size(Environment *env) { return env && env->value_journal ? env->value_journal->count : 0; }\n';p.write_text(s)
p=R/'src/eval.c';s=p.read_text();marker='static Value eval_evaluated_call(ASTNode *node, Environment *env, const char *name,';assert s.count(marker)==1
hooks='''/* I count only parameter-site journal growth in this private observer. */
extern size_t origin_parameter_journal_size(Environment *env);
static struct { size_t calls, added; } origin_parameter_counts[8];
void origin_print_parameter_counts(void) {
 const char *names[]={"literal","snapshot-call","other-call","identifier","field","other","borrowed","async-fallback"};
 for(int i=0;i<8;++i) fprintf(stderr,"{\\"event\\":\\"parameter-journal-census\\",\\"class\\":\\"%s\\",\\"calls\\":%zu,\\"added_entries\\":%zu}\\n",names[i],origin_parameter_counts[i].calls,origin_parameter_counts[i].added);
}
''';s=replace(s,marker,hooks+'\n'+marker);s=replace(s,'EvalCallName call_name, Value *args, bool *record_snapshot) {','EvalCallName call_name, Value *args, bool *record_snapshot, const unsigned char *argument_origins) {')
a='        eval_define_runtime_var(env, func->params[i].name, func->params[i].type, false, param_value);\n        /* I retire a fresh literal only after this binding copied its fields. */';b='''        int origin_class = -1;
        size_t origin_before = 0;
        if (param_value.type == VAL_STRUCT && param_value.as.struct_val) {
            ASTNode *site = node->as.call.args[i];
            origin_class = func->is_async ? 7 :
                (func->params[i].type == TYPE_BORROW_SHARED || func->params[i].type == TYPE_BORROW_MUT) ? 6 :
                site && site->type == AST_STRUCT_LITERAL ? 0 :
                site && site->type == AST_CALL ? ((argument_origins[i] & 2) ? 1 : 2) :
                site && site->type == AST_IDENTIFIER ? 3 :
                site && site->type == AST_FIELD_ACCESS ? 4 : 5;
            origin_before = origin_parameter_journal_size(env);
        }
        eval_define_runtime_var(env, func->params[i].name, func->params[i].type, false, param_value);
        if (origin_class >= 0) {
            size_t origin_after = origin_parameter_journal_size(env);
            if (origin_after < origin_before) abort();
            origin_parameter_counts[origin_class].calls++;
            origin_parameter_counts[origin_class].added += origin_after - origin_before;
        }
        /* I retire a fresh literal only after this binding copied its fields. */''';s=replace(s,a,b)
a='        args[i] = eval_expression(node->as.call.args[i], env);\n        origins[i] = args[i].type == VAL_STRING && args[i].as.string_val == g_owned_string_result;';b='''        bool argument_snapshot = false;
        args[i] = eval_expression_with_record_origin(node->as.call.args[i], env, &argument_snapshot);
        origins[i] = (args[i].type == VAL_STRING && args[i].as.string_val == g_owned_string_result ? 1 : 0) |
            (argument_snapshot ? 2 : 0);''';s=replace(s,a,b);s=replace(s,'eval_evaluated_call(node, env, name, call_name, args, record_snapshot);','eval_evaluated_call(node, env, name, call_name, args, record_snapshot, origins);');p.write_text(s)
p=R/'src/main.c';s=p.read_text();s=replace(s,'            if (observe) origin_observe_clear(env);','            if (observe) {\n                extern void origin_print_parameter_counts(void);\n                origin_print_parameter_counts();\n                origin_observe_clear(env);\n            }');p.write_text(s);save('source-proof.json',{'base_revision':'1a1a03fd7c414ed6cc14e01560a94170d8b3bec5','base_observer':str(P),'before':original,'derived':{n:sha(R/n) for n in original},'parameter_binding_copy_call_unchanged':(R/'src/eval.c').read_text().count('eval_define_runtime_var(env, func->params[i].name, func->params[i].type, false, param_value);') == (P/'source/src/eval.c').read_text().count('eval_define_runtime_var(env, func->params[i].name, func->params[i].type, false, param_value);'),'policy':'I count struct parameter sites and changes to journal vector count. I perform no copy elision, no early retirement and no per-entry output. Reused journal slots may undercount constructor events.','qualification':False})
commands=[]
for n in ['env','main','eval']:
 line=next(l for l in (N/'stdout').read_text().splitlines() if l.startswith('/usr/bin/cc ') and f' -c src/{n}.c -o obj/{n}.o' in l);cmd=shlex.split(line);cmd[cmd.index('-o')+1]=str(Q/(n+'.o'));start=time.monotonic()
 with (Q/(n+'.compile.stdout')).open('wb') as so,(Q/(n+'.compile.stderr')).open('wb') as se:run=subprocess.run(cmd,cwd=R,stdout=so,stderr=se,timeout=90)
 commands.append({'command':cmd,'exit_code':run.returncode,'seconds':time.monotonic()-start});save('build.json',commands);assert run.returncode==0
cmd=shlex.split((P/'link-command.txt').read_text())
for i,arg in enumerate(cmd):
 if arg=='bin/nanoc_c':cmd[i]=str(R/arg)
 elif arg in ['obj/env.o','obj/main.o','obj/eval.o']:cmd[i]=str(Q/(Path(arg).stem+'.o'))
 elif arg.endswith(('.o','.a')):cmd[i]=str(N/arg)
deps={p:sha(Path(p)) for p in cmd if p.endswith(('.o','.a'))};save('link-inputs.json',deps)
with (Q/'link.stdout').open('wb') as so,(Q/'link.stderr').open('wb') as se:run=subprocess.run(cmd,cwd=R,stdout=so,stderr=se,timeout=90)
commands.append({'command':cmd,'exit_code':run.returncode});save('build.json',commands);assert run.returncode==0
(Q/'tmp').mkdir();(Q/'cache').mkdir();runner=(P/'observe.py').read_text().replace(str(P),str(Q)).replace('two derived objects','three derived objects');(Q/'observe.py').write_text(runner);(Q/'observe.mk').write_text('.PHONY: __origin_parameter_census\n__origin_parameter_census:\n\t@/usr/bin/python3 '+str(Q/'observe.py')+'\n');env=dict(os.environ,TMPDIR=str(Q/'tmp'),NANO_BUILD_CACHE=str(Q/'cache'),NANO_SHADOW_TIMEOUT_SECONDS='60',NANO_SHADOW_PHASE_TRACE='1');env.pop('NANO_SHADOW_TRACE',None)
run=subprocess.run(['make','-f','Makefile.gnu','-f',str(Q/'observe.mk'),'-j1','CC=/usr/bin/cc','__origin_parameter_census'],cwd=R,env=env,timeout=330);assert run.returncode==0
assert all(sha(Path(p))==h for p,h in deps.items());proof=json.loads((Q/'source-proof.json').read_text());assert all(sha(R/n)==h for n,h in proof['derived'].items());save('terminal-guards.json',{'link_inputs_unchanged':True,'derived_source_unchanged':True})
