from pathlib import Path
import importlib.util,sys,json,subprocess,re,hashlib
state=Path(__file__).resolve().parent;sys.path.insert(0,str(state));import parser_query_binding_gate as gate
repo=Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204');source=subprocess.check_output(['git','show','0f6dd5c800aae08255eb2723ff558d79ebb0ed82:src_nano/parser.nano'],cwd=repo).decode();proof=json.loads((state/'parser-query-binding-proof.json').read_bytes());imports=proof['import_scope'];rows=[]
def analyze(s,**kw):
 assert not any(t.kind=='char' for t in gate.lex(s)),'I refuse char literals outside this first-scanner subset.'
 return gate.analyze(s,kw.get('foreign_types',imports['types']),kw.get('foreign_aliases',imports['aliases']),kw.get('foreign_names',imports['names']))
def control(label,s,*,refuse=False,sites=None,reason=None,**kw):
 try:r=analyze(s,**kw)
 except AssertionError as e:
  assert refuse,(label,str(e));rows.append(dict(case=label,expected_refusal=True,refusal=str(e),passed=True));return
 assert not refuse,label
 if sites is not None:assert len(r['sites'])==sites,(label,len(r['sites']),sites)
 if reason:assert sum(t['reason']==reason for t in r['residual'])==sum(t['reason']==reason for t in proof['residual'])+1,label
 rows.append(dict(case=label,expected_refusal=False,eligible=len(r['sites']),passed=True))
selected=proof['binding_sites'][0];fn=selected['function'];orig=selected['start'];body=next(f['body'] for f in analyze(source)['functions'] if f['name']==fn);tokens=gate.lex(source);open_pos=tokens[body].end
inject=lambda content:source[:open_pos]+'\n'+content+'\n'+source[open_pos:]
control('unchanged-qualified-source',source,sites=357)
control('multiline-call-retained',inject('(parser_current\n '+selected['parser_variable']+')'),sites=357,reason='multiline')
control('dotted-call-retained',inject('(parser_current shape.p)'),sites=357,reason='dotted')
control('nested-call-retained',inject('(parser_current (parser_new tokens 1 "x"))'),sites=357,reason='nested-or-other')
control('string-and-comment-calls-ignored',inject('let text: string = "# (parser_current forged) { }"\n# (parser_current forged)\n/* (parser_is_at_end forged) */'),sites=357)
control('char-literal-subset-refusal',inject("let brace: int = '{'"),refuse=True)
control('fstring-subset-refusal',inject('let text: string = f"{(parser_current p)}"'),refuse=True)
control('lambda-operand-binding-refusal',inject('(fn ('+selected['parser_variable']+': int) -> int { return 0 })'),refuse=True)
control('match-operand-binding-refusal',inject('match option { Some('+selected['parser_variable']+') => { } }'),refuse=True)
for name in sorted(gate.PROTECTED):
 control('local-shadow-'+name,inject('let '+name+': int = 0'),refuse=True)
control('mutable-helper-shadow',inject('let mut parser_token_read_current: int = 0'),refuse=True)
control('for-wrapper-shadow',inject('for parser_is_at_end in [1] { }'),refuse=True)
control('top-level-helper-shadow','let parser_token_read_at_end: int = 0\n'+source,refuse=True)
control('imported-wrapper-shadow',source,foreign_names=imports['names']+['parser_current'],refuse=True)
control('import-alias-operand',source,foreign_aliases=imports['aliases']+[selected['parser_variable']],refuse=True)
for kind in ['struct','enum','union']:
 control('type-operand-'+kind,kind+' '+selected['parser_variable']+' { Item }\n'+source,refuse=True)
# I change an actually resolved site's binder rather than an unrelated declaration.
for kind in ['parameter','let','let-mut']:
 site=next(s for s in proof['binding_sites'] if s['binding']['kind']==kind);start=site['binding']['declaration'];match=re.match(r'[A-Za-z_][A-Za-z0-9_]*\s*:\s*Parser\b',source[start:]);assert match
 end=start+match.end();s=source[:start]+source[start:end].rsplit('Parser',1)[0]+'int'+source[end:]
 control('wrong-type-'+kind,s,refuse=True)
# I prove that a same-name for binder is conservatively rejected even if outside the old call.
control('for-operand-shadow',inject('for '+selected['parser_variable']+' in [1] { }'),refuse=True)
# I model one omitted source declaration and require no invented active binding.
site=next(s for s in proof['binding_sites'] if s['binding']['kind']!='parameter');f=next(f for f in analyze(source)['functions'] if f['name']==site['function']);at=tokens[f['body']].end
control('use-before-local-binding',source[:at]+'\n(parser_current '+site['parser_variable']+')\n'+source[at:],refuse=True)
# Same-line sites force an offset-shift case; the dry run writes no Nano file.
sites=proof['binding_sites'];after=source
for s in sorted(sites,key=lambda s:s['start'],reverse=True):
 current=source[s['start']:s['end']];assert re.fullmatch(r'\((parser_current|parser_is_at_end)[ \t]+'+re.escape(s['parser_variable'])+r'[ \t]*\)',current)
 helper={'parser_current':'parser_token_read_current','parser_is_at_end':'parser_token_read_at_end'}[s['callee']];operand=s['parser_variable'];replacement='('+helper+' '+operand+'.tokens '+operand+'.position '+operand+'.token_count)';s['old_expression']=current;s['new_expression']=replacement;after=after[:s['start']]+replacement+after[s['end']:]
shift=0
for s in sites:s['new_start']=s['start']+shift;s['new_end']=s['new_start']+len(s['new_expression']);shift+=len(s['new_expression'])-(s['end']-s['start'])
for s in sites:
 s['offset_unit']='Unicode code points with explicit UTF-8 byte offsets'
 s['old_start_utf8']=len(source[:s['start']].encode());s['old_end_utf8']=len(source[:s['end']].encode())
 s['new_start_utf8']=len(after[:s['new_start']].encode());s['new_end_utf8']=len(after[:s['new_end']].encode())
restored=after
for s in sorted(sites,key=lambda s:s['new_start'],reverse=True):assert restored[s['new_start']:s['new_end']]==s['new_expression'];restored=restored[:s['new_start']]+s['old_expression']+restored[s['new_end']:]
assert restored.encode()==source.encode();assert after.count('\n')==source.count('\n')
post=analyze(after);pre=analyze(source);assert post['sites']==[];assert [(r['callee'],r['reason']) for r in post['residual']]==[(r['callee'],r['reason']) for r in pre['residual']]
assert pre['exported']==post['exported'] and len(pre['functions'])==len(post['functions'])==279
assert [(s['name'],source[s['start']:s['end']]) for s in pre['shadows']]==[(s['name'],after[s['start']:s['end']]) for s in post['shadows']]
# My declaration signatures and unchanged protected functions are byte-bound.
bt=gate.lex(source);at=gate.lex(after)
for before,changed in zip(pre['functions'],post['functions']):
 assert source[bt[before['header']].start:bt[before['body']].start]==after[at[changed['header']].start:at[changed['body']].start]
 if before['name'] in gate.PROTECTED|{'parser_match','parser_expect','parser_advance','parser_token_read_match'}:assert source[bt[before['header']].start:bt[before['end']].end]==after[at[changed['header']].start:at[changed['end']].end]
def projections(s):
 tokens=gate.lex(s);pairs,scopes=gate.structure(tokens);decl=gate.declarations(tokens,pairs,scopes);found=[]
 for i,t in enumerate(tokens):
  if t.value!='(' or i+11>=len(tokens) or tokens[i+1].value not in ['parser_token_read_current','parser_token_read_at_end']:continue
  end=pairs[i]
  if end!=i+11:continue
  operand=tokens[i+2].value
  if [q.value for q in tokens[i+2:end]]!=[operand,'.','tokens',operand,'.','position',operand,'.','token_count']:continue
  fn=next((f for f in decl['functions'] if f['body']<i<f['end']),None)
  if fn:found.append((t.start,tokens[end].end,fn['name'],tokens[i+1].value,operand))
 return found
before_projections=projections(source);after_projections=projections(after)
assert len(after_projections)-len(before_projections)==357
for patch in sites:
 expected=(patch['new_start'],patch['new_end'],patch['function'],{'parser_current':'parser_token_read_current','parser_is_at_end':'parser_token_read_at_end'}[patch['callee']],patch['parser_variable'])
 assert expected in after_projections,expected
assert [q.value for q in bt if q.value in ['{','}']]==[q.value for q in at if q.value in ['{','}']]

assert post['tokens']-pre['tokens']==357*8
for path in ['src_nano/parser.nano']:
 assert hashlib.sha256((repo/path).read_bytes()).hexdigest()=='da61fa4621151d673f81a81c5b57d99a5a4c9a19dc91ba5a95a62d14c1cd4064'
report=dict(controls=rows,all_controls_passed=all(r['passed'] for r in rows),dry_run_in_memory_only=True,source_before_sha256=hashlib.sha256(source.encode()).hexdigest(),predicted_after_sha256=hashlib.sha256(after.encode()).hexdigest(),forward_sites=len(sites),reverse_recovers_qualified_utf8_bytes_exactly=True,independent_post_lexer_rederives_all_sites=True,qualified_projection_sites=len(before_projections),dry_run_projection_sites=len(after_projections),all_new_projection_operand_triples_exact=True,code_brace_scope_topology_unchanged=True,residual_counts=proof['residual_counts'],all_279_shadow_bodies_and_order_preserved=True,all_declaration_signatures_and_exports_preserved=True,all_wrappers_helpers_bodies_preserved=True,total_line_count_preserved=True,data_tokens_before=pre['tokens'],data_tokens_after=post['tokens'],predicted_added_field_accesses=357*3,predicted_expression_nodes_added_not_native_AST_proof=357*5,native_AST_codegen_capacity_checks_pending=True,native_execution=False,source_file_modified=False)
(state/'parser-query-gate-controls.json').write_text(json.dumps(report,indent=2)+'\n');(state/'parser-query-inverse-dry-run.json').write_text(json.dumps(dict(sites=sites,source_before_sha256=report['source_before_sha256'],predicted_after_sha256=report['predicted_after_sha256'],source_written=False),indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='controls'}))
