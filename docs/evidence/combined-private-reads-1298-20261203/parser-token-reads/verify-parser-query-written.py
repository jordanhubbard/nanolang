"""I verify my written parser caller experiment as data, without native execution."""
from pathlib import Path
import hashlib,json,subprocess,sys
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p))
import parser_query_binding_gate as gate
repo=p.parents[3]
sha=lambda raw:hashlib.sha256(raw).hexdigest()
raw=(repo/'src_nano/parser.nano').read_bytes()
assert sha(raw)=='0f66d2ae8afc0e0bdfc04a2100fec7548a3f2bac7941e21cc790e65601e641e9'
manifest_raw=(p/'parser-query-inverse-dry-run.json').read_bytes()
assert sha(manifest_raw)=='271f790d623f7db80cb8c7072bde5294d81cc3c2d48a6d28db08336ecb1e56d2'
m=json.loads(manifest_raw);restored=raw
for site in reversed(m['sites']):
 start,end=site['new_start_utf8'],site['new_end_utf8']
 assert restored[start:end]==site['new_expression'].encode()
 restored=restored[:start]+site['old_expression'].encode()+restored[end:]
before=(p/'parser-qualified-before-callers.nano.txt').read_bytes()
assert restored==before and sha(before)=='da61fa4621151d673f81a81c5b57d99a5a4c9a19dc91ba5a95a62d14c1cd4064'
proof=json.loads((p/'parser-query-binding-proof.json').read_bytes());imports=proof['import_scope']
a,b=before.decode(),raw.decode();pre=gate.analyze(a,imports['types'],imports['aliases'],imports['names']);post=gate.analyze(b,imports['types'],imports['aliases'],imports['names'])
assert len(pre['sites'])==357 and not post['sites']
assert [(s['reason'],s['callee']) for s in pre['residual']]==[(s['reason'],s['callee']) for s in post['residual']]
assert {k:sum(s['reason']==k for s in post['residual']) for k in ['dotted','shadow']}=={'dotted':9,'shadow':20}
assert len(pre['shadows'])==len(post['shadows'])==279
assert [(s['name'],a[s['start']:s['end']]) for s in pre['shadows']]==[(s['name'],b[s['start']:s['end']]) for s in post['shadows']]
assert pre['exported']==post['exported'] and a.count('\n')==b.count('\n')
at,bt=gate.lex(a),gate.lex(b)
for f,g in zip(pre['functions'],post['functions']):
 assert a[at[f['header']].start:at[f['body']].start]==b[bt[g['header']].start:bt[g['body']].start]
 if f['name'] in gate.PROTECTED|{'parser_advance','parser_match','parser_expect','parser_token_read_match'}:
  assert a[at[f['header']].start:at[f['end']].end]==b[bt[g['header']].start:bt[g['end']].end]
helper_names=['parser_token_read_current','parser_token_read_at_end']
helper_before=sum(a.count('('+n+' ') for n in helper_names)
helper_count=sum(b.count('('+n+' ') for n in helper_names)
assert helper_before==21 and helper_count==378 and helper_count-helper_before==357
diff=subprocess.check_output(['git','diff','0f6dd5c800aae08255eb2723ff558d79ebb0ed82','--','src_nano/parser.nano'],cwd=repo)
assert sha(diff)==sha((p/'caller-implementation.diff.txt').read_bytes())=='1f3b6feb71ebc01ac4424a164170a090c652d359e1b9908db6b6aa6fb9601fe7'
changed=subprocess.check_output(['git','diff','--name-only','0f6dd5c800aae08255eb2723ff558d79ebb0ed82'],cwd=repo,text=True).splitlines()
assert all(f=='src_nano/parser.nano' or f.startswith('docs/') for f in changed)
report=dict(written_source_sha256=sha(raw),manifest_path=str((p/'parser-query-inverse-dry-run.json').relative_to(repo)),manifest_sha256=sha(manifest_raw),reviewed_diff_path=str((p/'caller-implementation.diff.txt').relative_to(repo)),reviewed_diff_sha256=sha(diff),source_recovered_byte_exactly=True,all_279_shadows_and_signatures_preserved=True,helper_call_occurrences=helper_count,residuals={'dotted':9,'shadow':20},product_diff_only_parser=True,native_execution=False,benefit_accepted=False)
(p/'caller-postwrite-verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
