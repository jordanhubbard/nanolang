"""I bridge exactly one historical AST whitelist without changing its sources."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys

B=Path(__file__).resolve().parent

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,B/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
    if sys.version_info[:3]!=(3,14,7):raise RuntimeError('I require my original3.14.7bridge interpreter.')
    current=load('portable_ast_bridge','check_portable_preparation_preservation.py')
    for name,digest in current.ANCHORS.items():current.need(current.sha((B/name).read_bytes())==digest,'bridge','changed historical '+name)
    old=load('historical_ast_bridge','check_legacy_preparation_preservation.py')
    output=io.StringIO()
    with contextlib.redirect_stdout(output):old.main()
    result=json.loads(output.getvalue())
    current.need((result['call_count'],result['full_ast_exact_edits'],result['current_api_sites'])==(83,50,9),'bridge','changed historical acceptance')
    delta=json.loads((B/'legacy-preparation-harness-delta.json').read_bytes());prior=json.loads((B/'legacy-preparation-ast-whitelist.json').read_bytes())
    a,z=ast.parse(delta['before']),ast.parse(delta['after'])
    current.source_seal(delta['before'].encode(),delta['after'].encode(),delta)
    old_rows=old.exact_delta(a,z);rows=current.exact_delta(a,z)
    current.need(old_rows==prior['exact_ast_edits'] and len(rows)==len(old_rows)==50,'bridge','changed original exact rows')
    mapping=[]
    for i,(previous,now)in enumerate(zip(old_rows,rows)):
        locator=lambda row:{k:v for k,v in row.items()if k not in ('before','after')}
        current.need(locator(previous)==locator(now),'bridge','changed row position '+str(i))
        mapping.append(dict(index=i,locator=locator(now),old_sha256=current.data_digest(previous),new_sha256=current.data_digest(now)))
    old_sites=old.sites(z);new_sites=current.sites(z);site_mapping=[]
    current.need(old_sites==prior['current_api_sites']and len(new_sites)==len(old_sites)==9,'bridge','changed original API sites')
    for i,(previous,now)in enumerate(zip(old_sites,new_sites)):
        current.need((previous['line'],previous['function'])==(now['line'],now['function'])and[kw['name']for kw in previous['keywords']]==[kw['name']for kw in now['keywords']],'bridge','changed API site position')
        site_mapping.append(dict(index=i,line=now['line'],function=now['function'],old_sha256=current.data_digest(previous),new_sha256=current.data_digest(now)))
    old_calls=old.original_calls(z);new_calls=current.original_calls(z)
    current.need(len(old_calls)==len(new_calls)==83 and old.original_calls(a)==old_calls and current.original_calls(a)==new_calls,'bridge','changed original assertion correspondence')
    call_mapping=[dict(index=i,old_sha256=current.sha(before.encode()),new_sha256=current.sha(after.encode()))for i,(before,after)in enumerate(zip(old_calls,new_calls))]
    white=dict(kind='portable_exact_ast_whitelist',schema=current.SCHEMA,historical_anchors=current.ANCHORS,exact_ast_edits=rows,current_api_sites=new_sites,eight_ledger_names=prior['eight_ledger_names'],canonical_before=current.dump(a),canonical_after=current.dump(z))
    # These are separate checks; no historical target definition is imported.
    legacy_collapse=old.exact_delta(ast.parse('enabled = True'),ast.parse('enabled = 1'))
    typed=current.exact_delta(ast.parse('enabled = True'),ast.parse('enabled = 1'))
    current.need(legacy_collapse==[] and len(typed)==1,'bridge','missing bool/int original countermodel')
    with(B/'portable-preservation-whitelist.json').open('x')as f:f.write(json.dumps(white,sort_keys=True,indent=2)+'\n')
    receipt=dict(kind='historical_to_portable_ast_bridge',runtime='.'.join(map(str,sys.version_info[:3])),historical_result=result,historical_stdout=output.getvalue(),row_mapping=mapping,site_mapping=site_mapping,call_mapping=call_mapping,historical_anchors=current.ANCHORS,
        whitelist_sha256=current.sha((B/'portable-preservation-whitelist.json').read_bytes()),observations=current.observations(a,z),legacy_bool_int_countermodel=legacy_collapse,portable_bool_int_countermodel=typed,actual_target_imports=False,actual_native=False)
    with(B/'portable-preservation-bridge.json').open('x')as f:f.write(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(kind=receipt['kind'],rows=len(mapping),sites=len(site_mapping),calls=len(call_mapping),whitelist_sha256=receipt['whitelist_sha256']),indent=2))

if __name__=='__main__':main()
