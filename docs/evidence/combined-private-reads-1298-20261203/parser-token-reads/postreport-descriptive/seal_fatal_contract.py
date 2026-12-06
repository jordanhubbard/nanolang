"""I bind an actual static-contract adjudication; I replay no target or model."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;R=Path.cwd()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def main():
    inv=json.loads((B/'fatal-contract-review-invocation.json').read_bytes());start=json.loads((B/'fatal-contract-review-started.json').read_bytes());review=json.loads((B/'fatal-contract-review-review.json').read_bytes())['structured_output'];checks=0
    def need(value):
        nonlocal checks
        if not value:raise RuntimeError('I refuse my fatal-contract source seal.')
        checks+=1
    need(review['verdict']=='approve' and 'fatal fallback contract adjudication' in review['scope'])
    need(not any(f['severity'].lower() in ('medium','high','blocker') for f in review['findings']))
    need(inv['exit_code']==0 and inv['timed_out'] is False and inv['sources_unchanged'] is True and inv['source_before_sha256']==inv['source_after_sha256']==start['source_before_sha256'])
    need(inv['tools']==['Read','Glob','Grep'] and inv['restricted'] is True and inv['mcp_servers']==[] and inv['nested_agents_allowed'] is False and inv['source_edits_allowed'] is False)
    for name,d in inv['source_after_sha256'].items():need(sha((R/name).read_bytes())==d)
    prompt=str((B/'fatal-contract-review-prompt.txt').relative_to(R));need(inv['prompt_sha256']==start['prompt_sha256']==inv['source_after_sha256'][prompt])
    audit=json.loads((B/'fatal-contract-source-audit.json').read_bytes());need(audit['checks']==140 and all(audit[k] is False for k in ('source_edited','target_definition_executed','actual_exit_status_observed','historical_runtime_models_replayed','historical_full_input_maps_replayed','native_accepted','whole_main_approved','release_accepted')))
    package=json.loads((B/'whole-main-renewed-package.json').read_bytes());need(len(package['files'])==96 and len(package['code_roles'])==31)
    for name,row in package['files'].items():need(sha((B/name).read_bytes())==row['sha256'])
    additional={}
    for name in ('fatal-contract-review-invocation.json','fatal-contract-review-started.json','fatal-contract-review-review.json','fatal-contract-decision.md','whole-main-renewed-package.json','seal_fatal_contract.py'):
        raw=(B/name).read_bytes();additional[name]=dict(bytes=len(raw),sha256=sha(raw))
    raw=(R/'docs/ROADMAP.md').read_bytes();additional['docs/ROADMAP.md']=dict(bytes=len(raw),sha256=sha(raw))
    result=dict(kind='static_fatal_contract_adjudication_seal_no_target_replay',checks=checks,declared_review_inputs=len(inv['source_after_sha256']),review_input_hashes=inv['source_after_sha256'],additional=additional,runtime_source_edited=False,target_definition_executed=False,actual_exit_status_observed=False,whole_main_approved=False,native_accepted=False,release_accepted=False)
    (B/'fatal-contract-final-seal.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('review_input_hashes','additional')},sort_keys=True))
if __name__=='__main__':main()
