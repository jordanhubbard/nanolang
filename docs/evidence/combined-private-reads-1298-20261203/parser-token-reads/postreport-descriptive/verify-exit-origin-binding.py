"""I replay the reviewed exit-design projection; I change no file or native state."""
import argparse
import hashlib
import json
from pathlib import Path
import re

BASE=Path(__file__).resolve().parent


def require(condition,message):
    if not condition:raise RuntimeError(message)


def sha(body):return hashlib.sha256(body).hexdigest()


def verified_bytes(name):
    """I read my admitted bundle; an unbound standalone caller must refuse."""
    try:
        reader=globals().get('_bundle_data')
        body=reader.verified_bytes(name)
        require(type(body) is bytes,'I refuse missing or invalid verified bundle data.')
        return body
    except Exception:
        require(False,'I refuse missing or invalid verified bundle data.')


def file(base,name):
    require(type(name) is str and re.fullmatch(r'[A-Za-z0-9_.-]+',name) is not None,
            'I refuse a non-local binding filename.')
    require(type(base) is type(BASE) and base==BASE,'I refuse a foreign verified binding base.')
    return verified_bytes(name)


def unique(pairs):
    result={}
    for key,value in pairs:
        require(key not in result,'I refuse duplicate binding JSON keys.')
        result[key]=value
    return result


def document(body):return json.loads(body,object_pairs_hook=unique)


def same(left,right):
    if type(left) is not type(right):return False
    if type(left) is dict:
        return left.keys()==right.keys() and all(same(left[k],right[k]) for k in left)
    if type(left) is list:
        return len(left)==len(right) and all(same(a,b) for a,b in zip(left,right))
    return left==right


def verify(base=BASE,*,proposal_only=False):
    projection_bytes=file(base,'exit-origin-design-projection.json');projection=document(projection_bytes)
    spec_bytes=file(base,'exit-origin-design-binding.proposed.json');spec=document(spec_bytes)
    require(projection['kind']=='proposed_exit_origin_design_projection' and projection['applied'] is False,
            'I refuse a changed projection identity.')
    require(spec['kind']=='proposed_exit_origin_design_binding' and spec['applied_exact_reviewed_projection'] is False,
            'I refuse a changed binding proposal identity.')
    parent=file(base,'design.md');parent_binding_bytes=file(base,'sample-identity-design-binding.json')
    parent_binding=document(parent_binding_bytes);identity=file(base,'sample-identity-amendment.md')
    require(sha(parent)==projection['parent_design_sha256']==spec['parent_design_sha256']==
            parent_binding['bound_design_sha256']=='5861bcc6b14f8f4e6b3bc46781032e2481492e78638c17006f4b7e10c7a5bc99',
            'I refuse parent design drift.')
    require(sha(parent_binding_bytes)==projection['parent_binding_sha256']==spec['parent_binding_sha256']==
            '83f0c12fcb439c52ffd64053092f89bee82c048d9b5a2dacc856132ef45db6e3',
            'I refuse parent binding drift.')
    require(sha(identity)==projection['parent_identity_amendment_sha256']==spec['parent_identity_amendment_sha256']==
            parent_binding['bound_amendment_sha256'],'I refuse identity amendment drift.')
    amendment=file(base,'exit-origin-amendment.md');proposed=file(base,'design-with-exit-origin.proposed.md')
    require(sha(amendment)==projection['amendment_sha256']==spec['amendment_sha256'],
            'I refuse exit amendment drift.')
    require(sha(projection_bytes)==spec['projection_sha256'],'I refuse projection hash drift.')
    clauses=projection['replacements']
    require(type(clauses) is list and len(clauses)==2 and clauses==spec['replacement_clauses'],
            'I refuse a different replacement set.')
    result=parent.decode()
    for clause in clauses:
        require(type(clause) is dict and set(clause)=={'old','new'} and
                all(type(clause[k]) is str and clause[k] for k in clause),
                'I refuse malformed replacement clauses.')
        require(result.count(clause['old'])==1,'I refuse an ambiguous replacement clause.')
        result=result.replace(clause['old'],clause['new'])
    require(result.encode()==proposed and sha(proposed)==projection['proposed_design_sha256']==spec['bound_design_sha256'],
            'I refuse any unreviewed projected design difference.')
    require(spec['schema_version']==2 and type(spec['schema_version']) is int and spec['EOF_deferral'] is False and
            spec['old_0f_observation_stays_refused'] is True,'I refuse a weakened design boundary.')
    flags=('native_execution_approved','observation_accepted','accepted_interior_postreport','accepted_cleanup_cost',
           'accepted_cpu_attribution','accepted_speedup','original_gate_passed','adopted','release_accepted')
    require(all(spec[name] is False for name in flags),'I refuse inflated proposal claims.')
    output=dict(kind='exit_origin_design_projection_verification',parent_design_sha256=sha(parent),
        amendment_sha256=sha(amendment),projected_design_sha256=sha(proposed),
        exact_two_clause_projection_verified=True,parent_bound_files_unchanged=True,
        old_0f_observation_stays_refused=True,native_execution_approved=False,descriptive_raw_report_valid=False)
    if proposal_only:return dict(output,approved_binding_checked=False)
    binding=document(file(base,'exit-origin-design-binding.json'))
    review_name=spec['expected_approval_review'];invocation_name=review_name.replace('-review.json','-invocation.json')
    require(review_name.endswith('-review.json') and invocation_name!=review_name,'I refuse a malformed review name.')
    review_bytes=file(base,review_name);review=document(review_bytes)
    invocation_bytes=file(base,invocation_name);invocation=document(invocation_bytes)
    require(review['structured_output']['verdict']=='approve' and
            not any(row.get('severity')=='blocking' for row in review['structured_output'].get('findings',[])),
            'I refuse a design without actual approval.')
    require(invocation['exit_code']==0 and invocation['timed_out'] is False and
            invocation['sources_unchanged'] is True and
            invocation['source_before_sha256']==invocation['reviewed_source_sha256'],
            'I refuse a failed or changed-source review invocation.')
    for name in ('exit-origin-amendment.md','exit-origin-design-projection.json',
                 'exit-origin-design-binding.proposed.json','design-with-exit-origin.proposed.md',
                 'design.md','sample-identity-amendment.md','sample-identity-design-binding.json'):
        suffix='/'+name
        matches=[value for key,value in invocation['reviewed_source_sha256'].items() if key.endswith(suffix)]
        require(matches==[sha(file(base,name))],'I refuse bytes outside the actual design review: '+name)
    expected=dict(spec,kind='approved_exit_origin_design_binding',applied_exact_reviewed_projection=True,
        reviewed_binding_proposal_sha256=sha(spec_bytes),approved_review=review_name,
        approved_review_sha256=sha(review_bytes),approved_invocation=invocation_name,
        approved_invocation_sha256=sha(invocation_bytes),observer_policy_decision_reviewed=True)
    require(same(binding,expected),'I refuse a changed or unreviewed final binding.')
    require(file(base,spec['bound_design'])==proposed,'I refuse a bound projection differing from the reviewed bytes.')
    return dict(output,approved_binding_checked=True,binding_sha256=sha(file(base,'exit-origin-design-binding.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proposal-only',action='store_true')
    args=parser.parse_args()
    print(json.dumps(verify(proposal_only=args.proposal_only),indent=2))
