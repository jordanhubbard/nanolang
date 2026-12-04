"""I verify the exact approved two-clause projection without mutating it."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parent
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def require(condition, text):
    if not condition:
        raise RuntimeError(text)


proposal_bytes = (base/'design-replacement-proposal.json').read_bytes()
proposal = json.loads(proposal_bytes)
binding = json.loads((base/'sample-identity-design-binding.json').read_bytes())
old = (base/'design-before-sample-identity-binding.md').read_bytes()
amendment = (base/'sample-identity-amendment.md').read_bytes()
current = (base/'design.md').read_bytes()
require(sha(old) == proposal['old_design_sha256'] == binding['old_design_sha256'], 'I refuse old design drift.')
require(sha(amendment) == proposal['amendment_sha256'] == binding['bound_amendment_sha256'],
        'I refuse bound amendment drift; I require a new review.')
require(sha(proposal_bytes) == binding['proposal_sha256'] and
        proposal['replacements'] == binding['replacement_clauses'] and len(proposal['replacements']) == 2,
        'I refuse projection changes.')
projected = old.decode()
for before, after in proposal['replacements'].items():
    require(projected.count(before) == 1, 'I refuse ambiguous replacement clauses.')
    projected = projected.replace(before, after)
require(projected.encode() == current and sha(current) == proposal['projected_design_sha256'] ==
        binding['bound_design_sha256'], 'I refuse bound design drift; I require a new review.')
review_path = base/binding['approved_review']
require(review_path.parent == base and sha(review_path.read_bytes()) == binding['approved_review_sha256'],
        'I refuse approval record drift.')
require(json.loads(review_path.read_bytes())['structured_output']['verdict'] == 'approve',
        'I refuse a design without source review approval.')
for key in ('old_0f_observation_stays_refused', 'applied_exact_reviewed_projection',
            'future_bound_document_edits_require_new_review'):
    require(binding[key] is True, 'I refuse a missing binding boundary.')
require(binding['native_execution_approved'] is False and binding['observation_accepted'] is False,
        'I refuse an inflated design approval.')
print(json.dumps({'kind':'sample_design_binding_verification',
    'old_design_sha256':sha(old), 'bound_design_sha256':sha(current),
    'bound_amendment_sha256':sha(amendment), 'exact_two_clause_projection_verified':True,
    'old_0f_observation_stays_refused':True, 'native_execution_approved':False,
    'descriptive_raw_report_valid':False}, indent=2))
