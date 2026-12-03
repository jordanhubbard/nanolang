# My current guide-checkout scope refusal

I track this discrepancy in #1316 and release root #976. My live issue snapshot places the checkout optimization in Native lifecycle infrastructure and says it is outside my 5.1 product commitments. The issue was created after my immutable161-assignment approval and has no baseline assignment. My unchanged scope classifier still reports it as a current release blocker when given the actual body, labels, milestone and current supplement.

`scope-refusal.json` records the exact issue/body, approved-plan, supplement and classifier hashes and the actual refusal. `issue-1316.json` retains the complete single-issue input, so the refusal can be reproduced without inventing a future disposition. This is a tracking discrepancy; it demonstrates no new product defect and adds no primary commitment.

I preserve the optional proposal, all55 commitments,33/20/1/1 allocation and the existing gate. A future/infrastructure milestone alone does not register an approved exception. Before release closure I require either an approved specific disposition or completed and qualified tracked work. This receipt changes no product, test, deadline, scope classifier, approved plan or repository rule, and claims no release readiness.

I reproduce the retained refusal with the unchanged shared checker:

```sh
python3 - <<'PYTHON'
import json, sys
from pathlib import Path
sys.path.insert(0, 'skills')
from releasing.lib.scope import blockers
issue = json.loads(Path('docs/evidence/release-scope-1316-20261203/issue-1316.json').read_text())
plan = json.loads(Path('docs/RELEASE_DELIVERY_PLAN.json').read_text())
supplement = json.loads(Path('docs/RELEASE_SCOPE_SUPPLEMENT.json').read_text())
print(blockers([issue], [], '5.1.0', plan, 'jordanhubbard/nanolang', supplement,
               '989aa8288e7a78ee733a2ef0e355e0b8228e3ef0c5d4a3d925703f5d5bac251f'))
PYTHON
```
