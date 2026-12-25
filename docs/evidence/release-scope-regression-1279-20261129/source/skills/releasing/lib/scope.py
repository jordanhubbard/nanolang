"""I classify release work using explicit, approved delivery dispositions."""
from __future__ import annotations

import hashlib
import re

MARKER = '<!-- approved-delivery-split-20261128 -->'


class ScopeError(ValueError):
    """I cannot establish a complete, approved release-scope decision."""


def approved_assignments(plan: dict, repository: str) -> dict:
    if not isinstance(plan, dict) or not isinstance(plan.get('approval'), dict):
        raise ScopeError('I require a structured approval record.')
    if (plan.get('schema') != 1 or plan.get('repository', '').casefold() != repository.casefold()
            or plan.get('approval', {}).get('approved') is not True
            or not plan.get('approval', {}).get('owner_message')):
        raise ScopeError('I require the approved delivery plan for this repository.')
    for field in ('test_selections_changed', 'assertions_changed', 'timeouts_changed', 'ruleset_changed'):
        if plan.get(field) is not False:
            raise ScopeError('I cannot use a delivery decision to waive tests, budgets or repository rules.')
    assignments = {}
    if not isinstance(plan.get('github_assignments'), list):
        raise ScopeError('I require explicit delivery assignments.')
    for row in plan['github_assignments']:
        if not isinstance(row, dict):
            raise ScopeError('I require structured delivery assignments.')
        key = (row.get('kind'), row.get('number'))
        if key[0] not in ('issue', 'pr') or type(key[1]) is not int or key[1] <= 0 or key in assignments:
            raise ScopeError('I require unique, explicit issue and PR dispositions.')
        destination, number = row.get('delivery'), row.get('milestone_number')
        if destination is not None and (not isinstance(destination, str) or type(number) is not int or number <= 0):
            raise ScopeError('I require an exact approved milestone destination.')
        if destination is None and not re.fullmatch('[0-9a-f]{64}', row.get('reviewed_body_sha256', '')):
            raise ScopeError('I require the reviewed body identity for a non-gate exception.')
        assignments[key] = row
    current = plan.get('current_product_release')
    if not current or not assignments or assignments.get(('issue', plan.get('current_release_issue')), {}).get('delivery') != current:
        raise ScopeError('I require the current product release and its root issue.')
    # Current product defects and their reviewed prerequisite issues cannot be
    # moved by changing only a milestone or one assignment in the plan.
    protected = set()
    for row in plan.get('current_blockers', []):
        protected.add(row['issue'])
        protected.update(row.get('also', []))
    if not protected or any(assignments.get(('issue', n), {}).get('delivery') != current for n in protected):
        raise ScopeError('I retain current shipped-path blockers in the current release.')
    return assignments


def _mentions(text: str, version: str) -> bool:
    full = version.removeprefix('v')
    family = '.'.join(full.split('.')[:2])
    return any(re.search(r'(?<![\w.])v?' + re.escape(name) + r'(?![\w.])', text)
               for name in {full, family})


def blocks_release(kind: str, item: dict, version: str, plan: dict, assignments: dict) -> tuple[bool, str]:
    number = item.get('number')
    title, body = item.get('title'), item.get('body') or ''
    labels, milestone = item.get('labels'), item.get('milestone') or {}
    if (type(number) is not int or not isinstance(title, str) or not isinstance(body, str)
            or not isinstance(labels, list) or any(not isinstance(x, dict) or not isinstance(x.get('name'), str) for x in labels)
            or not isinstance(milestone, dict)):
        raise ScopeError('I cannot classify an incomplete GitHub issue or PR.')
    target = 'v' + version.removeprefix('v')
    names = {x['name'] for x in labels}
    if 'release/' + target in names or milestone.get('title') == target:
        return True, 'I retain an explicit current release label or milestone.'
    scoped = _mentions(title + '\n' + body, version)
    registered = {m['title'] for m in plan.get('milestones', [])}
    if target not in registered:
        return scoped, 'I use ordinary scope matching outside the approved delivery map.'
    row = assignments.get((kind, number))
    if row is None:
        return True, 'I require review of unregistered work before excluding it.'
    destination = row.get('delivery')
    if destination == plan['current_product_release']:
        return True, 'I retain current and mixed shipped-product work until it closes.'
    if destination is None:
        digest = hashlib.sha256(body.encode()).hexdigest()
        if (milestone or digest != row['reviewed_body_sha256'] or title != row['original_title']):
            return True, 'I require a fresh review of a changed non-gate exception.'
        return False, 'I retain the exact reviewed non-gate boundary.'
    if (milestone.get('number'), milestone.get('title')) != (row['milestone_number'], destination):
        return True, 'I refuse an approved/live milestone mismatch.'
    if (not body.startswith(MARKER) or '**Current delivery: ' + destination + '**' not in body):
        return True, 'I require the explicit current approved disposition.'
    return False, 'I retain this approved later or infrastructure contract at its actual destination.'


def blockers(issues: list, prs: list, version: str, plan: dict, repository: str) -> list[dict]:
    assignments = approved_assignments(plan, repository)
    result = []
    for kind, rows in (('issue', issues), ('pr', prs)):
        if not isinstance(rows, list) or len(rows) >= 1000:
            raise ScopeError('I cannot establish complete release scope from a missing or capped GitHub list.')
        seen = set()
        for item in rows:
            if not isinstance(item, dict) or item.get('number') in seen:
                raise ScopeError('I require unique GitHub items.')
            seen.add(item.get('number'))
            blocked, reason = blocks_release(kind, item, version, plan, assignments)
            if blocked:
                result.append(dict(kind=kind, number=item['number'], title=item['title'], url=item.get('url', ''), reason=reason))
    return result
