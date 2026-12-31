#!/usr/bin/env python3
"""I split one make goal's prerequisites into balanced CI shards and time each one.

My instrumented `make test-units` outgrew one 120-minute CI step (#1383). I do
not raise that budget. Instead I read the goal's direct prerequisites from
make's own database, keep prerequisites that depend on each other in the same
shard, balance the shards by measured seconds (longest first), and run each
prerequisite as its own make invocation so every one gets a duration line.

A single `make test-units` runs a shared phony helper (for example `nano_vm`)
once. I keep that behavior inside a shard: after a prerequisite succeeds I pass
`-o` for every phony target it reached, so make does not repeat it.

Operations:
  list       print the goal's prerequisites in make order
  plan       print every shard's prerequisites and estimated seconds
  run        run one shard, print a duration line per prerequisite, write a report
  summarize  merge shard reports into one ranked table, and optionally refresh weights
"""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / 'scripts' / 'ci_test_shard_weights.json'
DEFAULT_SECONDS = 60.0
RULE = re.compile(r'^([^\s:=#][^:=]*?)::?(?!=)\s*(.*)$')
SOURCE_BORROW_TARGETS = ('test-source-borrow-emission', 'test-inline-owned-construction')
SOURCE_BORROW_PRODUCER_DIR = 'NANO_SHARD_SOURCE_BORROW_PRODUCERS'


def database(makefile, goal, root=ROOT):
    """I return make's printed rule database for the goal without running recipes."""
    result = subprocess.run(['make', '-f', makefile, '-pRrq', '-n', goal], cwd=root,
                            capture_output=True, text=True, env={**os.environ, 'LC_ALL': 'C'})
    # -q exits 1 when the goal is out of date; 2 means make itself failed.
    if result.returncode not in (0, 1):
        raise RuntimeError(f'make could not print its database for {goal}:\n{result.stderr}')
    return result.stdout


def parse_rules(text):
    """I read prerequisites (normal and order-only) and the .PHONY set from a make database."""
    deps, phony = {}, set()
    for line in text.splitlines():
        if not line or line[0] in '#\t' or line.startswith(' '):
            continue
        match = RULE.match(line)
        if not match:
            continue
        if '=' in match[2]:
            continue  # a target-specific variable, not a prerequisite list
        names = match[1].split()
        prerequisites = match[2].replace('|', ' ').split()
        for name in names:
            if name == '.PHONY':
                phony.update(prerequisites)
            else:
                existing = deps.setdefault(name, [])
                existing.extend(p for p in prerequisites if p not in existing)
    return deps, phony


def closure(deps, target):
    seen, stack = set(), [target]
    while stack:
        for prerequisite in deps.get(stack.pop(), ()):
            if prerequisite not in seen:
                seen.add(prerequisite)
                stack.append(prerequisite)
    return seen


def members(deps, goal):
    if goal not in deps:
        raise RuntimeError(f'make has no rule for {goal}')
    return list(deps[goal])


def groups(deps, goal):
    """I keep goal prerequisites that reach one another in the same indivisible group."""
    items = members(deps, goal)
    index = {name: i for i, name in enumerate(items)}
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for name in items:
        related = closure(deps, name)
        # I keep the fixtures together without making either suite run the other.
        if name in SOURCE_BORROW_TARGETS:
            related.update(SOURCE_BORROW_TARGETS)
        for reached in related & index.keys():
            a, b = find(index[name]), find(index[reached])
            if a != b:
                parent[max(a, b)] = min(a, b)
    grouped = {}
    for name in items:
        grouped.setdefault(find(index[name]), []).append(name)
    return [grouped[key] for key in sorted(grouped)]


def load_weights(path):
    if path is None or not Path(path).is_file():
        return {}
    value = json.loads(Path(path).read_text())
    weights = {}
    for field in ('estimated_seconds', 'seconds'):
        entries = value.get(field, {})
        if not isinstance(entries, dict) or not all(
            type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0
            for seconds in entries.values()
        ):
            raise RuntimeError(f'{path}: {field} must map target names to finite non-negative seconds')
        weights.update({name: float(seconds) for name, seconds in entries.items()})
    return weights


def estimate(name, weights, default=DEFAULT_SECONDS):
    return weights.get(name, default)


def plan(deps, goal, count, weights, default=DEFAULT_SECONDS):
    """I place groups longest first on the least loaded shard; ties go to the lowest shard.

    Every goal prerequisite lands in exactly one shard, and each shard keeps
    make's own prerequisite order.
    """
    if count < 1:
        raise RuntimeError('I need at least one shard')
    order = {name: i for i, name in enumerate(members(deps, goal))}
    weighted = [(sum(estimate(n, weights, default) for n in g), g) for g in groups(deps, goal)]
    weighted.sort(key=lambda item: (-item[0], order[item[1][0]]))
    shards = [[] for _ in range(count)]
    loads = [0.0] * count
    for seconds, group in weighted:
        target = min(range(count), key=lambda i: (loads[i], i))
        shards[target].extend(group)
        loads[target] += seconds
    return [sorted(shard, key=order.__getitem__) for shard in shards], loads


def run_shard(makefile, targets, make_args, deps, phony, report, label, runner=subprocess.run, root=ROOT):
    """I run each target alone, record its seconds and status, and keep going after a failure."""
    storage = (tempfile.TemporaryDirectory(prefix='nano-shard-borrow-')
               if set(SOURCE_BORROW_TARGETS).issubset(targets) else nullcontext())
    with storage as producer_dir:
        env = os.environ.copy()
        env.pop(SOURCE_BORROW_PRODUCER_DIR, None)
        shared_env = {**env, SOURCE_BORROW_PRODUCER_DIR: producer_dir} if producer_dir else env
        done_phony = set()
        results = []
        started = time.monotonic()
        write_report(report, label, results, 0, len(targets))
        for position, target in enumerate(targets, 1):
            skip = sorted(done_phony - {target})
            argv = ['make', '-f', makefile] + [f'-o{name}' for name in skip] + [target] + list(make_args)
            print(f'::group::[{label}] {position}/{len(targets)} {target}', flush=True)
            begin = time.monotonic()
            target_env = shared_env if target in SOURCE_BORROW_TARGETS else env
            code = runner(argv, cwd=root, env=target_env).returncode
            seconds = time.monotonic() - begin
            print('::endgroup::', flush=True)
            status = 'pass' if code == 0 else 'fail'
            print(f'[{label}] {status.upper()} {seconds:8.1f}s {target}', flush=True)
            if code != 0:
                print(f'::error::{target} failed with exit status {code} in {label}', flush=True)
            else:
                done_phony.update(n for n in closure(deps, target) | {target} if n in phony)
            results.append(dict(target=target, seconds=round(seconds, 1), status=status, exit_code=code))
            write_report(report, label, results, time.monotonic() - started, len(targets))
        return results


def write_report(path, label, results, seconds, planned):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(dict(label=label, planned=planned, seconds=round(seconds, 1),
                           results=results), indent=1, sort_keys=True) + '\n'
    # I leave the last complete report in place until its replacement is ready.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{path.name}.', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def ranking(results, limit):
    lines = []
    for item in sorted(results, key=lambda r: -r['seconds'])[:limit]:
        lines.append(f"{item['seconds']:8.1f}s  {item['status']:4}  {item['target']}")
    return lines


def valid_duration(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def read_verified_report(path):
    report = json.loads(Path(path).read_text(encoding='utf-8'))
    if (not isinstance(report, dict) or not isinstance(report.get('label'), str)
            or type(report.get('planned')) is not int or not valid_duration(report.get('seconds'))
            or not isinstance(report.get('results'), list)):
        raise ValueError('I require a shard label, planned count, duration and result list')
    for index, row in enumerate(report['results'], 1):
        if (not isinstance(row, dict) or not isinstance(row.get('target'), str)
                or not valid_duration(row.get('seconds')) or row.get('status') not in ('pass', 'fail')
                or type(row.get('exit_code')) is not int):
            raise ValueError(f'I require a target, duration, status and integer exit code in result {index}')
    return report


def summarize(reports, weights_out, limit, expected_shards=None):
    results, failed, incomplete = [], [], []
    pending = dict(expected_shards or {})
    for path in reports:
        if expected_shards is None:
            value = json.loads(Path(path).read_text())
        else:
            try:
                value = read_verified_report(path)
            except (OSError, ValueError, OverflowError, RecursionError) as error:
                incomplete.append(f'{path}: invalid timing report: {error}')
                continue
        label, planned, rows = value['label'], value['planned'], value['results']
        if expected_shards is not None:
            targets = pending.get(label)
            if targets is None:
                incomplete.append(f'{path}: unexpected or repeated report for {label}')
                continue
            if planned != len(targets) or [row['target'] for row in rows] != targets[:len(rows)]:
                incomplete.append(f'{path}: {label} does not match my Make shard plan')
                continue
            del pending[label]
        results.extend(rows)
        if len(rows) != planned:
            incomplete.append(f"{label}: {len(rows)}/{planned} targets finished")
        print(f"{label}: {len(rows)}/{planned} targets, {value['seconds']:.1f}s")
        failed.extend(row['target'] for row in rows if row['status'] != 'pass' or row['exit_code'] != 0)
    incomplete.extend(f'{label}: missing report' for label in pending)
    print(f'Slowest {limit} of {len(results)} targets:')
    print('\n'.join(ranking(results, limit)))
    if weights_out:
        # I record only passing targets: a failure's duration does not predict a pass.
        seconds = {r['target']: r['seconds'] for r in results if r['status'] == 'pass' and r['exit_code'] == 0}
        previous = json.loads(Path(weights_out).read_text()) if Path(weights_out).is_file() else {}
        merged = {**previous.get('seconds', {}), **seconds}
        previous['seconds'] = merged
        Path(weights_out).write_text(json.dumps(previous, indent=1, sort_keys=True) + '\n')
    for line in incomplete:
        print(f'::error::{line}')
    for target in failed:
        print(f'::error::{target} failed')
    return 1 if failed or incomplete else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('operation', choices=('list', 'plan', 'run', 'summarize'))
    parser.add_argument('--makefile', default='Makefile.gnu')
    parser.add_argument('--goal', default='test-units')
    parser.add_argument('--count', type=int, default=1, help='number of shards')
    parser.add_argument('--index', type=int, default=0, help='zero-based shard to run')
    parser.add_argument('--weights', default=str(DEFAULT_WEIGHTS), help='measured seconds per target')
    parser.add_argument('--default-seconds', type=float, default=DEFAULT_SECONDS)
    parser.add_argument('--report', help='JSON report written after every target')
    parser.add_argument('--weights-out', help='summarize: write measured seconds as a new weights file')
    parser.add_argument('--verify-plan', action='store_true',
                        help='summarize: require reports for the exact Make plan selected by --count')
    parser.add_argument('--root', default=str(ROOT), help='directory make runs in')
    parser.add_argument('--top', type=int, default=40)
    parser.add_argument('rest', nargs='*', help='run: make variables (NAME=value); summarize: report files')
    args = parser.parse_intermixed_args(argv)
    try:
        if args.operation == 'summarize' and not args.verify_plan:
            return summarize(args.rest, args.weights_out, args.top)
        root = Path(args.root).resolve()
        deps, phony = parse_rules(database(args.makefile, args.goal, root))
        if args.operation == 'list':
            print('\n'.join(members(deps, args.goal)))
            return 0
        weights = load_weights(args.weights)
        shards, loads = plan(deps, args.goal, args.count, weights, args.default_seconds)
        if args.operation == 'summarize':
            expected = {f'shard {index}/{args.count}': targets for index, targets in enumerate(shards, 1)}
            return summarize(args.rest, args.weights_out, args.top, expected)
        if args.operation == 'plan':
            for i, (shard, load) in enumerate(zip(shards, loads)):
                print(f'shard {i + 1}/{args.count}: {len(shard)} targets, about {load / 60:.1f} minutes')
                for name in shard:
                    print(f'  {name}')
            return 0
        if not 0 <= args.index < args.count:
            raise RuntimeError(f'shard index {args.index} is outside 0..{args.count - 1}')
        if not all(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*=.*', a, re.S) for a in args.rest):
            raise RuntimeError('run accepts only make variable assignments after the options')
        label = f'shard {args.index + 1}/{args.count}'
        targets = shards[args.index]
        print(f'[{label}] {len(targets)} of {len(deps[args.goal])} {args.goal} targets, '
              f'estimated {loads[args.index] / 60:.1f} minutes', flush=True)
        results = run_shard(args.makefile, targets, args.rest, deps, phony, args.report, label, root=root)
        print(f'[{label}] slowest targets:')
        print('\n'.join(ranking(results, args.top)))
        failed = [r['target'] for r in results if r['status'] != 'pass']
        if failed:
            print(f'[{label}] {len(failed)} failed: ' + ' '.join(failed))
            return 1
        print(f'[{label}] all {len(results)} targets passed')
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
