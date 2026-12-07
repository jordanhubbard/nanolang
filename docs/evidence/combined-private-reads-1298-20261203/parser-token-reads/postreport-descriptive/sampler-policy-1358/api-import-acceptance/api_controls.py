"""I run my frozen composition controls inside their existing finite I/O monitor."""
import ast
import copy
import hashlib
import json
import re
import sys
import types
from contextlib import contextmanager


def need(value, message):
    if not value:
        raise RuntimeError(message)


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def selected_method(name, raw, klass, method, namespace):
    tree = ast.parse(raw)
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == klass)
    nodes = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == method]
    need(len(nodes) == 1, 'I select one exact pure fixture-oracle method.')
    ns = dict(namespace)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<' + name + '>',
                 'exec', dont_inherit=True, optimize=sys.flags.optimize), ns)
    return ns[method]


def seed_builder(raw):
    """I retain fixture construction only; I execute no preserved baseline suite."""
    original = next(n for n in ast.parse(raw).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'run')
    positions = tuple(range(9)) + tuple(range(13, 21)) + (25, 26)
    node = copy.deepcopy(original)
    node.name = 'fixture_arguments'
    node.body = [copy.deepcopy(original.body[n]) for n in positions]
    need([n.name for n in node.body if isinstance(n, ast.FunctionDef)] == ['case', 'args'],
         'I retain only the original two fixture functions.')
    need(all(isinstance(n, (ast.Assign, ast.FunctionDef)) for n in node.body),
         'I exclude baseline assertion execution from my fixture recipe.')
    node.body += ast.parse("return {route:args(case(route)) for route in ('forced','held-writer')}").body
    tree = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    namespace = dict(copy=copy, json=json)
    exec(compile(tree, '<sampler1358-fixture-construction>', 'exec',
                 dont_inherit=True, optimize=sys.flags.optimize), namespace)
    return namespace[node.name], dict(source_sha256=sha(raw), positions=list(positions),
                                      baseline_assertion_statements_selected=False)


def death_oracle(raw, status):
    nodes = [n for n in ast.parse(raw).body
             if isinstance(n, ast.FunctionDef) and n.name in ('_raw_record', 'record_from_row')]
    need(len(nodes) == 2, 'I select my exact two pure death-record fixture functions.')
    module = types.ModuleType('sampler1358_fixture_death')
    module.__dict__.update(status=status, require=status.require, integer=status.integer,
                           sha=status.sha, copy=copy,
                           FIELDS=(status.FIELDS - {'expected_stderr_sha256'}) | {'strict_attempt'})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<sampler1358-death-oracle>',
                 'exec', dont_inherit=True, optimize=sys.flags.optimize), module.__dict__)
    return module


def fixture_hasher(raw):
    nodes = [n for n in ast.parse(raw).body
             if isinstance(n, ast.FunctionDef) and n.name in ('sha', 'ast_sha')]
    need(len(nodes) == 2, 'I retain the exact original pure fixture AST hasher.')
    namespace = dict(ast=ast, json=json, hashlib=hashlib)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<sampler1358-fixture-hasher>',
                 'exec', dont_inherit=True, optimize=sys.flags.optimize), namespace)
    return namespace['ast_sha']


def run(worker):
    # I load trusted fixture definitions before entering the existing I/O monitor.
    api = worker.module('api_models', 'frozen_api_helpers')
    fixture_module = worker.module('api_fixtures', 'frozen_current_fixtures')
    policy = worker.module('policy_controls', 'frozen_policy_controls')
    owner = worker.module('owner_models', 'frozen_owner_fixture_builder')
    raw_models = worker.module('raw_models', 'frozen_raw_fixture_builder')
    clock_models = worker.module('clock_models', 'frozen_clock_fixture_builder')
    make_seeds, recipe = seed_builder(worker.raw('seed_models'))
    selector = worker.module('selected_epoch', 'frozen_local_selector')
    selection = selector.select()
    bound = selector.reader(selection)
    entry = bound._entry
    adoption = worker.json('adoption')
    readers = {name: worker.input(row['path']) for name, row in adoption['readers'].items()}

    class Adapter:
        def raw(self, key):
            return worker.raw('reader_loader' if key == 'reader-loader.py.txt' else 'loader_plan')
        def path(self, key):
            return worker.path('reader_loader' if key == 'reader-loader.py.txt' else 'loader_plan')
        def module(self, key, label, **kw):
            return worker.module('api_monitor' if key == 'baseline-entry/check.py' else 'reader_loader', label)

    adapter = Adapter()
    monitor = api.monitor(adapter, entry, readers)
    direct = fixture_module.Direct(adapter, readers)

    def error_record(error):
        frames = []
        trace = error.__traceback__
        while trace is not None and len(frames) < 64:
            frames.append(dict(file=trace.tb_frame.f_code.co_filename,
                               function=trace.tb_frame.f_code.co_name, line=trace.tb_lineno))
            trace = trace.tb_next
        return dict(type=type(error).__name__, message=str(error)[:2048], frames=frames)

    @contextmanager
    def observed_monitor(stage):
        before = set(sys.modules)
        inner = None
        try:
            with monitor.monitored() as observed_hits:
                try:
                    yield observed_hits
                except BaseException as error:
                    inner = error_record(error)
                    raise
        except BaseException as error:
            worker.failure_context = dict(case=stage, observations=dict(inner_error=inner,
                outer_error=error_record(error), new_modules=sorted(set(sys.modules) - before -
                    set(monitor.STATIC + monitor.DYNAMIC))), native_execution=False)
            raise

    fixture_assertions = []
    def fixture_need(label, value):
        need(value, 'I require the original fixture consistency condition: ' + label)
        fixture_assertions.append(label)

    sources = {key: worker.raw(name) for key, name in worker.config['seed_sources'].items()}
    schema_module = worker.module('seed_schema_models', 'original_schema_derivation')
    ast_sha = fixture_hasher(worker.raw('seed_ast_hasher'))
    with observed_monitor('api-seed-construction') as seed_hits:
        with direct.graph() as document:
            schema = schema_module.derive(types.SimpleNamespace(need=fixture_need,
                     sources=sources, document=document, roots=document.roots, ast_sha=ast_sha))
            base = types.SimpleNamespace(document=document, roots=document.roots,
                   owner_model=owner, need=fixture_need, encode=encode, sha=sha,
                   sources=sources, schema=schema, selected_method=selected_method)
            arguments = make_seeds(base)
            context = types.SimpleNamespace(document=document, owner_model=owner,
                      base_arguments=arguments, encode=encode, sha=sha,
                      death=death_oracle(worker.raw('death_sampler'), document.raw_lifecycle.held.status))
            raw = raw_models.Models(context)
            clock_context = types.SimpleNamespace(document=document,
                            previous=types.SimpleNamespace(document=document),
                            sources=dict(sources), need=fixture_need, encode=encode, sha=sha)
            model = clock_models.Models(clock_context, raw)
            fixtures = fixture_module.Fixtures(dict(models=model), worker.raw('manifest'),
                       worker.raw('policy'), worker.json('route_plan'))
        need(seed_hits == [], 'I build my fixture data without forbidden I/O.')

    public_calls = []
    def call(api_name, values):
        need(api_name == 'policy', 'I execute only my focused bound policy entry.')
        start, stat_start = len(monitor.executions), len(monitor.stat_probes)
        error = None
        try:
            return bound.verify_policy_document(**dict(zip(api.KEYS, values)))
        except BaseException as caught:
            error = caught
            raise
        finally:
            trace = monitor.executions[start:]
            expected = [api.BASE + '/' + row[1] for row in entry.EXPECTED_GRAPH]
            need(trace == expected and len(trace) == 26,
                 'I observe every real bound-reader execution inside the monitor.')
            stats = [(name, 'ENOENT') for name in trace if name in monitor.STAT_FILES]
            need(monitor.stat_probes[stat_start:] == (stats if sys.version_info[:2] == (3, 12) else []),
                 'I retain my exact versioned bound-reader metadata profile.')
            need(entry._ACTIVE is None and entry._BROKEN is False and
                 all(n not in sys.modules for n in monitor.STATIC + monitor.DYNAMIC),
                 'I retain the actual bound reader cleanup and alias ownership.')
            public_calls.append(dict(control=values[0], executions=len(trace),
                                refused=error is not None, clean=True))

    with observed_monitor('api-policy-controls') as hits:
        result = policy.run(fixtures, direct, worker.raw('reader_document'),
                            public_call=call, public_refusal=entry.DocumentRefusal)
        need(hits == [], 'I retain no forbidden composition I/O.')
    need(result['complete'] is True and result['count'] == 48 and len(public_calls) == 9,
         'I complete the frozen forty-eight controls and nine actual bound calls.')
    need(len(monitor.executions) == 416 and len(direct.executions) == 7,
         'I observe one seed, six direct and nine bound twenty-six-instance graphs.')
    expected_stats = [(name, 'ENOENT') for name in monitor.executions if name in monitor.STAT_FILES]
    need(monitor.stat_probes == (expected_stats if sys.version_info[:2] == (3, 12) else []),
         'I account for every monitored reader metadata event.')
    worker.write('api-monitor-trace.json', dict(executions=monitor.executions,
                 metadata_probes=monitor.probes, public_calls=public_calls,
                 forbidden_hits=hits, seed_forbidden_hits=seed_hits,
                 fixture_recipe=recipe))
    worker.write('api-stat-trace.json', dict(events=monitor.stat_events,
                 records=monitor.stat_probes))
    worker.write('api-direct-loads.json', dict(graphs=direct.executions))
    return dict(complete=True, count=48, checks=result['checks'], monitored=True,
                reader_executions=416, direct_graphs=7, bound_calls=public_calls,
                forbidden_hits=hits, seed_forbidden_hits=seed_hits,
                fixture_assertions=len(fixture_assertions), baseline_suites_executed=False,
                native_execution=False, independent_full_reader_checked=False)
