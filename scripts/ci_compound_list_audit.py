"""I collect unmodified list-call outcomes; collection is not release acceptance."""
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / '.test_output/compound-list-audit'
PRODUCT = 'd75a8de3f121486a563e41e9b5bf1afee30667b5'
sys.path.insert(0, str(ROOT))
from tests.native_process import run_captured


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def floor(label):
    rows = []
    for path in [ROOT, Path(os.environ['RUNNER_TEMP']), Path(os.environ.get('TMPDIR', '/tmp'))]:
        disk = shutil.disk_usage(path)
        rows.append(dict(path=str(path), free=disk.free, total=disk.total))
    memory = {line.split(':')[0]: int(line.split()[1]) * 1024
              for line in Path('/proc/meminfo').read_text().splitlines()
              if line.startswith(('MemTotal:', 'MemAvailable:'))}
    save(label + '-admission.json', dict(disks=rows, memory=memory))
    assert all(r['free'] >= 20 * 1024**3 and r['free'] / r['total'] >= .10 for r in rows)
    assert memory['MemAvailable'] / memory['MemTotal'] > .10


def execute(label, argv, timeout, env):
    floor(label)
    started = time.monotonic()
    timed_out = False
    try:
        result = run_captured(argv, timeout=timeout, cwd=ROOT, env=env)
        stdout, stderr, code = result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired as error:
        stdout, stderr = error.stdout or b'', error.stderr or b''
        code, timed_out = None, True
    (OUT / (label + '.stdout')).write_bytes(stdout)
    (OUT / (label + '.stderr')).write_bytes(stderr)
    result = dict(argv=list(map(str, argv)), exit_code=code, timeout=timed_out,
                  timeout_seconds=timeout, elapsed_seconds=time.monotonic() - started,
                  qualification=False)
    save(label + '.json', result)
    return result


def checked(label, argv, timeout, env):
    row = execute(label, argv, timeout, env)
    assert row['exit_code'] == 0 and not row['timeout'], label
    return row


def fixture(body, definitions=''):
    return definitions + '\nfn probe() -> int {\n' + body + '''
}
shadow probe { assert (== (probe) 42) }
fn main() -> int { return (- (probe) 42) }
shadow main { assert (== (main) 0) }
'''


def fixtures():
    cases = {}
    for element, value, check in [('bool', 'true', '(list_bool_get items 0)'),
                                  ('int', '42', '(== (list_int_get items 0) 42)')]:
        cases['primitive-' + element] = fixture(f'''
    let items: List<{element}> = (list_{element}_with_capacity 8)
    let before: bool = (list_{element}_is_empty items)
    (list_{element}_push items {value})
    let valid: bool = (and before (and (not (list_{element}_is_empty items)) {check}))
    (list_{element}_free items)
    if valid {{ return 42 }}
    return 0
''')
    for element in ['AuditPoint', 'Audit_Point']:
        definition = f'struct {element} {{ value: int }}\n'
        for operation in ['neighbors', 'with_capacity', 'is_empty']:
            constructor = f'(list_{element}_with_capacity 8)' if operation == 'with_capacity' else f'(list_{element}_new)'
            before = f'(list_{element}_is_empty items)' if operation == 'is_empty' else f'(== (list_{element}_length items) 0)'
            cases[element + '-' + operation] = fixture(f'''
    let items: List<{element}> = {constructor}
    let before: bool = {before}
    (list_{element}_push items {element} {{ value: 42 }})
    let item: {element} = (list_{element}_get items 0)
    let valid: bool = (and before (and (== item.value 42) (== (list_{element}_length items) 1)))
    (list_{element}_free items)
    if valid {{ return 42 }}
    return 0
''', definition)
    cases['declared-compound'] = fixture('    return (list_AuditPoint_with_capacity 42)\n', '''
struct AuditPoint { value: int }
fn list_AuditPoint_with_capacity(value: int) -> int { return value }
shadow list_AuditPoint_with_capacity { assert (== (list_AuditPoint_with_capacity 42) 42) }
''')
    return cases


def main():
    assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == PRODUCT
    subprocess.run(['git', 'diff', '--exit-code', 'HEAD'], check=True)
    names = subprocess.check_output(['git', 'ls-files', '-z']).decode().split('\0')
    sources = {n: digest(ROOT / n) for n in names if n and (ROOT / n).is_file()}
    save('sources-before.json', sources)
    cc = shlex.split(os.environ.get('CC', 'cc'))
    tools = {str(Path(shutil.which(n)).resolve()): digest(Path(shutil.which(n)).resolve())
             for n in [cc[0], 'as', 'ld', 'make', 'python3']}
    save('tools-before.json', tools)
    env = dict(os.environ, NANO_BUILD_CACHE=str(ROOT / 'obj/module_cache'),
               NANO_SHADOW_TIMEOUT_SECONDS='10', NANO_SHADOW_TRACE='1')
    save('invocation.json', dict(product_revision=PRODUCT, audit_revision=os.environ['AUDIT_REVISION'],
        environment={n: env.get(n) for n in ['CC', 'CFLAGS', 'LDFLAGS', 'PATH', 'TMPDIR',
            'NANO_BUILD_CACHE', 'NANO_SHADOW_TIMEOUT_SECONDS', 'NANO_SHADOW_TRACE']},
        qualification=False, scope_change=False,
        limits='I collect independent unmodified-source diagnostic outcomes. I establish no paired timing, original emitter/platform acceptance, complete tool/provider closure or authorized delivery exclusion.'))
    checked('compiler-version', cc + ['--version'], 30, env)
    checked('build', ['make', '-f', 'Makefile.gnu', '-j2', 'CC=' + os.environ.get('CC', 'cc'),
        'bin/nanoc_c', 'nano_virt', 'nano_vm'], 600, env)
    images = {str(ROOT / 'bin' / n): digest(ROOT / 'bin' / n) for n in ['nanoc_c', 'nano_virt', 'nano_vm']}
    save('images-before.json', images)
    generated = OUT / 'generated-provider'
    generated.mkdir()
    checked('generate-provider', ['bash', 'scripts/generate_list.sh', 'AuditPoint', generated, 'AuditPoint'], 20, env)
    (generated / 'type.h').write_text('#ifndef AUDIT_POINT_TYPE_H\n#define AUDIT_POINT_TYPE_H\ntypedef struct { int value; } AuditPoint;\n#endif\n')
    (generated / 'driver.c').write_text('''#include "list_AuditPoint.h"
#include <assert.h>
int main(void) {
    List_AuditPoint *items = nl_list_AuditPoint_with_capacity(8);
    assert(nl_list_AuditPoint_is_empty(items));
    assert(nl_list_AuditPoint_capacity(items) >= 8);
    nl_list_AuditPoint_push(items, (AuditPoint){42});
    assert(!nl_list_AuditPoint_is_empty(items));
    assert(nl_list_AuditPoint_get(items, 0).value == 42);
    nl_list_AuditPoint_free(items);
    return 0;
}
''')
    checked('build-provider', cc + ['-std=c99', '-Wall', '-Wextra', '-Werror', '-UNDEBUG',
        '-include', str(generated / 'type.h'), str(generated / 'driver.c'),
        str(generated / 'list_AuditPoint.c'), '-o', str(generated / 'driver')], 60, env)
    provider = checked('run-provider', [generated / 'driver'], 10, env)
    outcomes = {}
    for label, source in fixtures().items():
        directory = OUT / label
        directory.mkdir()
        path = directory / 'fixture.nano'
        path.write_text(source)
        case_env = dict(env, TMPDIR=str(directory))
        rows = {}
        for route in ['cseed', 'nanovirt']:
            output = directory / ('product' if route == 'cseed' else 'product.nvm')
            sentinel = b'I retain the prior output on refusal.\n'
            output.write_bytes(sentinel)
            report = directory / 'shadow-report.json'
            argv = [ROOT / 'bin/nanoc_c', path, '-o', output, '--llm-shadow-json', report] if route == 'cseed' else [ROOT / 'bin/nano_virt', path, '--emit-nvm', '-o', output]
            row = execute(label + '-' + route + '-compile', argv, 300, case_env)
            data = output.read_bytes() if output.is_file() else None
            row['output_preserved'] = data == sentinel
            row['output_sha256'] = hashlib.sha256(data).hexdigest() if data is not None else None
            if route == 'cseed' and report.exists():
                row['shadow_report_sha256'] = digest(report)
                try:
                    row['shadow_report'] = json.loads(report.read_text())
                except (ValueError, UnicodeError) as error:
                    row['shadow_report_error'] = repr(error)
            if row['exit_code'] == 0:
                assert not row['output_preserved'] and not row['timeout']
                if route == 'cseed':
                    assert data is not None and data[:6] == b'\x7fELF\x02\x01'
                    run = execute(label + '-cseed-execute', [output], 10, case_env)
                else:
                    verified = execute(label + '-vm-verify', [ROOT / 'bin/nano_vm', '--verify-only', output], 30, case_env)
                    row['verification'] = verified
                    run = execute(label + '-vm-execute', [ROOT / 'bin/nano_vm', output], 10, case_env) if verified['exit_code'] == 0 else None
                row['execution'] = run
            rows[route] = row
            outcomes[label] = rows
            save('outcomes.json', outcomes)
    after = {n: digest(ROOT / n) for n in sources}
    image_after = {n: digest(Path(n)) for n in images}
    tool_after = {n: digest(Path(n)) for n in tools}
    save('sources-after.json', after); save('images-after.json', image_after); save('tools-after.json', tool_after)
    assert after == sources and image_after == images and tool_after == tools
    artifacts = {str(p.relative_to(OUT)): digest(p) for p in OUT.rglob('*') if p.is_file()}
    save('artifacts.json', artifacts)
    controls = {}
    for label in ['primitive-bool', 'primitive-int']:
        controls[label] = all(outcomes[label][route]['exit_code'] == 0
            and outcomes[label][route].get('execution') is not None
            and outcomes[label][route]['execution']['exit_code'] == 0 for route in ['cseed', 'nanovirt'])
        report = outcomes[label]['cseed'].get('shadow_report', {})
        controls[label] = controls[label] and report.get('success') is True and report.get('completed') is True and report.get('test_count') == 2
    refusals_preserved = all(row['output_preserved'] for routes in outcomes.values() for row in routes.values()
                            if row['exit_code'] != 0 and not row['timeout'])
    save('result.json', dict(collection_completed=True, controls=controls, qualification=False,
        generated_provider_exit_code=provider['exit_code'], refusals_preserved=refusals_preserved,
        scope_change=False, original_release_gate_passed=False, outcomes=outcomes))
    assert refusals_preserved, 'I retain a changed prior output on refusal.'
    assert all(controls.values()), 'I retain failed primitive controls; I accept no generic-call conclusion from them.'
    print(json.dumps(dict(collection_completed=True, cases=len(outcomes), controls=controls,
        compile_exits={name: {route: row['exit_code'] for route, row in rows.items()} for name, rows in outcomes.items()},
        qualification=False)))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    main()
