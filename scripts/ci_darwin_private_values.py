"""I extend my frozen Darwin ownership controller with private Value controls."""
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path
import subprocess

import ci_darwin_record_fixtures as original

PRODUCT = '08e38a2a83a6981ababd0f587c5d19676a07e0c6'
FROZEN = 'cc72cf52e456982fe7a258c0c2ac2128216888c48abf51313282745af9ee5c3d'

def main():
    assert hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest() == FROZEN
    root = Path.cwd().resolve()
    out = root/'.test_output/darwin-record-fixtures'
    binary = root/'obj/test_private_value_copy'
    assert not binary.exists()
    assert hashlib.sha256((root/'tests/test_private_value_copy.c').read_bytes()).hexdigest() == '46dd7a269cc10f9a94b66132102f5f7a9d8b8bb79791752971605fc598b8e61a'
    original.PRODUCT = PRODUCT
    original.TARGETS = [*original.TARGETS, 'test-private-value-copy']
    result = dict(product=PRODUCT, observer=sys.argv[sys.argv.index('--observer')+1], passed=False, release_accepted=False, measured_benefit_accepted=False)
    try:
        original.main()
        raw = binary.read_bytes()
        original.guard.native_image(raw, True)
        digest = hashlib.sha256(raw).hexdigest()
        (out/'images/test_private_value_copy').write_bytes(raw)
        tools = json.loads((out/'tools-before.json').read_text())
        symbols = subprocess.check_output([tools['nm']['path'], str(binary)], timeout=30)
        (out/'private-value-copy.nm').write_bytes(symbols)
        assert b'__asan_init' in symbols and b'__ubsan_' in symbols
        environment = dict(os.environ, **json.loads((out/'environment.json').read_text()))
        (out/'private-admission').mkdir()
        original.guard.admission(root, out/'private-admission')
        started = time.monotonic()
        command = dict(argv=[str(binary)], timeout_seconds=60, terminal=False)
        original.guard.save(out/'private-command.json', command)
        process = subprocess.Popen([str(binary)], cwd=root, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            stdout, stderr = process.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            command['timed_out'] = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate(timeout=10)
        (out/'private-control.stdout').write_bytes(stdout)
        (out/'private-control.stderr').write_bytes(stderr)
        command.update(terminal=True, pid=process.pid, exit_code=process.returncode, elapsed_seconds=time.monotonic()-started)
        original.guard.save(out/'private-command.json', command)
        assert process.returncode == 0 and not command.get('timed_out', False)
        lines = stdout.decode().splitlines()
        assert len(lines) == 8 and lines[-1] == 'I preserve private Value snapshots and all managed ownership boundaries.'
        rows = [json.loads(line) for line in lines[:-1]]
        expected = [dict(raw_flag_cases=16,value_copy_calls=16), dict(managed_alias_export_cases=1,value_copy_calls=1), dict(public_zero_large_carrier_cases=5,value_copy_calls=0), dict(nested_fallback_cases=2,outer_copy_calls=1,inner_copy_calls=1), dict(protected_value_spans=16,value_copy_calls=16), dict(heap_exact_spans=16,value_copy_calls=16), dict(private_value_copy=1)]
        assert rows == expected
        assert hashlib.sha256(binary.read_bytes()).hexdigest() == digest
        assert json.loads((out/'sources-after.json').read_text()) == original.guard.source_guard(root)
        after_tools = {name: dict(path=row['path'],size=Path(row['path']).stat().st_size,sha256=hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()) for name,row in tools.items()}
        assert after_tools == tools
        original.guard.save(out/'private-tools-after.json', after_tools)
        original_result = json.loads((out/'result.json').read_text())
        assert original_result['passed'] is True
        commands = json.loads((out/'commands.json').read_text())
        controller_hashes = {name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ['ci_darwin_record_fixtures.py','ci_selfhosted_compound_audit.py','ci_run_current_copy_census.py']}
        result.update(passed=True, private_targets=original.TARGETS, original_commands=commands, controller_hashes=controller_hashes, original_result=original_result, rows=rows, private_image_sha256=digest, private_image_bytes=len(raw), frozen_controller_sha256=FROZEN)
    finally:
        original.guard.save(out/'private-value-result.json', result)
        original.guard.save(out/'private-manifest.json', {str(path.relative_to(out)):dict(bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in out.rglob('*') if path.is_file() and (path.name.startswith('private-') or path.name=='test_private_value_copy' or path.relative_to(out).parts[0]=='private-admission') and path.name!='private-manifest.json'})
    assert result['passed']

if __name__ == '__main__':
    main()
