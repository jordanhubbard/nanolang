#!/usr/bin/env python3
"""I retain my frozen paired-driver checks while selecting private Value controls."""
import ast
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys

TEMPLATE_SHA256 = '12c976ce78711c31e1a0f7f766f7cd90b6fa9247a930b0b5d4a3952973bba272'
REPLACEMENTS = [("BASE = 'a41113f04b02f658f866770323f91ae24994de39'",
  "BASE = 'c01f192b35ae33a84182469234cd248a7cbfcc11'"),
 ("fixture = 'test_packed_record_copy' if args.packed else 'test_record_name_copy'",
  "fixture = 'test_private_value_copy' if args.packed else 'test_record_name_copy'"),
 ("target_list = TARGETS + (['test-record-name-copy'] if args.packed else [])",
  "target_list = TARGETS + (['test-record-name-copy', 'test-packed-record-copy'] if args.packed "
  'else [])'),
 ("'.test_output/packed-record-copy'", "'.test_output/private-value-copy'"),
 ("'.test_output/short-names-baseline'", "'.test_output/value-copy-baseline'"),
 ("'.test_output/short-names-disabled'", "'.test_output/value-copy-disabled'"),
 ("        allowed.update({'tests/test_packed_record_copy.c', "
  "'.github/workflows/packed-record-copy.yml'})",
  "        allowed.update({'tests/test_packed_record_copy.c', "
  "'.github/workflows/packed-record-copy.yml', 'tests/test_private_value_copy.c', "
  "'scripts/qualify_private_value_copy.py', 'scripts/capture_private_value_shell.py', "
  "'.github/workflows/private-value-copy.yml'})"),
 ("'docs/evidence/current-packed-copy-1298-20261203/'",
  "'docs/evidence/current-packed-copy-1298-20261203/', "
  "'docs/evidence/private-value-copy-1298-20261203/'"),
 ('# I validate private packed clones while retaining every public name-copy test.',
  '# I validate private Value-array copies without changing existing ownership fixtures.'),
 ("'.short-record-disabled.mk'", "'.private-value-disabled.mk'"),
 ("'NANO_DISABLE_PACKED_RECORD_COPY' if args.packed",
  "'NANO_DISABLE_PRIVATE_VALUE_COPY' if args.packed"),
 ('                expected_rows = [dict(layout_case=i, canonical=i in (0,1,4),\n'
  "                    single_copy=int(role == 'candidate' and i in (0,1,4))) for i in range(8)]\n"
  '                expected_rows += [dict(empty_and_oversized=2), '
  'dict(protected_packed_spans=16),\n'
  "                                  dict(packed_record_copy=int(role == 'candidate'))]\n",
  "                enabled = int(role == 'candidate')\n"
  '                expected_rows = [dict(raw_flag_cases=16, value_copy_calls=16 * enabled),\n'
  '                    dict(managed_alias_export_cases=1, value_copy_calls=enabled),\n'
  '                    dict(public_zero_large_carrier_cases=5, value_copy_calls=0),\n'
  '                    dict(nested_fallback_cases=2, outer_copy_calls=enabled, '
  'inner_copy_calls=enabled),\n'
  '                    dict(protected_value_spans=16, value_copy_calls=16 * enabled),\n'
  '                    dict(heap_exact_spans=16, value_copy_calls=16 * enabled),\n'
  '                    dict(private_value_copy=enabled)]\n'),
 ("'I preserve independent packed record metadata and every fallback.'",
  "'I preserve private Value snapshots and all managed ownership boundaries.'"),
 ("            run(role, 'original-components', make + target_list, 600)",
  "            env['NANO_PRIVATE_COPY_CAPTURE_ROOT'] = str(out/'eval-images'/role)\n"
  "            run(role, 'original-components', make + ['SHELL=' + "
  "str(root/'scripts/capture_private_value_shell.py')] + target_list, 600)\n"
  '            retain_component_images(source, out, role, args.profile)')]

def prepared_source():
    source = Path('scripts/qualify_short_record_names.py').read_text()
    assert hashlib.sha256(source.encode()).hexdigest() == TEMPLATE_SHA256
    original = source
    for before, after in REPLACEMENTS:
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    before_asserts = sum(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(original)))
    after_asserts = sum(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(source)))
    assert before_asserts == after_asserts
    return original, source, before_asserts


def retain_component_images(source, out, role, profile):
    retained = {}
    for name in ['obj/test_private_value_copy', 'obj/test_env_record_storage']:
        path = source/name
        assert path.is_file() and os.access(path, os.X_OK)
        with path.open('rb') as stream:
            magic = stream.read(4)
        assert magic in [b'\x7fELF', b'\xcf\xfa\xed\xfe', b'\xfe\xed\xfa\xcf']
        relative = str(path.relative_to(source))
        destination = out/'original-images'/role/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        shutil.copyfile(path, destination)
        symbols = subprocess.check_output(['nm', str(path)])
        destination.with_name(destination.name + '.nm').write_bytes(symbols)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == before
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == before
        retained[relative] = {'sha256': before, 'bytes': path.stat().st_size,
                              'retained': str(destination), 'asan_symbol': b'__asan_init' in symbols}
        assert retained[relative]['asan_symbol'] == (profile == 'san')
    capture = json.loads((out/'eval-images'/role/'capture.json').read_text())
    captured = out/'eval-images'/role/'test_eval'
    assert capture['captured_before_execution'] is True
    assert capture['source'] == str(source/'tests/test_eval')
    assert hashlib.sha256(captured.read_bytes()).hexdigest() == capture['sha256']
    symbols = subprocess.check_output(['nm', str(captured)])
    captured.with_name(captured.name + '.nm').write_bytes(symbols)
    retained['tests/test_eval'] = {
        'sha256': capture['sha256'], 'bytes': captured.stat().st_size,
        'retained': str(captured), 'asan_symbol': b'__asan_init' in symbols,
        'captured_before_execution': True,
    }
    assert retained['tests/test_eval']['asan_symbol'] == (profile == 'san')
    (out/(role+'-original-images.json')).write_text(json.dumps(retained, indent=2) + '\n')


def main():
    original, source, count = prepared_source()
    out = Path('.test_output/private-value-copy')
    out.mkdir(parents=True, exist_ok=True)
    (out/'applied-paired-driver.py').write_text(source)
    (out/'driver-boundary.json').write_text(json.dumps({
        'template_sha256': TEMPLATE_SHA256,
        'applied_sha256': hashlib.sha256(source.encode()).hexdigest(),
        'original_assert_count': count, 'applied_assert_count': count,
        'replacements': REPLACEMENTS, 'release_accepted': False,
    }, indent=2) + '\n')
    if '--packed' not in sys.argv:
        sys.argv.append('--packed')
    exec(compile(source, str(out/'applied-paired-driver.py'), 'exec'),
         {'__name__': '__main__', '__file__': str(Path('scripts/qualify_short_record_names.py').resolve()), 'retain_component_images': retain_component_images})


if __name__ == '__main__':
    main()
