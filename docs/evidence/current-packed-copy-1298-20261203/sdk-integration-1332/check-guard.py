"""I check exact diagnostic-file admission without running native qualification."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    path = args.repo / 'scripts/qualify_short_record_names.py'
    source = path.read_text()
    module = ast.parse(source)
    node = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == 'packed_observer_paths')
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    git = lambda *argv: subprocess.check_output(['git', *argv], cwd=args.repo)
    tree = {}
    parent = '059f856c35a85919f3d1c257b6d141170bdc4a08'
    for row in git('ls-tree', '-rz', parent).split(b'\0'):
        if row:
            info, name = row.split(b'\t', 1)
            tree[name.decode()] = info.decode()
    allowed = scope['packed_observer_paths'](tree)
    checks = [dict(case='actual-frozen-parent', accepted=True)]
    for name in sorted(allowed):
        for kind in ('changed-blob', 'missing-path', 'changed-mode'):
            changed = dict(tree)
            if kind == 'changed-blob':
                changed[name] = '100644 blob ' + '0' * 40
            elif kind == 'missing-path':
                changed.pop(name)
            else:
                changed[name] = changed[name].replace('100644', '100755', 1)
            try:
                scope['packed_observer_paths'](changed)
            except AssertionError as error:
                assert error.args == (name,)
            else:
                raise AssertionError((name, kind))
            checks.append(dict(path=name, case=kind, accepted=False))
    original = ast.parse(git('show', '2863d2d7fb528d34746915265e4438c984458c48:scripts/qualify_short_record_names.py'))
    module.body.remove(node)
    main_node = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    new_guard = next(n for n in main_node.body if isinstance(n, ast.If) and
        ast.get_source_segment(source, n) == 'if args.packed:\n        allowed.update(packed_observer_paths(new_tree))')
    main_node.body.remove(new_guard)
    assert ast.dump(module) == ast.dump(original)
    args.out.write_text(json.dumps(dict(frozen_parent=parent,
        qualifier_sha256=hashlib.sha256(source.encode()).hexdigest(), allowed_observer_paths=sorted(allowed),
        checks=checks, other_driver_ast_unchanged=True, native_execution=False), indent=2) + '\n')
    print('I accept the frozen parent and reject nine changed,missing or executable-mode diagnostic blobs;all other driver AST remains unchanged.')


if __name__ == '__main__':
    main()
