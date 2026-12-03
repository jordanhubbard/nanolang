"""I inspect real retained Linux and Darwin bootstrap inputs without executing them."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-root', type=Path, required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('observer_data_only', args.repo / 'scripts/ci_selfhosted_compound_audit.py')
    observer = importlib.util.module_from_spec(spec); spec.loader.exec_module(observer)
    spec = importlib.util.spec_from_file_location('reader_data_only', args.repo / 'docs/evidence/selfhosted-compound-audit-1322-20261203/read-candidate.py')
    reader = importlib.util.module_from_spec(spec); spec.loader.exec_module(reader)
    rows = []
    for artifact, darwin in [(15677112692, False), (15677797485, True)]:
        metadata = json.loads((args.private_root / f'{artifact}.json').read_text())
        archive = args.private_root / f'{artifact}.zip'
        assert archive.stat().st_size == metadata['size_in_bytes']
        assert 'sha256:' + hashlib.sha256(archive.read_bytes()).hexdigest() == metadata['digest']
        with zipfile.ZipFile(archive) as z:
            names = z.namelist(); assert len(names) == len(set(names)) and z.testzip() is None
            markers = [n for n in names if n.endswith('/bin/nanoc_bootstrap.json')]
            assert len(markers) == 1
            prefix = markers[0][:-len('bin/nanoc_bootstrap.json')]
            receipt = json.loads(z.read(markers[0]))
            assert receipt['phase'] == 'stage2' and receipt['raw_stage1_stage2_equal']
            assert receipt['shadow_timeout_seconds'] == 30 and receipt['stage_timeout_seconds'] == 1800
            assert len(receipt['steps']) == 17 and all(s['exit_code'] == 0 for s in receipt['steps'])
            one = z.read(prefix + 'bin/nanoc_stage1.nvm'); two = z.read(prefix + 'bin/nanoc_stage2.nvm')
            assert one == two and observer.sha(two) == receipt['artifacts']['nanoc_stage2.nvm']
            assert reader.module_import_paths(two) == set(receipt['hosts'])
            binary = z.read(prefix + 'bin/nanoc_stage2')
            assert observer.sha(binary) == receipt['artifacts']['nanoc_stage2']
            observer.native_image(binary, darwin)
            rejected = []
            for label, body, mode in [('other-platform', binary, not darwin), ('wrong-machine', bytearray(binary), darwin)]:
                if label == 'wrong-machine':
                    if darwin: struct.pack_into('<I', body, 4, 0x01000007)
                    else: struct.pack_into('<H', body, 18, 183)
                try: observer.native_image(body, mode)
                except AssertionError: rejected.append(label)
                else: raise AssertionError(label)
            assert len(receipt['hosts']) == 6
            host_rows = []
            for name, digest in receipt['hosts'].items():
                relative = observer.host_relative(Path(receipt['root']), receipt, name, darwin)
                raw = z.read(prefix + str(relative)); assert observer.sha(raw) == digest
                observer.native_image(raw, darwin)
                host_rows.append(str(relative))
            first = next(iter(receipt['hosts']))
            for label, name in [('outside-root', '/outside/' + Path(first).name),
                                ('wrong-suffix', first[:-6] + '.so' if darwin else first[:-3] + '.dylib'),
                                ('mutable-generation', first.replace(Path(first).parent.name, 'mutable-generation'))]:
                try: observer.host_relative(Path(receipt['root']), receipt, name, darwin)
                except (AssertionError, ValueError): rejected.append(label)
                else: raise AssertionError(label)
            rows.append(dict(artifact=artifact, platform='darwin' if darwin else 'linux',
                provider_product=metadata['workflow_run']['head_sha'], bootstrap_steps=17,
                raw_module_bytes=len(two), native_stage2_bytes=len(binary), immutable_host_paths=host_rows,
                refused_controls=rejected, native_execution=False, accepted_isolated_product=False))
    args.out.write_text(json.dumps(dict(rows=rows, accepted_preparation=True, accepted_release=False), indent=2) + '\n')
    print(json.dumps([dict(platform=r['platform'], hosts=len(r['immutable_host_paths']), refusals=len(r['refused_controls'])) for r in rows]))


if __name__ == '__main__':
    main()
