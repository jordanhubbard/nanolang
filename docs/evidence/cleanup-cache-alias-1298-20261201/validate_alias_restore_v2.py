from pathlib import Path
import sys, json, zipfile, shutil, os, hashlib
W=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130')
Q=Path(__file__).resolve().parent
E=Q.parent/'compact-original-4b0d-20261130'
sys.path.insert(0,str(W/'scripts'))
import ci_shadow_cleanup_phases as observer
C=Q/'alias-validation-v2';C.mkdir();root=C/'alias-control-root';root.mkdir()
receipt=json.loads((E/'darwin-bootstrap/nanoc_bootstrap.json').read_text())
(root/'bin').mkdir();(root/'bin/nanoc_bootstrap.json').write_text(json.dumps(receipt))
bases=sorted({Path(p).relative_to(receipt['root']).parent.parent for p in receipt['hosts']})
with zipfile.ZipFile(E/'darwin-bootstrap.zip') as z:
    for info in z.infolist():
        name=Path(info.filename)
        if not name.is_relative_to('nanolang/nanolang'):continue
        relative=name.relative_to('nanolang/nanolang')
        if not any(relative.is_relative_to(base) for base in bases):continue
        assert '..' not in relative.parts and not relative.is_absolute()
        target=root/relative
        if info.is_dir():target.mkdir(parents=True,exist_ok=True)
        else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(info))
def unchanged_directories():
    assert all((root/base/'current').is_dir() and not (root/base/'current').is_symlink() for base in bases)
def snapshot():
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for base in bases for p in (root/base).rglob('*') if p.is_file() and not p.is_symlink()}
before=snapshot();base=root/bases[0];alias=base/'current'
original_plan=json.loads((Q/'alias-topology-readback.json').read_text())['unique_content_matches']
generation=base/original_plan[str(bases[0])]['unique_matching_generation']
control=base/'.observer-publication-control';control.symlink_to(generation.name,target_is_directory=True)
try:
    os.replace(control,alias)
    raise RuntimeError('My directory publication control unexpectedly succeeded.')
except IsADirectoryError as error:
    directory_errno=error.errno
finally:
    if control.is_symlink():control.unlink()
unchanged_directories();assert snapshot()==before
ambiguous=base/'.nano-gen-observer-ambiguous';shutil.copytree(generation,ambiguous)
negative=C/'ambiguous-control';negative.mkdir()
try:
    observer.restore_cache_aliases(root,negative)
    raise RuntimeError('My ambiguous generation was accepted.')
except AssertionError as error:
    ambiguous_refusal=str(error)
    assert ', 2)' in ambiguous_refusal,ambiguous_refusal
unchanged_directories();assert not (negative/'cache-alias-mirrors').exists();assert not (negative/'cache-alias-plan.json').exists()
ambiguous.rename(negative/'duplicate-generation')
assert snapshot()==before
file=next(p for p in sorted(alias.rglob('*')) if p.is_file());original=file.read_bytes()
file.write_bytes(original+b'\nobserver-mismatch\n')
negative2=C/'mismatch-control';negative2.mkdir();(negative2/'changed-bytes').write_bytes(file.read_bytes())
try:
    observer.restore_cache_aliases(root,negative2)
    raise RuntimeError('My mismatched mirror was accepted.')
except AssertionError as error:
    mismatch_refusal=str(error)
    assert ', 0)' in mismatch_refusal,mismatch_refusal
finally:file.write_bytes(original)
unchanged_directories();assert not (negative2/'cache-alias-mirrors').exists();assert not (negative2/'cache-alias-plan.json').exists();assert snapshot()==before
positive=C/'positive-alias-control';positive.mkdir();records=observer.restore_cache_aliases(root,positive)
assert len(records)==6
for record in records:
    current=root/record['cache']/'current'
    assert current.is_symlink() and os.readlink(current)==record['relative_target']
    assert current.resolve()==(current.parent/record['relative_target']).resolve()
control.symlink_to(generation.name,target_is_directory=True);os.replace(control,alias)
assert alias.is_symlink() and alias.resolve()==generation.resolve()
after=snapshot();canonical_before={n:v for n,v in before.items() if '/current/' not in n}
assert after==canonical_before
report={'qualification':False,'product_executed':False,'real_archive_control':True,
        'actual_caches':len(records),'mirror_entries':sum(len(r['entries']) for r in records),
        'directory_publication_refused_errno':directory_errno,'restored_link_publication_succeeded':True,
        'ambiguity_refused_before_mutation':ambiguous_refusal,
        'mismatch_refused_before_mutation':mismatch_refusal,
        'all_canonical_generation_bytes_unchanged':True,'all_mirrors_preserved':True,
        'unique_links':{r['cache']:r['relative_target'] for r in records},
        'observer_script_sha256':hashlib.sha256((W/'scripts/ci_shadow_cleanup_phases.py').read_bytes()).hexdigest()}
(Q/'alias-controls-v2.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
