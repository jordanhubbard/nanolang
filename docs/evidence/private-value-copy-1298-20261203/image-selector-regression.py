"""I reproduce my image-selection failure with host true, not product code."""
import hashlib, importlib.util, json, os, shutil, subprocess, tempfile
from pathlib import Path
root = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('corrected', root/'scripts/qualify_private_value_copy.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
old = {}; exec(subprocess.check_output(['git','show','82e94bf9f75c8d2ea8e8f25e40c0da5893fd9489:scripts/qualify_private_value_copy.py'], cwd=root), old)
with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as temporary:
    source = Path(temporary)/'source'; out = Path(temporary)/'out'
    (source/'obj').mkdir(parents=True); (source/'tests').mkdir()
    for name in ['obj/test_private_value_copy','obj/test_env_record_storage','tests/test_eval']:
        shutil.copy('/usr/bin/true', source/name)
    unrelated = subprocess.check_output(['git','show','82e94bf9f75c8d2ea8e8f25e40c0da5893fd9489:tests/test_cond_comprehensive'], cwd=root)
    (source/'tests/test_cond_comprehensive').write_bytes(unrelated)
    (source/'tests/test_cond_comprehensive').chmod(0o755)
    capture = out/'eval-images'/'baseline'; capture.mkdir(parents=True)
    shutil.copyfile(source/'tests/test_eval',capture/'test_eval')
    digest = hashlib.sha256((capture/'test_eval').read_bytes()).hexdigest()
    (capture/'capture.json').write_text(json.dumps(dict(captured_before_execution=True,source=str(source/'tests/test_eval'),sha256=digest)))
    (source/'tests/test_eval').unlink()
    failed = False
    try: old['retain_component_images'](source,out,'baseline','normal')
    except subprocess.CalledProcessError as error:
        assert error.cmd[-1] == str(source/'tests/test_cond_comprehensive'); failed = True
    assert failed
    module.retain_component_images(source,out,'baseline','normal')
    manifest = json.loads((out/'baseline-original-images.json').read_text())
    assert set(manifest) == {'obj/test_private_value_copy','obj/test_env_record_storage','tests/test_eval'}
    assert all(v['sha256']==digest and not v['asan_symbol'] for v in manifest.values())
    print(json.dumps(dict(old_selector_reproduced_failure=failed, corrected_selector_accepted_expected_images=True, expected_images=sorted(manifest), actual_project_native_code_executed=False, release_accepted=False),sort_keys=True))
