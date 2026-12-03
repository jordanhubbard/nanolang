"""I read my complete Darwin packet without executing retained images."""
import hashlib,json,subprocess,zipfile
from pathlib import Path
base=Path(__file__).parent/'darwin-run-47173045069'
receipt=json.loads((base/'receipt.json').read_text()); path=Path(receipt['raw_zip'])
assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['sha256']
with zipfile.ZipFile(path) as z:
    assert z.testzip() is None
    def read(n):return json.loads(z.read(n))
    result=read('private-value-result.json'); original=read('result.json')
    assert result['passed'] is True and original['passed'] is True and original['positive_leak_detected'] is True
    assert result['product']=='08e38a2a83a6981ababd0f587c5d19676a07e0c6' and result['observer']=='fd35c8bf32ac2231269d82568ca22def0f165368'
    assert result['release_accepted'] is False and result['measured_benefit_accepted'] is False
    assert result['original_result']==original
    manifests=0
    for file,sizekey in [('artifacts.json','size'),('private-manifest.json','bytes')]:
        manifest=read(file)
        for name,row in manifest.items():
            raw=z.read(name);assert len(raw)==row[sizekey] and hashlib.sha256(raw).hexdigest()==row['sha256'];manifests+=1
    assert 'private-admission/admission.json' in read('private-manifest.json')
    before=read('sources-before.json');assert before==read('sources-after.json')
    assert read('tools-before.json')==read('tools-after.json')==read('private-tools-after.json')
    assert read('images-before.json')==read('images-after.json')
    environment=read('environment.json');assert environment['ASAN_OPTIONS']=='detect_leaks=1:halt_on_error=1:abort_on_error=1'
    assert environment['LSAN_OPTIONS']=='detect_leaks=1:exitcode=23' and environment['UBSAN_OPTIONS']=='halt_on_error=1:print_stacktrace=1'
    commands=read('commands.json');assert [x['label'] for x in commands]==['compiler-version','positive-leak-build','positive-leak-run','original-strict-fixtures']
    assert [x['seconds'] for x in commands]==[30,60,60,600]
    assert all(not x['timeout'] for x in commands)
    assert all(x['exit_code']==0 for x in commands if x['label']!='positive-leak-run')
    assert b'Direct leak of 1337 byte(s)' in z.read('positive-leak-run.stderr') and b'LeakSanitizer: detected memory leaks' in z.read('positive-leak-run.stderr')
    assert commands[2]['exit_code'] in [1,23,-6]
    assert result['private_targets']==['test-env-record-storage','test-record-name-copy','test-packed-record-copy','test-private-value-copy']
    assert commands[-1]['argv'][-4:]==result['private_targets'] and commands==result['original_commands']
    command=read('private-command.json');assert command['terminal'] and command['exit_code']==0 and command['timeout_seconds']==60 and not command.get('timed_out')
    text=z.read('private-control.stdout').decode().splitlines();assert len(text)==8 and text[-1]=='I preserve private Value snapshots and all managed ownership boundaries.'
    expected=[dict(raw_flag_cases=16,value_copy_calls=16),dict(managed_alias_export_cases=1,value_copy_calls=1),dict(public_zero_large_carrier_cases=5,value_copy_calls=0),dict(nested_fallback_cases=2,outer_copy_calls=1,inner_copy_calls=1),dict(protected_value_spans=16,value_copy_calls=16),dict(heap_exact_spans=16,value_copy_calls=16),dict(private_value_copy=1)]
    assert [json.loads(x) for x in text[:-1]]==expected==result['rows']
    assert z.read('private-control.stderr')==b''
    symbols=z.read('private-value-copy.nm');assert b'__asan_init' in symbols and b'__ubsan_' in symbols
    image=z.read('images/test_private_value_copy');assert image[:8]==bytes.fromhex('cffaedfe0c000001') and len(image)==result['private_image_bytes'] and hashlib.sha256(image).hexdigest()==result['private_image_sha256']
    local=Path('/home/jkh/.worktrees/nanolang/short-record-names-1298-20261202')
    assert result['frozen_controller_sha256']=='cc72cf52e456982fe7a258c0c2ac2128216888c48abf51313282745af9ee5c3d'
    for name,digest in result['controller_hashes'].items():assert hashlib.sha256((local/'scripts'/name).read_bytes()).hexdigest()==digest
    for name,row in before.items():
        if name.startswith(('src/','tests/')) or name=='Makefile.gnu':
            candidate=Path('/home/jkh/.worktrees/nanolang/private-value-copy-1298-20261203')/name
            assert hashlib.sha256(candidate.read_bytes()).hexdigest()==row['sha256']
    for name,row in read('tools-before.json').items():assert hashlib.sha256(z.read('selected-tools/'+name)).hexdigest()==row['sha256']
    for name,digest in read('images-before.json').items():assert hashlib.sha256(z.read('images/'+Path(name).name)).hexdigest()==digest
    assert b'use-after-poison' in z.read('retired-slot-poison.stderr')
    summary=dict(**receipt,product=result['product'],observer=result['observer'],manifest_hash_checks=manifests,source_before_after_checks=len(before),commands=5,original_and_private_passed=True,exact_rows=expected,positive_leak_detected=True,release_accepted=False,measured_benefit_accepted=False)
(base/'independent-readback.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))
