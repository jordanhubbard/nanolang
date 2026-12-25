#!/usr/bin/env python3
"""I verify source-selection evidence without importing tests or running products."""
import argparse,ast,copy,gzip,hashlib,importlib.util,json,re,sys,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sha=lambda raw:hashlib.sha256(raw).hexdigest()
ORIGINAL='099e8db9af1cd5baddecf3b0e531c4a5c837830f';PRODUCT='4e0d06879c4d22534fbc672868a42b3fca9b266e'

def deny_execution(event,args):
    if event in ('subprocess.Popen','os.system','os.exec','socket.connect')or(event=='import'and str(args[0]).split('.')[0]in ('tests','scripts')):
        raise AssertionError('I inspect source; I do not execute its tests,tools or network requests.')
sys.addaudithook(deny_execution)

def tree_entries(raw):
    result={};at=0
    while at<len(raw):
        space=raw.index(b' ',at);zero=raw.index(b'\0',space)
        mode=raw[at:space].decode();name=raw[space+1:zero].decode();oid=raw[zero+1:zero+21].hex()
        assert name not in result;result[name]=(mode,oid);at=zero+21
    assert at==len(raw);return result

def check_git(proof,content):
    assert set(proof['revisions'])=={ORIGINAL,PRODUCT}
    def obj(kind,oid):
        row=proof['objects'][oid];assert row['kind']==kind;raw=content(row['sha256'])
        assert sha(raw)==row['sha256']and len(raw)==row['bytes']
        assert hashlib.sha1(kind.encode()+b' '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==oid
        return raw
    for revision,row in proof['revisions'].items():
        raw=obj('commit',revision);assert raw.decode().splitlines()[0]=='tree '+row['root_tree']
    for key,row in proof['files'].items():
        revision,name=key.split(':',1);assert not Path(name).is_absolute()and '..'not in Path(name).parts
        tree=proof['revisions'][revision]['root_tree'];chain=[]
        for i,part in enumerate(Path(name).parts):
            chain.append(tree);mode,child=tree_entries(obj('tree',tree))[part]
            if i<len(Path(name).parts)-1:assert mode=='40000';tree=child
            else:
                assert mode in ('100644','100755')and row['mode']==mode and row['blob']==child
                data=content(row['sha256']);assert len(data)==row['bytes']and sha(data)==row['sha256']
                assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==child
        assert chain==row['trees']

def rules(source,name):
    lines=source.splitlines(keepends=True);result=[]
    for i,line in enumerate(lines):
        if re.match('^'+re.escape(name)+r'\s*:',line):
            end=i+1;j=i+1
            while j<len(lines)and(lines[j].startswith(('\t','#'))or not lines[j].strip()):
                if lines[j].startswith('\t'):end=j+1
                j+=1
            result.append(''.join(lines[i:end]))
    assert result;return result

def check_semantics(catalog,mapping,inventory,bodies,fresh):
    assert catalog['qualification']is False and catalog['m1_3_complete']is False and catalog['tests_imported_or_executed']is False
    assert len(catalog['methods'])==416 and catalog==fresh
    assert len(catalog['modules'])==40 and len(catalog['recovered_helper_bindings'])==11
    assert sum(r['skip_at_frozen_discovery']for r in catalog['methods'].values())==9
    assert mapping['qualification']is False and mapping['m1_3_complete']is False and mapping['source_review_only']is True
    assert mapping['execution_requirements_unmet']is True
    assert mapping['required_original_junit_routes']==['seed-native','seed-vm','stage1','stage2']
    assert mapping['required_additional_junit_route']=='C-produced NanoISA-to-C AOT'
    assert mapping['junit_compile_seconds']==120 and mapping['junit_run_seconds']==60
    groups={g['issue']:g for g in inventory['groups']};assert len(mapping['groups'])==len(groups)==8
    seen=set();selected=set();count=0
    for row in mapping['groups']:
        number=row['issue'];assert number not in seen;seen.add(number);original=groups[number]
        assert sha(bodies[number].encode())==row['original_body_sha256']
        requirements=[line for line in bodies[number].splitlines()if line.startswith('- ')]
        if number==980:requirements+=[next(line for line in bodies[number].splitlines()if line.startswith('Acceptance:'))]
        if number==987:requirements=[next(line for line in bodies[number].splitlines()if line.startswith('I require the unchanged nine-method'))]
        expected=sorted(i for i in catalog['methods']if any(i.startswith(m+'.')for m in original['modules']))
        assert row['full_required_method_selection']==expected
        assert row['original_make_targets']==original['targets']
        assert row['original_make_prerequisites_and_bindings']=={t:inventory['make_query']['targets'][t]for t in original['targets']}
        assert row['original_producer_policy']==inventory['producer_policy'][str(number)]
        assert row['every_original_runtime_subcase_required']is True
        assert [r['original_requirement']for r in row['criteria']]==requirements
        assert len(row['criteria'])==len(requirements)
        for index,criterion in enumerate(row['criteria'],1):
            assert criterion['id']==str(number)+'.'+str(index)
            witnesses=criterion['primary_source_witnesses'];assert witnesses and len(witnesses)==len(set(witnesses))and set(witnesses)<=set(expected)
            assert criterion['acceptance_proven']is False and criterion['required_evidence']
        selected.update(expected);count+=len(requirements)
    assert seen==set(groups)and selected==set(catalog['methods'])and count==35
    assert len(mapping['specific_source_boundaries'])==6 and len(mapping['remaining_review_and_execution'])==4

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-current-source',action='store_true');parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    raw=(HERE/'manifest.json').read_bytes();assert sha(raw)=='c7f6f8bc84975304b4a7d48898f3078078283e67e4e2944a660ea1ca26a49471';manifest=json.loads(raw)
    assert manifest['qualification']is False and manifest['m1_3_complete']is False and manifest['product_or_test_execution']is False
    cache={}
    for key,row in manifest['objects'].items():
        assert re.fullmatch('[a-f0-9]{64}',key)
        raw=(HERE/'objects'/(key+'.gz')).read_bytes();assert len(raw)==row['compressed_bytes']and sha(raw)==row['compressed_sha256']
        data=gzip.decompress(raw);assert len(data)==row['bytes']and sha(data)==key;cache[key]=data
    def content(key):return cache[key]
    def logical(name):
        row=manifest['files'][name];raw=content(row['sha256']);assert len(raw)==row['bytes'];return raw
    report=lambda name:json.loads(logical(name))
    census_raw=logical('original-census-manifest.json');assert sha(census_raw)=='b888a6999e3b1298ce0bd6b8ca06096b29cfa98ea33aed203016fc947521f5b9';census=json.loads(census_raw)
    inventory=report('inventory.json');row,=[r for r in census['files']if r['path']=='preparation/inventory.json'];assert sha(logical('inventory.json'))==row['sha256']
    bodies={}
    for number in (978,979,980,981,985,986,987,1081):
        name='issues/'+str(number)+'.json';row,=[r for r in census['files']if r['path']=='preparation/issue-'+str(number)+'.json']
        assert sha(logical(name))==row['sha256'];bodies[number]=report(name)['body']
    gap=report('closure-gap.json');assert gap['closed_closure_admission']is False and gap['product_or_test_execution']is False
    assert gap['missing_original_record']not in {r['path']for r in census['files']}
    expected_controls=['drop-method','drop-imported-helper','narrow-producers','erase-obligation','extend-budget','erase-added-route','claim-acceptance','erase-platform-predicate','change-runtime-loop']
    for interpreter in ['python315','python312']:
        assert logical('controls/'+interpreter+'.stderr')==b''
        lines=logical('controls/'+interpreter+'.stdout').decode().splitlines();record=json.loads(lines[0])
        assert record['semantic_refusal_controls']==expected_controls and record['product_or_test_execution']is False
        assert lines[-1].startswith('I verify35 original obligation rows,416 direct method identities,40 imported source modules')
    proof=report('git-source-proof.json');check_git(proof,content)
    catalog=report('catalog.json');mapping=report('obligations.json');fixtures=report('fixture-bindings.json')
    assert len(fixtures)==21
    for path,row in fixtures.items():assert row['sha256']==proof['files'][ORIGINAL+':'+path]['sha256']and row['current_equals_original099']is True
    for module,row in catalog['modules'].items():assert row['sha256']==proof['files'][ORIGINAL+':'+row['path']]['sha256']
    canonical={r['path']:r for r in census['files']}
    assert set(catalog['recovered_helper_bindings'])=={r['path']for r in catalog['modules'].values()if 'current/'+r['path']not in canonical}
    for path,row in catalog['recovered_helper_bindings'].items():
        assert row['original_revision']==ORIGINAL and row['absent_from_original_capsule']is True and row['current_equals_original']is True
        assert row['blob']==proof['files'][ORIGINAL+':'+path]['blob']and row['sha256']==proof['files'][ORIGINAL+':'+path]['sha256']
    helper=HERE/'catalog_source.py';assert sha(helper.read_bytes())==manifest['reader_helper_sha256']
    spec=importlib.util.spec_from_file_location('source_review_catalog',helper);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    work=ROOT/'.test_output';work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='source-review-',dir=work)as temp:
        temp=Path(temp)
        for row in catalog['modules'].values():
            path=temp/row['path'];path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content(row['sha256']))
        fresh,source_files=module.collect(temp,inventory,census,catalog['recovered_helper_bindings'])
    check_semantics(catalog,mapping,inventory,bodies,fresh)
    contracts=report('make-contracts.json');assert len(contracts)==18 and set(contracts)==set(inventory['make_query']['targets'])
    original=content(proof['files'][ORIGINAL+':Makefile.gnu']['sha256']).decode();current=content(proof['files'][PRODUCT+':Makefile.gnu']['sha256']).decode()
    for name,row in contracts.items():
        assert row['original']==rules(original,name)==rules(current,name)==row['current']
        assert row['original_prerequisites']==inventory['make_query']['targets'][name]
    if args.check_current_source:
        for path,data in source_files.items():assert(ROOT/path).read_bytes()==data,path
        for path,row in fixtures.items():assert sha((ROOT/path).read_bytes())==row['sha256'],path
        for name in contracts:assert rules((ROOT/'Makefile.gnu').read_text(),name)==contracts[name]['original']
    controls=[]
    if args.self_test:
        changes=[('drop-method',lambda c,m:c['methods'].pop(next(iter(c['methods'])))),('drop-imported-helper',lambda c,m:c['modules'].pop('tests.characterize_assembler_debug')),('narrow-producers',lambda c,m:m['groups'][0]['original_producer_policy'].update(native_fixture_compilers=['nanoc_c'])),('erase-obligation',lambda c,m:m['groups'][0]['criteria'].pop()),('extend-budget',lambda c,m:m.update(junit_compile_seconds=121)),('erase-added-route',lambda c,m:m.update(required_additional_junit_route='seed-vm')),('claim-acceptance',lambda c,m:m.update(m1_3_complete=True)),('erase-platform-predicate',lambda c,m:next(v for v in c['methods'].values()if v['skip_at_frozen_discovery']).update(skip_at_frozen_discovery=False)),('change-runtime-loop',lambda c,m:next(v for v in c['modules']['tests.test_selfhost_native_array_slice']['controls']if v['kind']=='loop').update(iterable="('nanoc_c',)"))]
        for name,change in changes:
            c,m=copy.deepcopy(catalog),copy.deepcopy(mapping);change(c,m)
            try:check_semantics(c,m,inventory,bodies,fresh)
            except(AssertionError,KeyError):controls.append(name)
            else:raise AssertionError('I accepted a changed source obligation: '+name)
        print(json.dumps({'semantic_refusal_controls':controls,'product_or_test_execution':False}))
    print('I verify35 original obligation rows,416 direct method identities,40 imported source modules,11 recovered helper bindings,21 literal test fixtures and18 unchanged Make rules. The1751 static control records are not executed subcases; M1.3 and release acceptance remain open.')

if __name__=='__main__':main()
