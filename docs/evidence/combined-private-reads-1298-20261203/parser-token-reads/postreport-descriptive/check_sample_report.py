"""I check report data with synthetic identities, never native acceptance."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import re
import zipfile

BASE=Path(__file__).resolve().parent


def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,BASE/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


r=load('sample_report_controls','sample_report.py')
golden=load('sample_native_golden','check_identity.py')
mach=load('sample_image_golden','check_macho_image.py')
results=[]


def equal(left,right):
    if left!=right:raise RuntimeError(repr(left)+' != '+repr(right))


def check(name,fn,message=None):
    try:fn()
    except (r.Refusal,TypeError) as error:
        if message is None or message not in str(error):raise RuntimeError(name+': '+str(error)) from error
    else:
        if message is not None:raise RuntimeError(name+': missing refusal')
    results.append({'name':name,'passed':True})


def packet_wire(packet):return json.dumps(packet,separators=(',',':')).encode()+b'\n'


def inputs(image=None,path='/Users/runner/work/nanolang/bin/nanoc_c',pid=300,parent=200):
    image=bytes(mach.fixture()) if image is None else image
    pre,pc=golden.fixture();post,qc=golden.fixture()
    for packet,ctx,helper in ((pre,pc,400),(post,qc,401)):
        packet['helper_pid']=ctx['helper_pid']=helper
        ctx.update(parent_pid=parent,child_pid=pid,executable=path)
        for role,process_id,ppid in (('parent',parent,100),('child',pid,parent)):
            packet[role]['pid']=process_id
            for key in ('first_bsd','second_bsd'):packet[role][key].update(pid=process_id,ppid=ppid)
            packet[role]['path'].update(bytes_hex=path.encode().hex(),result=len(path.encode()))
    for obj in (post,post['parent'],post['child']):
        for key in ('before_ns','after_ns'):obj[key]+=500
    for key in ('outer_start_ns','outer_end_ns'):qc[key]+=500
    sha=hashlib.sha256(image).hexdigest()
    return dict(image=image,pre_packet=packet_wire(pre),post_packet=packet_wire(post),
        pre_context=pc,post_context=qc,sample_start_ns=1100,sample_end_ns=1400,
        disk_guard=dict(clock='CLOCK_MONOTONIC',realpath_before_hex=path.encode().hex(),
            realpath_after_hex=path.encode().hex(),realpath_before_ns=100,realpath_after_ns=1800,
            sha256_before=sha,sha256_after=sha,sha256_before_ns=200,sha256_after_ns=2100,
            original_launch_ns=500,original_terminal_ns=2000))


def report(name='nanoc_c',pid=300,parent=200,header_path=None,image_path=None):
    header_path=header_path or '/Users/USER/*/'+name
    image_path=image_path or '/Users/*/'+name
    return f'''Analysis of sampling {name} (pid {pid}) every 10 milliseconds
Process:         {name} [{pid}]
Path:            {header_path}
Load Address:    0x102810000
Identifier:      {name}
Version:         0
Code Type:       ARM64
Platform:        macOS
Parent Process:  {name} [{parent}]
Target Type:     live task
OS Version:     macOS 27.0.1 (26A434)
Report Version: 7
Analysis Tool:  /usr/bin/sample
----

Call graph:
    3 Thread_42   DispatchQueue_1: com.apple.main-thread  (serial)
      3 main  (in {name}) + 16  [0x102810010]
      + 2 env_clear_variables  (in {name}) + 32  [0x102810020]
      +   1 env_journal_clear  (in {name}) + 48  [0x102810030]
      + 1 env_reclaim_static_arrays  (in {name}) + 64  [0x102810040]

Total number in stack (recursive counted multiple, when >=5):
I retain this summary as opaque text.
Sort by top of stack, same collapsed (when >= 5):
I infer no time from this summary.
Binary Images:
       0x102810000 -        0x102811fff +{name} (0) <01020304-0506-0708-090A-0B0C0D0E0F10> {image_path}
       0x180000000 -        0x180000fff  libSystem.B.dylib (1) <FFFFFFFF-FFFF-FFFF-FFFF-FFFFFFFFFFFF> /usr/lib/libSystem.B.dylib
'''.encode()


def read(raw=None,change=None,**options):
    data=inputs(**options)
    if change:change(data)
    return r.read_product_report(report() if raw is None else raw,**data)


def replaced(before,after):
    raw=report();equal(raw.count(before),1)
    return raw.replace(before,after)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retained-archive',type=Path)
    parser.add_argument('--retained-readback-out',type=Path)
    args=parser.parse_args()
    positive=read()
    check('privacy forms remain basename-only data',lambda:equal(
        (positive['header_path_identity'],positive['image_path_identity'],positive['descriptive_raw_report_valid']),
        ('privacy_template_basename_only','privacy_template_basename_only',False)))
    check('journal path endpoint represented by its node id',lambda:equal(
        positive['watched_aggregate_path_endpoints']['env_journal_clear'],[2]))
    check('full positive node parent chain',lambda:equal([n['parent'] for n in positive['nodes']],[None,0,1,0]))
    check('opaque summaries are returned without interpreting them',lambda:equal(
        positive['opaque_total_summary_utf8'],'Total number in stack (recursive counted multiple, when >=5):\nI retain this summary as opaque text.\n'))
    check('literal header and image path forms',lambda:equal(read(report(
        header_path='/Users/runner/work/nanolang/bin/nanoc_c',image_path='/Users/runner/work/nanolang/bin/nanoc_c'))['header_path_identity'],
        'literal_native_path'))
    check('literal path outside Users allowed without privacy inference',lambda:equal(read(report(
        header_path='/private/bin/nanoc_c',image_path='/private/bin/nanoc_c'),path='/private/bin/nanoc_c')['image_path_identity'],'literal_native_path'))
    check('privacy outside Users refuses',lambda:read(path='/private/bin/nanoc_c'),'ineligible sample privacy path')
    check('header privacy minimum depth refuses',lambda:read(path='/Users/runner/nanoc_c'),'ineligible sample privacy path')
    check('unknown privacy spelling refuses',lambda:read(report(header_path='/Users/*/nanoc_c')),'ineligible sample privacy path')
    check('wrong fixed native basename refuses',lambda:read(path='/Users/runner/work/other'),'fixed sample basename')
    fixture_inputs=inputs(path='/Users/runner/work/owned_fixture')
    check('separate fixed fixture wrapper',lambda:equal(r.read_fixture_report(report(name='owned_fixture'),**fixture_inputs)['descriptive_raw_report_valid'],False))
    check('product cannot use fixture wrapper name',lambda:r.read_product_report(report(name='owned_fixture'),**fixture_inputs),'fixed sample basename')
    check('parser refuses prebuilt native success dict',lambda:read(change=lambda d:d.update(pre_packet={'accepted':True})),'non-byte identity document')
    check('parser takes no independent PID keyword',lambda:r.read_product_report(report(),**inputs(),pid=300),'unexpected keyword argument')
    check('parser takes no independent basename keyword',lambda:r.read_product_report(report(),**inputs(),basename='nanoc_c'),'unexpected keyword argument')
    for field in ('realpath_before_hex','realpath_after_hex'):
        check('controller '+field+' required',lambda field=field:read(change=lambda d:d['disk_guard'].__setitem__(field,'00')),'controller realpath equality')
    for field in ('sha256_before','sha256_after'):
        check('disk '+field+' required',lambda field=field:read(change=lambda d:d['disk_guard'].__setitem__(field,'0'*64)),'changed on-disk sample image')
    for field,value in (('realpath_before_ns',501),('realpath_after_ns',1540),('sha256_before_ns',501),
                        ('sha256_after_ns',1999),('original_terminal_ns',1500)):
        check('disk timing '+field,lambda field=field,value=value:read(change=lambda d:d['disk_guard'].__setitem__(field,value)),'mistimed controller disk guards')
    check('foreign disk clock refuses',lambda:read(change=lambda d:d['disk_guard'].update(clock='MACH_ABSOLUTE_TIME')),'foreign disk-guard clock')
    check('boolean disk time refuses',lambda:read(change=lambda d:d['disk_guard'].update(original_launch_ns=True)),'invalid original_launch_ns')
    def changed_generation(data):
        packet=json.loads(data['post_packet']);packet['child']['usage']['start_absolute']+=1
        data['post_packet']=packet_wire(packet)
    check('post native generation cannot be omitted',lambda:read(change=changed_generation),'changed child generation')
    check('sample bracket must be contained by real query brackets',lambda:read(change=lambda d:d.update(sample_end_ns=1600)),'outside paired identity brackets')
    for before,after,message in (
        (b'(pid 300)',b'(pid 301)','foreign sample introduction'),
        (b'Process:         nanoc_c [300]',b'Process:         nanoc_c [301]','report PID or parent'),
        (b'nanoc_c [200]',b'nanoc_c [201]','report PID or parent'),
        (b'Code Type:       ARM64',b'Code Type:       X86-64','sample Code Type'),
        (b'Target Type:     live task',b'Target Type:     corpse','sample Target Type'),
        (b'Report Version: 7',b'Report Version: 8','sample Report Version'),
        (b'Analysis Tool:  /usr/bin/sample',b'Analysis Tool:  /other/sample','sample Analysis Tool'),
        (b'Load Address:    0x102810000',b'Load Address:    0x102814000','UUID or load address'),
        (b'01020304-0506-0708-090A-0B0C0D0E0F10',b'01020304-0506-0708-090A-0B0C0D0E0F11','UUID or load address'),
        (b'com.apple.main-thread',b'com.apple.main-thread.extra','labeled main thread'),
        (b'com.apple.main-thread',b'prefix.com.apple.main-thread','labeled main thread'),
        (b'Thread_42   DispatchQueue_1: com.apple.main-thread  (serial)',b'Thread_42','labeled main thread'),
        (b'      +   1 env_journal_clear',b'      +    1 env_journal_clear','invalid frame depth'),
        (b'      +   1 env_journal_clear',b'      +       1 env_journal_clear','broken tree indentation'),
        (b'      +   1 env_journal_clear',b'      +   3 env_journal_clear','aggregate frame counts'),
        (b'      + 1 env_reclaim_static_arrays',b'      + 2 env_reclaim_static_arrays','aggregate frame counts'),
        (b'+ 48  [0x102810030]',b'+ 48  [0x102820000]','PC range or image-label mismatch'),
        (b'env_journal_clear  (in nanoc_c)',b'env_journal_clear  (in libSystem.B.dylib)','PC range or image-label mismatch'),
        (b'      +   1 env_journal_clear',b'UNKNOWN      +   1 env_journal_clear','frame grammar'),
        (b'Total number in stack (recursive counted multiple, when >=5):',b'Total number in stack BAD','total summary'),
        (b'Binary Images:',b'Binary Images MISSING:','Binary Images section'),
    ):
        check('report refusal '+after.decode(),lambda before=before,after=after:read(replaced(before,after)),message)
    def unaligned():
        raw=report().replace(b'0x102810000',b'0x102810001')
        return read(raw)
    check('same header/image start but unaligned refuses',unaligned,'unaligned sample load or slide')
    check('PC inside TEXT but beyond reported image refuses',lambda:read(report().replace(
        b'0x102811fff',b'0x102810025')),'PC range or image-label mismatch')
    check('PC inside reported image but beyond TEXT refuses',lambda:read(report().replace(
        b'0x102811fff',b'0x102813fff').replace(b'0x102810030',b'0x102812010')),'PC range or image-label mismatch')
    check('program PC falling in another image refuses',lambda:read(replaced(
        b'0x102810030',b'0x180000010')),'PC range or image-label mismatch')
    check('duplicate UUID under another name refuses',lambda:read(report().replace(
        b'FFFFFFFF-FFFF-FFFF-FFFF-FFFFFFFFFFFF',b'01020304-0506-0708-090A-0B0C0D0E0F10')),'UUID or load address')
    check('duplicate image start is rejected by earlier overlap guard',lambda:read(report().replace(
        b'0x180000000 -',b'0x102810000 -')),'overlapping binary-image ranges')
    check('reversed image interval refuses',lambda:read(report().replace(
        b'0x180000fff',b'0x17fffffff')),'reversed binary-image range')
    check('original launch at pre-query start refuses',lambda:read(change=lambda d:d['disk_guard'].update(
        original_launch_ns=999)),'mistimed controller disk guards')
    program_line=report().split(b'Binary Images:\n')[1].splitlines()[0]
    check('duplicate program image refuses',lambda:read(report()+program_line+b'\n'),'overlapping binary-image ranges')
    main_line=b'    3 Thread_42   DispatchQueue_1: com.apple.main-thread  (serial)\n'
    check('duplicate thread id refuses',lambda:read(report().replace(main_line,main_line+main_line)),'duplicate thread ids')
    second=(b'    3 Thread_43   DispatchQueue_2: com.apple.main-thread  (serial)\n'
            b'      3 main  (in nanoc_c) + 16  [0x102810010]\n')
    check('two labeled mains refuse',lambda:read(report().replace(b'Total number in stack',second+b'Total number in stack')),'ambiguous labeled main thread')
    check('duplicate header refuses',lambda:read(report().replace(b'Version:         0\n',b'Version:         0\nProcess: duplicate\n')),'duplicate sample header fields')
    check('PC list complete qualifies symbol',lambda:equal(read(replaced(
        b'+ 32  [0x102810020]',b'+ 32,36  [0x102810020,0x102810024]'))['watched_aggregate_path_endpoints']['env_clear_variables'],[1]))
    elided=read(replaced(b'+ 32  [0x102810020]',b'+ 32,36,...  [0x102810020,0x102810024,...]'))
    check('elided program row and descendants never qualify',lambda:equal(
        (elided['watched_aggregate_path_endpoints']['env_clear_variables'],elided['watched_aggregate_path_endpoints']['env_journal_clear']),([],[])))
    check('elided sibling does not suppress unrelated qualified branch',lambda:equal(
        elided['watched_aggregate_path_endpoints']['env_reclaim_static_arrays'],[3]))
    for replacement in (b'+ 32,...  [0x102810020]',b'+ 32  [0x102810020,...]',
                        b'+ 32,36  [0x102810020]',b'+ 32,..  [0x102810020,...]'):
        check('PC/offset list mismatch '+repr(replacement),lambda replacement=replacement:read(replaced(
            b'+ 32  [0x102810020]',replacement)),'frame')
    check('invalid UTF8 refuses',lambda:read(report()+b'\xff\n'),'non-UTF8')
    check('NUL refuses',lambda:read(report()+b'\0\n'),'NUL-bearing')
    check('incomplete final line refuses',lambda:read(report()[:-1]),'incomplete')
    check('unknown image trailer refuses',lambda:read(report()+b'truncated image\n'),'binary-image grammar')
    for control in ('\t','\r','\v','\f','\x1c','\x1d','\x1e','\x7f','\x85','\u2028','\u2029'):
        check('non-LF line/control character '+repr(control),lambda control=control:read(report().replace(
            b'Version:         0',b'Version:         0'+control.encode())),'non-LF sample control')
    check('CRLF report refuses explicitly',lambda:read(report().replace(b'\n',b'\r\n')),'non-LF sample control')
    check('arbitrary prefix bars are not drawing columns',lambda:read(replaced(
        b'      3 main',b'||||||3 main')),'aggregate drawing columns')
    check('missing image PC refuses',lambda:read(replaced(b'+ 48  [0x102810030]',b'+ 48')),'frame grammar')
    check('fat MachO refuses before report assertions',lambda:read(change=lambda d:d.update(image=b'\xca\xfe\xba\xbe'+d['image'][4:])),'image metadata')
    def source_contract():
        for function in (r.read_product_report,r.read_fixture_report):
            equal(set(inspect.signature(function).parameters),{'raw','image','pre_packet','post_packet',
                'pre_context','post_context','sample_start_ns','sample_end_ns','disk_guard'})
        tree=ast.parse((BASE/'sample_report.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_inputs')
        calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        equal(sum(n.func.attr=='parse_query' for n in calls),2)
        equal(sum(n.func.attr=='validate_pair' for n in calls),1)
        pairs=next(n for n in calls if n.func.attr=='validate_pair')
        equal([ast.unparse(n) for n in pairs.args],['pre','post'])
        assignments={n.targets[0].id:ast.unparse(n.value) for n in ast.walk(fn)
                     if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
        equal(assignments['pid'],"pre['child']['pid']")
        equal(assignments['parent'],"pre['child']['first_bsd']['ppid']")
        equal(assignments['path_hex'],"pre['child']['path']['bytes_hex']")
        matching_flags=0
        for node in ast.walk(tree):
            if isinstance(node,ast.Dict):
                for key,value in zip(node.keys,node.values):
                    if isinstance(key,ast.Constant) and key.value=='descriptive_raw_report_valid':
                        matching_flags+=1
                        equal(ast.dump(value),ast.dump(ast.Constant(False)))
            if isinstance(node,ast.Subscript) and isinstance(node.ctx,ast.Store) and isinstance(node.slice,ast.Constant):
                equal(node.slice.value=='descriptive_raw_report_valid',False)
        equal(matching_flags,1)
        equal((r.MAX_REPORT,r.MAX_LINE,r.MAX_NODES,r.MAX_DEPTH,r.MAX_IMAGES),(67108864,65536,200000,8192,4096))
    check('fixed public API, raw-pair validation and false observation flag source',source_contract)
    if args.retained_archive:
        if args.retained_readback_out is None:raise RuntimeError('I require an exclusive retained output.')
        with args.retained_archive.open('rb') as stream:equal(hashlib.file_digest(stream,'sha256').hexdigest(),
            'aefdea05457fd52fdbf75b484e722b4255abe17cab5ef7842761982b422b012d')
        with zipfile.ZipFile(args.retained_archive) as archive:
            raw=archive.read('dispatch-start.sample.txt');image=archive.read('images/nanoc_c')
        result=read(raw,image=image,pid=4876,parent=3241)
        check('real retained report parses all 32450 frame rows',lambda:equal(len(result['nodes']),32450))
        check('real retained report processes the one explicitly elided row',lambda:equal(sum(n['addresses_elided'] for n in result['nodes']),1))
        check('real retained report processes four complete multi-PC rows',lambda:equal(
            sum(len(n['visible_pcs'])>1 and not n['addresses_elided'] for n in result['nodes']),4))
        check('real retained report remains data-only with synthetic native inputs',lambda:equal(result['descriptive_raw_report_valid'],False))
        independent=json.loads((BASE/'independent-retained-frame-facts.json').read_text())
        elided_ids=[i for i,n in enumerate(result['nodes']) if n['addresses_elided']]
        excluded_descendants=sum(n['image']=='nanoc_c' and not n['program_symbol_eligible'] and
                                 not n['addresses_elided'] for n in result['nodes'])
        check('independent raw scan agrees with frame count/elision and exclusions',lambda:equal(
            (result['report_sha256'],len(result['nodes']),elided_ids,excluded_descendants),
            (independent['report_sha256'],independent['frame_rows'],independent['elided_row_indices'],
             independent['program_descendants_of_elided_rows'])))
        custody=json.loads((BASE/'retained-sample-input-custody.json').read_text())
        for row in custody['files']:
            body=raw if row['member']=='dispatch-start.sample.txt' else image
            equal(hashlib.sha256(body).hexdigest(),row['sha256'])
        digest=hashlib.sha256(json.dumps(result['nodes'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
        summary={k:v for k,v in result.items() if k!='nodes'}
        summary.update(frame_nodes=len(result['nodes']),frame_nodes_sha256=digest,
                       addresses_elided_rows=sum(n['addresses_elided'] for n in result['nodes']),
                       elided_row_node_indices=elided_ids,
                       program_rows_disqualified_by_elided_ancestry=excluded_descendants,
                       synthetic_native_identity_inputs=True,old_observation_stays_refused=True)
        with args.retained_readback_out.open('x') as output:output.write(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'kind':'sample_report_source_data_controls','passed':len(results),
                      'native_execution':False,'controls':results},indent=2))


if __name__=='__main__':main()
