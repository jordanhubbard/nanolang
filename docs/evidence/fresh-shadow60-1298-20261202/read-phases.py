"""I verify retained diagnostic bytes without executing a product image."""
import ast, hashlib, json, os
from pathlib import Path
import subprocess, sys, textwrap, zipfile
PRODUCT='53f627d33f4493b1c90f3d904b2418f9fd2a8257'
OBSERVER='7c781f06cb44f0fd939aad0cfb94ad0c102cbf28'
RUN=46809434822
ORIGINAL_SEED='6e47a8f646c27954a3109c54d03c683643b4545d7221ba0c399734734b051a25'
Q='.test_output/shadow-completion-diagnostic/'
PINS={'run-api.json': 'd43e67a97f471e36ccfb78d2d0926a83846ed314a1d702659a557d7daef3aeb5', 'jobs-api.json': '7426b8c34c30d3213079191274f8f4b7ce132e293872f2355ab3b1107552f7f4', 'artifacts-api.json': '6c5bf5ddb09214bfefa915d6eaf5d84c27b5c3173703ba807dabf2604b7e618f'}

def sha(b):return hashlib.sha256(b).hexdigest()
def git(repo,revision,name):
    return subprocess.check_output(['git','-C',str(repo),'show',revision+':'+name],env=dict(os.environ,GIT_NO_REPLACE_OBJECTS='1'))

def read(repo,directory):
    def load(name):
        raw=(directory/name).read_bytes();assert sha(raw)==PINS[name],('I refuse changed API bytes.',name)
        return json.loads(raw)
    run,jobs,api=map(load,['run-api.json','jobs-api.json','artifacts-api.json'])
    assert run['id']==RUN and run['head_sha']==OBSERVER and run['conclusion']=='success' and run['status']=='completed'
    assert run['repository']['full_name']=='jordanhubbard/nanolang'
    assert jobs['total_count']==len(jobs['jobs'])==2 and all(j['conclusion']=='success' and j['run_id']==RUN and j['head_sha']==OBSERVER for j in jobs['jobs'])
    items=[a for a in api['artifacts'] if a['name'].startswith('fresh-shadow60-')]
    assert len(items)==2 and api['total_count']==len(api['artifacts'])
    library=git(repo,'209086012068f031748bccbff105cb61d863b61e','docs/evidence/fresh-call-arguments-1298-20261202/read-focused.py').decode()
    tree=ast.parse(library);scope=dict(hashlib=hashlib,subprocess=subprocess,os=os)
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['sha','git_hashes']]
    assert len(selected)==2;exec(compile(ast.Module(body=selected,type_ignores=[]),'<pinned Git helper>','exec'),scope)
    workflow=git(repo,OBSERVER,'.github/workflows/fresh-argument-shadow-diagnostic.yml').decode()
    script=textwrap.dedent(workflow.split("cat > .test_output/shadow-completion-diagnostic/run.py <<'PY'\n",1)[1].split('\n          PY\n',1)[0])+'\n'
    images={'bin/'+n for n in ['nanoc_c','nano_virt','nano_vm','nvm2c','nanoisa','nano_as_capture.so','nano_aot_runtime.o']}
    images|={'lib/libnano_'+n+'_runtime.a' for n in ['file','socket','services','websocket']}
    summaries=[]
    for item in items:
        mode='final-cleanup' if '-final-cleanup-' in item['name'] else 'production-phases'
        assert item['name']=='fresh-shadow60-'+mode+'-'+OBSERVER
        assert item['workflow_run']['id']==RUN and item['workflow_run']['head_sha']==OBSERVER
        path=directory/(str(item['id'])+'.zip');raw=path.read_bytes()
        assert len(raw)==item['size_in_bytes'] and 'sha256:'+sha(raw)==item['digest']
        with zipfile.ZipFile(path) as z:
            assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
            doc=lambda name:json.loads(z.read(Q+name))
            invocation,result=doc('invocation.json'),doc('result.json')
            assert invocation['product_revision']==PRODUCT and invocation['observer_revision']==OBSERVER and invocation['observer_mode']==mode
            assert invocation['run_count']==1 and not invocation['qualification']
            assert invocation['shadow_seconds']==60 and invocation['original_release_shadow_seconds']==10 and invocation['command_seconds']==300
            assert invocation['environment']['NANO_SHADOW_TIMEOUT_SECONDS']=='60' and invocation['environment']['NANO_SHADOW_PHASE_TRACE']=='1'
            assert invocation['environment']['NANO_SHADOW_TRACE'] is None
            root=invocation['cwd'];assert len(invocation['command'])==4
            output=Path(invocation['command'][3]);assert output.name=='nanoc_c' and str(output.parent)==invocation['environment']['TMPDIR'] and str(output.parent).startswith('/tmp/nano-native-shadows-')
            assert invocation['command'][:3]==[root+'/bin/nanoc_c',root+'/tests/selfhost_shadow_emitter.nano','-o']
            assert result['exit_code']==0 and not result['command_timeout'] and result['elapsed_seconds']<300 and result['primary_error'] is None
            assert not result['qualification'] and not result['original_release_gate_passed']
            before,after=doc('identities-before.json'),doc('identities-after.json');assert before==after and len(before)==6264
            assert doc('identity-status.json')==dict(identities_equal=True,primary_error=None)
            rooted={k[len(root)+1:]:v for k,v in before.items() if k.startswith(root+'/')}
            host={k:v for k,v in before.items() if not k.startswith(root+'/')};assert set(host)=={'/usr/bin/x86_64-linux-gnu-gcc-15','/usr/bin/x86_64-linux-gnu-as','/usr/bin/x86_64-linux-gnu-ld.bfd','/usr/bin/make','/usr/bin/python3.14'}
            assert sha(z.read(Q+'run.py'))==sha(script.encode())==rooted[Q+'run.py']
            assert images<=rooted.keys()
            for n in images:assert sha(z.read(n))==rooted[n],n
            sources={n:v for n,v in rooted.items() if n not in images|{Q+'run.py'}}
            assert len(sources)==6247 and {'src/eval.c','src/env.c','src/main.c','src/eval/value_journal.inc','src_nano/typecheck.nano','tests/selfhost_shadow_emitter.nano'}<=sources.keys()
            expected=scope['git_hashes'](repo,PRODUCT,sources.keys())
            if mode=='final-cleanup':
                original={};observed={}
                for n in ['src/env.c','src/main.c','src/eval/value_journal.inc']:
                    original[n]=z.read(Q+'observer-sources/'+Path(n).name+'.original')
                    observed[n]=z.read(Q+'observer-sources/'+Path(n).name+'.observed')
                    assert original[n]==git(repo,PRODUCT,n)
                    expected[n]=sha(observed[n])
                helper=ast.parse(git(repo,PRODUCT,'scripts/ci_current_shadow_cleanup.py').decode());audit=dict(hashlib=hashlib)
                definitions=[]
                for n in helper.body:
                    if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='GC_READER' for t in n.targets):audit['GC_READER']=ast.literal_eval(n.value)
                    if isinstance(n,ast.FunctionDef) and n.name in ['function_source','audit_clones']:definitions.append(n)
                assert len(definitions)==2;exec(compile(ast.Module(body=definitions,type_ignores=[]),'<pinned clone audit>','exec'),audit)
                proof=audit['audit_clones'](original['src/env.c'].decode(),original['src/eval/value_journal.inc'].decode(),observed['src/env.c'].decode(),observed['src/eval/value_journal.inc'].decode())
                assert doc('clone-proof.json')['proof']==proof
                assert sha(observed['src/env.c'])=='fcbc91e94a19968e5d77463b024d97b8bf9e9a47ac06ee6e4f4ce70a2fd108a5'
                assert sha(observed['src/eval/value_journal.inc'])=='786820e63c17a733039f2ea2bf901a9ccbd3ff8c364a33002d44cf0786724007'
                assert sha(observed['src/main.c'])=='88b9f2eccb9dee0fb7a4d6e3b82d83a25c147eab5f858ffe80a700cecb0f2689'
            assert sources==expected
            original_factory=doc('original-factory.json');seed=doc('source-artifact.json')
            assert seed['id']==15568923852 and seed['workflow_run']['head_sha']==PRODUCT and seed['workflow_run']['id']==46807091916
            assert seed['size_in_bytes']==84102199 and seed['digest']=='sha256:da5100610348a124f3c32f8f531305bf3da72cbb30c489b3daf185f286fe8b4c'
            assert original_factory['exit_code']==1 and original_factory['guards_equal'] and not original_factory['factory_command_passed']
            original_hash=original_factory['inputs_before'][root+'/bin/nanoc_c'];assert original_hash==ORIGINAL_SEED
            assert z.read(Q+'retained-seed.sha256').decode().strip()==original_hash==sha(z.read(Q+'retained-original-nanoc_c'))
            assert (rooted['bin/nanoc_c']==original_hash)==(mode=='production-phases')
            stderr=z.read(Q+'command.stderr').decode();events=[];decoder=json.JSONDecoder();index=0
            while True:
                index=stderr.find('{"event":"cseed-shadow-phase"',index)
                if index<0:break
                event,length=decoder.raw_decode(stderr[index:]);events.append(event);index+=length
            record=doc('phase-readback.json');assert events==record['phases'] and record['selected_tests']==1139 and record['observer_mode']==mode
            supervisor=events[-1];child=events[:-1]
            assert supervisor['phase']=='supervisor-status' and supervisor['pid']==result['parent_pid']==record['parent_pid']
            assert supervisor['completed'] and supervisor['reaped'] and not supervisor['parent_timeout'] and not supervisor['clock_failure']
            assert supervisor['deadline_seconds']==60 and supervisor['exit_code']==supervisor['signal']==0
            assert all(e['pid']==supervisor['child_pid'] and e['clock_ok'] for e in child)
            labels=[e['phase'] for e in child]
            required=['dispatch-start','report-start','report-returned','dispatch-returned','completion-written','flush-start','flush-end']
            if mode=='final-cleanup':required[3:3]=['cleanup-start','cleanup-index-done','cleanup-arrays-done','cleanup-bindings-done','cleanup-journal-start','cleanup-journal-retire-done','cleanup-journal-free-done','cleanup-end']
            assert all(labels.count(n)==1 for n in required)
            if mode=='production-phases':assert labels==required
            extras=['cleanup-array-roots-done','cleanup-array-registry-start','cleanup-array-retire-done','cleanup-array-detach-done','cleanup-journal-progress']
            assert set(labels)<=set(required+extras) and [labels.index(n) for n in required]==sorted(labels.index(n) for n in required)
            byname={e['phase']:e for e in child if e['phase']!='cleanup-journal-progress'}
            assert byname['dispatch-start']['value']==60 and byname['report-start']['value']==1139
            assert all(byname[n]['value']==1 for n in ['report-returned','dispatch-returned','completion-written'])
            ns=lambda e:e['monotonic_seconds']*10**9+e['monotonic_nanoseconds']
            assert [ns(e) for e in events]==sorted(ns(e) for e in events)
            intervals=[dict(start=a['phase'],end=b['phase'],seconds=(ns(b)-ns(a))/1e9) for a,b in zip(events,events[1:])]
            assert intervals==record['observed_intervals_seconds']
            gc=[json.loads(l) for l in stderr.splitlines() if l.startswith('{"event":"cseed-cleanup-gc"')]
            assert gc==doc('cleanup-gc.json') and len(gc)==(mode=='final-cleanup')
            if gc:
                assert gc[0]['pid']==supervisor['child_pid'] and all(type(gc[0][n]) is int and gc[0][n]>=0 for n in ['num_objects','current_usage'])
                count=byname['cleanup-journal-start']['value'];assert byname['cleanup-journal-retire-done']['value']==count
                assert [e['value'] for e in child if e['phase']=='cleanup-journal-progress']==list(range(0,count,65536))
            emitter=z.read(Q+'emitter');assert sha(emitter)==result['output_sha256'] and emitter[:6]==b'\x7fELF\x02\x01' and int.from_bytes(emitter[18:20],'little')==62
            for label in ['before-capture','before-support','before-observe']:
                admission=doc('admission-'+label+'.json');assert admission['disks']
                assert all(d['free']>=20*1024**3 and d['free']/d['total']>=.10 for d in admission['disks'])
                assert admission['memory']['MemAvailable']/admission['memory']['MemTotal']>.10
            delta=lambda a,b:(ns(byname[b])-ns(byname[a]))/1e9
            timing=dict(dispatch=delta('dispatch-start','report-start'),cleanup=delta('report-returned','dispatch-returned'),completion=delta('dispatch-start','completion-written'))
            if gc:timing.update(journal_retirement=delta('cleanup-journal-start','cleanup-journal-retire-done'),journal_entries=byname['cleanup-journal-start']['value'],gc=gc[0])
            summaries.append(dict(mode=mode,artifact=item['id'],archive_bytes=len(raw),members=len(z.namelist()),source_guards=len(sources),total_guards=len(before),timing=timing,compiler_sha256=rooted['bin/nanoc_c'],retained_original_seed_sha256=original_hash))
    assert {s['mode'] for s in summaries}=={'production-phases','final-cleanup'}
    return dict(product=PRODUCT,observer=OBSERVER,run=RUN,diagnostics=summaries,qualification=False,
                limits='I verify complete archive digests/member CRCs, recorded source guards against Git, image guards, normalized clones and raw phase times. The derivative compiler hash is recorded; its source/build relation rests on the pinned CI/controller and normalized source audit, not an independently reproduced build. Host tools/SDK are not byte-closed; original84MB failure archive is represented by its pinned metadata and restored seed, not independently reread here. No historical-host/cache or cross-mode timing comparison, original10 or release acceptance follows.')

if __name__=='__main__':print(json.dumps(read(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve()),indent=2))
