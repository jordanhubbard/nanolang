"""I construct fixed synthetic API bytes; my unvalidated fields remain explicit."""
import copy,dataclasses,hashlib,json
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
ROUTES=('live','wrong-parent','nonfatal','alarm','forced','held-writer')
UID=1001
GID=1002
DEVICE=5
INODE=123
CONTROLLER_PID=100
BASE=Path('/__nanolang_trusted_clock_reader_1349__/readers')
DOC_TRUE=('reported_control_document_relations_match','reported_publication_projection_bound','reported_protocol_projection_bound','reported_run_uid_bound','reported_raw_query_lifecycle_bound')
def need(ok,message):
    if not ok:raise AssertionError(message)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return (json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
def semantic(value):return json.loads(json.dumps(dataclasses.asdict(value),sort_keys=True,allow_nan=False))

class Fixtures:
    def __init__(self,captured,manifest_raw,policy_raw,plan):
        self.base=captured['models'];self.manifest_raw=manifest_raw;self.policy_raw=policy_raw;self.manifest=json.loads(manifest_raw);self.plan=plan['rows']
        self.old_manifest_raw=self.base.h.sources['candidate-manifest.json'];self.old_policy_raw=self.base.h.sources['policy.json'];old=json.loads(self.old_manifest_raw)
        need(set(self.manifest['files'])==set(old['files'])|{'sampler_policy.py'} and set(self.manifest['python_files'])==set(old['python_files'])|{'sampler_policy.py'} and {n for n in old['files'] if old['files'][n]!=self.manifest['files'][n]}=={'native_controller.py','observer_run.py','observer_bootstrap.py'},'I require only my declared sampler-policy producer changes.')
        need(set(self.plan)==set(ROUTES) and len(self.manifest['files'])==97 and len(self.manifest['python_files'])==32,'I require my exact six-route fixture epoch.')
    def build(self,route):
        case=self.base.build(route);data=case['control']['data'];schema=self.plan[route]
        # Null placeholders occupy the approved unvalidated frontier only. They
        # never serve as source report/image/sampler proof or host observations.
        for key in schema['data_keys']:
            if key not in data:data[key]=None
        if route=='alarm':data['attach_success_established']=False
        if schema['contract_binding_sha256'] is not None:case['control']['contract']=dict(binding_sha256=schema['contract_binding_sha256'],implementation_approved=False,native_execution_approved=False)
        self.seal(case)
        need(set(case['control'])==set(schema['outer_keys']) and set(data)==set(schema['data_keys']),'I require my source-shaped exact fixture keys.')
        return case
    def seal(self,case):
        self.base.seal(case);storage=case['control']['data']['owner_manifest_storage'];raw=case['capture']['manifest']
        need(storage['device']==DEVICE and storage['inode']==INODE,'I require my fixed synthetic stat identity.')
        case['control']['data']['owner_manifest_readback']=dict(schema=1,path=storage['path'],bytes=len(raw),sha256=sha(raw),device=DEVICE,inode=INODE,mode=0o100600,uid=UID,gid=GID,nlink=1,effective_uid=UID,source_host_identity_checked=True,caller_bytes_checked=True,zip_readback_checked=False)
        return case
    def build_policy(self,control):
        case=copy.deepcopy(self.build(control))
        if control in ('live','alarm','forced'):
            owner=json.loads(self.arguments(case)[8])
            sample=next(row for row in owner['processes'] if row['label']=='sample')
            case['control']['data']['sampler_row_policy']=dict(schema=1,label='sample',pid=sample['pid'],owned_session=True,cleanup_decided=control=='forced',reap_after_finalizers=True)
        return case
    def arguments(self,case):return self.rebind(self.base.arguments(case))
    def rebind(self,values):
        args=list(copy.deepcopy(values));need(args[3]==self.old_manifest_raw and args[5]==self.old_policy_raw,'I require the preserved qualified old pair before epoch rebinding.');ready=json.loads(args[1]);run=json.loads(args[2]);inventory=json.loads(args[4]);manifest=self.manifest
        inventory.update(manifest_bytes=len(self.manifest_raw),manifest_sha256=sha(self.manifest_raw),external_manifest_sha256=sha(self.manifest_raw),files=[dict(name=name,role='code' if name in manifest['python_files'] else 'data',bytes=row['bytes'],sha256=row['sha256'],path='files/'+name) for name,row in sorted(manifest['files'].items())]);run['verified_bundle']=copy.deepcopy(inventory)
        ready.update(manifest_sha256=sha(self.manifest_raw),entry_sha256=manifest['files']['observer_entry.py']['sha256'],bootstrap_sha256=manifest['files']['observer_bootstrap.py']['sha256']);run_raw=encode(run);ready['run_envelope']=dict(path='run-envelope.json',bytes=len(run_raw),sha256=sha(run_raw));ready_raw=encode(ready);inventory_raw=encode(inventory)
        updates={}
        for name,row in manifest['files'].items():updates['verified-bundle/files/'+name]=(row['bytes'],row['sha256'])
        for path,raw in (('entry-ready.json',ready_raw),('run-envelope.json',run_raw),('verified-bundle/manifest.json',self.manifest_raw),('verified-bundle/inventory.json',inventory_raw)):updates[path]=(len(raw),sha(raw))
        # I preserve ordering, multiplicity and every non-epoch index row. A
        # malformed index never becomes valid through a dict/sort round trip.
        index=tuple((path,*updates[path]) if path in updates else row for row in args[-1] for path in (row[0],))
        original_names=set(json.loads(self.old_manifest_raw)['files'])
        additions=[('verified-bundle/files/'+name,row['bytes'],row['sha256']) for name,row in sorted(manifest['files'].items()) if name not in original_names]
        for extra in additions:
            if not any(row[0]==extra[0] for row in index):
                at=next((i for i,row in enumerate(index) if row[0]>extra[0]),len(index))
                index=index[:at]+(extra,)+index[at:]
        args[1:6]=[ready_raw,run_raw,self.manifest_raw,inventory_raw,self.policy_raw];args[-1]=index
        need(run['source_identity']['effective_uid']==UID,'I retain a fixed reported UID, never my worker UID.')
        return tuple(args)
    def expected_previous(self,api,previous,values):
        """I permit only declared epoch references and new document fields to differ."""
        result=copy.deepcopy(previous);index={p:(n,d) for p,n,d in values[-1]}
        def root(value):
            value['provided_manifest_sha256']=sha(self.manifest_raw)
            additions=set(self.manifest['files'])-set(json.loads(self.old_manifest_raw)['files'])
            for name in sorted(additions):
                path='verified-bundle/files/'+name;size,digest=index[path]
                value['references'].append(dict(role='bundle:'+name,path=path,bytes=size,sha256=digest))
            value['references'].sort(key=lambda ref:ref['role'])
            value['inventory_paths']+=len(additions)
            value['closed_namespace_paths']+=len(additions)
            value['declared_bundle_files']=len(self.manifest['files'])
            for ref in value['references']:
                pair=index[ref['path']];ref['bytes'],ref['sha256']=pair
        root(result['root'])
        if api=='document':
            root(result['lifecycle']['root']);schema=self.plan[values[0]]
            result.update(sampler_policy=None,sampler_policy_present=False,reported_sampler_policy_consistent=False,envelope_data_keys=schema['data_keys'],raw_child_unvalidated_data_keys=result['lifecycle']['unvalidated_data_keys'],raw_child_record_only_fields=result['lifecycle']['record_only_fields'],additionally_relation_bound_keys=schema['document_additionally_relation_checked_keys'],discharged_child_obligations=[[name,items] for name,items in schema['reported_relations_discharged_child_obligations'].items()],obligations=schema['document_obligations'])
        return result

class Direct:
    def __init__(self,run,readers):
        self.run=run;self.readers=readers;self.loader=run.module('reader-loader.py.txt','fourpub1352_direct_loader');self.hashes={n:sha(raw) for n,raw in readers.items()};self.plan=json.loads(run.raw('loader-plan.json'));self.executions=[]
    @contextmanager
    def graph(self):
        pinned=self.loader.Pinned(BASE,self.readers,self.hashes);primary=None
        try:
            document=pinned.load();graph=pinned.graph(document)
            need(len(graph)==26 and {f for m,f in graph.values()}==set(self.readers) and len(self.readers)==20,'I require my independent direct25-instance19-file graph.')
            need([(r['alias'],r['file']) for r in pinned.executed]==[(r['alias'],r['file']) for r in self.plan['expected_execution_order']],'I require the exact direct reader execution order.')
            yield document
        except BaseException as error:primary=error;raise
        finally:
            try:pinned.close()
            except BaseException as error:
                if primary is None or isinstance(primary,Exception) and not isinstance(error,Exception):raise
                try:primary.add_note('I also fail my direct-reader cleanup: '+type(error).__name__)
                except BaseException:pass
            self.executions.append([dict(row) for row in pinned.executed])
    def call(self,api,values):
        with self.graph() as document:
            value=(document.raw_lifecycle if api=='raw' else document).verify(*values)
            need(type(value) is (document.raw_lifecycle.Result if api=='raw' else document.Result),'I require my exact direct public result class.')
            return semantic(value)
    def refuses(self,api,values,reason=None):
        with self.graph() as document:
            target=document.raw_lifecycle if api=='raw' else document;error=None
            try:target.verify(*values)
            except BaseException as caught:error=caught
            kind=target.LifecycleRefusal if api=='raw' else target.DocumentRefusal
            message='I refuse my reported raw control lifecycle.' if api=='raw' else 'I refuse my reported control document.'
            need(type(error) is kind and error.args==(message,) and error.__cause__ is None and error.__context__ is None and error.__suppress_context__ is True,'I require my exact redacted direct refusal.')
            if reason is not None:
                error=None
                try:target._verify(*values)
                except BaseException as caught:error=caught
                need(type(error) is target._Invalid and error.reason==reason,'I require my exact private document guard attribution.')
