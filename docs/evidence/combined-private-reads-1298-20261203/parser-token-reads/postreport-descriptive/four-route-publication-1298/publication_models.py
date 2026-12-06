"""I observe real publication calls in my finite source model, never native custody."""
import base64,contextlib,functools,hashlib,json,types,zlib
from pathlib import Path,PurePosixPath
VIRTUAL='/__nanolang_clock_source_models_1349__'
MAX_MANIFEST=32*1024**2
MAX_COMPRESSED=5*1024**2
MAX_RECEIPT=8*1024**2
MAX_BLOB_TABLE=7*1024**2
MAX_NONBLOB=MAX_RECEIPT-MAX_BLOB_TABLE
PATH_TYPE=type(Path())
STRICT_MESSAGE='I refuse my retained publication evidence.'
FORWARD_MESSAGE='I require my actual retained publication pair unchanged in returned control data.'
ROUTE_FUNCTION={'live':'live_fixture_control','wrong-parent':'identity_fixture_control','nonfatal':'identity_fixture_control','alarm':'alarm_fixture_control'}
class ProofError(RuntimeError):pass
def encode(value):return (json.dumps(value,indent=2,allow_nan=False,ensure_ascii=True)+'\n').encode()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def primitive(value):return json.loads(encode(value))

class Blobs:
    """I preserve the JSON projection; exact type schemas are separate guards."""
    def __init__(self):self.rows={};self.case_bytes=0;self.table_bytes=len(encode({}))
    def account(self,case_rows=None):
        if case_rows is not None:self.case_bytes=len(encode(case_rows))
        if self.case_bytes>MAX_NONBLOB:raise ProofError('I refuse my publication case budget.')
        self.table_bytes=len(encode(self.rows))
        if self.table_bytes>MAX_BLOB_TABLE:raise ProofError('I refuse my aggregate publication blob budget.')
        if self.table_bytes+self.case_bytes>MAX_RECEIPT:raise ProofError('I refuse my aggregate publication receipt budget.')
    def freeze(self,value):
        raw=encode(value)
        if not 0<len(raw)<=MAX_MANIFEST:raise ProofError('I refuse my modeled publication snapshot cap.')
        digest=sha(raw)
        if digest in self.rows:
            if self.read_raw(digest)!=raw:raise ProofError('I refuse a changed immutable publication snapshot.')
            self.account();return digest
        packed=zlib.compress(raw,1)
        if not 0<len(packed)<=MAX_COMPRESSED:raise ProofError('I refuse my compressed publication snapshot cap.')
        row=dict(bytes=len(raw),sha256=digest,encoding='zlib-base64',compressed_bytes=len(packed),compressed_sha256=sha(packed),payload=base64.b64encode(packed).decode('ascii'))
        if len(encode(row))>MAX_BLOB_TABLE:raise ProofError('I refuse my encoded publication row budget.')
        self.rows[digest]=row
        # I retain the over-budget row as failure evidence, then fail closed.
        self.account();return digest
    def read_raw(self,digest):
        if type(digest) is not str or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest) or digest not in self.rows:raise ProofError('I refuse my publication snapshot address.')
        row=self.rows[digest]
        if type(row) is not dict or set(row)!={'bytes','sha256','encoding','compressed_bytes','compressed_sha256','payload'} or type(row['bytes']) is not int or not 0<row['bytes']<=MAX_MANIFEST or type(row['compressed_bytes']) is not int or not 0<row['compressed_bytes']<=MAX_COMPRESSED or row['encoding']!='zlib-base64' or row['sha256']!=digest or type(row['payload']) is not str:raise ProofError('I refuse my publication snapshot schema/cap.')
        if len(row['payload'])>4*((MAX_COMPRESSED+2)//3) or len(encode(row))>MAX_BLOB_TABLE:raise ProofError('I refuse my encoded publication row budget.')
        try:packed=base64.b64decode(row['payload'],validate=True)
        except (ValueError,base64.binascii.Error):raise ProofError('I refuse my publication base64 bytes.') from None
        if base64.b64encode(packed).decode('ascii')!=row['payload']:raise ProofError('I refuse my noncanonical publication base64.')
        if len(packed)!=row['compressed_bytes'] or sha(packed)!=row['compressed_sha256']:raise ProofError('I refuse changed compressed publication bytes.')
        inflater=zlib.decompressobj()
        try:raw=inflater.decompress(packed,row['bytes']+1)
        except zlib.error:raise ProofError('I refuse my publication zlib bytes.') from None
        if not inflater.eof:raise ProofError('I refuse my incomplete publication stream.')
        if inflater.unused_data:raise ProofError('I refuse my trailing publication stream.')
        if inflater.unconsumed_tail:raise ProofError('I refuse my unconsumed publication stream.')
        if len(raw)!=row['bytes'] or not 0<len(raw)<=MAX_MANIFEST:raise ProofError('I refuse my publication raw length.')
        if sha(raw)!=digest:raise ProofError('I refuse my publication raw digest.')
        return raw
    def read(self,digest):return json.loads(self.read_raw(digest))
    def snapshot(self):
        self.account()
        # I validate one raw buffer at a time, without retaining a decoded list.
        for digest in self.rows:self.read_raw(digest)
        return primitive(self.rows)

class Publications:
    def __init__(self,owners,loader,queue_view_type):
        self.owners=owners;self.loader=loader;self.queue_view_type=queue_view_type;self.blobs=Blobs();self.contexts={};self.cases=[];self.live={};self.restore=[];self.leases=[];self.guards=[];self.controls=[];self.guard_bindings=[]
    def require(self,ok,message,stage='publication-proof',*,expected=False):
        if not ok:
            error=ProofError(message)
            case=self.owners.current
            token=self.owners.expectation
            scoped=(expected and case is not None and token is not None and not token['used'] and token['route']==case['route'] and token['ordinal']==case['ordinal'] and token['type'] is ProofError and token['message']==message and case['spec']['kind']=='omitted-receipt')
            if not scoped:self.owners.latch.capture(error,stage,None if case is None else case['ordinal'])
            raise error
    def freeze(self,value):
        try:
            self.blobs.account(self.cases);return self.blobs.freeze(value)
        except BaseException as error:
            self.owners.latch.capture(error,'publication-snapshot',None if self.owners.current is None else self.owners.current['ordinal']);raise
    def read_blob(self,digest):
        try:return self.blobs.read(digest)
        except BaseException as error:
            self.owners.latch.capture(error,'publication-snapshot-read',None if self.owners.current is None else self.owners.current['ordinal']);raise
    def selected_function(self,module,name,file):
        fn=getattr(module,name);pin=self.loader.module_pins.get(id(module))
        self.require(pin is not None and pin['file']==file and type(fn) is types.FunctionType and fn.__globals__ is module.__dict__ and fn.__code__.co_filename==VIRTUAL+'/'+file,'I require my actual selected publication function.')
        return fn
    def install(self,module):
        n=module.n;self.require(id(n) not in self.contexts,'I install my publication recorder once per actual native root.')
        public=self.selected_function(n.publication,'readback','publication.py');retained=self.selected_function(n.publication,'retained_readback','publication.py')
        originals={name:self.selected_function(n,name,'native_controller.py') for name in set(ROUTE_FUNCTION.values())}
        ctx=dict(module=module,n=n,public=public,retained=retained,originals=originals);self.contexts[id(n)]=ctx
        @functools.wraps(public)
        def record_public(*args,**kwargs):
            case,row=self.current(ctx);self.arguments(args,kwargs);self.observe_public_arguments(case,args);manifest,path,storage=args;clean=self.capture_arguments(manifest,path,storage);event=dict(input=clean,complete=False);row['public'].append(event)
            try:value=public(*args,**kwargs)
            except BaseException as error:
                event['error_type']=type(error).__name__;self.owners.latch.capture(error,'public-readback',case['ordinal']);raise
            event.update(complete=True,return_snapshot=self.freeze(value));return value
        @functools.wraps(retained)
        def record_retained(*args,**kwargs):
            case,row=self.current(ctx);self.arguments(args,kwargs);manifest,path,storage=args;clean=self.capture_arguments(manifest,path,storage);self.require(len(row['public'])==1 and row['public'][0]['complete'],'I require my actual public pass before retained readback.')
            prior=row['public'][0]['input'];self.require(clean==prior and storage is not self.live[case['ordinal']].get('public_storage'),'I require equal snapshots from distinct public and retained property copies.')
            event=dict(input=clean,complete=False,sentinel_inserted=False,sentinel_removed=False);row['retained'].append(event);active=self.live[case['ordinal']];strict=case['spec']['kind']=='post-public-retained-refusal';sentinel=object()
            if strict:
                token=self.owners.expectation;name=ROUTE_FUNCTION[case['route']]
                self.require(getattr(n,name) is originals[name] and token is not None and not token['used'] and token['type'] is RuntimeError and token['message']==STRICT_MESSAGE and token['route']==case['route'] and token['ordinal']==case['ordinal'],'I require my original production body and exact strict-refusal scope.')
                self.require('model_retained_fault' not in storage,'I refuse an existing publication sentinel.');storage['model_retained_fault']=sentinel;event['sentinel_inserted']=True
            try:
                try:value=retained(*args,**kwargs)
                except BaseException as error:
                    event.update(error_type=type(error).__name__,error_message=self.owners.latch.message(error));active['retained_error']=error
                    if not (strict and type(error) is RuntimeError and error.args==(STRICT_MESSAGE,)):self.owners.latch.capture(error,'retained-readback',case['ordinal'])
                    raise
                self.require(not strict,'I require the real retained guard to refuse its extra key.')
                self.require(type(value) is tuple and len(value)==2 and type(value[0]) is dict and type(value[1]) is dict,'I require the actual retained pair.')
                self.check_pair(value,clean,event);event.update(complete=True,storage_snapshot=self.freeze(value[0]),receipt_snapshot=self.freeze(value[1]));self.require(event['receipt_snapshot']==row['public'][0]['return_snapshot'],'I require the same actual public and retained receipt bytes.');event['public_return_matches_retained']=True;active['returned_pair']=value;return value
            finally:
                if strict:
                    self.require(storage.pop('model_retained_fault',None) is sentinel,'I require removal of only my transient sentinel.','sentinel-restoration')
                    self.require(self.freeze(storage)==clean['storage'],'I require my transient retained input restored.','sentinel-restoration');event['sentinel_removed']=True
        for name,fn in (('readback',record_public),('retained_readback',record_retained)):
            self.lease(n.publication,name,fn,'publication-recorder')
        return ctx
    def check_pair(self,pair,clean,event):
        storage,receipt=pair;manifest=self.blobs.rows[clean['manifest']]
        self.require(set(storage)=={'path','published','error','temporary_path','temporary_removed','nlink','bytes','sha256','device','inode'} and set(receipt)=={'schema','path','bytes','sha256','device','inode','mode','uid','gid','nlink','effective_uid','source_host_identity_checked','caller_bytes_checked','zip_readback_checked'},'I require my exact real publication return schemas.')
        self.require(self.freeze(storage)==clean['storage'] and storage['path']==receipt['path']==clean['path'] and storage['sha256']==receipt['sha256']==clean['manifest'] and type(receipt['bytes']) is int and storage['bytes']==receipt['bytes']==manifest['bytes'],'I require frozen actual manifest byte/hash/path equality.')
        self.require(storage['published'] is True and storage['error'] is None and storage['temporary_removed'] is True and type(storage['nlink']) is int and storage['nlink']==1,'I require the actual clean retained storage state.')
        self.require(type(receipt['schema']) is int and receipt['schema']==1 and type(receipt['mode']) is int and receipt['mode']==0o100600 and type(receipt['nlink']) is int and receipt['nlink']==1,'I require exact mode and link policy.')
        self.require(all(type(receipt[n]) is int and 0<=receipt[n]<=2**32-1 for n in ('uid','gid','effective_uid')) and receipt['uid']==receipt['effective_uid'],'I require exact typed source UID/GID relations.')
        self.require(all(type(receipt[n]) is int and receipt[n]>=int(n=='inode') and receipt[n]==storage[n] for n in ('device','inode')),'I require exact actual retained stat correspondence.')
        self.require(receipt['source_host_identity_checked'] is receipt['caller_bytes_checked'] is True and receipt['zip_readback_checked'] is False,'I retain the source receipt claim boundary.')
        event.update(stable_policy_values={n:receipt[n] for n in ('mode','nlink','uid','gid','effective_uid')},storage_bytes=storage['bytes'],receipt_bytes=receipt['bytes'],raw_manifest_bytes=manifest['bytes'],size_matches_actual_bytes=(storage['bytes']==receipt['bytes']==manifest['bytes']))
    def lease(self,target,name,replacement,kind):
        before=getattr(target,name);self.restore.append((target,name,before,replacement));setattr(target,name,replacement);self.require(getattr(target,name) is replacement,'I require my exact installed publication lease.')
        self.leases.append(dict(target=name,kind=kind,entered=True,restored=False));return self.leases[-1]
    def current(self,ctx):
        case=self.owners.current;self.require(case is not None and case['module'] is ctx['module'],'I require my actual publication source case.')
        self.require(case['ordinal'] in self.live,'I require publication case admission before source effects.');return case,self.live[case['ordinal']]['record']
    def arguments(self,args,kwargs):
        self.require(len(args)==3 and not kwargs and type(args[0]) is dict and type(args[2]) is dict,'I require my original publication call arguments.')
        self.require(type(args[1]) is PATH_TYPE,'I require my exact source Path argument.')
    def capture_arguments(self,manifest,path,storage):
        return dict(manifest=self.freeze(manifest),path=str(path),storage=self.freeze(storage))
    def begin_case(self,case):
        ordinal=case['ordinal'];self.require(ordinal not in self.live,'I admit each publication case once.');ctx=self.contexts[id(case['module'].n)];row=dict(ordinal=ordinal,route=case['route'],kind=case['spec']['kind'],public=[],retained=[],forward_attempted=False,forwarded=False,strict_oracle=False,prepared_calls=None,forbidden_reaches=[],complete=False);self.cases.append(row);self.live[ordinal]=dict(record=row,ctx=ctx,prepared=None)
        if case['spec']['kind']=='post-public-retained-refusal':
            name=ROUTE_FUNCTION[case['route']];self.require(getattr(ctx['n'],name) is ctx['originals'][name] and not case.get('source_substitution_active',False),'I refuse a substituted body in my strict-retained negative.')
    def observe_public_arguments(self,case,args):
        # I keep this strong input reference only for this active case, not in JSON.
        self.live[case['ordinal']]['public_storage']=args[2]
    def observe_prepared_patch(self,case,module,callback):
        self.require(case['module'] is module and type(callback) is types.FunctionType and callback.__globals__ is module.__dict__,'I require the original prepared callback.')
        cells=dict(zip(callback.__code__.co_freevars,callback.__closure__ or ()));self.require('prepared' in cells and type(cells['prepared'].cell_contents) is list,'I require my actual prepared callback list.')
        active=self.live[case['ordinal']];self.require(active['prepared'] is None,'I observe one actual prepared callback.');active['prepared']=cells['prepared'].cell_contents
    def forward(self,module,value):
        ctx=self.contexts[id(module.n)];case,row=self.current(ctx);active=self.live[case['ordinal']];self.require(not row['forward_attempted'],'I check returned publication forwarding once.');row['forward_attempted']=True
        self.require(type(value) is dict and type(value.get('data')) is dict,'I require my actual returned control data.');pair=active.get('returned_pair');events=row['retained']
        self.require(type(pair) is tuple and len(events)==1 and events[0]['complete'],'I require the real retained return before forwarding.')
        data=value['data'];event=events[0];ok=(data.get('owner_manifest_storage') is pair[0] and data.get('owner_manifest_readback') is pair[1] and self.freeze(data['owner_manifest_storage'])==event['storage_snapshot'] and self.freeze(data['owner_manifest_readback'])==event['receipt_snapshot'])
        self.require(ok,FORWARD_MESSAGE,expected=True);row['forwarded']=True;return value
    def strict_oracle(self,case,primary):
        active=self.live[case['ordinal']];row=active['record'];pump=case['state'].pump;events=row['retained'];self.require(len(events)==1 and active.get('retained_error') is primary and type(primary) is RuntimeError and primary.args==(STRICT_MESSAGE,),'I require the actual strict-retained primary identity.')
        self.require(set(vars(primary))=={'native_control_cleanup','native_control_manifest'},'I require exact strict-primary attachment fields before helper notes.')
        event=events[0];self.require(len(row['public'])==1 and row['public'][0]['complete'] and not event['complete'] and event['sentinel_inserted'] and event['sentinel_removed'],'I require the ordered real public-pass/retained-refusal/restoration.')
        path=event['input']['path'];self.require(path==row['public'][0]['input']['path'],'I require identical observed publication paths.')
        cleanup=dict(manifest_path=path,forensic_path=str(PurePosixPath(path).parent/'forensic.json'),cleanup_deadlines_ns={},owner_remains_unclosed=False)
        self.require(encode(primary.native_control_cleanup)==encode(cleanup),'I require my exact actual strict-refusal cleanup projection.')
        manifest=self.read_blob(event['input']['manifest']);self.require(encode(primary.native_control_manifest)==encode(manifest)==encode(pump.final_manifest),'I require frozen/cached actual strict-refusal manifest equality.')
        self.require(pump._owner_closed is True and pump._pending_signal is None and case['state'].finalized is True,'I require source-closed ownership before acknowledging the skipped model exit.')
        self.require(all(type(r['terminal_ns']) is int and r['process'] is not None and type(r['process'].returncode) is int for r in pump.children.values()),'I require every actual source child reaped.')
        prepared=active['prepared'];self.require(type(prepared) is list and len(prepared)==1,'I require exactly the original first prepared gate.')
        views=case['views'];self.require(len(views)==case['spec']['expected_distinct_notice_queues'] and all(type(v) is self.queue_view_type and v.closed is True and type(v.raw.closed) is int and v.raw.closed==v.close_calls==1 for v in views),'I require every strict-negative actual notice queue closed once.')
        self.require(not row['forbidden_reaches'],'I refuse post-refusal query/report/document work.')
        row.update(strict_oracle=True,error_attributes=sorted(vars(primary)),cleanup_snapshot=self.freeze(primary.native_control_cleanup),manifest_snapshot=self.freeze(primary.native_control_manifest),prepared_calls=1,source_already_closed=True,model_post_yield_skipped=True,post_propagation_file_reads=0)
    def end_case(self,case,primary):
        active=self.live[case['ordinal']];row=active['record'];spec=case['spec'];self.require(len(row['public'])==spec['expected_actual_public_calls'] and len(row['retained'])==spec['expected_real_retained_calls'],'I require exact per-case public/retained real call counts.')
        if spec['kind']=='post-public-retained-refusal':self.strict_oracle(case,primary)
        self.require(type(spec['expected_forward_attempted']) is bool and row['forward_attempted'] is spec['expected_forward_attempted'] and type(spec['expected_forwarded']) is bool and row['forwarded'] is spec['expected_forwarded'],'I require exact nonvacuous publication forwarding outcomes.')
        if active['prepared'] is not None:row['prepared_calls']=len(active['prepared'])
        row['complete']=True
        try:self.blobs.account(self.cases)
        except BaseException as error:self.owners.latch.capture(error,'publication-case-budget',case['ordinal']);raise
    def release_case(self,case):
        # I release exception/return/callback references after the primitive oracle.
        active=self.live.pop(case['ordinal']);self.require(active['record']['complete'],'I require publication oracle completion before releasing its case.')
    @contextlib.contextmanager
    def strict_guards(self,module,observer_module):
        case=self.owners.current;self.require(case is not None and case['module'] is module and case['spec']['kind']=='post-public-retained-refusal','I require the exact strict-negative guard scope.');n=module.n;installed=[]
        targets=[(n,'_identity_retained_queries','identity-retained-query'),(n.files.ReportFile,'verify_after_finalization','report-final-verification'),(n.files.NegativeReportFile,'verify_negative_after_finalization','negative-report-final-verification'),(observer_module.FixedRun,'_publish','document-publication')]
        primary=None
        try:
            for target,name,label in targets:
                original=getattr(target,name)
                def guard(*args,_label=label,**kwargs):
                    row=self.live[case['ordinal']]['record'];row['forbidden_reaches'].append(_label);self.require(False,'I refuse forbidden strict-negative continuation: '+_label,'post-refusal-guard')
                setattr(target,name,guard);installed.append((target,name,original,guard));self.guard_bindings.append((target,name,original,guard));self.guards.append(dict(case=case['ordinal'],target=label,installed=True,restored=False))
            yield
        except BaseException as error:primary=error;raise
        finally:
            errors=[]
            for target,name,original,guard in reversed(installed):
                try:
                    if getattr(target,name) is not guard:raise ProofError('I refuse a changed strict-guard binding.')
                except BaseException as error:self.owners.latch.capture(error,'strict-guard-restoration',case['ordinal']);errors.append(error)
                try:setattr(target,name,original)
                except BaseException as error:self.owners.latch.capture(error,'strict-guard-restoration',case['ordinal']);errors.append(error)
            for row in self.guards:
                if row['case']==case['ordinal']:row['restored']=all(getattr(target,name) is original for target,name,original,guard in installed)
            for entry in installed:
                self.guard_bindings=[item for item in self.guard_bindings if item is not entry and not all(a is b for a,b in zip(item,entry))]
            if errors:
                chosen=next((e for e in errors if not isinstance(e,Exception)),None)
                if chosen is not None:self.owners.latch.note(chosen,primary);raise chosen
                if primary is None:raise errors[0]
                self.owners.latch.note(primary,errors[0])
    def abort_case(self,case):
        active=self.live.pop(case['ordinal'],None)
        if active is not None:active['record']['aborted']=True
    def guarded_original(self,target,name,value):
        matches=[original for obj,attr,original,guard in self.guard_bindings if obj is target and attr==name and guard is value]
        self.require(len(matches)==1,'I require one exact active strict guard binding.')
        return matches[0]
    def is_guard(self,target,name,value):
        return any(obj is target and attr==name and guard is value for obj,attr,original,guard in self.guard_bindings)
    def selftests(self):
        self.require(not self.controls,'I run publication codec controls once.')
        def check(ok,label):self.require(ok,'I retain my codec control: '+label)
        store=Blobs();value={'literal':[1,None,'é']};digest=store.freeze(value);check(store.read(digest)==value,'roundtrip');self.controls.append(dict(name='lossless JSON projection roundtrip',passed=True))
        check(store.freeze(value)==digest and len(store.rows)==1,'deduplicate');self.controls.append(dict(name='deduplicate immutable bytes',passed=True))
        value['literal'][0]=7;check(store.read(digest)=={'literal':[1,None,'é']},'immutable input');self.controls.append(dict(name='input mutation cannot rewrite snapshot',passed=True))
        faults={
            'invalid-base64':'I refuse my publication base64 bytes.',
            'truncated-stream':'I refuse my incomplete publication stream.',
            'trailing-stream':'I refuse my trailing publication stream.',
            'long-length':'I refuse my publication raw length.',
            'short-length':'I refuse my incomplete publication stream.',
            'wrong-digest':'I refuse my publication snapshot schema/cap.',
            'over-cap':'I refuse my publication snapshot schema/cap.',
            'compressed-length':'I refuse changed compressed publication bytes.',
            'compressed-hash':'I refuse changed compressed publication bytes.',
            'malformed-schema':'I refuse my publication snapshot schema/cap.',
            'compressed-over-cap':'I refuse my publication snapshot schema/cap.',
            'base64-over-cap':'I refuse my encoded publication row budget.',
            'noncanonical-base64':'I refuse my noncanonical publication base64.',
        }
        for name,message in faults.items():
            store=Blobs();digest=store.freeze({'counter':1});row=store.rows[digest]
            if name=='invalid-base64':row['payload']='!'
            elif name in ('truncated-stream','trailing-stream'):
                packed=base64.b64decode(row['payload']);packed=packed[:-1] if name=='truncated-stream' else packed+b'ignored';row.update(payload=base64.b64encode(packed).decode('ascii'),compressed_bytes=len(packed),compressed_sha256=sha(packed))
            elif name=='long-length':row['bytes']+=1
            elif name=='short-length':row['bytes']=1
            elif name=='wrong-digest':row['sha256']='0'*64
            elif name=='over-cap':row['bytes']=MAX_MANIFEST+1
            elif name=='compressed-length':row['compressed_bytes']+=1
            elif name=='compressed-hash':row['compressed_sha256']='0'*64
            elif name=='malformed-schema':row['extra']=None
            elif name=='compressed-over-cap':row['compressed_bytes']=MAX_COMPRESSED+1
            elif name=='base64-over-cap':row['payload']='A'*(4*((MAX_COMPRESSED+2)//3)+1)
            else:
                # A one-byte stream has two padding characters. Only its top
                # two bits are significant; altered low bits decode equally.
                packed=b'x';row.update(payload='eB==',compressed_bytes=1,compressed_sha256=sha(packed))
            try:store.read(digest)
            except ProofError as error:check(error.args==(message,),name+' exact refusal')
            else:raise ProofError('I require my codec control refusal: '+name+'.')
            self.controls.append(dict(name=name,passed=True))
        for name,message in (
            ('aggregate-blob-budget','I refuse my aggregate publication blob budget.'),
            ('case-budget','I refuse my publication case budget.'),
            ('dedupe-conflict','I refuse my publication raw digest.'),
        ):
            store=Blobs()
            try:
                if name=='aggregate-blob-budget':
                    # I exercise account's serialized table bound directly;
                    # this is not a schema-valid publication return fixture.
                    store.rows['fault']={'payload':'x'*MAX_BLOB_TABLE};store.account()
                elif name=='case-budget':store.account(['x'*MAX_NONBLOB])
                else:
                    digest=store.freeze({'counter':1});other=encode({'counter':2});packed=zlib.compress(other,1);store.rows[digest].update(bytes=len(other),compressed_bytes=len(packed),compressed_sha256=sha(packed),payload=base64.b64encode(packed).decode('ascii'));store.freeze({'counter':1})
            except ProofError as error:check(error.args==(message,),name+' exact refusal')
            else:raise ProofError('I require my codec control refusal: '+name+'.')
            self.controls.append(dict(name=name,passed=True))
        # Stream guard-disabled sensitivities and full-receipt overflow controls
        # remain required authoring before COMPLETE, never claimed by this list.
    def stable_projection(self):
        return [dict(ordinal=r['ordinal'],route=r['route'],kind=r['kind'],public_calls=len(r['public']),public_passes=sum(e['complete'] for e in r['public']),retained_calls=len(r['retained']),retained_passes=sum(e['complete'] for e in r['retained']),stable_policy=[e['stable_policy_values'] for e in r['retained'] if e['complete']],size_checked_events=sum(e['complete'] for e in r['retained']),size_matches_actual_bytes=(all(e['size_matches_actual_bytes'] for e in r['retained'] if e['complete']) if any(e['complete'] for e in r['retained']) else None),public_return_matches_retained=[e['public_return_matches_retained'] for e in r['retained'] if e['complete']],forward_attempted=r['forward_attempted'],forwarded=r['forwarded'],strict_oracle=r['strict_oracle'],prepared_calls=r['prepared_calls'],forbidden_reaches=r['forbidden_reaches'],complete=r['complete']) for r in self.cases]
    def snapshot(self):return primitive(dict(zlib_version=zlib.ZLIB_VERSION,zlib_runtime_version=zlib.ZLIB_RUNTIME_VERSION,cases=self.cases,blobs=self.blobs.snapshot(),stable=self.stable_projection(),leases=self.leases,guards=self.guards,controls=self.controls))
    def close(self,primary=None):
        errors=[]
        if self.live:
            error=ProofError('I retain unfinished publication cases.');self.owners.latch.capture(error,'publication-close');errors.append(error)
        for (target,name,before,installed),row in zip(reversed(self.restore),reversed(self.leases)):
            try:
                if getattr(target,name) is not installed:raise ProofError('I refuse a foreign publication recorder binding at restoration.')
            except BaseException as error:self.owners.latch.capture(error,'publication-restoration');errors.append(error)
            try:setattr(target,name,before);row['restored']=getattr(target,name) is before
            except BaseException as error:self.owners.latch.capture(error,'publication-restoration');errors.append(error)
        self.restore=[]
        if errors:
            chosen=next((e for e in errors if not isinstance(e,Exception)),None)
            if chosen is not None:self.owners.latch.note(chosen,primary);raise chosen
            if primary is not None:self.owners.latch.note(primary,errors[0])
            else:raise errors[0]
