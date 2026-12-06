"""I sensitize my proof/channel helpers with isolated state, never a real verifier."""
import ast,copy,errno,hashlib,json,os,sys,types
from pathlib import Path
from unittest.mock import patch

def need(ok,message):
    if not ok:raise AssertionError(message)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def caught(action):
    try:action()
    except BaseException as error:return error
    raise AssertionError('I require my named helper-control refusal.')
def method_variant(raw,namespace,cls,name,before,after):
    tree=ast.parse(raw);class_node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls);node=next(n for n in class_node.body if isinstance(n,ast.FunctionDef) and n.name==name);text=ast.get_source_segment(raw.decode(),node)
    need(text.count(before)==1,'I require one exact helper guard.');at=text.index(before);changed=text[:at]+after+text[at+len(before):];need(changed[:at]+before+changed[at+len(after):]==text,'I require my exact helper guard inverse.')
    original=getattr(namespace[cls],name);program=compile(changed,original.__code__.co_filename,'exec',dont_inherit=True,optimize=sys.flags.optimize);codes=[c for c in program.co_consts if type(c) is types.CodeType and c.co_name==name]
    need(len(codes)==1 and codes[0].co_freevars==original.__code__.co_freevars,'I retain my helper closure shape.');fn=types.FunctionType(codes[0],namespace,name,original.__defaults__,original.__closure__);fn.__kwdefaults__=original.__kwdefaults__
    return fn,dict(class_name=cls,method=name,before=before,after=after,original_sha256=sha(text.encode()),variant_sha256=sha(changed.encode()),inverse_checked=True)

def proof_controls(run,owners_module,publication_module,source_module):
    records=[]
    def owner():return types.SimpleNamespace(latch=owners_module.Latch(),current=None,expectation=None)
    def publication(owners):
        value=object.__new__(publication_module.Publications);value.owners=owners;value.active_assignment=None;return value
    message='I model a swallowed publication proof failure.'
    for label,cls,raw_key,kind,before,after in (
        ('publication','Publications','publication_models.py',publication_module.ProofError,"if not scoped:self.owners.latch.capture(error,stage,None if case is None else case['ordinal'])","if False:self.owners.latch.capture(error,stage,None if case is None else case['ordinal'])"),
        ('clock','Proof','source_model.py',source_module.SourceProofError,"if not expected:owners.latch.capture(error,'clock-forwarding-proof',None if case is None else case['ordinal'])","if False:owners.latch.capture(error,'clock-forwarding-proof',None if case is None else case['ordinal'])")):
        owners=owner();pub=publication(owners)
        if label=='publication':instance=pub;original=publication_module.Publications.require;namespace=vars(publication_module)
        else:instance=object.__new__(source_module.Proof);instance.publications=pub;original=source_module.Proof.require;namespace=vars(source_module)
        error=caught(lambda:original(instance,False,message));need(type(error) is kind and error.args==(message,) and owners.latch.first['type']==kind.__name__,'I latch before a modeled original handler can swallow my proof error.')
        first=copy.deepcopy(owners.latch.first);owners.latch.capture(RuntimeError('cleanup'),'secondary');need(owners.latch.first==first,'I preserve my earliest proof failure.')
        continued=[]
        def next_case():owners.latch.check('before-case');continued.append(True)
        blocked=caught(next_case);need(type(blocked) is owners_module.ModelRefusal and continued==[],'I block the next case after a swallowed proof failure.')
        variant,edit=method_variant(run.raw(raw_key),namespace,cls,'require',before,after);other=owner();other_pub=publication(other)
        if label=='publication':other_instance=other_pub
        else:other_instance=object.__new__(source_module.Proof);other_instance.publications=other_pub
        swallowed=caught(lambda:variant(other_instance,False,message));need(type(swallowed) is kind and other.latch.first is None,'I reproduce my missing-latch counterexample.');other.latch.check('before-case');continued.append(True)
        records.append(dict(name=label+' swallowed proof blocks next case',original_latches=True,original_blocks=True,guard_disabled_allows_continuation=continued==[True],synthetic_only=True,**edit))
    def scoped():
        owners=owner();owners.current=dict(route='live',ordinal=1,spec=dict(kind='omitted-receipt'));owners.expectation=dict(route='live',ordinal=1,type=publication_module.ProofError,message=publication_module.FORWARD_MESSAGE,used=False);pub=publication(owners);pub.active_assignment=dict(row=dict(kind='omitted-receipt',ordinal=1));return owners,pub
    owners,pub=scoped();error=caught(lambda:pub.require(False,publication_module.FORWARD_MESSAGE,expected=True));need(type(error) is publication_module.ProofError and owners.latch.first is None,'I admit only my exact modeled omission expectation.');need(owners_module.Models.claim_primary(owners,owners.current,error) is True and owners.expectation['used'],'I consume my actual one-shot model token.')
    error=caught(lambda:pub.require(False,publication_module.FORWARD_MESSAGE,expected=True));need(owners.latch.first is not None,'I refuse reuse of the consumed token.');records.append(dict(name='one exact omission token then refuse reuse',passed=True,synthetic_only=True))
    for fault in ('route','ordinal','type','message','used','case-kind','assignment-kind','assignment-ordinal','missing-assignment'):
        owners,pub=scoped()
        if fault=='route':owners.expectation['route']='alarm'
        elif fault=='ordinal':owners.expectation['ordinal']=2
        elif fault=='type':owners.expectation['type']=RuntimeError
        elif fault=='message':owners.expectation['message']='foreign'
        elif fault=='used':owners.expectation['used']=True
        elif fault=='case-kind':owners.current['spec']['kind']='original'
        elif fault=='assignment-kind':pub.active_assignment['row']['kind']='q-write-substitution'
        elif fault=='assignment-ordinal':pub.active_assignment['row']['ordinal']=2
        else:pub.active_assignment=None
        error=caught(lambda:pub.require(False,publication_module.FORWARD_MESSAGE,expected=True));need(type(error) is publication_module.ProofError and owners.latch.first is not None,'I refuse each foreign expectation dimension before source handling.');records.append(dict(name='refuse omission '+fault,passed=True,synthetic_only=True))
    class BadRender(RuntimeError):
        def __str__(self):raise KeyboardInterrupt('render')
    class BadNote(RuntimeError):
        def add_note(self,note):raise SystemExit(78)
    latch=owners_module.Latch();error=BadRender();latch.capture(error,'render-control');first=copy.deepcopy(latch.first);latch.note(BadNote());need(latch.first==first and {r['kind'] for r in latch.diagnostics}=={'render','note'},'I retain failure evidence even when rendering and notes fail.');records.append(dict(name='render/note failures cannot replace earliest evidence',passed=True,synthetic_only=True))
    need(len(records)==13,'I require my complete proof-helper control census.');return records

class StreamProxy:
    def __init__(self,stream,primary=None,*,fileno_failure=False,close_failure=False,write_failure=False):self.stream=stream;self.primary=primary;self.fileno_failure=fileno_failure;self.close_failure=close_failure;self.write_failure=write_failure;self.close_calls=0;self.writes=0;self.reads=0
    @property
    def closed(self):return self.stream.closed
    def fileno(self):
        if self.fileno_failure:raise self.primary
        return self.stream.fileno()
    def close(self):
        self.close_calls+=1;self.stream.close()
        if self.close_failure:raise self.primary
    def write(self,raw):
        self.writes+=1
        if self.write_failure:raise self.primary
        return self.stream.write(raw)
    def read(self,*a):self.reads+=1;return self.stream.read(*a)
    def flush(self):return self.stream.flush()
    def seek(self,*a):return self.stream.seek(*a)
class Output:
    def __init__(self,path,**faults):self.path=path;self.faults=faults;self.proxy=None;self.fd=None
    def __truediv__(self,name):need(name=='source-model.json','I use the exact diagnostic filename.');return self
    def open(self,*a,**kw):
        stream=(self.path/'source-model.json').open(*a,**kw);self.fd=stream.fileno();self.proxy=StreamProxy(stream,**self.faults);return self.proxy

def channel_controls(run,root):
    namespace=type(run).diagnostic_channel.__globals__;channel_class=namespace['DiagnosticChannel'];rows=[];serial=0
    def fake(**faults):
        nonlocal serial
        serial+=1;path=root/('channel-'+str(serial));path.mkdir(exist_ok=False);output=Output(path,**faults);return types.SimpleNamespace(stage='source-model',output=output,first_failure=None,artifacts={})
    def closed(fake_run):
        output=fake_run.output;error=caught(lambda:os.fstat(output.fd));need(type(error) is OSError and error.errno==errno.EBADF and output.proxy.closed and output.proxy.close_calls==1,'I close exactly my acquired descriptor once.');return True
    actual=fake()
    with channel_class(actual,'source-model.json') as channel:channel.write(dict(complete=True))
    need(closed(actual) and actual.artifacts['source-model.json']['closed'] and actual.first_failure is None,'I retain my real diagnostic nearby positive.');rows.append(dict(name='normal diagnostic write/readback/close',passed=True))
    actual=fake()
    def omitted_receipt():
        with channel_class(actual,'source-model.json'):pass
    error=caught(omitted_receipt);need(type(error) is RuntimeError and error.args==('I require an explicit source diagnostic receipt.',) and closed(actual),'I refuse a missing explicit success receipt after closing its fallback.');rows.append(dict(name='missing explicit receipt fails closed',passed=True))
    for kind in (RuntimeError,KeyboardInterrupt,SystemExit):
        primary=kind('constructor');actual=fake(primary=primary,fileno_failure=True);error=caught(lambda:channel_class(actual,'source-model.json'));need(error is primary and closed(actual),'I preserve a constructor primary and close its acquired stream.');rows.append(dict(name='constructor fileno failure '+kind.__name__,passed=True))
    for stage in ('Effects-constructor','Loader-constructor','partial-entry','fence-restore'):
        for kind in (RuntimeError,KeyboardInterrupt):
            primary=kind(stage);actual=fake();fence=types.SimpleNamespace(phase='setup')
            def action():
                with channel_class(actual,'source-model.json') as channel:
                    if stage=='Effects-constructor':raise primary
                    channel.bind_fence(fence)
                    if stage=='Loader-constructor':raise primary
                    # My inert fence records the same setup/closed lifecycle;
                    # I test this channel, never substitute a source verifier.
                    fence.phase='source'
                    try:raise primary
                    finally:fence.phase='closed'
            error=caught(action);need(error is primary and closed(actual) and actual.artifacts['source-model.json']['closed'],'I preserve my setup/exit primary while writing only after closure.');rows.append(dict(name=stage+' '+kind.__name__,passed=True))
    primary=RuntimeError('write');actual=fake(primary=primary,write_failure=True)
    def failed_write():
        with channel_class(actual,'source-model.json') as channel:channel.write(dict(complete=True))
    error=caught(failed_write);need(error is primary and closed(actual) and actual.output.proxy.writes==1,'I never retry a failed diagnostic write.');rows.append(dict(name='one failed write attempt only',passed=True))
    for primary in (RuntimeError('source-primary'),KeyboardInterrupt('source-primary')):
        cleanup=RuntimeError('close');actual=fake(primary=cleanup,close_failure=True)
        def failed_close():
            with channel_class(actual,'source-model.json'):raise primary
        error=caught(failed_close);need(error is primary and closed(actual) and not actual.artifacts['source-model.json']['closed'],'I keep my chosen primary and label a throwing close unverified.');rows.append(dict(name='close secondary preserves '+type(primary).__name__,passed=True))
    actual=fake();channel=channel_class(actual,'source-model.json');fence=types.SimpleNamespace(phase='source');channel.bind_fence(fence)
    try:
        error=caught(lambda:channel.write(dict(complete=True)));need(type(error) is RuntimeError and actual.output.proxy.writes==actual.output.proxy.reads==0,'I refuse diagnostic I/O while my source fence is live.')
    finally:fence.phase='closed';channel.close_owned()
    need(closed(actual),'I close my isolated guard-negative descriptor after restoring its inert fence.');rows.append(dict(name='live fence refuses diagnostic I/O',passed=True))
    variant,edit=method_variant(run.raw('runtime.py'),namespace,'DiagnosticChannel','outside',"need(self.fence is None or self.fence.phase in ('setup','closed'),'I refuse diagnostic I/O inside my source fence.')","need(True,'I refuse diagnostic I/O inside my source fence.')")
    actual=fake();channel=channel_class(actual,'source-model.json');channel.bind_fence(types.SimpleNamespace(phase='source'))
    with patch.object(channel_class,'outside',new=variant):channel.write(dict(complete=True))
    need(closed(actual) and actual.output.proxy.writes==1,'I reproduce the same forbidden diagnostic I/O with only its guard disabled.');rows.append(dict(name='live fence guard-disabled witness',invalid_fixture_only=True,guard_disabled_permits_io=True,**edit))
    actual=fake();channel=channel_class(actual,'source-model.json');error=caught(lambda:channel.write(dict(complete=True,payload='x'*(8*1024**2))));need(type(error) is RuntimeError and error.args==('I refuse my source receipt byte cap.',) and actual.first_failure['type']=='ReceiptTooLarge' and len((actual.output.path/'source-model.json').read_bytes())<=65536 and closed(actual),'I preserve my actual bounded overflow summary and close.');rows.append(dict(name='overflow fails with bounded diagnostic',passed=True))
    actual=fake();channel=channel_class(actual,'source-model.json');channel.write(dict(complete=True));error=caught(lambda:channel.write(dict(complete=True)));need(type(error) is RuntimeError and actual.output.proxy.writes==1,'I refuse a second write before touching my closed stream.')
    variant,edit=method_variant(run.raw('runtime.py'),namespace,'DiagnosticChannel','write',"need(not self.write_attempted,'I refuse a second diagnostic write attempt.')","need(True,'I refuse a second diagnostic write attempt.')")
    error=caught(lambda:variant(channel,dict(complete=True)));need(type(error) is ValueError and actual.output.proxy.writes==2 and closed(actual),'I sensitize my single-write guard on the same channel and closed stream.');rows.append(dict(name='single-write guard-disabled witness',invalid_fixture_only=True,second_attempt_observed=True,**edit))
    primary=RuntimeError('unverified-close');actual=fake(primary=primary,close_failure=True);channel=channel_class(actual,'source-model.json');error=caught(channel.close_owned);need(error is primary and closed(actual) and not channel.closed_verified,'I retain an unverified throwing close.')
    error=caught(channel.close_owned);need(type(error) is RuntimeError and actual.output.proxy.close_calls==1,'I refuse retry of an unverified close.')
    variant,edit=method_variant(run.raw('runtime.py'),namespace,'DiagnosticChannel','close_owned',"need(not self.close_attempted,'I retain an unverified diagnostic close without retrying its descriptor.')","need(True,'I retain an unverified diagnostic close without retrying its descriptor.')")
    variant(channel);need(channel.closed_verified and actual.output.proxy.close_calls==1,'I sensitize my no-retry guard without closing any reused descriptor.');rows.append(dict(name='unverified-close guard-disabled witness',invalid_fixture_only=True,original_refuses_retry=True,guard_disabled_reclassifies_close=True,**edit))
    need(len(rows)==21,'I require my complete channel-control census.');return rows
