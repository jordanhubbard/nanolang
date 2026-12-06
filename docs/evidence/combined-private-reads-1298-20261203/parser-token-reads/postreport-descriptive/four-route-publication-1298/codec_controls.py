"""I sensitize lossless snapshot guards; synthetic inflater states claim no stream proof."""
import ast,copy,types
from unittest.mock import patch

def need(ok,message):
    if not ok:raise AssertionError(message)
def caught(action):
    try:action()
    except BaseException as error:return error
    raise AssertionError('I require my codec guard to refuse.')
def variant(run,module,method,before,after):
    raw=run.raw('publication_models.py');tree=ast.parse(raw);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Blobs');node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==method);text=ast.get_source_segment(raw.decode(),node)
    need(text.count(before)==1,'I require one exact codec guard edit.');at=text.index(before);changed=text[:at]+after+text[at+len(before):];need(changed[:at]+before+changed[at+len(after):]==text,'I retain my exact codec inverse.')
    original=getattr(module.Blobs,method);program=compile(changed,original.__code__.co_filename,'exec',dont_inherit=True,optimize=__import__('sys').flags.optimize);codes=[c for c in program.co_consts if type(c) is types.CodeType and c.co_name==method];need(len(codes)==1 and codes[0].co_freevars==original.__code__.co_freevars,'I retain my actual codec closure shape.');fn=types.FunctionType(codes[0],vars(module),method,original.__defaults__,original.__closure__);fn.__kwdefaults__=original.__kwdefaults__
    return fn,dict(method=method,before=before,after=after,original_sha256=module.sha(text.encode()),variant_sha256=module.sha(changed.encode()),inverse_checked=True)
def run(run,module):
    rows=[]
    def fixture():
        store=module.Blobs();digest=store.freeze({'value':1});return store,digest
    def packed(store,digest,raw):store.rows[digest].update(payload=module.base64.b64encode(raw).decode('ascii'),compressed_bytes=len(raw),compressed_sha256=module.sha(raw))
    guards=(
        ('canonical-base64',"if base64.b64encode(packed).decode('ascii')!=row['payload']:",'I refuse my noncanonical publication base64.'),
        ('eof','if not inflater.eof:','I refuse my incomplete publication stream.'),
        ('unused-data','if inflater.unused_data:','I refuse my trailing publication stream.'),
        ('unconsumed-tail','if inflater.unconsumed_tail:','I refuse my unconsumed publication stream.'),
        ('raw-length',"if len(raw)!=row['bytes'] or not 0<len(raw)<=MAX_MANIFEST:",'I refuse my publication raw length.'),
        ('raw-digest','if sha(raw)!=digest:','I refuse my publication raw digest.'),
        ('compressed-hash',"if len(packed)!=row['compressed_bytes'] or sha(packed)!=row['compressed_sha256']:",'I refuse changed compressed publication bytes.'),
        ('compressed-length',"if len(packed)!=row['compressed_bytes'] or sha(packed)!=row['compressed_sha256']:",'I refuse changed compressed publication bytes.'))
    real_inflater=module.zlib.decompressobj
    for name,before,message in guards:
        store,digest=fixture();row=store.rows[digest];original_raw=store.read_raw(digest)
        if name=='canonical-base64':
            alphabet='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
            for number in range(32):
                store=module.Blobs();digest=store.freeze({'value':number});row=store.rows[digest]
                if row['payload'].endswith('='):break
            else:raise AssertionError('I require one padded real compressed fixture.')
            original_raw=store.read_raw(digest);value=row['payload'];at=-3 if value.endswith('==') else -2;index=alphabet.index(value[at]);row['payload']=value[:at]+alphabet[index+1]+value[at+1:]
            need(module.base64.b64decode(value)==module.base64.b64decode(row['payload']),'I change only unused base64 pad bits.')
        elif name in ('eof','unused-data'):
            value=module.base64.b64decode(row['payload']);packed(store,digest,value[:-1] if name=='eof' else value+b'ignored')
        elif name=='raw-length':row['bytes']+=1
        elif name=='raw-digest':packed(store,digest,module.zlib.compress(module.encode({'value':2}),1))
        elif name=='compressed-hash':row['compressed_sha256']='0'*64
        elif name=='compressed-length':row['compressed_bytes']+=1
        class InflaterState:
            def __init__(self):self.inner=real_inflater()
            def decompress(self,*a):return self.inner.decompress(*a)
            @property
            def eof(self):return self.inner.eof
            @property
            def unused_data(self):return self.inner.unused_data
            @property
            def unconsumed_tail(self):return b'isolated-state'
        changed,edit=variant(run,module,'read_raw',before,'if False:')
        def check():
            error=caught(lambda:store.read_raw(digest));need(type(error) is module.ProofError and error.args==(message,),'I require my exact codec guard refusal.')
            admitted=changed(store,digest);wanted=module.encode({'value':2}) if name=='raw-digest' else original_raw;need(admitted==wanted,'I require the identical invalid snapshot to pass only with its guard disabled.')
        if name=='unconsumed-tail':
            # A real bounded overrun also fails EOF/length/digest. I isolate
            # this redundant state guard and label the substituted state.
            with patch.object(module.zlib,'decompressobj',new=InflaterState):check()
        else:check()
        rows.append(dict(name=name,original_refuses=True,guard_disabled_admits=True,synthetic_inflater_state=name=='unconsumed-tail',real_unconsumed_stream_isolation_claimed=False,**edit))
    # I isolate the schema guard with an extra member and a valid real stream.
    raw=run.raw('publication_models.py').decode();cls=next(n for n in ast.parse(raw).body if isinstance(n,ast.ClassDef) and n.name=='Blobs');fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='read_raw');node=next(n for n in fn.body if isinstance(n,ast.If) and isinstance(n.test,ast.BoolOp) and 'set(row)' in ast.unparse(n.test));before=ast.get_source_segment(raw,node.test);changed,edit=variant(run,module,'read_raw',before,'False');store,digest=fixture();store.rows[digest]['foreign']=None;error=caught(lambda:store.read_raw(digest));need(type(error) is module.ProofError and error.args==('I refuse my publication snapshot schema/cap.',) and changed(store,digest)==module.encode({'value':1}),'I sensitize my exact row schema guard.');rows.append(dict(name='row-schema',original_refuses=True,guard_disabled_admits=True,**edit))
    budget_guards=(
        ('blob-budget',"if self.table_bytes>MAX_BLOB_TABLE:",'I refuse my aggregate publication blob budget.'),
        ('cached-receipt-budget',"if self.table_bytes+self.case_bytes>MAX_RECEIPT:",'I refuse my aggregate publication receipt budget.'),
        ('nested-receipt-budget',"if case_rows is not None and len(encode(dict(publication_blobs=self.rows,observations=case_rows)))>MAX_RECEIPT:",'I refuse my aggregate publication receipt budget.'))
    for name,before,message in budget_guards:
        store=module.Blobs();observations=None
        if name=='blob-budget':store.rows={'test':{'payload':'x'*(module.MAX_BLOB_TABLE+1-len(module.encode({'test':{'payload':''}})))}}
        elif name=='cached-receipt-budget':store.case_bytes=module.MAX_RECEIPT+1
        else:
            store.rows={'test':{'payload':'x'*(module.MAX_BLOB_TABLE-len(module.encode({'test':{'payload':''}})))}};observations={'case':'y'*(module.MIN_NONBLOB_RESERVE-len(module.encode({'case':''})))}
            need(len(module.encode(store.rows))==module.MAX_BLOB_TABLE and len(module.encode(observations))==module.MIN_NONBLOB_RESERVE,'I isolate only real JSON nesting overhead beyond both admitted sub-budgets.')
        changed,edit=variant(run,module,'account',before,'if False:');error=caught(lambda:store.account(observations));need(type(error) is module.ProofError and error.args==(message,),'I require my exact aggregate budget refusal.');need(changed(store,observations) is None,'I sensitize each aggregate budget guard independently.');rows.append(dict(name=name,original_refuses=True,guard_disabled_admits=True,synthetic_budget_table=True,**edit))
    need(len(rows)==12,'I require my codec sensitivity census.');return rows
