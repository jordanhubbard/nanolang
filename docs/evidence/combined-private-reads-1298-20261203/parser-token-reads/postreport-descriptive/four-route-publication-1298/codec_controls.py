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
    # Exact str identity is independently observable even when its bytes and
    # equality match a known valid address. I execute no source publication.
    class ForeignAddress(str):pass
    store,digest=fixture();address=ForeignAddress(digest);before="if type(digest) is not str or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest) or digest not in self.rows:";changed,edit=variant(run,module,'read_raw',before,'if False:');error=caught(lambda:store.read_raw(address));need(type(error) is module.ProofError and error.args==('I refuse my publication snapshot address.',) and changed(store,address)==module.encode({'value':1}),'I sensitize my exact snapshot address type.');rows.append(dict(name='exact address type',original_refuses=True,guard_disabled_admits=True,synthetic_address_subclass=True,**edit))
    # Valid compressed bytes cannot independently exceed an implied base64 cap
    # without another cap firing. I isolate each redundant length observation;
    # no natural-stream isolation or oversized-byte admission is claimed here.
    need('len' not in vars(module),'I require my original builtin length binding.')
    builtin_len=len
    for name,predicate in (('encoded payload bound',"len(row['payload'])>4*((MAX_COMPRESSED+2)//3)"),('encoded row bound',"len(encode(row))>MAX_BLOB_TABLE")):
        store,digest=fixture();row=store.rows[digest];payload=row['payload'];encoded_row=module.encode(row);changed,edit=variant(run,module,'read_raw',predicate,'False')
        def length(value):
            if name=='encoded payload bound' and value is payload:return 4*((module.MAX_COMPRESSED+2)//3)+1
            if name=='encoded row bound' and type(value) is bytes and value==encoded_row:return module.MAX_BLOB_TABLE+1
            return builtin_len(value)
        with patch.object(module,'len',new=length,create=True):
            error=caught(lambda:store.read_raw(digest));need(type(error) is module.ProofError and error.args==('I refuse my encoded publication row budget.',) and changed(store,digest)==module.encode({'value':1}),'I isolate only my named encoded-length guard.')
        rows.append(dict(name=name,original_refuses=True,guard_disabled_admits=True,synthetic_length_state=True,natural_oversized_stream_isolation_claimed=False,**edit))
    # I construct an actual valid stored-DEFLATE stream, with the real Adler32,
    # exactly one byte above the compressed cap. Its base64 size still equals
    # the admitted cap spelling, so this is a natural stream counterexample.
    def stored(raw,level=1):
        blocks=[]
        for at in range(0,len(raw),65535):
            part=raw[at:at+65535];size=len(part);blocks.append(bytes((int(at+size==len(raw)),))+size.to_bytes(2,'little')+(size^65535).to_bytes(2,'little')+part)
        return b'\x78\x01'+b''.join(blocks)+(module.zlib.adler32(raw)&0xffffffff).to_bytes(4,'big')
    target=module.MAX_COMPRESSED+1;blocks=(target-6+65539)//65540;size=target-6-5*blocks;value='x'*(size-3);raw=module.encode(value);packed_raw=stored(raw);need(len(raw)==size and len(packed_raw)==target and module.zlib.decompress(packed_raw)==raw,'I require my actual canonical JSON/valid over-cap stream fixture.')
    digest=module.sha(raw);store=module.Blobs();store.rows[digest]=dict(bytes=len(raw),sha256=digest,encoding='zlib-base64',compressed_bytes=len(packed_raw),compressed_sha256=module.sha(packed_raw),payload=module.base64.b64encode(packed_raw).decode('ascii'));changed,edit=variant(run,module,'read_raw',"not 0<row['compressed_bytes']<=MAX_COMPRESSED",'False');error=caught(lambda:store.read_raw(digest));need(type(error) is module.ProofError and error.args==('I refuse my publication snapshot schema/cap.',) and changed(store,digest)==raw,'I isolate my real one-byte-over compressed read guard.');rows.append(dict(name='real compressed read cap plus one',original_refuses=True,guard_disabled_admits=True,actual_valid_zlib_stream=True,compressed_bytes=target,**edit))
    changed,edit=variant(run,module,'freeze','if not 0<len(packed)<=MAX_COMPRESSED:','if False:')
    with patch.object(module.zlib,'compress',new=stored):
        error=caught(lambda:module.Blobs().freeze(value));need(type(error) is module.ProofError and error.args==('I refuse my compressed publication snapshot cap.',),'I retain my exact freeze compressed-cap refusal.');other=module.Blobs();admitted=changed(other,value);need(admitted==digest and other.rows[digest]['compressed_bytes']==target,'I admit the identical stored stream only with the freeze cap disabled.')
    rows.append(dict(name='freeze compressed cap',original_refuses=True,guard_disabled_admits=True,synthetic_compressor_choice=True,actual_valid_zlib_stream=True,**edit))
    value='x'*(module.MAX_MANIFEST-2);changed,edit=variant(run,module,'freeze','if not 0<len(raw)<=MAX_MANIFEST:','if False:');error=caught(lambda:module.Blobs().freeze(value));need(type(error) is module.ProofError and error.args==('I refuse my modeled publication snapshot cap.',),'I refuse an actual JSON projection one byte over my raw cap.');other=module.Blobs();admitted=changed(other,value);need(other.rows[admitted]['bytes']==module.MAX_MANIFEST+1,'I sensitize only the freeze raw-input guard; decode retains its separate cap.');rows.append(dict(name='freeze raw cap plus one',original_refuses=True,guard_disabled_admits=True,actual_raw_bytes=module.MAX_MANIFEST+1,decode_cap_relaxed=False,**edit))
    store,digest=fixture();encoded_row=module.encode(store.rows[digest]);changed,edit=variant(run,module,'freeze','if len(encode(row))>MAX_BLOB_TABLE:','if False:')
    def row_length(value):return module.MAX_BLOB_TABLE+1 if type(value) is bytes and value==encoded_row else builtin_len(value)
    with patch.object(module,'len',new=row_length,create=True):
        error=caught(lambda:module.Blobs().freeze({'value':1}));need(type(error) is module.ProofError and error.args==('I refuse my encoded publication row budget.',),'I retain the exact freeze-row guard refusal.');other=module.Blobs();need(changed(other,{'value':1})==digest,'I isolate the redundant encoded-row observation without changing aggregate guards.')
    rows.append(dict(name='freeze encoded row bound',original_refuses=True,guard_disabled_admits=True,synthetic_length_state=True,**edit))
    store,digest=fixture();store.read_raw=lambda address:module.encode({'value':2});changed,edit=variant(run,module,'freeze','if self.read_raw(digest)!=raw:','if False:');error=caught(lambda:store.freeze({'value':1}));need(type(error) is module.ProofError and error.args==('I refuse a changed immutable publication snapshot.',) and changed(store,{'value':1})==digest,'I isolate an inconsistent decoder during deduplication, not a SHA collision.');rows.append(dict(name='dedupe consistency guard',original_refuses=True,guard_disabled_admits=True,synthetic_decoder_state=True,sha_collision_claimed=False,**edit))
    real_compress=module.zlib.compress;calls=[]
    def counted(raw,level):calls.append(len(raw));return real_compress(raw,level)
    changed,edit=variant(run,module,'freeze','if digest in self.rows:','if False:')
    with patch.object(module.zlib,'compress',new=counted):
        store=module.Blobs();digest=store.freeze({'value':1});need(store.freeze({'value':1})==digest and len(calls)==1,'I retain my real dedupe-before-compression positive.');need(changed(store,{'value':1})==digest and len(calls)==2,'I observe recompression only with the original dedupe branch disabled.')
    rows.append(dict(name='dedupe before compression',passed=True,original_compressor_calls=1,guard_disabled_compressor_calls=2,guard_disabled_recompresses=True,**edit))
    for name,before,after,message,error_type in (
        ('base64 error translation',"except (ValueError,base64.binascii.Error):raise ProofError('I refuse my publication base64 bytes.') from None",'except (ValueError,base64.binascii.Error):raise','I refuse my publication base64 bytes.',module.base64.binascii.Error),
        ('zlib error translation',"except zlib.error:raise ProofError('I refuse my publication zlib bytes.') from None",'except zlib.error:raise','I refuse my publication zlib bytes.',module.zlib.error)):
        store,digest=fixture()
        if name.startswith('base64'):store.rows[digest]['payload']='!'
        else:packed(store,digest,b'bad')
        changed,edit=variant(run,module,'read_raw',before,after);error=caught(lambda:store.read_raw(digest));need(type(error) is module.ProofError and error.args==(message,),'I require the exact original decoder-boundary refusal.');exposed=caught(lambda:changed(store,digest));need(type(exposed) is error_type,'I expose the same decoder error only with its translation guard disabled.');rows.append(dict(name=name,original_refuses=True,guard_disabled_exposes_decoder_error=True,decoder_error_type=error_type.__name__,**edit))
    need(len(rows)==23,'I require my codec sensitivity census.');return rows
