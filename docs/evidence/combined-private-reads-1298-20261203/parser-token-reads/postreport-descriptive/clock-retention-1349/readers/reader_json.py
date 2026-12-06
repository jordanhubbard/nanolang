"""I share bounded canonical document parsing; I execute no artifact code."""
import json,math

MAX_DOCUMENT=64*1024**2

MAX_DEPTH=32

MAX_TOKENS=2000000

MAX_VALUES=1000000

MAX_STRING=16384

class _Invalid(RuntimeError):
    def __init__(self,reason):self.reason=reason;super().__init__(reason)

def _need(ok,reason):
    if not ok:raise _Invalid(reason)

def _encode(value):return (json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode('utf-8')

def _pairs(rows):
    result={}
    for key,value in rows:_need(key not in result,'duplicate_key');result[key]=value
    return result

def _integer(raw):
    _need(len(raw)<=40,'integer_length');value=int(raw);_need(-2**127<=value<2**127,'integer_range');return value

def _float(raw):
    _need(len(raw)<=40,'float_length');value=float(raw);_need(math.isfinite(value),'float_finite');return value

def _nonnumber(raw):raise _Invalid('nonfinite_json')

def _json(raw):
    _need(type(raw) is bytes and 0<len(raw)<=MAX_DOCUMENT,'document_bytes')
    quoted=False;escape=False;stack=[];tokens=0;start=0
    for offset,char in enumerate(raw):
        if quoted:
            _need(offset-start<=MAX_STRING,'string_length')
            if escape:escape=False
            elif char==92:escape=True
            elif char==34:quoted=False
        elif char==34:quoted=True;start=offset+1
        elif char in (123,125,91,93,58,44):
            tokens+=1;_need(tokens<=MAX_TOKENS,'token_limit')
            if char in (123,91):stack.append(char);_need(len(stack)<=MAX_DEPTH,'depth_limit')
            elif char in (125,93):_need(bool(stack) and stack.pop()==(123 if char==125 else 91),'delimiters')
    _need(not quoted and not stack,'json_end')
    value=json.loads(raw.decode('utf-8'),object_pairs_hook=_pairs,parse_int=_integer,parse_float=_float,parse_constant=_nonnumber)
    _need(type(value) is dict,'document_object');pending=[value];count=0
    while pending:
        item=pending.pop();count+=1;_need(count<=MAX_VALUES,'value_limit')
        if type(item) is dict:
            for key,child in item.items():
                _need(type(key) is str and len(json.dumps(key,ensure_ascii=True).encode('ascii'))-2<=MAX_STRING,'key_length');pending.append(child)
        elif type(item) is list:pending.extend(item)
        elif type(item) is str:_need(len(json.dumps(item,ensure_ascii=True).encode('ascii'))-2<=MAX_STRING,'decoded_string_length')
        else:_need(item is None or type(item) in (int,float,bool),'json_type')
    _need(_encode(value)==raw,'canonical_document');return value

def _same(left,right):
    # I retain JSON numeric types and the sign of floating zero, ignoring object order.
    return json.dumps(left,sort_keys=True,ensure_ascii=True,allow_nan=False)==json.dumps(right,sort_keys=True,ensure_ascii=True,allow_nan=False)
