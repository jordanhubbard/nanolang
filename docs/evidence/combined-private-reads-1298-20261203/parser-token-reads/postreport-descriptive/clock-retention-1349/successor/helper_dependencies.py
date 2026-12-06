"""I parse dependency words; my caller admits each path before resolving it."""
import shlex

MAX_RAW=8*1024**2
MAX_WORDS=1024
MAX_PATH=4096

class DependencyRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

def _need(value):
    if not value:raise _Invalid('I refuse my helper dependency words.')

def _caps():
    _need(all(type(value) is int and value>0 for value in (MAX_RAW,MAX_WORDS,MAX_PATH)))

def _word(value):
    _need(type(value) is str and len(value.encode('utf-8',errors='strict'))<=MAX_PATH)

def _tokenize(raw):
    _caps();_need(type(raw) is bytes and 0<len(raw)<=MAX_RAW and raw.endswith(b'\n') and b'\0' not in raw)
    text=raw.decode('utf-8',errors='strict').replace('\\\n',' ')
    target,separator,tail=text.partition(':')
    _need(separator==':' and target=='owned-helper' and ':' not in tail and not any(c in text for c in '$#'))
    lexer=shlex.shlex(tail,posix=True);lexer.whitespace_split=True;lexer.commenters='';lexer.source=None
    words=[]
    for word in lexer:
        _need(len(words)<MAX_WORDS);_word(word);words.append(word)
    _need(bool(words) and len(set(words))==len(words))
    return tuple(words)

def _raw_path(value):
    _caps();_word(value)
    _need(value.startswith('/') and not any(ord(c)<32 or 127<=ord(c)<=159 for c in value))
    return value

def _canonical_path(value):
    _caps();_word(value)
    _need(value.isascii() and 1<len(value) and value.startswith('/') and not value.endswith('/'))
    _need(not any(ord(c)<32 or ord(c)==127 for c in value))
    _need(all(part not in ('','.','..') for part in value[1:].split('/')))
    return value

def tokenize(raw):
    """I return lexical words, including relative/empty words for caller admission."""
    ok=False;value=None
    try:value=_tokenize(raw);ok=True
    except Exception:pass
    if not ok:raise DependencyRefusal('I refuse my helper dependency words.')
    return value

def raw_path(value):
    ok=False;result=None
    try:result=_raw_path(value);ok=True
    except Exception:pass
    if not ok:raise DependencyRefusal('I refuse my helper dependency words.')
    return result

def canonical_path(value):
    ok=False;result=None
    try:result=_canonical_path(value);ok=True
    except Exception:pass
    if not ok:raise DependencyRefusal('I refuse my helper dependency words.')
    return result

def beneath(path,root):
    """I compare already admitted canonical strings, with a strict component edge."""
    return path.startswith(root+'/')
