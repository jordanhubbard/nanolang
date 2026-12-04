"""I publish new JSON custody bytes without overwriting an existing destination."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import stat
import sys


def publish(value,path,storage,*,limit=None):
    """I mutate independent storage evidence even when publication fails."""
    temporary=None;primary=None
    storage.update(path=str(path),published=False,error=None,temporary_path=None,temporary_removed=False,nlink=None)
    try:
        payload=(json.dumps(value,indent=2)+'\n').encode()
        if limit is not None and (type(limit) is not int or limit<=0 or len(payload)>limit):
            raise ValueError('I refuse an invalid or exceeded publication byte limit.')
        storage.update(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())
        with tempfile.NamedTemporaryFile(prefix='.owned-capture-',dir=Path(path).parent,delete=False) as stream:
            temporary=Path(stream.name);storage['temporary_path']=str(temporary)
            wrote=stream.write(payload)
            if type(wrote) is not int or wrote!=len(payload):raise OSError('I refuse a short publication write.')
            stream.flush();os.fsync(stream.fileno())
            status=os.fstat(stream.fileno())
            if status.st_size!=len(payload):raise OSError('I refuse changed publication length.')
            storage.update(device=status.st_dev,inode=status.st_ino)
        os.link(temporary,path)
        storage['published']=True
        storage['nlink']=os.stat(path,follow_symlinks=False).st_nlink
    except BaseException as error:
        primary=error
        storage['error']=repr(error)
        raise
    finally:
        if temporary is not None:
            try:temporary.unlink()
            except BaseException as error:
                storage['temporary_cleanup_error']=repr(error)
                if primary is None:raise
                primary.controller_temporary_cleanup_error=repr(error)
            else:
                storage['temporary_removed']=True
                if storage['published']:
                    try:storage['nlink']=os.stat(path,follow_symlinks=False).st_nlink
                    except BaseException as error:
                        storage['post_publication_stat_error']=repr(error)
                        if primary is None:raise
                        primary.controller_post_publication_stat_error=repr(error)



def readback(value,path,storage,*,limit=None):
    """I require actual caller outcome and clean publication, never a file alone.

    Failed post-link cleanup may leave bytes different from a raised packet.
    Those bytes are explicitly non-authoritative. A future ZIP reader must
    independently bind the successful whole-main outcome and retained receipt.
    I establish no directory-fsync or crash-durability guarantee.
    """
    def require(condition,message):
        if not condition:raise RuntimeError('I refuse '+message+'.')
    require(type(storage) is dict and storage.get('published') is True and storage.get('error') is None and
            storage.get('temporary_removed') is True and type(storage.get('nlink')) is int and storage['nlink']==1 and
            storage.get('temporary_cleanup_error') is None and storage.get('post_publication_stat_error') is None,
            'unclean publication readback')
    payload=(json.dumps(value,indent=2)+'\n').encode()
    require(limit is None or (type(limit) is int and limit>0 and len(payload)<=limit),'invalid readback limit')
    require(storage.get('path')==str(path) and type(storage.get('bytes')) is int and storage['bytes']==len(payload) and
            storage.get('sha256')==hashlib.sha256(payload).hexdigest(),'caller/publication byte custody mismatch')
    require(type(storage.get('temporary_path')) is str and not os.path.lexists(storage['temporary_path']),
            'leftover publication temporary file')
    require(not list(Path(path).parent.glob('.owned-capture-*')),'leftover capture publication temporaries')
    descriptor=os.open(path,os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW|os.O_CLOEXEC)
    def identity(status):
        return (status.st_dev,status.st_ino,status.st_mode,status.st_size,status.st_nlink,status.st_mtime_ns,status.st_ctime_ns)
    try:
        before=os.fstat(descriptor)
        require(stat.S_ISREG(before.st_mode) and before.st_nlink==1 and before.st_size==len(payload) and
                type(storage.get('device')) is int and type(storage.get('inode')) is int and
                (before.st_dev,before.st_ino)==(storage['device'],storage['inode']),'changed published file identity')
        chunks=[];left=len(payload)+1
        while left:
            chunk=os.read(descriptor,min(left,65536))
            if not chunk:break
            chunks.append(chunk);left-=len(chunk)
        require(b''.join(chunks)==payload and identity(os.fstat(descriptor))==identity(before),
                'published bytes differing from actual caller outcome')
    finally:
        primary=sys.exc_info()[1]
        try:os.close(descriptor)
        except BaseException as error:
            if primary is None:raise
            primary.publication_readback_close_error=repr(error)
    return dict(bytes=len(payload),sha256=storage['sha256'],source_host_identity_checked=True,
                caller_bytes_checked=True,zip_readback_checked=False)
