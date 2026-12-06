"""I share bounded retained sampler stream checks within the trusted controller."""
import os
import stat


def bind_streams(record,row,directory,*,require,status,sha):
    """I preserve each caller's existing refusal class and fixed status constants."""
    for name,pipe in record['pipes'].items():
        file=row['files'][name];state=row['channels'][name];path=directory/('sample.'+name)
        require(file.get('path')==str(path) and file.get('sha256')==pipe['sha256'] and
            type(file.get('bytes')) is int and file['bytes']==pipe['retained_bytes']==pipe['total_bytes'],
            'changed finalized negative sampler stream custody')
        require(state.get('end')=='eof' and state.get('retention_valid') is True and
            type(state.get('retained_bytes')) is int and state['retained_bytes']==state.get('total_bytes')==file['bytes'] and
            state.get('first_read_zero_ns')==pipe['first_read_zero_ns'] and
            state.get('eof_processing_complete_ns')==pipe['eof_processing_complete_ns'],
            'changed finalized negative sampler EOF custody')
        with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC),'rb') as stream:
            before=os.fstat(stream.fileno())
            require(stat.S_ISREG(before.st_mode) and before.st_nlink==1 and before.st_size==file['bytes']<=status.LIMIT,
                'invalid finalized negative sampler stream file')
            raw=stream.read(status.LIMIT+1);after=os.fstat(stream.fileno())
            keys=('st_dev','st_ino','st_mode','st_nlink','st_size','st_mtime_ns','st_ctime_ns')
            require(all(getattr(before,key)==getattr(after,key) for key in keys) and len(raw)==file['bytes'] and sha(raw)==pipe['sha256'],
                'changed finalized negative sampler retained bytes')
