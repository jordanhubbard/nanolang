"""I retain regular-file snapshots within my single-controller trust boundary."""
import hashlib
import os
from pathlib import Path
import stat
import sys


def close_descriptor(descriptor):
    primary=sys.exc_info()[1]
    try:os.close(descriptor)
    except BaseException as error:
        if primary is None:raise
        primary.observer_descriptor_close_error=repr(error)


class FileRefusal(ValueError):pass


def require(condition,message):
    if not condition:raise FileRefusal(message)


def identity(status):
    return dict(device=status.st_dev,inode=status.st_ino,size=status.st_size,links=status.st_nlink,
                mode=status.st_mode,mtime_ns=status.st_mtime_ns,ctime_ns=status.st_ctime_ns)


def open_regular(path,limit,*,one_link=False,executable=False):
    require(type(limit) is int and limit>0,'I refuse an invalid observer-file bound')
    descriptor=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
    try:
        status=os.fstat(descriptor)
        require(stat.S_ISREG(status.st_mode),'I refuse a nonregular observer file')
        require(0<status.st_size<=limit,'I refuse an empty or oversized observer file')
        require(not one_link or status.st_nlink==1,'I refuse a multiply linked report file')
        require(not executable or status.st_mode & 0o111,'I refuse a nonexecutable observer tool')
        return descriptor,identity(status)
    except BaseException:
        close_descriptor(descriptor)
        raise


def read_descriptor(descriptor,expected,limit):
    require(identity(os.fstat(descriptor))==expected,'I refuse changed observer-file identity')
    with os.fdopen(os.dup(descriptor),'rb') as stream:
        stream.seek(0);raw=stream.read(limit+1)
    require(len(raw)==expected['size']<=limit and identity(os.fstat(descriptor))==expected,
            'I refuse changed observer-file bytes or metadata during read')
    return raw


def snapshot(path,limit,*,executable=False):
    descriptor,metadata=open_regular(path,limit,executable=executable)
    try:raw=read_descriptor(descriptor,metadata,limit)
    finally:close_descriptor(descriptor)
    return raw,dict(metadata,path=str(path),sha256=hashlib.sha256(raw).hexdigest())


class ReportFile:
    def __init__(self,path,limit):
        self.path=Path(path);self.limit=limit;self.descriptor=None;self.metadata=None
        self.digest=None;self.verified_after_finalization=False;self.close_error=None

    def require_absent(self):
        require(not os.path.lexists(self.path),'I refuse a stale or pre-existing sample report')

    def open_after_sampler(self):
        require(self.descriptor is None,'I refuse a repeated sample-report open')
        self.descriptor,self.metadata=open_regular(self.path,self.limit,one_link=True)

    def read(self):
        require(self.descriptor is not None,'I require my owned sample-report descriptor')
        raw=read_descriptor(self.descriptor,self.metadata,self.limit)
        self.digest=hashlib.sha256(raw).hexdigest()
        return raw

    def verify_after_finalization(self):
        require(self.digest is not None,'I require an initial sample-report snapshot')
        descriptor,metadata=open_regular(self.path,self.limit,one_link=True)
        try:
            require(metadata==self.metadata,'I refuse replaced sample-report identity after finalization')
            raw=read_descriptor(descriptor,self.metadata,self.limit)
            require(hashlib.sha256(raw).hexdigest()==self.digest,'I refuse changed sample report after finalization')
        finally:close_descriptor(descriptor)
        self.verified_after_finalization=True

    def evidence(self):
        return dict(path=str(self.path),metadata=self.metadata,sha256=self.digest,
            reverified_after_owner_finalization=self.verified_after_finalization,
            descriptor_open=self.descriptor is not None,close_error=self.close_error,
            full_artifact_readback_not_checked=True)

    def close(self):
        if self.descriptor is None:return
        descriptor,self.descriptor=self.descriptor,None
        try:close_descriptor(descriptor)
        except BaseException as error:
            self.close_error=repr(error);raise


class NegativeReportFile(ReportFile):
    """I retain a negative report or repeated absence; I never parse a stack."""
    def __init__(self,path,limit):
        super().__init__(path,limit)
        self.negative_state=None;self.absence_rechecked_after_finalization=False

    def after_negative_sampler(self):
        require(self.negative_state is None,'I refuse a repeated negative report check')
        if os.path.lexists(self.path):
            self.open_after_sampler();self.negative_state='present'
        else:
            self.require_absent();self.negative_state='absent-after-sampler'
        return self.negative_state

    def read_negative_after_fixture(self):
        require(self.negative_state is not None,'I require my post-sampler negative report check')
        if self.negative_state=='present':return self.read()
        self.require_absent();return None

    def verify_negative_after_finalization(self):
        require(self.negative_state is not None,'I require my post-sampler negative report check')
        if self.negative_state=='present':self.verify_after_finalization()
        else:
            self.require_absent();self.absence_rechecked_after_finalization=True

    def negative_evidence(self):
        return dict(mode=self.negative_state,absence_rechecked_after_finalization=self.absence_rechecked_after_finalization,
            report=self.evidence(),descriptive_raw_report_valid=False)


class ForcedReportFile(NegativeReportFile):
    """I retain even an empty forced report as forensic bytes, never a stack."""
    def _open_forced(self):
        descriptor=os.open(self.path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
        try:
            value=os.fstat(descriptor)
            require(stat.S_ISREG(value.st_mode) and value.st_nlink==1 and 0<=value.st_size<=self.limit,
                'I refuse an invalid forced report file')
            return descriptor,identity(value)
        except BaseException:
            close_descriptor(descriptor);raise

    def open_after_sampler(self):
        require(self.descriptor is None,'I refuse a repeated forced report open')
        self.descriptor,self.metadata=self._open_forced()

    def verify_after_finalization(self):
        require(self.digest is not None,'I require my initial forced report snapshot')
        descriptor,metadata=self._open_forced()
        try:
            require(metadata==self.metadata,'I refuse replaced forced report identity')
            raw=read_descriptor(descriptor,self.metadata,self.limit)
            require(hashlib.sha256(raw).hexdigest()==self.digest,'I refuse changed forced report bytes')
        finally:close_descriptor(descriptor)
        self.verified_after_finalization=True
