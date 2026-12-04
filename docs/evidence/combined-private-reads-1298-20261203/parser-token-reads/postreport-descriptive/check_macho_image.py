"""I test image metadata as data; I execute no native image."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import zipfile

base=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('macho_metadata_boundary',base/'macho_image.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
results=[]


def equal(left,right):
    if left!=right:raise RuntimeError(repr(left)+' != '+repr(right))


def check(name,fn,message=None):
    try:fn()
    except m.Refusal as error:
        if message is None or message not in str(error):raise RuntimeError(name+': '+str(error)) from error
    else:
        if message is not None:raise RuntimeError(name+': missing refusal')
    results.append({'name':name,'passed':True})


def segment(name,vm,virtual_size,offset,size,prot):
    return struct.pack('<II16sQQQQiiII',0x19,72,name.encode(),vm,virtual_size,offset,size,prot,prot,0,0)


def fixture():
    commands=(segment('__PAGEZERO',0,0x100000000,0,0,0)+
              segment('__TEXT',0x100000000,0x2000,0,0x2000,5)+
              segment('__LINKEDIT',0x100002000,0x1000,0x2000,0x1000,1)+
              struct.pack('<II16s',0x1b,24,bytes(range(1,17))))
    raw=bytearray(0x3000)
    raw[:32]=struct.pack('<8I',0xfeedfacf,0x100000c,0,2,4,len(commands),0,0)
    raw[32:32+len(commands)]=commands
    return raw


def changed(offset,value,fmt='<I'):
    raw=fixture();struct.pack_into(fmt,raw,offset,value)
    return m.image_metadata(bytes(raw))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retained-archive',type=Path)
    parser.add_argument('--retained-metadata-out',type=Path)
    args=parser.parse_args()
    image=bytes(fixture());metadata=m.image_metadata(image)
    check('thin ARM64 executable metadata',lambda:equal(metadata['uuid'],'01020304-0506-0708-090A-0B0C0D0E0F10'))
    check('text base excludes PAGEZERO',lambda:equal(metadata['preferred_load_address'],0x100000000))
    check('only file-backed executable range',lambda:equal(metadata['file_backed_executable_vm_ranges'],[[0x100000000,0x100002000]]))
    check('metadata never verifies full executable or accepts observation',lambda:equal(
        (metadata['full_executable_verification'],metadata['descriptive_raw_report_valid']),(False,False)))
    check('slid ranges',lambda:equal(m.runtime_ranges(metadata,0x102810000),[[0x102810000,0x102812000]]))
    check('slid overflow refuses',lambda:m.runtime_ranges(metadata,2**64-1),'overflowing slid')
    check('boolean load address refuses',lambda:m.runtime_ranges(metadata,True),'invalid sample image load')
    check('short header refuses',lambda:m.image_metadata(image[:31]),'truncated Mach-O header')
    check('universal magic refuses',lambda:changed(0,0xcafebabe),'non-ARM64 executable')
    check('other CPU refuses',lambda:changed(4,0x1000007),'non-ARM64 executable')
    check('object file refuses',lambda:changed(12,1),'non-ARM64 executable')
    check('reserved header refuses',lambda:changed(28,1),'non-ARM64 executable')
    for offset,value in ((16,0),(16,1000),(20,239),(20,0x4000)):
        check('bad command header '+str((offset,value)),lambda offset=offset,value=value:changed(offset,value),'load-command bounds')
    for value in (0,7,73,0x2000):
        check('bad command size '+str(value),lambda value=value:changed(36,value),'command size')
    check('unconsumed load bytes refuse',lambda:changed(16,3),'unused Mach-O command bytes')
    check('wrong UUID size refuses',lambda:changed(252,16),'LC_UUID size')
    check('missing UUID refuses',lambda:changed(248,0x2f),'missing or ambiguous Mach-O UUID')
    def zero_uuid():
        raw=fixture();raw[256:272]=b'\0'*16;m.image_metadata(bytes(raw))
    check('zero UUID refuses',zero_uuid,'zero Mach-O UUID')
    def duplicate_uuid():
        raw=fixture();raw[272:296]=raw[248:272]
        struct.pack_into('<I',raw,16,5);struct.pack_into('<I',raw,20,264)
        m.image_metadata(bytes(raw))
    check('duplicate UUID refuses',duplicate_uuid,'missing or ambiguous Mach-O UUID')
    check('inconsistent sections refuse',lambda:changed(104+64,1),'section count')
    check('zero-sized VM span refuses',lambda:changed(104+32,0,'<Q'),'segment ranges')
    check('physical segment past EOF refuses',lambda:changed(176+40,0x2800,'<Q'),'segment ranges')
    check('physical overlap refuses',lambda:changed(176+40,0x1000,'<Q'),'overlapping Mach-O fileoff')
    check('virtual overlap refuses',lambda:changed(176+24,0x100001000,'<Q'),'overlapping Mach-O vmaddr')
    check('overflowing VM refuses',lambda:changed(176+24,2**64-1,'<Q'),'segment ranges')
    check('file span greater than VM refuses',lambda:changed(104+32,0x1000,'<Q'),'segment ranges')
    check('invalid protection refuses',lambda:changed(104+60,7),'segment protections')
    def rename_text(name):
        raw=fixture();raw[112:128]=name.ljust(16,b'\0');m.image_metadata(bytes(raw))
    check('missing __TEXT refuses',lambda:rename_text(b'__OTHER'),'unbound Mach-O text base')
    check('duplicate segment name refuses',lambda:rename_text(b'__LINKEDIT'),'duplicate Mach-O segment names')
    check('interior NUL segment refuses',lambda:rename_text(b'__T\0EXT'),'segment name')
    check('non-executable text refuses',lambda:changed(104+60,1),'unbound Mach-O text base')
    check('text base without header refuses',lambda:changed(104+48,200,'<Q'),'unbound Mach-O text base')
    if args.retained_archive:
        if args.retained_metadata_out is None:raise RuntimeError('I require an exclusive retained output path.')
        with args.retained_archive.open('rb') as stream:archive_sha=hashlib.file_digest(stream,'sha256').hexdigest()
        equal(archive_sha,'aefdea05457fd52fdbf75b484e722b4255abe17cab5ef7842761982b422b012d')
        with zipfile.ZipFile(args.retained_archive) as archive:
            raw=archive.read('images/nanoc_c');actual=m.image_metadata(raw)
        check('real retained old image UUID metadata',lambda:equal(actual['uuid'],'E747583C-E927-3525-BDBE-05A221135793'))
        check('real retained old image size',lambda:equal(len(raw),12894648))
        check('real retained old text base, not PAGEZERO',lambda:equal(actual['preferred_load_address'],0x100000000))
        custody=json.loads((base/'retained-sample-input-custody.json').read_text())
        expected_image=next(row for row in custody['files'] if row['member']=='images/nanoc_c')
        check('real retained image hash equals independent custody',lambda:equal(actual['sha256'],expected_image['sha256']))
        with args.retained_metadata_out.open('x') as output:output.write(json.dumps({
            'artifact':15820990496,'archive_sha256':archive_sha,'image':actual,
            'synthetic_native_identity_inputs_only':True,'descriptive_raw_report_valid':False,
            'native_execution':False},indent=2)+'\n')
    print(json.dumps({'kind':'macho_metadata_source_data_controls','passed':len(results),
                      'native_execution':False,'controls':results},indent=2))


if __name__=='__main__':main()
