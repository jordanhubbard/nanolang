"""I inspect source and synthetic object data without compiling or executing products."""
from pathlib import Path
import ast
import hashlib
import json
import struct
import subprocess
import sys
import yaml
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'scripts'))
import ci_combined_private_reads as reader
ast.parse((root/'scripts/ci_combined_private_reads.py').read_text())
raw=bytearray(320);raw[:6]=b'\x7fELF\x02\x01';struct.pack_into('<H',raw,18,62)
struct.pack_into('<Q',raw,40,128);struct.pack_into('<HHH',raw,58,64,3,2)
raw[64:68]=b'ABCD';names=b'\0.text\0.shstrtab\0';raw[68:68+len(names)]=names
struct.pack_into('<IIQQQQIIQQ',raw,192,1,1,6,0,64,4,0,0,1,0)
struct.pack_into('<IIQQQQIIQQ',raw,256,7,3,0,0,68,len(names),0,0,1,0)
assert reader.executable_code(bytes(raw),False).endswith(b'ABCD')
refused=[]
for name,body in [('empty',b''),('wrong-architecture',bytes(raw[:18]+b'\x00\x00'+raw[20:])),('truncated-section-table',bytes(raw[:64]))]:
    try:reader.executable_code(body,False)
    except Exception as exc:refused.append(dict(case=name,error=type(exc).__name__))
    else:raise AssertionError(name)
mach=bytearray(188);mach[:4]=bytes.fromhex('cffaedfe')
struct.pack_into('<I',mach,4,0x0100000c);struct.pack_into('<II',mach,16,1,152)
struct.pack_into('<II',mach,32,0x19,152);struct.pack_into('<I',mach,96,1)
position=104;mach[position:position+6]=b'__text';struct.pack_into('<QQI',mach,position+32,0,4,184)
struct.pack_into('<I',mach,position+64,0x80000400);mach[184:188]=b'ABCD'
assert reader.executable_code(bytes(mach),True).endswith(b'ABCD')
flow=yaml.load((root/'.github/workflows/combined-private-reads.yml').read_text(),Loader=yaml.BaseLoader)
assert len(flow['jobs']['names']['strategy']['matrix']['include'])==6
assert len([step for step in flow['jobs']['names']['steps'] if step.get('uses','').startswith('actions/checkout@')])==6
base=subprocess.check_output(['git','show',reader.BASE+':Makefile.gnu'],cwd=root)
assert (root/'Makefile.gnu').read_bytes().startswith(base+b'\n')
e=Path(__file__).parent
originals={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'tests').glob('test_*.c') if (e/'constituent-fixtures'/p.name).exists()}
assert len(originals)==4
for name,digest in originals.items():assert digest==hashlib.sha256((e/'constituent-fixtures'/Path(name).name).read_bytes()).hexdigest()
record=dict(terminal=True,data_only=True,native_compile_or_execution=False,controller_ast_parsed=True,workflow_yaml_parsed=True,six_profiles_preserved=True,baseline_make_prefix_identical=True,original_fixtures=originals,synthetic_elf_reader_checked=True,synthetic_macho_reader_checked=True,reader_refusals=refused,qualified=False,initial_control_refusal='I retained the x86-64 reader architecture guard; my local /usr/bin/true is ARM64 and was refused. Synthetic format controls then used the intended x86-64 ELF and ARM64 Mach-O headers.')
(e/'implementation-static-controls.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
