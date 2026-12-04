"""I count old raw frame facts independently of the report reader."""
import hashlib
import json
from pathlib import Path
import re

base=Path(__file__).resolve().parent
custody=json.loads((base/'retained-sample-input-custody.json').read_text())
entry=next(row for row in custody['files'] if row['member']=='dispatch-start.sample.txt')
raw=Path(entry['path']).read_bytes()
digest=hashlib.sha256(raw).hexdigest()
if digest!=entry['sha256'] or digest!='bde7a1599d1cfdc6feec239597756f6f2bd8322b394f6ea583013e90792c5004':
    raise RuntimeError('I refuse a changed raw report.')
lines=raw.decode('utf-8').split('\n')
begin=lines.index('Call graph:')
end=lines.index('Total number in stack (recursive counted multiple, when >=5):')
frame_count=complete=descendants=0
elided_indices=[];opaque_depths=[];examples=[]
for line in lines[begin+1:end]:
    if not line.strip() or re.match(r'^ *[0-9]+ Thread_',line):continue
    if '  (in ' not in line or not line.endswith(']'):raise RuntimeError('I refuse unexpected raw frame syntax.')
    depth=len(re.match(r'^[ +!:|]*',line).group())
    opaque_depths=[value for value in opaque_depths if value<depth]
    image=line.split('  (in ',1)[1].split(')',1)[0]
    address_text=line.rsplit('[',1)[1][:-1]
    if image=='nanoc_c' and opaque_depths:descendants+=1
    if address_text.endswith(',...'):
        elided_indices.append(frame_count)
        if image=='nanoc_c':opaque_depths.append(depth)
        examples.append(address_text)
    elif ',' in address_text:
        complete+=1;examples.append(address_text)
    frame_count+=1
print(json.dumps({'kind':'independent_raw_frame_scan','report_sha256':digest,
    'frame_rows':frame_count,'complete_multi_pc_rows':complete,'elided_row_indices':elided_indices,
    'program_descendants_of_elided_rows':descendants,'raw_pc_list_examples':examples,
    'imports_sample_report':False,'descriptive_raw_report_valid':False,'native_execution':False},indent=2))
