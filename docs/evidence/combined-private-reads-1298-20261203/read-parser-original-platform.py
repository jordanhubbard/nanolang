"""I preserve every frozen original-platform reader assertion at my current source."""
import argparse, hashlib, json, subprocess
from pathlib import Path
PRODUCT='0f6dd5c800aae08255eb2723ff558d79ebb0ed82'
RUN=47286700403
JOBS={'linux-cache':144884987014,'linux-bootstrap':144884986560,'darwin-cache':144884986956,'darwin-bootstrap':144884986932}
parser=argparse.ArgumentParser()
parser.add_argument('--cohort',required=True,choices=JOBS)
for name in ['archive','metadata','job','repo','out']:parser.add_argument('--'+name,type=Path,required=True)
args=parser.parse_args()
path='docs/evidence/packed-record-copy-1298-20261203/read-original-platform.py'
source=subprocess.check_output(['git','show','af4c62e10e2559c49494c393586d046fce39ca8d:'+path],cwd=args.repo)
assert hashlib.sha256(source).hexdigest()=='daa881d001b02298ffe04b10cccd0e086937c43eb90ffa8a5bb057a2a7dd3fc8'
scope={'__name__':'frozen_platform_reader'}
exec(compile(source,path,'exec'),scope)
scope['HEAD']=PRODUCT;scope['RUN']=RUN
scope['PROFILES']={name:(*row[:2],JOBS[name],*row[3:]) for name,row in scope['PROFILES'].items()}
report=scope['read'](args)
report.update(platform_reader_revision='af4c62e10e2559c49494c393586d046fce39ca8d',platform_reader_path=path,platform_reader_sha256=hashlib.sha256(source).hexdigest())
with args.out.open('x') as output:output.write(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
