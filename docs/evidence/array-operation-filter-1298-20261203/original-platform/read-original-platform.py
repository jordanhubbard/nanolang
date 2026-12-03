"""I preserve every frozen original-platform reader assertion at my current source."""
import argparse, hashlib, json, subprocess
from pathlib import Path
PRODUCT='42237bb7d07f61c79949d6271f1eaaf72418d000'
RUN=47205039571
JOBS={'linux-cache':144606751341,'linux-bootstrap':144606751657,'darwin-cache':144606750926,'darwin-bootstrap':144606751712}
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
args.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
