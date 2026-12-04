"""I preserve my frozen census reader at explicit receiver identities."""
from pathlib import Path
import hashlib,subprocess,sys
REV = '82976a15ef0a19a47aa6b67f7c7a86c0a4f92217'
SOURCE = 'docs/evidence/current-copy-census-1298-20261203/read-census.py'
SHA = 'ce45b12818d2e5d3bde5aae439477c415202ad8a73edcc0137415e6646d70a17'
REPLACEMENTS = {'af4c62e10e2559c49494c393586d046fce39ca8d': '4712ae8e2e70f7f2b877f33cc417695f2e342f97', 'ci_run_current_copy_census.py': 'ci_run_prebound_copy_census.py', 'ci_current_copy_census.py': 'ci_prebound_copy_census.py', "f'current-copy-census-{os_name}-{PRODUCT}-{args.observer}'": "f'prebound-copy-census-{os_name}-{PRODUCT}-{args.observer}'"}
COUNTS = {'af4c62e10e2559c49494c393586d046fce39ca8d': 1, 'ci_run_current_copy_census.py': 1, 'ci_current_copy_census.py': 3, "f'current-copy-census-{os_name}-{PRODUCT}-{args.observer}'": 1}
BINDINGS = {'--observer': '854ea46be2c6e2e10de2de39110d9d7e555f15f2', '--run': '47258682614', '--job-id': '144792409925', '--platform': 'darwin', '--product': '4712ae8e2e70f7f2b877f33cc417695f2e342f97'}
assert '--repo' in sys.argv and '--out' in sys.argv
repo = Path(sys.argv[sys.argv.index('--repo') + 1])
out = Path(sys.argv[sys.argv.index('--out') + 1])
assert not out.exists(), 'I refuse an existing report.'
for flag,value in BINDINGS.items():
    assert sys.argv.count(flag) == 1 and sys.argv[sys.argv.index(flag) + 1] == value, 'I require my exact receiver census identity: ' + flag
raw = subprocess.check_output(['git','show',REV+':'+SOURCE],cwd=repo)
assert hashlib.sha256(raw).hexdigest() == SHA
text = raw.decode()
for before,after in REPLACEMENTS.items():
    assert text.count(before) == COUNTS[before]
    text = text.replace(before,after)
exec(compile(text,SOURCE,'exec'),{'__name__':'__main__'})
