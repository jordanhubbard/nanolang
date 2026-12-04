"""I retain every frozen body-reader assertion at my exact receiver identities."""
from pathlib import Path
import hashlib,subprocess,sys
REV = '4f9d3994785e5f86298211ba5fc2f0d6cd3e28fb'
SOURCE = 'docs/evidence/private-value-cpu-1298-20261203/read-body-packet.py'
SHA = '9bb563d29e5c6294cada8d3b9f6e475b9407f9ba1265591ef89d3c8e82ca2564'
REPLACEMENTS = {'08e38a2a83a6981ababd0f587c5d19676a07e0c6': '4712ae8e2e70f7f2b877f33cc417695f2e342f97', 'e6ec2c54e954291724d3b3641576690896760f48': '710239efc8486ca48a2ed3c0335dddf3dedce5af', '47181098539': '47255687757', '144520263650': '144782276722', '05d2f7c7cfc613bf2714421f4ac2f23aed50a14dafaccdfea17e1d83caa72880': '9eb27f27c13a3cf968229ee780fc286a81527d3946793c14b3bd62ef2db26622', 'private-value-cpu-': 'prebound-record-cpu-', 'ci_private_value_cpu.py': 'ci_prebound_record_cpu.py', '73685057': '73694814', '15761473180': '15791961309', '47171708592': '47238331254', '144486543324': '144723078375'}
COUNTS = {'08e38a2a83a6981ababd0f587c5d19676a07e0c6': 1, 'e6ec2c54e954291724d3b3641576690896760f48': 1, '47181098539': 1, '144520263650': 1, '05d2f7c7cfc613bf2714421f4ac2f23aed50a14dafaccdfea17e1d83caa72880': 1, 'private-value-cpu-': 1, 'ci_private_value_cpu.py': 2, '73685057': 1, '15761473180': 1, '47171708592': 1, '144486543324': 1}
assert '--repo' in sys.argv and '--out' in sys.argv
repo = Path(sys.argv[sys.argv.index('--repo') + 1])
out = Path(sys.argv[sys.argv.index('--out') + 1])
assert not out.exists(), 'I refuse an existing report.'
source = subprocess.check_output(['git','show',REV+':'+SOURCE],cwd=repo)
assert hashlib.sha256(source).hexdigest() == SHA
text = source.decode()
for before,after in REPLACEMENTS.items():
    assert text.count(before) == COUNTS[before]
    text = text.replace(before,after)
exec(compile(text,SOURCE,'exec'),{'__name__':'__main__'})
