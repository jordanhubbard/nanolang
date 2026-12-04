"""I retain every frozen body-reader assertion at my exact combined identities."""
from pathlib import Path
import hashlib,subprocess,sys
REV = '4f9d3994785e5f86298211ba5fc2f0d6cd3e28fb'
SOURCE = 'docs/evidence/private-value-cpu-1298-20261203/read-body-packet.py'
SHA = '9bb563d29e5c6294cada8d3b9f6e475b9407f9ba1265591ef89d3c8e82ca2564'
REPLACEMENTS = {'08e38a2a83a6981ababd0f587c5d19676a07e0c6': '6da08eace402a19ebac72a3ea5d5fe3260b1d6a4', 'e6ec2c54e954291724d3b3641576690896760f48': '6dc3532691a26c2277db92b64146c5bf92b6548a', '47181098539': '47277107648', '144520263650': '144853424226', '05d2f7c7cfc613bf2714421f4ac2f23aed50a14dafaccdfea17e1d83caa72880': 'c4f30c07fc3bc93658d0d14c5bb5441529e602137e8b9dc89cd07f620427fc09', 'private-value-cpu-': 'combined-private-cpu-', 'ci_private_value_cpu.py': 'ci_combined_private_cpu.py', '73685057': '73698936', '15761473180': '15812373275', '47171708592': '47270684471', '144486543324': '144832280349'}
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
