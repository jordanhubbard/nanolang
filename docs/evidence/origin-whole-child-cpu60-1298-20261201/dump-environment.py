import os,json
from pathlib import Path
Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/origin-whole-child-cpu60-1298-20261201/make-environment.json').write_text(json.dumps(dict(os.environ),indent=2)+"\n")
