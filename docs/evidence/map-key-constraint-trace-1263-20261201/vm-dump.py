from pathlib import Path
import sys,json
Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/map-key-constraint-trace-1263-20261201/vm-link.json').write_text(json.dumps(sys.argv[1:],indent=2)+'\n')
