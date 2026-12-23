import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

root = Path(sys.argv[1])
seen = set()
started = {}
while True:
    for label in ("historical", "host-closure", "field-lookup"):
        for log in (root / label / "obj/bootstrap-nanoisa").glob("run-*/02-stage1.log"):
            start = started.setdefault(log, time.monotonic())
            for index, line in enumerate(log.read_text(errors="replace").splitlines()):
                if (log, index) in seen:
                    continue
                seen.add((log, index))
                if line.startswith("[") or "checking passed" in line or "cannot lower" in line:
                    item = {
                        "utc": datetime.now(timezone.utc).isoformat(),
                        "seconds_since_log_appeared": round(time.monotonic() - start, 3),
                        "marker": line,
                    }
                    with (root / "evidence" / label / "phases.jsonl").open("a") as stream:
                        print(json.dumps(item), file=stream)
    time.sleep(0.5)
