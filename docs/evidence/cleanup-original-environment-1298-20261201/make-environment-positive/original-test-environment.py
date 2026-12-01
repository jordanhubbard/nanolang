import json, os
print(json.dumps({name: os.environ.get(name) for name in ("NANO_BUILD_CACHE", "LDFLAGS", "CC")}))
