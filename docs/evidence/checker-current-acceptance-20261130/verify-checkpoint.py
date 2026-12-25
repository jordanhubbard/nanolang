#!/usr/bin/env python3
"""I check checkpoint data integrity; I do not grant component acceptance."""
import gzip,hashlib,json,re
from pathlib import Path
if not __debug__:raise SystemExit('I refuse optimized Python verification.')
b=Path(__file__).resolve().parent
sha=lambda raw:hashlib.sha256(raw).hexdigest()
raw=(b/'checkpoint-manifest.json').read_bytes();assert sha(raw)=='74a855bd72c145d5c7ee185591930f9846c8b34a577e39ba44fe10e8a29cfe68'
m=json.loads(raw);assert m['component_acceptance_complete'] is False and m['whole_release'] is False
for row in m['files'].values():
 key=row['object'];assert re.fullmatch('[a-f0-9]{64}',key)
 packed=(b/'objects'/(key+'.gz')).read_bytes();assert sha(packed)==key and len(packed)==row['gzip_bytes']
 raw=gzip.decompress(packed);assert sha(raw)==row['sha256'] and len(raw)==row['bytes']
print('I verified checkpoint object integrity only; my original eight-target normal and two-unit sanitizer acceptance remain pending.')
