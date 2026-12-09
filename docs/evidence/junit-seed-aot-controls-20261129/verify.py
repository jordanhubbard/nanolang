#!/usr/bin/env python3
"""I verify retained observations without executing their programs."""
import hashlib
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parent
manifest = json.loads((root/'manifest.json').read_text())
archive = root/'observations.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest['archive_sha256']
with tarfile.open(archive, 'r:gz') as stream:
    members = stream.getmembers()
    assert all(member.isfile() for member in members)
    assert len({member.name for member in members}) == len(members)
    assert {member.name for member in members} == {row['path'] for row in manifest['files']}
    for row in manifest['files']:
        data = stream.extractfile(row['path']).read()
        assert len(data) == row['bytes']
        assert hashlib.sha256(data).hexdigest() == row['sha256']
assert manifest['qualification'] is False and manifest['whole_release'] is False
print('I verified all62 retained observations; I did not execute qualification.')
