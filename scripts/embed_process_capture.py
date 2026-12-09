#!/usr/bin/env python3
"""I embed the same process capture source in standalone native output."""
import argparse
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'src/runtime/process_capture_text.h'
OUTPUT = ROOT/'src/nanoisa/process_capture_source.h'
raw = SOURCE.read_bytes()
text = ('/* I generate this from process_capture_text.h; SHA256 '+hashlib.sha256(raw).hexdigest()+' */\n'
        'static const char nano_process_capture_text_source[] =\n'+
        ''.join(json.dumps(line)+'\n' for line in raw.decode().splitlines(keepends=True))+';\n')
parser = argparse.ArgumentParser()
parser.add_argument('--check', action='store_true')
args = parser.parse_args()
if args.check:
    if not OUTPUT.exists() or OUTPUT.read_text() != text:
        raise SystemExit('I require regeneration of my embedded process capture source.')
else:
    OUTPUT.write_text(text)
