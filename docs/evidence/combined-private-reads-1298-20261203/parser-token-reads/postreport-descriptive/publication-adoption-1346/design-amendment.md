# My complete synthetic-path census and exit priority

I preserve the actual revised design approval and adopt its low findings before runtime authoring. This amendment supersedes the undercounted path allowance in plan-v2 correction1. Source reading finds THREE import-time resolve sites, not one: held_writer.py:9, detached_identity.py:6, sample_status.py:8. I do not run a discovery target and then widen the guard. My exact allowed lstat path set is the fixed root /__nanolang_trusted_reader_1346__, its readers child, and exactly readers/{held_writer.py,detached_identity.py,sample_status.py}. readlink, '/', all other synthetic source filenames and any other path remain forbidden. All three source sites use Path(__file__).resolve().parent and the exact lexical parent must stay fixed. os.lstat of the root must produce exact ENOENT before any snapshot executes and after cleanup. This finite absence observation admits no namespace reservation or race-free host claim. Each mode records observed allowed probes and refuses any extra path; no probe is silently widened.

I preload all stdlib dependencies at wrapper-module import time (including unittest.mock, dataclasses, bisect, functools, collections, copy, re, json, hashlib, math, pathlib, importlib.util, types, stat, os, sys and _thread) before its API is monitored. That wrapper import/Python/stdlib startup remains externally trusted and outside API no-byte-IO qualification. I require exact four-mode API probe records and graph records, with kernel/result timing excluded only where explicitly variable.

| Primary | Teardown | Public outcome | Terminal broken latch |
| --- | --- | --- | --- |
| success | clean | return immutable reader Result | no |
| exact reader DocumentRefusal | clean | stable wrapper DocumentRefusal | no |
| other ordinary Exception | clean | stable EntryRefusal | no |
| non-Exception BaseException | clean | same primary object | no |
| success or ordinary Exception | ordinary cleanup failure/foreign alias/factory/root occupied | EntryRefusal, discard result | yes |
| success or ordinary Exception | non-Exception teardown BaseException | same teardown object | yes |
| non-Exception primary | any cleanup failure including teardown BaseException | same primary object | yes |

Cleanup continues best-effort over the bounded10owned aliases after a teardown error; it never retries an alias delete or restores a foreign factory. It retains the first teardown BaseException object without formatting and still clears its OWN active token. Pre-entry root occupation refuses with EntryRefusal without setting a token or deleting foreign aliases; a root that becomes occupied only at post-cleanup latches broken and returns no result. A changed original factory (whether foreign or an interrupted own mock.patch restoration) latches broken. Tests inject a non-Exception teardown failure with an ordinary primary and a post-cleanup-only occupied root, checking this exact table and subsequent refusal before any API IO. All previous source, review, test-phase and scope requirements remain.
