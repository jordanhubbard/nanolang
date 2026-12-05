"""I assemble a static package inventory; I grant no execution approval."""
import ast
import hashlib
import json
from pathlib import Path
import re

MAX_FILES=512
MAX_FILE=16*1024**2
MAX_TOTAL=128*1024**2
MAX_MANIFEST=1024**2
ROOTS=('main_git_context.py','native_controller.py','observer_run.py')
TRUSTED=('observer_bootstrap.py','observer_entry.py')
LOADERS=frozenset(('spec_from_file_location','load','_load','sibling'))
READS=frozenset(('open','read','read_bytes','read_text','readline','readlines','readinto',
    'snapshot','absolute_snapshot','verified_bytes','file','stat','lstat','fstat','statvfs',
    'fstatvfs','listdir','scandir','readlink','resolve','exists','is_file','is_dir','is_symlink',
    'access','read_descriptor','tool_snapshot','_initial_snapshot','lexists','iterdir','glob','rglob',
    'ZipFile','fdopen','read1','readinto1','peek','fopen','walk','fwalk','which','samefile','owner','group','is_mount','is_socket','is_fifo',
    'is_block_device','is_char_device','expanduser','absolute','read_pipe'))
DOMAINS=('bundle-code','bundle-data','loader-dispatch','external','trusted')
HELPERS={
    'controller_io.py':('_load','filename'),'exit_window.py':('load','filename'),
    'forced_sampler.py':('load','file'),'held_writer.py':('load','file'),
    'native_controller.py':('load','file'),'process_pump.py':('sibling','filename'),
    'product_controller.py':('load','filename'),'sample_report.py':('_load','filename')}
EXCLUSION_SITES_SHA='b937f59470eb9f27f31c2e9c169770b77b58e3272e05c3e02a12284700da976d'
CLASSIFICATION_SHA='08c89e9fc72c52d0ce4aae03f4f6faadb32e97d89525ecb86c5730fc4748ee18'
BOUNDARIES=('externally-trusted-entry-bootstrap-python-stdlib',
    'repo-root-selector-provider-guard-and-other-admitted-source',
    'SDK-tools-dependencies-and-host-files','provider-entry-inputs',
    'output-artifacts-and-live-private-Git-configuration',
    'unhooked-bundle-data-reads','native-import-binding',
    'normal-owner-closure-and-latched-interrupt-exit','whole-main-native-security-release')

PRIMITIVE_PREFIXES=('argparse.',
 'ast.',
 'contextlib.',
 'copy.',
 'errno.',
 'functools.',
 'hashlib.',
 'importlib.',
 'io.',
 'json.',
 'os.',
 'pathlib.',
 'platform.',
 're.',
 'select.',
 'selectors.',
 'shlex.',
 'shutil.',
 'signal.',
 'stat.',
 'struct.',
 'subprocess.',
 'sys.',
 'tempfile.',
 'threading.',
 'time.',
 'types.',
 'uuid.',
 'zipfile.',
 'glob.',
 'fcntl.',
 'mmap.',
 'Path(',
 'Path.')
PRIMITIVE_EXCLUSIONS={'Path': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
         'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'Path(__file__).with_name': 'I explicitly exclude this exact source-bound '
                             'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                             'filesystem calls and all native/ownership boundaries remain separate.',
 'Path(path).is_absolute': 'I explicitly exclude this exact source-bound '
                           'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                           'filesystem calls and all native/ownership boundaries remain separate.',
 'Path.cwd': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
             'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'argparse.ArgumentParser': 'I explicitly exclude this exact source-bound '
                            'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                            'filesystem calls and all native/ownership boundaries remain separate.',
 'ast.Module': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
               'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'ast.dump': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
             'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'ast.dump(functions[0],include_attributes=False).encode': 'I explicitly exclude this exact source-bound '
                                                           'standard-library/controller/host/write/lifecycle call from '
                                                           'primitive reads; nested filesystem calls and all '
                                                           'native/ownership boundaries remain separate.',
 'ast.get_source_segment': 'I explicitly exclude this exact source-bound '
                           'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                           'filesystem calls and all native/ownership boundaries remain separate.',
 'ast.get_source_segment(controller_source.decode(),functions[0]).encode': 'I explicitly exclude this exact '
                                                                           'source-bound '
                                                                           'standard-library/controller/host/write/lifecycle '
                                                                           'call from primitive reads; nested '
                                                                           'filesystem calls and all native/ownership '
                                                                           'boundaries remain separate.',
 'ast.iter_fields': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                    'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                    'separate.',
 'ast.literal_eval': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                     'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                     'separate.',
 'ast.parse': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
              'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'copy.deepcopy': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                  'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'copy.deepcopy(stream).written': 'I explicitly exclude this exact source-bound '
                                  'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                                  'filesystem calls and all native/ownership boundaries remain separate.',
 'functools.wraps': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                    'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                    'separate.',
 'hashlib.blake2b': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                    'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                    'separate.',
 "hashlib.blake2b(domain.encode('ascii')+b'\\0'+raw,key=self._key,digest_size=32).hexdigest": 'I explicitly exclude '
                                                                                              'this exact source-bound '
                                                                                              'standard-library/controller/host/write/lifecycle '
                                                                                              'call from primitive '
                                                                                              'reads; nested '
                                                                                              'filesystem calls and '
                                                                                              'all native/ownership '
                                                                                              'boundaries remain '
                                                                                              'separate.',
 'hashlib.file_digest': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                        'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                        'separate.',
 "hashlib.file_digest(stream,'sha256').hexdigest": 'I explicitly exclude this exact source-bound '
                                                   'standard-library/controller/host/write/lifecycle call from '
                                                   'primitive reads; nested filesystem calls and all native/ownership '
                                                   'boundaries remain separate.',
 'hashlib.sha256': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                   'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'hashlib.sha256((BASE/filename).read_bytes()).hexdigest': 'I explicitly exclude this exact source-bound '
                                                           'standard-library/controller/host/write/lifecycle call from '
                                                           'primitive reads; nested filesystem calls and all '
                                                           'native/ownership boundaries remain separate.',
 'hashlib.sha256(ast.dump(functions[0],include_attributes=False).encode()).hexdigest': 'I explicitly exclude this '
                                                                                       'exact source-bound '
                                                                                       'standard-library/controller/host/write/lifecycle '
                                                                                       'call from primitive reads; '
                                                                                       'nested filesystem calls and '
                                                                                       'all native/ownership '
                                                                                       'boundaries remain separate.',
 'hashlib.sha256(ast.get_source_segment(controller_source.decode(),functions[0]).encode()).hexdigest': 'I explicitly '
                                                                                                       'exclude this '
                                                                                                       'exact '
                                                                                                       'source-bound '
                                                                                                       'standard-library/controller/host/write/lifecycle '
                                                                                                       'call from '
                                                                                                       'primitive '
                                                                                                       'reads; nested '
                                                                                                       'filesystem '
                                                                                                       'calls and all '
                                                                                                       'native/ownership '
                                                                                                       'boundaries '
                                                                                                       'remain '
                                                                                                       'separate.',
 'hashlib.sha256(body).hexdigest': 'I explicitly exclude this exact source-bound '
                                   'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                                   'filesystem calls and all native/ownership boundaries remain separate.',
 'hashlib.sha256(controller_source).hexdigest': 'I explicitly exclude this exact source-bound '
                                                'standard-library/controller/host/write/lifecycle call from primitive '
                                                'reads; nested filesystem calls and all native/ownership boundaries '
                                                'remain separate.',
 'hashlib.sha256(generated).hexdigest': 'I explicitly exclude this exact source-bound '
                                        'standard-library/controller/host/write/lifecycle call from primitive reads; '
                                        'nested filesystem calls and all native/ownership boundaries remain separate.',
 'hashlib.sha256(guard_source).hexdigest': 'I explicitly exclude this exact source-bound '
                                           'standard-library/controller/host/write/lifecycle call from primitive '
                                           'reads; nested filesystem calls and all native/ownership boundaries remain '
                                           'separate.',
 "hashlib.sha256(json.dumps(env,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest": 'I '
                                                                                                             'explicitly '
                                                                                                             'exclude '
                                                                                                             'this '
                                                                                                             'exact '
                                                                                                             'source-bound '
                                                                                                             'standard-library/controller/host/write/lifecycle '
                                                                                                             'call '
                                                                                                             'from '
                                                                                                             'primitive '
                                                                                                             'reads; '
                                                                                                             'nested '
                                                                                                             'filesystem '
                                                                                                             'calls '
                                                                                                             'and all '
                                                                                                             'native/ownership '
                                                                                                             'boundaries '
                                                                                                             'remain '
                                                                                                             'separate.',
 "hashlib.sha256(json.dumps(environment,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest": 'I '
                                                                                                                     'explicitly '
                                                                                                                     'exclude '
                                                                                                                     'this '
                                                                                                                     'exact '
                                                                                                                     'source-bound '
                                                                                                                     'standard-library/controller/host/write/lifecycle '
                                                                                                                     'call '
                                                                                                                     'from '
                                                                                                                     'primitive '
                                                                                                                     'reads; '
                                                                                                                     'nested '
                                                                                                                     'filesystem '
                                                                                                                     'calls '
                                                                                                                     'and '
                                                                                                                     'all '
                                                                                                                     'native/ownership '
                                                                                                                     'boundaries '
                                                                                                                     'remain '
                                                                                                                     'separate.',
 'hashlib.sha256(line_bytes).hexdigest': 'I explicitly exclude this exact source-bound '
                                         'standard-library/controller/host/write/lifecycle call from primitive reads; '
                                         'nested filesystem calls and all native/ownership boundaries remain separate.',
 'hashlib.sha256(payload).hexdigest': 'I explicitly exclude this exact source-bound '
                                      'standard-library/controller/host/write/lifecycle call from primitive reads; '
                                      'nested filesystem calls and all native/ownership boundaries remain separate.',
 'hashlib.sha256(prefix).hexdigest': 'I explicitly exclude this exact source-bound '
                                     'standard-library/controller/host/write/lifecycle call from primitive reads; '
                                     'nested filesystem calls and all native/ownership boundaries remain separate.',
 'hashlib.sha256(raw).hexdigest': 'I explicitly exclude this exact source-bound '
                                  'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                                  'filesystem calls and all native/ownership boundaries remain separate.',
 'hashlib.sha256(self.raw).hexdigest': 'I explicitly exclude this exact source-bound '
                                       'standard-library/controller/host/write/lifecycle call from primitive reads; '
                                       'nested filesystem calls and all native/ownership boundaries remain separate.',
 'hashlib.sha256(self.tree).hexdigest': 'I explicitly exclude this exact source-bound '
                                        'standard-library/controller/host/write/lifecycle call from primitive reads; '
                                        'nested filesystem calls and all native/ownership boundaries remain separate.',
 'importlib.machinery.ModuleSpec': 'I explicitly exclude this exact source-bound '
                                   'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                                   'filesystem calls and all native/ownership boundaries remain separate.',
 'importlib.util.module_from_spec': 'I explicitly exclude this exact source-bound '
                                    'standard-library/controller/host/write/lifecycle call from primitive reads; '
                                    'nested filesystem calls and all native/ownership boundaries remain separate.',
 'io.OwnedFixture': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                    'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                    'separate.',
 'io.capture.CaptureIncompleteError': 'I explicitly exclude this exact source-bound '
                                      'standard-library/controller/host/write/lifecycle call from primitive reads; '
                                      'nested filesystem calls and all native/ownership boundaries remain separate.',
 'io.capture.now_ns': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                      'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                      'separate.',
 'io.check_owner_manifest': 'I explicitly exclude this exact source-bound '
                            'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                            'filesystem calls and all native/ownership boundaries remain separate.',
 'io.collect_query': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                     'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                     'separate.',
 'io.collect_query_after_refusal': 'I explicitly exclude this exact source-bound '
                                   'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                                   'filesystem calls and all native/ownership boundaries remain separate.',
 'io.healthy': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
               'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'io.integer': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
               'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'io.protocol.checks.bind_alarm_lifecycle': 'I explicitly exclude this exact source-bound '
                                            'standard-library/controller/host/write/lifecycle call from primitive '
                                            'reads; nested filesystem calls and all native/ownership boundaries remain '
                                            'separate.',
 'io.protocol.checks.bind_negative_lifecycle': 'I explicitly exclude this exact source-bound '
                                               'standard-library/controller/host/write/lifecycle call from primitive '
                                               'reads; nested filesystem calls and all native/ownership boundaries '
                                               'remain separate.',
 'io.require': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
               'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'io.wait_for': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'io.write_pipe': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                  'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'json.dumps': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
               'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 "json.dumps(env,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode": 'I explicitly exclude this exact '
                                                                                 'source-bound '
                                                                                 'standard-library/controller/host/write/lifecycle '
                                                                                 'call from primitive reads; nested '
                                                                                 'filesystem calls and all '
                                                                                 'native/ownership boundaries remain '
                                                                                 'separate.',
 "json.dumps(environment,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode": 'I explicitly exclude this '
                                                                                         'exact source-bound '
                                                                                         'standard-library/controller/host/write/lifecycle '
                                                                                         'call from primitive reads; '
                                                                                         'nested filesystem calls and '
                                                                                         'all native/ownership '
                                                                                         'boundaries remain separate.',
 "json.dumps(environment,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode": 'I explicitly '
                                                                                                         'exclude this '
                                                                                                         'exact '
                                                                                                         'source-bound '
                                                                                                         'standard-library/controller/host/write/lifecycle '
                                                                                                         'call from '
                                                                                                         'primitive '
                                                                                                         'reads; '
                                                                                                         'nested '
                                                                                                         'filesystem '
                                                                                                         'calls and '
                                                                                                         'all '
                                                                                                         'native/ownership '
                                                                                                         'boundaries '
                                                                                                         'remain '
                                                                                                         'separate.',
 "json.dumps(value(node),ensure_ascii=True,separators=(',',':')).encode": 'I explicitly exclude this exact '
                                                                          'source-bound '
                                                                          'standard-library/controller/host/write/lifecycle '
                                                                          'call from primitive reads; nested '
                                                                          'filesystem calls and all native/ownership '
                                                                          'boundaries remain separate.',
 "json.dumps(value,sort_keys=True,ensure_ascii=True,separators=(',',':')).encode": 'I explicitly exclude this exact '
                                                                                   'source-bound '
                                                                                   'standard-library/controller/host/write/lifecycle '
                                                                                   'call from primitive reads; nested '
                                                                                   'filesystem calls and all '
                                                                                   'native/ownership boundaries remain '
                                                                                   'separate.',
 'json.loads': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
               'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os._exit': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
             'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.close': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
             'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.dup': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
           'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.environ.get': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                   'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.fchmod': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
              'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.fsdecode': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.fsencode': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.fsencode(path.resolve(strict=True)).hex': 'I explicitly exclude this exact source-bound '
                                               'standard-library/controller/host/write/lifecycle call from primitive '
                                               'reads; nested filesystem calls and all native/ownership boundaries '
                                               'remain separate.',
 'os.fspath': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
              'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.fsync': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
             'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.geteuid': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
               'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.getpid': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
              'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.link': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
            'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.mkdir': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
             'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.path.isabs': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                  'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.path.normpath': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                     'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                     'separate.',
 'os.rmdir': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
             'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.set_blocking': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                    'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                    'separate.',
 'os.unlink': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
              'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.urandom': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
               'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'os.urandom(16).hex': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                       'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                       'separate.',
 'os.write': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
             'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'platform.mac_ver': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                     'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                     'separate.',
 'platform.machine': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                     'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                     'separate.',
 'platform.release': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                     'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                     'separate.',
 'platform.system': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                    'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                    'separate.',
 'platform.version': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                     'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                     'separate.',
 're.compile': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
               'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 're.fullmatch': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                 'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'select.kevent': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                  'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'select.kqueue': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                  'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'selectors.DefaultSelector': 'I explicitly exclude this exact source-bound '
                              'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                              'filesystem calls and all native/ownership boundaries remain separate.',
 'shlex.shlex': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'signal.getsignal': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                     'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                     'separate.',
 'signal.pthread_sigmask': 'I explicitly exclude this exact source-bound '
                           'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                           'filesystem calls and all native/ownership boundaries remain separate.',
 'signal.signal': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                  'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'signal.valid_signals': 'I explicitly exclude this exact source-bound '
                         'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                         'filesystem calls and all native/ownership boundaries remain separate.',
 'stat.S_IMODE': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                 'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'stat.S_ISDIR': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                 'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'stat.S_ISREG': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                 'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'struct.unpack_from': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                       'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                       'separate.',
 'subprocess.Popen': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                     'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                     'separate.',
 'subprocess.check_output': 'I explicitly exclude this exact source-bound '
                            'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                            'filesystem calls and all native/ownership boundaries remain separate.',
 'sys._current_frames': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                        'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                        'separate.',
 'sys.exc_info': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call '
                 'from primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.',
 'sys.version.split': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                      'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                      'separate.',
 'tempfile.NamedTemporaryFile': 'I explicitly exclude this exact source-bound '
                                'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                                'filesystem calls and all native/ownership boundaries remain separate.',
 'threading.active_count': 'I explicitly exclude this exact source-bound '
                           'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                           'filesystem calls and all native/ownership boundaries remain separate.',
 'threading.current_thread': 'I explicitly exclude this exact source-bound '
                             'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                             'filesystem calls and all native/ownership boundaries remain separate.',
 'threading.main_thread': 'I explicitly exclude this exact source-bound '
                          'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                          'filesystem calls and all native/ownership boundaries remain separate.',
 'time.clock_gettime_ns': 'I explicitly exclude this exact source-bound '
                          'standard-library/controller/host/write/lifecycle call from primitive reads; nested '
                          'filesystem calls and all native/ownership boundaries remain separate.',
 'types.ModuleType': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle '
                     'call from primitive reads; nested filesystem calls and all native/ownership boundaries remain '
                     'separate.',
 'uuid.UUID': 'I explicitly exclude this exact source-bound standard-library/controller/host/write/lifecycle call from '
              'primitive reads; nested filesystem calls and all native/ownership boundaries remain separate.'}


class InventoryRefusal(ValueError):pass


def need(value):
    if not value:raise InventoryRefusal('I refuse my static package inventory.')


def sha(raw):return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value,sort_keys=True,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()


def unique(pairs):
    result={}
    for key,value in pairs:
        need(key not in result);result[key]=value
    return result


def name(value):
    need(type(value) is str and re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}',value) is not None)


def ast_sha(node):
    def value(item):
        if isinstance(item,ast.AST):return [type(item).__name__,[[key,value(child)] for key,child in ast.iter_fields(item) if child is not None]]
        if isinstance(item,list):return [value(child) for child in item]
        if type(item) is bytes:return ['bytes_hex',item.hex()]
        if type(item) is float:return ['float_hex',item.hex()]
        if type(item) is complex:return ['complex_hex',item.real.hex(),item.imag.hex()]
        if item is Ellipsis:return ['ellipsis']
        return item
    return sha(json.dumps(value(node),ensure_ascii=True,separators=(',',':')).encode())


def primitive(node):
    while isinstance(node,(ast.Attribute,ast.Call)):node=node.value if isinstance(node,ast.Attribute) else node.func
    return isinstance(node,ast.Name) and (node.id=='Path' or node.id+'.' in PRIMITIVE_PREFIXES)


def imports(tree):
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):need(all(row.asname is None for row in node.names))
        elif isinstance(node,ast.ImportFrom):
            need(node.level==0 and node.module=='pathlib' and len(node.names)==1 and node.names[0].name=='Path' and node.names[0].asname is None)


def exclusions(filename,raw):
    tree=ast.parse(raw,filename=filename);imports(tree);rows=[]
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call):continue
        method=node.func.id if isinstance(node.func,ast.Name) else node.func.attr if isinstance(node.func,ast.Attribute) else None
        if method in LOADERS|READS or not primitive(node.func):continue
        expression=ast.get_source_segment(raw.decode(),node.func);need(expression in PRIMITIVE_EXCLUSIONS)
        rows.append(dict(file=filename,line=node.lineno,column=node.col_offset,ast_sha256=ast_sha(node),expression=expression))
    return sorted(rows,key=lambda row:(row['line'],row['column']))


def sites(filename,raw):
    """I enumerate a fixed syntax; dynamic loader arguments refuse."""
    rows=[];tree=ast.parse(raw,filename=filename);imports(tree)
    helper=HELPERS.get(filename)
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call):continue
        method=node.func.id if isinstance(node.func,ast.Name) else node.func.attr if isinstance(node.func,ast.Attribute) else None
        if method not in LOADERS|READS:
            expression=ast.get_source_segment(raw.decode(),node.func)
            if primitive(node.func):need(expression in PRIMITIVE_EXCLUSIONS)
            continue
        literals=sorted({child.value for child in ast.walk(node) if isinstance(child,ast.Constant) and type(child.value) is str})
        targets=[];dispatch=None
        if method in LOADERS:
            if method=='spec_from_file_location':
                need(len(node.args)>=2);path=node.args[1]
                leaf=path.right if isinstance(path,ast.BinOp) and isinstance(path.op,ast.Div) else path.args[0] if isinstance(path,ast.Call) and isinstance(path.func,ast.Attribute) and path.func.attr=='with_name' and len(path.args)==1 else None
                if isinstance(leaf,ast.Constant) and type(leaf.value) is str:targets=[leaf.value]
                else:
                    need(helper is not None and isinstance(leaf,ast.Name) and leaf.id==helper[1])
                    definitions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==helper[0]]
                    need(len(definitions)==1 and any(n is node for n in ast.walk(definitions[0])))
                    need([n.arg for n in definitions[0].args.args]==['name',helper[1]])
                    dispatch=filename+'::'+helper[0]
            else:
                if filename=='observer_bootstrap.py' and isinstance(node.func,ast.Attribute) and method=='load' and len(node.args)==1:
                    targets=['native_controller.py']
                else:
                    need(len(node.args)==2 and not node.keywords and isinstance(node.args[1],ast.Constant) and type(node.args[1].value) is str)
                    targets=[node.args[1].value]
                    if helper is not None and isinstance(node.func,ast.Name) and method==helper[0]:dispatch=filename+'::'+helper[0]
                    elif filename=='controller_owner.py' and isinstance(node.func,ast.Attribute) and method=='_load':
                        need(isinstance(node.func.value,ast.Name) and node.func.value.id=='io');dispatch='controller_io.py::_load'
                for target in targets:name(target);need(target.endswith('.py'))
        rows.append(dict(file=filename,line=node.lineno,column=node.col_offset,method=method,
            literals=literals,targets=targets,dispatch=dispatch,ast_sha256=ast_sha(node)))
    return sorted(rows,key=lambda row:(row['line'],row['column']))


def dispatches(actual):
    result=[]
    for filename,(helper,parameter) in sorted(HELPERS.items()):
        key=filename+'::'+helper
        definitions=[row for row in actual if row['dispatch']==key and not row['targets']]
        callers=[row for row in actual if row['dispatch']==key and row['targets']]
        need(len(definitions)==1 and callers)
        result.append(dict(helper=key,parameter=parameter,site=[definitions[0]['file'],definitions[0]['line'],definitions[0]['column']],
            callers=[[row['file'],row['line'],row['column'],row['targets'][0]] for row in callers]))
    return result


def build(policy,bodies):
    """I accept exact bytes only; I perform no IO, import or native operation."""
    need(type(policy) is dict and set(policy)=={'schema','files','sites','boundaries','dispatches','primitive_exclusions','excluded_sites'})
    need(type(policy['schema']) is int and policy['schema']==1)
    need(policy['primitive_exclusions']==PRIMITIVE_EXCLUSIONS)
    entries=policy['files'];need(type(entries) is dict and 1<=len(entries)<=MAX_FILES)
    need(type(bodies) is dict and set(bodies)==set(entries))
    need(type(policy['boundaries']) is list and len(policy['boundaries'])==len(BOUNDARIES))
    for row,key in zip(policy['boundaries'],BOUNDARIES):
        need(type(row) is dict and set(row)=={'name','closed'} and type(row['name']) is str and row['name']==key and row['closed'] is False)
    code=[];trusted=[];manifest={};total=0
    for key,row in sorted(entries.items()):
        name(key);need(type(row) is dict and set(row)=={'role','bytes','sha256','reason'})
        need(type(row['reason']) is str and 0<len(row['reason'])<=512)
        need(type(row['role']) is str and row['role'] in ('code','data','trusted-data'))
        need(type(row['bytes']) is int and 0<row['bytes']<=MAX_FILE)
        need(type(row['sha256']) is str and re.fullmatch('[0-9a-f]{64}',row['sha256']) is not None)
        raw=bodies[key];need(type(raw) is bytes and len(raw)==row['bytes'] and sha(raw)==row['sha256'])
        total+=len(raw);need(total<=MAX_TOTAL)
        if row['role']=='code':need(key.endswith('.py'));code.append(key)
        if row['role']=='trusted-data':trusted.append(key)
        manifest[key]=dict(bytes=len(raw),sha256=sha(raw))
    need(tuple(trusted)==TRUSTED and set(ROOTS)<=set(code))
    excluded=[row for key in sorted([*code,*trusted]) for row in exclusions(key,bodies[key])]
    need(encode(policy['excluded_sites'])==encode(excluded) and sha(encode(excluded))==EXCLUSION_SITES_SHA)
    actual=[row for key in sorted([*code,*trusted]) for row in sites(key,bodies[key])]
    classified=policy['sites'];need(type(classified) is list and len(classified)==len(actual))
    need(encode(policy['dispatches'])==encode(dispatches(actual)))
    classification=[[row['file'],row['line'],row['column'],row['domain'],row['boundary']] for row in classified]
    need(sha(encode(classification))==CLASSIFICATION_SHA)
    graph={key:set() for key in code}
    for row,expected in zip(classified,actual):
        need(type(row) is dict and set(row)==set(expected)|{'domain','note','boundary'})
        need(type(row['domain']) is str and row['domain'] in DOMAINS)
        need(type(row['note']) is str and 0<len(row['note'])<=512)
        need(type(row['boundary']) is str and row['boundary'] in BOUNDARIES)
        if row['file'] in TRUSTED:need(row['domain']=='trusted' and row['boundary']==BOUNDARIES[0])
        # I compare encoded data to reject bool/int aliases and other JSON type drift.
        need(encode({key:row[key] for key in expected})==encode(expected))
        if row['method'] in LOADERS:
            if row['file'] not in TRUSTED:need(row['domain']==('bundle-code' if row['targets'] else 'loader-dispatch') and row['boundary']==BOUNDARIES[6])
            need(set(row['targets'])<=set(code))
            if row['file'] in graph:graph[row['file']].update(row['targets'])
        elif row['file'] not in TRUSTED:
            need(row['domain'] in ('bundle-data','external'))
            if row['domain']=='bundle-data':need(row['boundary']==BOUNDARIES[5])
    reached=set(ROOTS);pending=list(ROOTS)
    while pending:
        for child in graph[pending.pop()]-reached:reached.add(child);pending.append(child)
    need(reached==set(code))
    raw=encode(dict(schema=1,entry='native_controller.py',python_files=code,files=manifest))
    need(len(raw)<=MAX_MANIFEST)
    report=dict(kind='static_package_inventory_only',files=len(manifest),code_roles=len(code),
        trusted_data=list(TRUSTED),total_bytes=total,classified_call_sites=len(actual),
        ast_call_grammar=sorted(LOADERS|READS),loader_dispatches=policy['dispatches'],literal_loader_arguments_only=True,
        excluded_primitives=policy['primitive_exclusions'],excluded_call_sites=len(excluded),
        method_name_overapproximation=True,
        manifest_bytes=len(raw),manifest_sha256=sha(raw),
        boundaries=policy['boundaries'],complete_dynamic_read_closure_established=False,
        whole_main_approved=False,native_execution=False,release_accepted=False)
    return raw,report


def main():
    base=Path(__file__).resolve().parent
    policy=json.loads((base/'bundle-closure-policy.json').read_bytes(),object_pairs_hook=unique)
    # I read only explicitly admitted flat names, even when a policy is malformed.
    need(type(policy) is dict and type(policy.get('files')) is dict and len(policy['files'])<=MAX_FILES)
    bodies={}
    for key in policy['files']:
        name(key);path=base/key;need(not path.is_symlink() and path.is_file())
        with path.open('rb') as stream:raw=stream.read(MAX_FILE+1)
        need(0<len(raw)<=MAX_FILE);bodies[key]=raw
    raw,report=build(policy,bodies)
    (base/'static-package-manifest.json').write_bytes(raw)
    (base/'static-package-report.json').write_bytes(encode(report))


if __name__=='__main__':main()
