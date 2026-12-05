"""I check a static source package; I execute no observer, loader or native code."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import types
import sys

BASE=Path(__file__).resolve().parent
CHECKS=[]
CODE=tuple(sorted(('controller_io controller_owner death_sampler detached_identity exit_notice exit_window '
    'fixture_checks fixture_protocol forced_sampler guard_commands held_writer identity macho_image '
    'native_admission native_controller observer_file phase_window process_pump product_controller '
    'provider_binding publication sample_report sample_status sampler_custody verify-exit-origin-binding '
    'main_git_context observer_run helper_dependencies helper_build_argv helper_command_deadline helper_capture_policy').split()))
CODE=tuple(name+'.py' for name in CODE)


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

CLASSIFICATION_GROUPS={'bundle-code|native-import-binding': [('controller_io.py', 25, 11),
                                       ('controller_io.py', 26, 10),
                                       ('controller_owner.py', 21, 5),
                                       ('controller_owner.py', 24, 12),
                                       ('death_sampler.py', 10, 6),
                                       ('death_sampler.py', 13, 13),
                                       ('detached_identity.py', 7, 6),
                                       ('exit_window.py', 14, 6),
                                       ('exit_window.py', 15, 8),
                                       ('fixture_checks.py', 5, 8),
                                       ('fixture_protocol.py', 17, 8),
                                       ('forced_sampler.py', 21, 7),
                                       ('forced_sampler.py', 22, 7),
                                       ('forced_sampler.py', 23, 8),
                                       ('held_writer.py', 28, 9),
                                       ('held_writer.py', 31, 7),
                                       ('identity.py', 8, 8),
                                       ('macho_image.py', 14, 8),
                                       ('native_admission.py', 17, 5),
                                       ('native_admission.py', 19, 11),
                                       ('native_controller.py', 29, 8),
                                       ('native_controller.py', 30, 10),
                                       ('native_controller.py', 31, 14),
                                       ('native_controller.py', 32, 15),
                                       ('native_controller.py', 33, 12),
                                       ('native_controller.py', 34, 17),
                                       ('native_controller.py', 35, 11),
                                       ('native_controller.py', 36, 17),
                                       ('native_controller.py', 37, 15),
                                       ('observer_run.py', 278, 47),
                                       ('process_pump.py', 42, 14),
                                       ('process_pump.py', 43, 12),
                                       ('product_controller.py', 24, 10),
                                       ('product_controller.py', 29, 8),
                                       ('product_controller.py', 30, 6),
                                       ('product_controller.py', 31, 7),
                                       ('product_controller.py', 32, 13),
                                       ('sample_report.py', 19, 11),
                                       ('sample_report.py', 20, 8)],
 'bundle-data|unhooked-bundle-data-reads': [('native_controller.py', 71, 25),
                                            ('native_controller.py', 76, 28),
                                            ('native_controller.py', 614, 67),
                                            ('native_controller.py', 684, 55),
                                            ('observer_run.py', 90, 17),
                                            ('sample_report.py', 43, 25),
                                            ('sample_report.py', 46, 31),
                                            ('verify-exit-origin-binding.py', 22, 12),
                                            ('verify-exit-origin-binding.py', 22, 35),
                                            ('verify-exit-origin-binding.py', 23, 11),
                                            ('verify-exit-origin-binding.py', 47, 21),
                                            ('verify-exit-origin-binding.py', 48, 15),
                                            ('verify-exit-origin-binding.py', 53, 11),
                                            ('verify-exit-origin-binding.py', 53, 55),
                                            ('verify-exit-origin-binding.py', 54, 59),
                                            ('verify-exit-origin-binding.py', 63, 14),
                                            ('verify-exit-origin-binding.py', 63, 61),
                                            ('verify-exit-origin-binding.py', 89, 21),
                                            ('verify-exit-origin-binding.py', 92, 17),
                                            ('verify-exit-origin-binding.py', 93, 21),
                                            ('verify-exit-origin-binding.py', 106, 30),
                                            ('verify-exit-origin-binding.py', 112, 12),
                                            ('verify-exit-origin-binding.py', 113, 72)],
 'external|SDK-tools-dependencies-and-host-files': [('controller_io.py', 15, 7),
                                                    ('controller_io.py', 109, 30),
                                                    ('controller_io.py', 261, 67),
                                                    ('death_sampler.py', 8, 5),
                                                    ('death_sampler.py', 103, 51),
                                                    ('detached_identity.py', 6, 5),
                                                    ('exit_window.py', 5, 5),
                                                    ('forced_sampler.py', 7, 5),
                                                    ('forced_sampler.py', 137, 76),
                                                    ('held_writer.py', 9, 5),
                                                    ('main_git_context.py', 44, 40),
                                                    ('main_git_context.py', 102, 65),
                                                    ('main_git_context.py', 203, 15),
                                                    ('main_git_context.py', 216, 88),
                                                    ('native_admission.py', 16, 5),
                                                    ('native_admission.py', 81, 47),
                                                    ('native_controller.py', 21, 5),
                                                    ('native_controller.py', 91, 36),
                                                    ('native_controller.py', 190, 17),
                                                    ('native_controller.py', 253, 19),
                                                    ('native_controller.py', 272, 92),
                                                    ('native_controller.py', 283, 43),
                                                    ('native_controller.py', 292, 25),
                                                    ('native_controller.py', 296, 19),
                                                    ('native_controller.py', 299, 57),
                                                    ('native_controller.py', 301, 60),
                                                    ('native_controller.py', 304, 20),
                                                    ('native_controller.py', 307, 39),
                                                    ('native_controller.py', 313, 23),
                                                    ('native_controller.py', 318, 16),
                                                    ('native_controller.py', 319, 16),
                                                    ('native_controller.py', 321, 19),
                                                    ('native_controller.py', 322, 47),
                                                    ('native_controller.py', 325, 26),
                                                    ('native_controller.py', 328, 23),
                                                    ('native_controller.py', 600, 13),
                                                    ('native_controller.py', 614, 13),
                                                    ('native_controller.py', 636, 16),
                                                    ('native_controller.py', 637, 23),
                                                    ('native_controller.py', 671, 20),
                                                    ('native_controller.py', 678, 24),
                                                    ('native_controller.py', 811, 19),
                                                    ('native_controller.py', 856, 10),
                                                    ('native_controller.py', 1024, 52),
                                                    ('native_controller.py', 1031, 20),
                                                    ('native_controller.py', 1100, 10),
                                                    ('native_controller.py', 1206, 10),
                                                    ('native_controller.py', 1308, 52),
                                                    ('native_controller.py', 1314, 10),
                                                    ('native_controller.py', 1422, 72),
                                                    ('native_controller.py', 1426, 10),
                                                    ('observer_run.py', 105, 22),
                                                    ('observer_run.py', 110, 14),
                                                    ('observer_run.py', 116, 19),
                                                    ('observer_run.py', 118, 15),
                                                    ('process_pump.py', 197, 21),
                                                    ('product_controller.py', 15, 5),
                                                    ('product_controller.py', 90, 25),
                                                    ('product_controller.py', 91, 24),
                                                    ('product_controller.py', 99, 48),
                                                    ('product_controller.py', 240, 47),
                                                    ('product_controller.py', 284, 9),
                                                    ('product_controller.py', 284, 48),
                                                    ('sample_report.py', 9, 7),
                                                    ('sample_status.py', 8, 5),
                                                    ('verify-exit-origin-binding.py', 8, 5)],
 'external|output-artifacts-and-live-private-Git-configuration': [('controller_io.py', 58, 23),
                                                                  ('controller_io.py', 61, 13),
                                                                  ('controller_io.py', 62, 19),
                                                                  ('controller_io.py', 67, 19),
                                                                  ('controller_io.py', 281, 9),
                                                                  ('controller_io.py', 282, 12),
                                                                  ('controller_owner.py', 239, 21),
                                                                  ('controller_owner.py', 239, 51),
                                                                  ('controller_owner.py', 282, 25),
                                                                  ('controller_owner.py', 286, 25),
                                                                  ('controller_owner.py', 286, 58),
                                                                  ('death_sampler.py', 21, 16),
                                                                  ('death_sampler.py', 21, 39),
                                                                  ('death_sampler.py', 22, 15),
                                                                  ('forced_sampler.py', 29, 31),
                                                                  ('forced_sampler.py', 29, 54),
                                                                  ('forced_sampler.py', 30, 15),
                                                                  ('held_writer.py', 37, 31),
                                                                  ('held_writer.py', 37, 54),
                                                                  ('held_writer.py', 38, 15),
                                                                  ('held_writer.py', 271, 17),
                                                                  ('held_writer.py', 271, 27),
                                                                  ('held_writer.py', 272, 23),
                                                                  ('held_writer.py', 274, 20),
                                                                  ('held_writer.py', 274, 47),
                                                                  ('main_git_context.py', 49, 11),
                                                                  ('main_git_context.py', 91, 27),
                                                                  ('main_git_context.py', 92, 26),
                                                                  ('main_git_context.py', 94, 28),
                                                                  ('main_git_context.py', 95, 28),
                                                                  ('main_git_context.py', 103, 65),
                                                                  ('main_git_context.py', 105, 33),
                                                                  ('main_git_context.py', 106, 18),
                                                                  ('main_git_context.py', 119, 24),
                                                                  ('main_git_context.py', 120, 18),
                                                                  ('main_git_context.py', 121, 29),
                                                                  ('main_git_context.py', 122, 56),
                                                                  ('main_git_context.py', 126, 27),
                                                                  ('main_git_context.py', 134, 27),
                                                                  ('main_git_context.py', 136, 63),
                                                                  ('main_git_context.py', 137, 24),
                                                                  ('main_git_context.py', 142, 38),
                                                                  ('main_git_context.py', 145, 38),
                                                                  ('main_git_context.py', 193, 13),
                                                                  ('main_git_context.py', 202, 20),
                                                                  ('main_git_context.py', 203, 52),
                                                                  ('main_git_context.py', 205, 19),
                                                                  ('main_git_context.py', 214, 20),
                                                                  ('main_git_context.py', 216, 26),
                                                                  ('main_git_context.py', 216, 66),
                                                                  ('main_git_context.py', 217, 22),
                                                                  ('main_git_context.py', 256, 30),
                                                                  ('main_git_context.py', 257, 31),
                                                                  ('native_admission.py', 109, 16),
                                                                  ('native_controller.py', 91, 12),
                                                                  ('native_controller.py', 95, 24),
                                                                  ('native_controller.py', 95, 53),
                                                                  ('native_controller.py', 95, 72),
                                                                  ('native_controller.py', 117, 24),
                                                                  ('native_controller.py', 136, 23),
                                                                  ('native_controller.py', 138, 23),
                                                                  ('native_controller.py', 151, 25),
                                                                  ('native_controller.py', 162, 25),
                                                                  ('native_controller.py', 267, 35),
                                                                  ('native_controller.py', 285, 21),
                                                                  ('native_controller.py', 299, 35),
                                                                  ('native_controller.py', 301, 38),
                                                                  ('native_controller.py', 302, 27),
                                                                  ('native_controller.py', 305, 32),
                                                                  ('native_controller.py', 352, 15),
                                                                  ('native_controller.py', 354, 30),
                                                                  ('native_controller.py', 358, 18),
                                                                  ('native_controller.py', 362, 60),
                                                                  ('native_controller.py', 616, 24),
                                                                  ('native_controller.py', 619, 19),
                                                                  ('native_controller.py', 629, 18),
                                                                  ('native_controller.py', 713, 20),
                                                                  ('native_controller.py', 717, 41),
                                                                  ('native_controller.py', 735, 16),
                                                                  ('native_controller.py', 803, 16),
                                                                  ('native_controller.py', 900, 12),
                                                                  ('native_controller.py', 1024, 95),
                                                                  ('native_controller.py', 1066, 59),
                                                                  ('native_controller.py', 1310, 16),
                                                                  ('native_controller.py', 1399, 24),
                                                                  ('native_controller.py', 1402, 24),
                                                                  ('native_controller.py', 1423, 12),
                                                                  ('native_controller.py', 1552, 24),
                                                                  ('native_controller.py', 1552, 81),
                                                                  ('observer_file.py', 31, 15),
                                                                  ('observer_file.py', 33, 15),
                                                                  ('observer_file.py', 45, 21),
                                                                  ('observer_file.py', 46, 9),
                                                                  ('observer_file.py', 47, 27),
                                                                  ('observer_file.py', 48, 59),
                                                                  ('observer_file.py', 55, 12),
                                                                  ('observer_file.py', 66, 20),
                                                                  ('observer_file.py', 74, 12),
                                                                  ('observer_file.py', 83, 16),
                                                                  ('observer_file.py', 110, 11),
                                                                  ('observer_file.py', 118, 49),
                                                                  ('observer_file.py', 135, 19),
                                                                  ('observer_file.py', 137, 18),
                                                                  ('observer_file.py', 153, 16),
                                                                  ('observer_run.py', 104, 14),
                                                                  ('observer_run.py', 122, 20),
                                                                  ('observer_run.py', 167, 15),
                                                                  ('observer_run.py', 203, 25),
                                                                  ('observer_run.py', 210, 24),
                                                                  ('observer_run.py', 231, 53),
                                                                  ('observer_run.py', 262, 55),
                                                                  ('observer_run.py', 272, 24),
                                                                  ('process_pump.py', 125, 42),
                                                                  ('process_pump.py', 223, 47),
                                                                  ('process_pump.py', 560, 21),
                                                                  ('process_pump.py', 561, 67),
                                                                  ('process_pump.py', 567, 17),
                                                                  ('product_controller.py', 92, 17),
                                                                  ('product_controller.py', 101, 12),
                                                                  ('product_controller.py', 241, 15),
                                                                  ('product_controller.py', 291, 49),
                                                                  ('product_controller.py', 291, 87),
                                                                  ('product_controller.py', 293, 22),
                                                                  ('product_controller.py', 293, 48),
                                                                  ('product_controller.py', 293, 64),
                                                                  ('product_controller.py', 295, 22),
                                                                  ('product_controller.py', 295, 50),
                                                                  ('product_controller.py', 295, 69),
                                                                  ('product_controller.py', 295, 96),
                                                                  ('product_controller.py', 299, 22),
                                                                  ('product_controller.py', 299, 56),
                                                                  ('product_controller.py', 304, 22),
                                                                  ('product_controller.py', 304, 61),
                                                                  ('product_controller.py', 304, 100),
                                                                  ('product_controller.py', 355, 22),
                                                                  ('product_controller.py', 355, 64),
                                                                  ('product_controller.py', 357, 12),
                                                                  ('publication.py', 25, 19),
                                                                  ('publication.py', 30, 25),
                                                                  ('publication.py', 45, 41),
                                                                  ('publication.py', 71, 63),
                                                                  ('publication.py', 73, 21),
                                                                  ('publication.py', 74, 15),
                                                                  ('publication.py', 78, 15),
                                                                  ('publication.py', 84, 18),
                                                                  ('publication.py', 87, 55),
                                                                  ('sample_status.py', 46, 16),
                                                                  ('sample_status.py', 46, 39),
                                                                  ('sample_status.py', 47, 15),
                                                                  ('sample_status.py', 48, 8),
                                                                  ('sample_status.py', 51, 60),
                                                                  ('sample_status.py', 53, 22),
                                                                  ('sample_status.py', 54, 26),
                                                                  ('sample_status.py', 61, 30),
                                                                  ('sampler_custody.py', 18, 13),
                                                                  ('sampler_custody.py', 18, 23),
                                                                  ('sampler_custody.py', 19, 19),
                                                                  ('sampler_custody.py', 22, 16),
                                                                  ('sampler_custody.py', 22, 50)],
 'external|provider-entry-inputs': [('provider_binding.py', 76, 17),
                                    ('provider_binding.py', 76, 57),
                                    ('provider_binding.py', 80, 21),
                                    ('provider_binding.py', 84, 30)],
 'external|repo-root-selector-provider-guard-and-other-admitted-source': [('native_admission.py', 86, 46),
                                                                          ('native_admission.py', 87, 46),
                                                                          ('native_controller.py', 261, 58)],
 'loader-dispatch|native-import-binding': [('controller_io.py', 19, 11),
                                           ('exit_window.py', 9, 9),
                                           ('forced_sampler.py', 17, 9),
                                           ('held_writer.py', 24, 9),
                                           ('native_controller.py', 25, 9),
                                           ('process_pump.py', 37, 9),
                                           ('product_controller.py', 19, 9),
                                           ('sample_report.py', 13, 11)],
 'trusted|externally-trusted-entry-bootstrap-python-stdlib': [('observer_bootstrap.py', 81, 67),
                                                              ('observer_bootstrap.py', 97, 15),
                                                              ('observer_bootstrap.py', 99, 15),
                                                              ('observer_bootstrap.py', 105, 16),
                                                              ('observer_bootstrap.py', 109, 14),
                                                              ('observer_bootstrap.py', 117, 11),
                                                              ('observer_bootstrap.py', 119, 34),
                                                              ('observer_bootstrap.py', 119, 65),
                                                              ('observer_bootstrap.py', 120, 43),
                                                              ('observer_bootstrap.py', 120, 81),
                                                              ('observer_bootstrap.py', 150, 16),
                                                              ('observer_bootstrap.py', 156, 16),
                                                              ('observer_bootstrap.py', 215, 26),
                                                              ('observer_bootstrap.py', 216, 19),
                                                              ('observer_bootstrap.py', 219, 62),
                                                              ('observer_bootstrap.py', 239, 30),
                                                              ('observer_bootstrap.py', 262, 27),
                                                              ('observer_bootstrap.py', 262, 102),
                                                              ('observer_bootstrap.py', 263, 33),
                                                              ('observer_bootstrap.py', 264, 28),
                                                              ('observer_bootstrap.py', 268, 25),
                                                              ('observer_bootstrap.py', 294, 16),
                                                              ('observer_bootstrap.py', 298, 15),
                                                              ('observer_bootstrap.py', 302, 74),
                                                              ('observer_entry.py', 19, 30),
                                                              ('observer_entry.py', 20, 11),
                                                              ('observer_entry.py', 33, 19),
                                                              ('observer_entry.py', 85, 71),
                                                              ('observer_entry.py', 86, 8),
                                                              ('observer_entry.py', 87, 33),
                                                              ('observer_entry.py', 120, 41),
                                                              ('observer_entry.py', 121, 11),
                                                              ('observer_entry.py', 129, 61),
                                                              ('observer_entry.py', 131, 11),
                                                              ('observer_entry.py', 133, 30),
                                                              ('observer_entry.py', 134, 19),
                                                              ('observer_entry.py', 136, 19),
                                                              ('observer_entry.py', 140, 20),
                                                              ('observer_entry.py', 144, 75),
                                                              ('observer_entry.py', 144, 108),
                                                              ('observer_entry.py', 146, 56),
                                                              ('observer_entry.py', 147, 30),
                                                              ('observer_entry.py', 153, 13),
                                                              ('observer_entry.py', 155, 47),
                                                              ('observer_entry.py', 201, 14),
                                                              ('observer_entry.py', 203, 22),
                                                              ('observer_entry.py', 203, 79),
                                                              ('observer_entry.py', 211, 54),
                                                              ('observer_entry.py', 213, 103),
                                                              ('observer_entry.py', 230, 20),
                                                              ('observer_entry.py', 231, 11),
                                                              ('observer_entry.py', 251, 15),
                                                              ('observer_entry.py', 255, 24),
                                                              ('observer_entry.py', 268, 14),
                                                              ('observer_entry.py', 273, 18)]}


def check(name,value):
    if not value:raise RuntimeError('I fail my static package check: '+name)
    CHECKS.append(name)


def refuse(name,action,kind):
    try:action()
    except kind as error:check(name,True);return error
    raise RuntimeError('I miss my static package refusal: '+name)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def scanner(raw):
    tree=ast.parse(raw);body=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in ('require','sha','ast_pin','scan_python'):body.append(node)
        if isinstance(node,ast.ClassDef) and node.name=='BootstrapRefusal':body.append(node)
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('EXEC_NODES','STDLIB_IMPORTS') for t in node.targets):body.append(node)
    check('scanner extraction exact definitions '+sha(raw),len(body)==7)
    ns=dict(ast=ast,hashlib=hashlib,json=json)
    exec(compile(ast.Module(body=body,type_ignores=[]),'source-only-bootstrap-scanner','exec',dont_inherit=True,optimize=0),ns)
    return ns


def run():
    raw=(BASE/'build_observer_inventory.py').read_bytes()
    check('builder source pin',sha(raw)==BUILDER_SHA)
    module=types.ModuleType('static_package_builder');module.__file__=str(BASE/'build_observer_inventory.py')
    exec(compile(raw,module.__file__,'exec',dont_inherit=True,optimize=0),module.__dict__)
    policy_raw=(BASE/'bundle-closure-policy.json').read_bytes()
    check('policy source pin',sha(policy_raw)==POLICY_SHA)
    policy=json.loads(policy_raw,object_pairs_hook=module.unique)
    bodies={key:(BASE/key).read_bytes() for key in policy['files']}
    check('independent code role list',tuple(key for key in sorted(policy['files']) if policy['files'][key]['role']=='code')==CODE)
    check('Puck source unchanged',sha((BASE.parents[4]/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
    manifest,report=module.build(policy,bodies);doc=json.loads(manifest)
    check('all candidate sources bound',set(doc['files'])==set(bodies) and len(bodies)==96)
    check('manifest exact schema',set(doc)=={'schema','entry','files','python_files'} and doc['schema']==1 and doc['entry']=='native_controller.py')
    check('all current code roles',doc['python_files']==list(CODE) and len(CODE)==31)
    check('trusted entry bootstrap data only',not set(module.TRUSTED)&set(doc['python_files']))
    check('existing caps unchanged',(module.MAX_FILES,module.MAX_FILE,module.MAX_TOTAL,module.MAX_MANIFEST)==(512,16777216,134217728,1048576))
    check('all external boundaries open',len(report['boundaries'])==9 and all(row['closed'] is False for row in report['boundaries']))
    for key in ('complete_dynamic_read_closure_established','whole_main_approved','native_execution','release_accepted'):check('no authority '+key,report[key] is False)
    check('site count',report['classified_call_sites']==357)
    groups={}
    for row in policy['sites']:groups.setdefault(row['domain']+'|'+row['boundary'],[]).append((row['file'],row['line'],row['column']))
    check('independent exact domain boundary site sets',groups==CLASSIFICATION_GROUPS)
    for key,rows in CLASSIFICATION_GROUPS.items():check('exact boundary count '+key,len(groups[key])==len(rows))
    check('filesystem stdlib prefixes explicit',{'shutil.','tempfile.','pathlib.','stat.','glob.','fcntl.','mmap.'}<=set(PRIMITIVE_PREFIXES) and module.PRIMITIVE_PREFIXES==PRIMITIVE_PREFIXES)
    check('PATH lookup explicitly classified',sum(row['method']=='which' and row['boundary']==module.BOUNDARIES[2] for row in policy['sites'])==2)
    check('tempfile constructor explicitly excluded','tempfile.NamedTemporaryFile' in policy['primitive_exclusions'])
    check('omitted read primitives now covered',{'lexists','iterdir','glob','rglob','ZipFile','fdopen','read1','readinto1','peek','walk','fwalk'}<=module.READS)
    observed_exclusions=set()
    classified_keys={(r['file'],r['line'],r['column'],r['ast_sha256']) for r in policy['sites']}
    for name in (*CODE,*module.TRUSTED):
        for node in ast.walk(ast.parse(bodies[name])):
            if not isinstance(node,ast.Call):continue
            expression=ast.get_source_segment(bodies[name].decode(),node.func)
            root=node.func
            while isinstance(root,(ast.Attribute,ast.Call)):root=root.value if isinstance(root,ast.Attribute) else root.func
            if isinstance(root,ast.Name) and (root.id=='Path' or root.id+'.' in PRIMITIVE_PREFIXES):
                if (name,node.lineno,node.col_offset,module.ast_sha(node)) not in classified_keys:
                    check('explicit primitive exclusion '+name+':'+str(node.lineno)+':'+str(node.col_offset)+':'+module.ast_sha(node),expression in policy['primitive_exclusions'])
                    observed_exclusions.add(expression)
    check('exclusion sites bound',report['excluded_call_sites']==548 and len(policy['excluded_sites'])==548)
    refuse('from-import filesystem alias',lambda:module.sites('x.py',b'from tempfile import NamedTemporaryFile; NamedTemporaryFile()\n'),module.InventoryRefusal)
    refuse('renamed filesystem module',lambda:module.sites('x.py',b'import shutil as sh; sh.copy()\n'),module.InventoryRefusal)
    saved_dump=ast.dump
    try:
        ast.dump=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('I forbid dump-dependent site digests.'))
        check('portable site digests ignore ast dump',module.sites('native_controller.py',bodies['native_controller.py'])==[{k:v for k,v in row.items() if k not in ('domain','boundary','note')} for row in policy['sites'] if row['file']=='native_controller.py'])
    finally:ast.dump=saved_dump
    check('nested cwd excluded despite shared position','Path.cwd' in observed_exclusions and any((a['file'],a['line'],a['column'])==(e['file'],e['line'],e['column']) and a['ast_sha256']!=e['ast_sha256'] for a in policy['sites'] for e in policy['excluded_sites'] if e['expression']=='Path.cwd'))
    check('all primitive exclusions exercised',observed_exclusions==set(policy['primitive_exclusions']))
    check('eight literal dispatch tables',len(report['loader_dispatches'])==8 and all(row['callers'] for row in report['loader_dispatches']))
    refuse('nonliteral helper call',lambda:module.sites('native_controller.py',bodies['native_controller.py']+b"\nload('bad', selected)\n"),module.InventoryRefusal)
    refuse('new unclassified shutil primitive',lambda:module.sites('helper_dependencies.py',b'shutil.new_read_primitive()\n'),module.InventoryRefusal)
    refuse('new unclassified tempfile primitive',lambda:module.sites('helper_dependencies.py',b'tempfile.new_read_primitive()\n'),module.InventoryRefusal)
    check('shutil which call becomes classified site',module.sites('helper_dependencies.py',b"shutil.which('x')\n")[0]['method']=='which')
    check('loader alias is not path edge',module.sites('native_controller.py',bodies['native_controller.py']+b"\nload('fake.py', 'helper_dependencies.py')\n")[-1]['targets']==['helper_dependencies.py'])
    refuse('new unclassified OS primitive',lambda:module.sites('helper_dependencies.py',b'os.new_read_primitive()\n'),module.InventoryRefusal)
    check('manifest determinism',module.build(copy.deepcopy(policy),dict(reversed(list(bodies.items()))))[0]==manifest)
    before=(BASE/'bundle-closure-before.observer_bootstrap.py.txt').read_bytes();after=bodies['observer_bootstrap.py']
    delta=json.loads((BASE/'bundle-closure-source-delta.json').read_bytes())
    check('old bootstrap git hash',sha(before)==delta['before_sha256'])
    restored=after
    for row in reversed(delta['replacements']):
        check('unique exact source replacement '+row['before'],restored.count(row['after'].encode())==1)
        restored=restored.replace(row['after'].encode(),row['before'].encode(),1)
    check('only two literal location edits',restored==before and len(delta['replacements'])==2 and sha(after)==delta['after_sha256'])
    old=scanner(before);new=scanner(after);failures=[];seen=[]
    check('prefix coverage from actual bootstrap allowlist',{m+'.' for m in new['STDLIB_IMPORTS']}<=set(PRIMITIVE_PREFIXES) and set(PRIMITIVE_PREFIXES)-{m+'.' for m in new['STDLIB_IMPORTS']}=={'glob.','fcntl.','mmap.','Path(','Path.'})
    for key in CODE:
        try:old['scan_python'](key,bodies[key])
        except old['BootstrapRefusal'] as error:failures.append((key,str(error)))
        got=new['scan_python'](key,bodies[key]);seen.extend(got);check('current actual scanner '+key,True)
    check('sole original refusal exact diagnostic',failures==[('native_controller.py','I refuse an unreviewed direct code-execution site.')])
    expected={('native_controller.py', 264, 'compile'): '29e34f5995aefa3e8677e3a1a96dec4037c4f7d1af952ce61710fbe0028b5090',
 ('native_controller.py', 264, 'exec'): '924392fe3df0a9739a1d4ed79e57ad008e6f0e7303b26237deca0f6b6d1d56e2',
 ('provider_binding.py', 49, 'compile'): '2a095f6b7d4a7f0373b9b353467460b4888aaaee6c724f2e72c70223cce0a39a',
 ('provider_binding.py', 49, 'exec'): '8aeb2fd149b306235674cc0408fa0c69e93702c35f4284f91aa3f632af8c86ad',
 ('provider_binding.py', 63, 'compile'): 'fb085cf3ab4f261339010a71ff1559e7d587e9d2e62db90143c17d36d2f9c2b0',
 ('provider_binding.py', 63, 'exec'): '3b544c8e38ec8269a681c11df871eb572650c088699fd2a49667e8f3df77b528'}
    mapped={(name,264 if name=='native_controller.py' else line,operation):digest for (name,line,operation),digest in old['EXEC_NODES'].items()}
    check('same six unchanged AST digests',new['EXEC_NODES']==mapped==expected and set(seen)==set(expected) and len(seen)==6)
    def scanner_source(raw):
        return [ast.get_source_segment(raw.decode(),n) for n in ast.parse(raw).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ('require','sha','ast_pin','scan_python','BootstrapRefusal') or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='STDLIB_IMPORTS' for t in n.targets)]
    check('scanner grammar source byte identical',scanner_source(before)==scanner_source(after))
    actual_calls=[]
    for node in ast.walk(ast.parse(bodies['native_controller.py'])):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('exec','compile'):
            actual_calls.append(('native_controller.py',node.lineno,node.func.id))
    check('exact old failing key at264',set(actual_calls)=={('native_controller.py',264,'exec'),('native_controller.py',264,'compile')})
    for label,mutant in (
        ('moved approved node',b'\n'+bodies['native_controller.py']),
        ('same line changed approved AST',bodies['native_controller.py'].replace(b"'admitted-ci_select_capture_clang.py'",b"'unreviewed.py'")),
        ('extra eval',bodies['native_controller.py']+b'\neval("0")\n'),
        ('extra exec',bodies['native_controller.py']+b'\nexec("pass")\n'),
        ('extra builtin alias',bodies['native_controller.py']+b'\nx = __import__\n'),
        ('foreign import',bodies['native_controller.py']+b'\nimport ctypes\n'),
        ('copied loader alias',bodies['native_controller.py']+b'\nfrom importlib.util import spec_from_file_location\n')):
        refuse('actual scanner '+label,lambda mutant=mutant:new['scan_python']('native_controller.py',mutant),new['BootstrapRefusal'])
    original=json.loads((BASE/'bundle-closure-original-audit.json').read_bytes())
    check('all six original countermodel rows',len(original['sites'])==6 and all(row['same_ast_old_pin'] for row in original['sites']) and sum(row['current_location_pinned'] is False for row in original['sites'])==2)
    def changed(label,edit):
        p=copy.deepcopy(policy);d=dict(bodies);edit(p,d)
        refuse('inventory '+label,lambda:module.build(p,d),module.InventoryRefusal)
    changed('unknown policy key',lambda p,d:p.update(unknown=0))
    changed('schema bool',lambda p,d:p.update(schema=True))
    changed('missing body',lambda p,d:d.pop('native_controller.py'))
    changed('extra body',lambda p,d:d.update(extra=b'not admitted'))
    changed('empty body',lambda p,d:d.update({'design.md':b''}))
    changed('same length corrupt body',lambda p,d:d.update({'design.md':b'X'+d['design.md'][1:]}))
    changed('bytearray body',lambda p,d:d.update({'design.md':bytearray(d['design.md'])}))
    changed('unknown file field',lambda p,d:p['files']['design.md'].update(extra=True))
    changed('bool file size',lambda p,d:p['files']['design.md'].update(bytes=True))
    changed('wrong digest',lambda p,d:p['files']['design.md'].update(sha256='0'*64))
    changed('empty reason',lambda p,d:p['files']['design.md'].update(reason=''))
    changed('unknown role',lambda p,d:p['files']['design.md'].update(role='execute'))
    changed('demoted helper code',lambda p,d:p['files']['helper_dependencies.py'].update(role='data'))
    changed('trusted data as code',lambda p,d:p['files']['observer_entry.py'].update(role='code'))
    changed('missing site',lambda p,d:p['sites'].pop())
    changed('extra site',lambda p,d:p['sites'].append(copy.deepcopy(p['sites'][0])))
    changed('moved site',lambda p,d:p['sites'][0].update(line=p['sites'][0]['line']+1))
    changed('changed site digest',lambda p,d:p['sites'][0].update(ast_sha256='0'*64))
    changed('unknown site field',lambda p,d:p['sites'][0].update(extra=0))
    changed('wrong site domain',lambda p,d:p['sites'][0].update(domain='unknown'))
    for domain,replacement,label in (('bundle-data','external','bundle data as external'),('external','bundle-data','external as bundle data'),('trusted','external','trusted as external')):
        def swap(p,d,domain=domain,replacement=replacement):next(row for row in p['sites'] if row['domain']==domain)['domain']=replacement
        changed(label,swap)
    changed('wrong boundary id',lambda p,d:p['sites'][0].update(boundary='not-declared'))
    changed('wrong valid boundary',lambda p,d:p['sites'][0].update(boundary=module.BOUNDARIES[0]))
    changed('missing dispatch caller',lambda p,d:p['dispatches'][0]['callers'].pop())
    changed('wrong dispatch parameter',lambda p,d:p['dispatches'][0].update(parameter='other'))
    changed('missing primitive exclusion',lambda p,d:p['primitive_exclusions'].pop('os.close'))
    changed('closed external boundary',lambda p,d:p['boundaries'][0].update(closed=True))
    changed('missing external boundary',lambda p,d:p['boundaries'].pop())
    def install(p,d,key,raw,role='data'):
        d[key]=raw;p['files'][key]=dict(role=role,bytes=len(raw),sha256=sha(raw),reason='I retain synthetic cap control bytes only.')
    changed('traversal',lambda p,d:install(p,d,'../outside',b'x'))
    changed('absolute name',lambda p,d:install(p,d,'/outside',b'x'))
    changed('orphan code',lambda p,d:install(p,d,'orphan.py',b'\n',role='code'))
    changed('duplicate existing tempfile call',lambda p,d:install(p,d,'publication.py',d['publication.py']+b'\ntempfile.NamedTemporaryFile()\n',role='code'))
    changed('duplicate existing OS write',lambda p,d:install(p,d,'process_pump.py',d['process_pump.py']+b"\nos.write(2,b'x')\n",role='code'))
    changed('new unclassified call',lambda p,d:install(p,d,'helper_dependencies.py',d['helper_dependencies.py']+b'\nPath("new").read_bytes()\n',role='code'))
    changed('moved classified source',lambda p,d:install(p,d,'native_controller.py',b'\n'+d['native_controller.py'],role='code'))
    refuse('duplicate policy key',lambda:json.loads('{"schema":1,"schema":1}',object_pairs_hook=module.unique),module.InventoryRefusal)
    for length,valid in ((200,True),(201,False)):
        p=copy.deepcopy(policy);d=dict(bodies);install(p,d,'x'*length,b'x')
        if valid:check('name maximum200',module.build(p,d)[1]['files']==97)
        else:refuse('name over201',lambda:module.build(p,d),module.InventoryRefusal)
    p=copy.deepcopy(policy);d=dict(bodies)
    for number in range(512-len(d)):install(p,d,'cap-'+str(number),b'x')
    check('file count exact512',module.build(p,d)[1]['files']==512)
    install(p,d,'cap-over',b'x');refuse('file count513',lambda:module.build(p,d),module.InventoryRefusal)
    # I exercise actual fixed byte caps in memory, without changing a policy constant.
    maximum=b'x'*module.MAX_FILE;p=copy.deepcopy(policy);d=dict(bodies);install(p,d,'cap.data',maximum)
    check('file bytes exact16MiB',module.build(p,d)[1]['total_bytes']==sum(map(len,d.values())))
    install(p,d,'cap.data',maximum+b'x');refuse('file bytes one over',lambda:module.build(p,d),module.InventoryRefusal)
    p=copy.deepcopy(policy);d=dict(bodies);remaining=module.MAX_TOTAL-sum(map(len,d.values()));number=0
    while remaining:
        size=min(remaining,module.MAX_FILE);install(p,d,'total-'+str(number),maximum[:size]);remaining-=size;number+=1
    check('total bytes exact128MiB',module.build(p,d)[1]['total_bytes']==module.MAX_TOTAL)
    install(p,d,'total-over',b'x');refuse('total bytes one over',lambda:module.build(p,d),module.InventoryRefusal)
    return dict(kind='static_package_inventory_source_data_controls',checks=len(CHECKS),passed=CHECKS,
        manifest_sha256=sha(manifest),policy_sha256=sha(policy_raw),checker_sha256=sha(Path(__file__).read_bytes()),report=report,
        runtime=dict(version=sys.version,python_version='.'.join(map(str,sys.version_info[:3])),optimized=sys.flags.optimize,isolated=sys.flags.isolated),
        exec_digests=[dict(file=k[0],line=k[1],operation=k[2],sha256=v) for k,v in sorted(new['EXEC_NODES'].items())],
        current_observer_imported=False,loader_executed=False,native_execution=False,whole_main_approved=False,release_accepted=False)


BUILDER_SHA='9c6aef4cbfb78981d1559d4e809d49769e2b7d0bbd58cf10a05f1bf8adb77074'
POLICY_SHA='6d30d0ec626770f32c5f18d8db2faec9337198fd87ce802c2fafd9b20045ff8d'
if __name__=='__main__':print(json.dumps(run(),sort_keys=True,indent=2))
