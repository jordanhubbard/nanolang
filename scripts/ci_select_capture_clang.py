#!/usr/bin/env python3
"""I select the hosted Darwin capture toolchain qualified by actual replay."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

# Hosted replay 42382072384 and the capture receipt for linker diagnosis 42455526515.
DEVELOPER = Path('/Applications/Xcode_27.2.0.app/Contents/Developer')
SDK = DEVELOPER/'Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk'
SDK_VERSION = '27.2'
SDK_SETTINGS_SHA256 = '82165b15ee21419d4cffaba8895797391b908ac9499ba70f561f3e1bd16758d6'
PINS = {
    'clang': '04988adaddb282c8c074a1a55f8221452f18f64df3ca0006135f62031710377b',
    'as': '06770364632b454317238e79d670c094e27301c7322c3a488323bd42e4d0bcbc',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wrapper_source(compiler):
    # A symlink named cc changes diagnostic spelling; exec preserves clang's
    # actual basename without modifying any argument or backend choice.
    return ('#!'+sys.executable+'\nimport os,sys\ncompiler='+repr(str(compiler))+
            '\nos.execv(compiler, [compiler, *sys.argv[1:]])\n')


def select_sdk(qualified_sdk, environment):
    # A generic --sdk macosx lookup follows DEVELOPER_DIR and can select a
    # different SDK from the one whose capture/replay was qualified.
    if not qualified_sdk.is_dir():
        raise ValueError('I require the exact qualified macOS SDK directory.')
    sdk = subprocess.check_output(['xcrun', '--sdk', str(qualified_sdk), '--show-sdk-path'],
                                  env=environment, text=True, timeout=30).strip()
    if sdk != str(qualified_sdk):
        raise ValueError('I require the exact qualified macOS SDK path: '+repr(sdk))
    # I read the version and digest from the same settings bytes.
    settings = qualified_sdk/'SDKSettings.json'
    settings_bytes = settings.read_bytes()
    data = json.loads(settings_bytes)
    if data.get('Version') != SDK_VERSION:
        raise ValueError('I require the qualified macOS SDK version.')
    settings_sha256 = hashlib.sha256(settings_bytes).hexdigest()
    if settings_sha256 != SDK_SETTINGS_SHA256:
        raise ValueError('I require the qualified macOS SDK settings identity; observed '+settings_sha256+'.')
    return {'path': sdk, 'resolved': str(qualified_sdk.resolve()),
            'version': data['Version'], 'settings_sha256': settings_sha256}


def select(output, developer=DEVELOPER, pins=PINS, qualified_sdk=SDK):
    output.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, DEVELOPER_DIR=str(developer))
    tools = developer/'Toolchains/XcodeDefault.xctoolchain/usr/bin'
    identities = {}
    for name, expected in pins.items():
        path = (tools/name).resolve(strict=True)
        actual = digest(path)
        if actual != expected:
            raise ValueError('I require the qualified capture '+name+' identity; requalify changed tools.')
        identities[name] = {'path': str(path), 'sha256': actual}
    sdk_record = select_sdk(qualified_sdk, environment)
    sdk, sdk_version = sdk_record['path'], sdk_record['version']
    environment['SDKROOT'] = sdk
    compiler = Path(identities['clang']['path'])
    version = subprocess.check_output([compiler, '--version'], env=environment,
                                     text=True, timeout=30)
    if version.splitlines()[0] != 'Apple clang version 21.0.0 (clang-2100.4.1.1)':
        raise ValueError('I require the qualified capture compiler report.')
    selected = output/'selected-tools'
    selected.mkdir()
    wrappers = {}
    for name in ('cc', 'clang'):
        path = selected/name
        path.write_text(wrapper_source(compiler)); path.chmod(0o700)
        wrappers[name] = {'path': str(path), 'sha256': digest(path)}
    record = {'developer_dir': str(developer), 'sdk_root': sdk, 'sdk_version': sdk_version,
              'sdk_resolved': sdk_record['resolved'], 'sdk_settings_sha256': sdk_record['settings_sha256'],
              'tools': identities, 'wrappers': wrappers, 'version': version}
    (output/'capture-toolchain.json').write_text(json.dumps(record, indent=2)+'\n')
    with open(os.environ['GITHUB_ENV'], 'a') as stream:
        stream.write('DEVELOPER_DIR='+str(developer)+'\nSDKROOT='+sdk+'\n')
    with open(os.environ['GITHUB_PATH'], 'a') as stream:
        stream.write(str(selected)+'\n')
    return record


if __name__ == '__main__':
    select(Path('.test_output/retirement').resolve())
