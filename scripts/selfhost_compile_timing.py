"""I report elapsed wall time for my self-hosted compiler commands."""
import argparse
from contextlib import contextmanager
import signal
import subprocess
import time


@contextmanager
def compile_timing(label):
    print(f'I started self-hosted compile {label}.', flush=True)
    started = time.monotonic()
    outcome = 'failed'
    try:
        yield
        outcome = 'passed'
    except subprocess.TimeoutExpired:
        outcome = 'timed-out'
        raise
    except subprocess.CalledProcessError as error:
        if -error.returncode == getattr(signal, 'SIGALRM', None):
            outcome = 'timed-out'
        raise
    finally:
        elapsed = time.monotonic() - started
        print(f'I timed self-hosted compile {label} elapsed_seconds={elapsed:.3f} '
              f'outcome={outcome}.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('log')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error('I require a compiler command.')
    try:
        with open(args.log, 'wb') as log, compile_timing(args.label):
            subprocess.run(args.command, stdout=log, stderr=subprocess.STDOUT, check=True)
    except subprocess.CalledProcessError as error:
        return error.returncode if error.returncode >= 0 else 128 - error.returncode
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
