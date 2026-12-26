"""I run one strict example compile within its fixture budget."""
import signal
import subprocess
import sys

from native_process import ProcessCleanupTimeout, run_captured


def main(seconds, command):
    try:
        budget = int(seconds)
        if budget < 0:
            raise ValueError('I require a nonnegative example timeout.')
        result = run_captured(command, timeout=budget or None, stderr=subprocess.STDOUT)
    except ProcessCleanupTimeout:
        print('I could not finish my example compiler process-group cleanup.', file=sys.stderr)
        return 125
    except subprocess.TimeoutExpired as error:
        sys.stdout.buffer.write(error.output or b'')
        return 128 + signal.SIGALRM
    except (OSError, ValueError) as error:
        print(f'I could not supervise my example compiler ({error}).', file=sys.stderr)
        return 125

    sys.stdout.buffer.write(result.stdout)
    status = result.returncode
    return 128 - status if status < 0 else status


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2:]))
