"""I pin command dependencies while retaining the frozen guard function bodies."""
import subprocess

COMMANDS={'git':'/usr/bin/git','sysctl':'/usr/sbin/sysctl','vm_stat':'/usr/bin/vm_stat'}


class PinnedCommands:
    def check_output(self,argv,**kwargs):
        if not (type(argv) is list and argv and all(type(value) is str and '\0' not in value for value in argv) and argv[0] in COMMANDS):
            raise ValueError('I refuse an unadmitted frozen-guard command.')
        if set(kwargs)-{'cwd','text','timeout','encoding','errors'}:
            raise ValueError('I refuse unsupported frozen-guard command options.')
        options=dict(kwargs);options.setdefault('timeout',60)
        if type(options['timeout']) is not int or not 0<options['timeout']<=60 or options.get('shell'):
            raise ValueError('I refuse an unbounded or shell-based frozen-guard command.')
        return subprocess.check_output([COMMANDS[argv[0]],*argv[1:]],**options)
