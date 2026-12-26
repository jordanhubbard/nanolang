"""I declare a non-executable stack in my standalone Linux assembly fixtures."""

import sys


GNU_STACK_NOTE = '.section .note.GNU-stack,"",%progbits\n' if sys.platform == "linux" else ""
