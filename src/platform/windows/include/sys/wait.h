/* sys/wait.h for native Windows: status words produced by my waitpid shim.
 * An exit code c is encoded as (c & 0xff) << 8; a termination by kill() or by
 * a Windows exception is encoded as the equivalent POSIX signal number. */
#ifndef NL_WIN_SYS_WAIT_H
#define NL_WIN_SYS_WAIT_H
#include <sys/types.h>
#define WNOHANG 1
#define WUNTRACED 2
#define WCONTINUED 8
#define WEXITSTATUS(s) (((s) >> 8) & 0xff)
#define WTERMSIG(s) ((s) & 0x7f)
#define WSTOPSIG(s) WEXITSTATUS(s)
#define WIFEXITED(s) (WTERMSIG(s) == 0)
#define WIFSIGNALED(s) (WTERMSIG(s) != 0 && WTERMSIG(s) != 0x7f)
#define WIFSTOPPED(s) 0
#define WIFCONTINUED(s) 0
#define WCOREDUMP(s) 0
pid_t waitpid(pid_t pid, int *status, int options);
pid_t wait(int *status);
#endif
