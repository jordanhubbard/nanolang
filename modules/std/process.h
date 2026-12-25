#ifndef NANOLANG_STD_PROCESS_H
#define NANOLANG_STD_PROCESS_H

#include <stdint.h>
#include "../../src/runtime/dyn_array.h"

/* Run a command and capture stdout/stderr
 * I execute the full command through /bin/sh, capturing through anonymous
 * file descriptors. I return [exit_code, stdout, stderr], use -1 with a
 * diagnostic on setup/read failure, and return NULL on result allocation
 * failure. Embedded NUL output is rejected; this is a text API. I impose no
 * execution timeout or output quota. The caller owns the child command's
 * side effects, including when capture/result allocation later fails.
 */
DynArray* nl_os_process_run(const char* command);
/* I release only my unique, independently owned three-string results after
 * a foreign consumer copies them. Ordinary C callers retain manual cleanup. */
bool nl_os_process_run__nano_array_release_v1(void *result);

/* Spawn a process non-blocking
 * Returns process ID (pid) or -1 on error
 */
int64_t nl_os_process_spawn(const char* command);

/* Check if a process is still running
 * Returns 1 if running, 0 if exited, -1 on error
 */
int64_t nl_os_process_is_running(int64_t pid);

/* Wait for a process to complete
 * Returns exit code of the process, or -1 on error
 */
int64_t nl_os_process_wait(int64_t pid);

/* Signal the process group created for a spawned command. */
int64_t nl_os_process_kill_group(int64_t pid, int64_t signal_number);

/* Spawn a process non-blocking with pipes for stdout/stderr capture.
 * Returns array<string> with [pid, stdout_fd, stderr_fd], ["-1","-1","-1"] on
 * setup failure/null command, or NULL when result allocation fails.
 * Both fds are set non-blocking. Caller must close them with nl_os_fd_close().
 */
DynArray* nl_os_process_spawn_with_pipes(const char* command);
bool nl_os_process_spawn_with_pipes__nano_array_release_v1(void *result);

/* Non-blocking read from a file descriptor.
 * Returns available bytes as a C string, or "" if nothing ready.
 */
const char* nl_os_fd_read_available(int64_t fd);

/* Close a file descriptor. Returns 0 on success, -1 on error. */
int64_t nl_os_fd_close(int64_t fd);

#endif /* NANOLANG_STD_PROCESS_H */
