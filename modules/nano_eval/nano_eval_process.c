#define _POSIX_C_SOURCE 200809L

#include "nano_eval_process.h"
#include "nano_eval_ipc.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef _WIN32
#include <windows.h>
#else
extern char **environ;
#endif

int ne_find_program(const char *env, const char *fallback, char *path, size_t size) {
    const char *override = getenv(env);
    const char *candidates[] = {override, fallback};
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        if (!candidates[i] || !*candidates[i]) continue;
        int length = snprintf(path, size, "%s", candidates[i]);
        if (length >= 0 && (size_t)length < size && access(path, X_OK) == 0) return 0;
#ifdef _WIN32
        length = snprintf(path, size, "%s" NE_EXE, candidates[i]);
        if (length >= 0 && (size_t)length < size && access(path, X_OK) == 0) return 0;
#endif
    }
    return -1;
}

static int open_pipe(int ends[2]) {
    if (pipe(ends) != 0) return -1;
#ifndef _WIN32
    for (int i = 0; i < 2; i++) {
        if (ends[i] <= STDERR_FILENO) {
            int fd = fcntl(ends[i], F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
            if (fd < 0) return -1;
            close(ends[i]);
            ends[i] = fd;
        } else if (fcntl(ends[i], F_SETFD, FD_CLOEXEC) < 0) {
            return -1;
        }
    }
#endif
    return 0;
}

static int configure_writer(int fd) {
#ifdef _WIN32
    DWORD mode = PIPE_NOWAIT;
    return SetNamedPipeHandleState((HANDLE)_get_osfhandle(fd), &mode, NULL, NULL) ? 0 : -1;
#else
    return fcntl(fd, F_SETFL, O_NONBLOCK);
#endif
}

static int spawn_group(pid_t *pid, const posix_spawn_file_actions_t *actions, char *const argv[]) {
#ifdef _WIN32
    return nl_win_spawn_group(pid, argv[0], actions, argv);
#else
    posix_spawnattr_t attr;
    int rc = posix_spawnattr_init(&attr);
    if (rc != 0) return rc;
    rc = posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
    if (rc == 0) rc = posix_spawnattr_setpgroup(&attr, 0);
    if (rc == 0) rc = posix_spawn(pid, argv[0], actions, &attr, argv, environ);
    posix_spawnattr_destroy(&attr);
    return rc;
#endif
}

/* I use a binary request/reply pipe pair for the worker. With no request
 * pipe, I capture both output streams and give the child no editor input. */
int ne_spawn(char *const argv[], pid_t *pid, int *input, int *output) {
    int request[2] = {-1, -1};
    int reply[2] = {-1, -1};
    posix_spawn_file_actions_t actions;
    int rc = posix_spawn_file_actions_init(&actions);
    if (rc != 0) return -1;
    if (open_pipe(reply) != 0 ||
        (input && (open_pipe(request) != 0 || configure_writer(request[1]) != 0))) {
        rc = -1;
        goto done;
    }

    if (input) {
        rc = posix_spawn_file_actions_adddup2(&actions, request[0], STDIN_FILENO);
    } else {
        rc = posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    }
    if (rc == 0) rc = posix_spawn_file_actions_adddup2(&actions, reply[1], STDOUT_FILENO);
    if (rc == 0 && !input) rc = posix_spawn_file_actions_adddup2(&actions, reply[1], STDERR_FILENO);
    if (rc == 0) rc = spawn_group(pid, &actions, argv);
    if (rc == 0) {
        *output = reply[0];
        reply[0] = -1;
        if (input) {
            *input = request[1];
            request[1] = -1;
        }
    }

done:
    posix_spawn_file_actions_destroy(&actions);
    for (int i = 0; i < 2; i++) {
        if (request[i] >= 0) close(request[i]);
        if (reply[i] >= 0) close(reply[i]);
    }
    return rc == 0 ? 0 : -1;
}

void ne_terminate(pid_t pid) {
    if (kill(-pid, SIGKILL) != 0) kill(pid, SIGKILL);
    while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) {}
}

int ne_wait_until(pid_t pid, int *status, int64_t deadline) {
    for (;;) {
        pid_t result = waitpid(pid, status, WNOHANG);
        if (result == pid) return 0;
        if (result < 0 && errno != EINTR) return -1;
        int64_t remaining = deadline - ne_now_ms();
        if (remaining <= 0) {
            errno = ETIMEDOUT;
            return -1;
        }
        poll(NULL, 0, remaining < 10 ? (int)remaining : 10);
    }
}
