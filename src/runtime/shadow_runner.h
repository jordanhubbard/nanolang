#ifndef NANOLANG_SHADOW_RUNNER_H
#define NANOLANG_SHADOW_RUNNER_H

#include "shadow_timeout.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* I bound execution, not authority. Foreign calls retain the user's privileges. */
static inline int nl_run_shadow_entry(int (*entry)(void), int seconds) {
    seconds = nl_shadow_timeout_seconds(seconds);
    if (seconds < 1) return 1;
    int completion[2];
    if (pipe(completion) != 0) {
        fprintf(stderr, "I could not create the shadow completion channel\n");
        return 1;
    }
    if (fcntl(completion[0], F_SETFL, O_NONBLOCK) < 0 ||
        fcntl(completion[0], F_SETFD, FD_CLOEXEC) < 0 ||
        fcntl(completion[1], F_SETFD, FD_CLOEXEC) < 0) {
        close(completion[0]);
        close(completion[1]);
        fprintf(stderr, "I could not configure the shadow completion channel\n");
        return 1;
    }
    fflush(NULL);
#ifdef _WIN32
    /* Windows has no fork: a fresh copy of this program reaches this point and
     * runs the shadows, sharing only the completion channel (#1685). */
    pid_t child = nl_win_fork_reexec("program-shadows", &completion[1], 1);
#else
    pid_t child = fork();
#endif
    if (child < 0) {
        close(completion[0]);
        close(completion[1]);
        fprintf(stderr, "I could not start shadow execution\n");
        return 1;
    }
    if (child == 0) {
        close(completion[0]);
        if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) _exit(1);
        int result = entry();
        unsigned char done = 1;
        if (result == 0 && write(completion[1], &done, 1) != 1) result = 1;
        close(completion[1]);
        fflush(NULL);
        _exit(result);
    }
    close(completion[1]);
    int status = 0;
    int supervised = nl_shadow_supervise_child(child, seconds, &status);
    if (supervised != NL_SHADOW_CHILD_EXITED) {
        close(completion[0]);
        if (supervised == NL_SHADOW_CHILD_WAIT_FAILED)
            fprintf(stderr, "I could not wait for shadow execution\n");
        else if (supervised == NL_SHADOW_CHILD_CLOCK_FAILED)
            fprintf(stderr, "I could not measure the shadow deadline\n");
        else fprintf(stderr, "I stopped shadow execution after %d seconds\n", seconds);
        return 1;
    }
    unsigned char done = 0;
    int completed = read(completion[0], &done, 1) == 1 && done == 1;
    close(completion[0]);
    if (!completed || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "I rejected failed shadow execution\n");
        return 1;
    }
    return 0;
}

#endif
