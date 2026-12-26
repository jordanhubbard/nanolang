#ifndef NANOLANG_SHADOW_TIMEOUT_H
#define NANOLANG_SHADOW_TIMEOUT_H

#include <errno.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>

/* Instrumented test jobs may request more time, but never unbounded execution. */
static inline int nl_shadow_timeout_seconds(int default_seconds) {
    const char *value = getenv("NANO_SHADOW_TIMEOUT_SECONDS");
    if (!value) return default_seconds;
    unsigned seconds = 0;
    const char *cursor = value;
    while (*cursor >= '0' && *cursor <= '9') {
        seconds = seconds * 10 + (unsigned)(*cursor++ - '0');
        if (seconds > 300) break;
    }
    if (cursor == value || *cursor || seconds == 0 || seconds > 300) {
        fprintf(stderr, "I require NANO_SHADOW_TIMEOUT_SECONDS to be an integer from 1 to 300.\n");
        return -1;
    }
    return (int)seconds;
}

enum {
    NL_SHADOW_CHILD_EXITED = 0,
    NL_SHADOW_CHILD_TIMED_OUT = 1,
    NL_SHADOW_CHILD_CLOCK_FAILED = 2,
    NL_SHADOW_CHILD_WAIT_FAILED = 3
};

/* I poll a shadow child until it exits or its deadline passes. I measure the
 * clock after every poll, including the one that reaps the child: a reap I
 * first observe after the deadline (for example because I was stopped during
 * my polling sleep) is late, and a clock failure is never treated as on time.
 * I kill and reap only a child I have not already reaped. On WAIT_FAILED errno
 * holds the waitpid error. */
static inline int nl_shadow_supervise_child_with_start(pid_t child, int seconds, int *status,
        struct timespec *observed_start, bool *observed_start_ok) {
    struct timespec start, now, pause = {0, 10000000};
    int clock_ok = clock_gettime(CLOCK_MONOTONIC, &start) == 0;
    if (observed_start_ok) {
        *observed_start_ok = clock_ok;
        if (clock_ok) *observed_start = start;
    }
    for (;;) {
        pid_t waited = waitpid(child, status, WNOHANG);
        if (waited < 0 && errno != EINTR) return NL_SHADOW_CHILD_WAIT_FAILED;
        int clock_failed = !clock_ok || clock_gettime(CLOCK_MONOTONIC, &now) != 0;
        int expired = !clock_failed && (now.tv_sec - start.tv_sec > seconds ||
            (now.tv_sec - start.tv_sec == seconds && now.tv_nsec >= start.tv_nsec));
        int outcome = clock_failed ? NL_SHADOW_CHILD_CLOCK_FAILED :
            expired ? NL_SHADOW_CHILD_TIMED_OUT : NL_SHADOW_CHILD_EXITED;
        if (waited == child) return outcome;
        if (outcome != NL_SHADOW_CHILD_EXITED) {
            kill(child, SIGKILL);
            do { waited = waitpid(child, status, 0); } while (waited < 0 && errno == EINTR);
            return waited < 0 ? NL_SHADOW_CHILD_WAIT_FAILED : outcome;
        }
        nanosleep(&pause, NULL);
    }
}

static inline int nl_shadow_supervise_child(pid_t child, int seconds, int *status) {
    return nl_shadow_supervise_child_with_start(child, seconds, status, NULL, NULL);
}

#endif
