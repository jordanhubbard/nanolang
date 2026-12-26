#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE 1
/* I observe my native compiler supervisor with a scaled monotonic clock so
 * the unchanged 120-second budget elapses after 1.2 real seconds. */
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static struct timespec base;
static bool based;
static int scaled_clock(clockid_t id, struct timespec *out) {
    struct timespec now;
    if (clock_gettime(id, &now)) return -1;
    if (!based) { base = now; based = true; }
    long double real = (long double)(now.tv_sec - base.tv_sec) + (now.tv_nsec - base.tv_nsec) / 1e9L;
    long double fake = real * 100.0L;
    out->tv_sec = base.tv_sec + (time_t)fake;
    out->tv_nsec = base.tv_nsec;
    return 0;
}
#define clock_gettime scaled_clock
#include "runtime/native_compile.h"
#undef clock_gettime

static bool run(const char *command) { based = false; return compile_native(command); }

int main(void) {
    char directory[] = "/tmp/nano-native-compile-XXXXXX";
    assert(mkdtemp(directory));
    char marker[512], command[1024];
    assert(snprintf(marker, sizeof marker, "%s/escaped", directory) < (int)sizeof marker);

    assert(run("exit 0"));
    assert(!run("exit 3"));
    /* A compiler still running at the deadline fails and loses its descendants. */
    assert(snprintf(command, sizeof command, "(sleep 2; : > '%s') & sleep 5", marker) < (int)sizeof command);
    struct timespec before, after;
    assert(clock_gettime(CLOCK_MONOTONIC, &before) == 0);
    assert(!run(command));
    assert(clock_gettime(CLOCK_MONOTONIC, &after) == 0);
    assert(after.tv_sec - before.tv_sec < 4);
    /* A compiler that finishes while I am stopped is reaped after the deadline. */
    assert(snprintf(command, sizeof command,
        "(sleep 2; kill -CONT %ld) </dev/null >/dev/null 2>&1 & kill -STOP $PPID; exit 0", (long)getpid()) < (int)sizeof command);
    assert(!run(command));
    /* The same compiler resumed before the deadline still succeeds. */
    assert(snprintf(command, sizeof command,
        "(sleep 0.3; kill -CONT %ld) </dev/null >/dev/null 2>&1 & kill -STOP $PPID; exit 0", (long)getpid()) < (int)sizeof command);
    assert(run(command));
    struct timespec settle = {2, 500000000};
    nanosleep(&settle, NULL);
    assert(access(marker, F_OK) != 0);
    assert(rmdir(directory) == 0);
    puts("I refuse native compilation reaped after my unchanged 120-second budget.");
    return 0;
}
