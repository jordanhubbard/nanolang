#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(__APPLE__) || !defined(__aarch64__)
#error I require Darwin ARM64 for this observer
#endif
#include <errno.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef char nl_held_pid_size[(sizeof(pid_t) == 4) ? 1 : -1];

static uint64_t now_ns(void) {
    struct timespec value = {0};
    if (clock_gettime(CLOCK_MONOTONIC, &value) || value.tv_sec < 0 ||
        value.tv_nsec < 0 || value.tv_nsec >= 1000000000L) _exit(2);
    return (uint64_t)value.tv_sec * UINT64_C(1000000000) + (uint64_t)value.tv_nsec;
}

static uint64_t later_ns(uint64_t before) {
    for (unsigned int attempt = 0; attempt < 1024; ++attempt) {
        uint64_t after = now_ns();
        if (after > before) return after;
    }
    _exit(2);
}

static bool write_byte(int fd, char value) {
    ssize_t count;
    do { count = write(fd, &value, 1); } while (count < 0 && errno == EINTR);
    return count == 1;
}

static bool read_byte(int fd, char expected) {
    uint64_t deadline = now_ns() + UINT64_C(2000000000);
    for (;;) {
        uint64_t now = now_ns();
        if (now >= deadline) return false;
        int milliseconds = (int)((deadline - now + UINT64_C(999999)) / UINT64_C(1000000));
        struct pollfd item = {.fd = fd, .events = POLLIN};
        int ready = poll(&item, 1, milliseconds);
        if (ready < 0 && errno == EINTR) continue;
        if (ready != 1 || !(item.revents & (POLLIN | POLLHUP))) return false;
        char value = 0;
        ssize_t count;
        do { count = read(fd, &value, 1); } while (count < 0 && errno == EINTR);
        return count == 1 && value == expected;
    }
}

static void writer_run(int command, int ack) {
    if (!read_byte(command, 'g')) _exit(2);
    struct sigaction action;
    memset(&action, 0, sizeof action);
    action.sa_handler = SIG_DFL;
    sigemptyset(&action.sa_mask);
    sigset_t empty;
    sigemptyset(&empty);
    if (sigprocmask(SIG_SETMASK, &empty, NULL) || sigaction(SIGALRM, &action, NULL)) _exit(2);
    (void)alarm(15);
    if (!write_byte(ack, 'g')) _exit(2);
    close(command);
    close(ack);
    /* I hold only my inherited stdout/stderr, without a new session or exec. */
    for (;;) (void)pause();
}

static void stop_owned_child(pid_t child) {
    (void)kill(child, SIGKILL);
    uint64_t deadline = now_ns() + UINT64_C(2000000000);
    while (now_ns() < deadline) {
        int status = 0;
        pid_t result = waitpid(child, &status, WNOHANG);
        if (result == child || (result < 0 && errno != EINTR)) return;
        struct timespec delay = {0, 1000000};
        (void)nanosleep(&delay, NULL);
    }
}

int main(int argc, char **argv) {
    (void)argv;
    if (argc != 1 || signal(SIGCHLD, SIG_DFL) == SIG_ERR ||
        signal(SIGPIPE, SIG_IGN) == SIG_ERR) return 2;
    int command[2], ack[2];
    if (pipe(command)) return 2;
    if (pipe(ack)) { close(command[0]); close(command[1]); return 2; }
    pid_t child = fork();
    if (child < 0) return 2;
    if (!child) {
        close(command[1]); close(ack[0]); close(STDIN_FILENO);
        writer_run(command[0], ack[1]);
        _exit(2);
    }
    close(command[0]); close(ack[1]);
    pid_t group = getpgrp(), writer_group = getpgid(child);
    bool valid = group == getpid() && writer_group == group;
    if (valid) {
        printf("{\"event\":\"held-ready\",\"clock\":\"CLOCK_MONOTONIC\",\"at_ns\":%" PRIu64
               ",\"parent\":%d,\"controller\":%d,\"writer\":%d,\"pgid\":%d,\"writer_pgid\":%d}\n",
               now_ns(), getpid(), getppid(), child, group, writer_group);
        valid = fflush(stdout) == 0 && !ferror(stdout);
    }
    if (valid) valid = read_byte(STDIN_FILENO, 'g');
    uint64_t before = now_ns();
    if (valid) valid = write_byte(command[1], 'g') && read_byte(ack[0], 'g');
    if (valid) {
        printf("{\"event\":\"held-started\",\"clock\":\"CLOCK_MONOTONIC\","
               "\"before_ns\":%" PRIu64 ",\"after_ns\":%" PRIu64 "}\n", before, now_ns());
        valid = fflush(stdout) == 0 && !ferror(stdout);
    }
    if (valid) valid = read_byte(STDIN_FILENO, 'x');
    before = now_ns();
    if (valid) {
        uint64_t after = later_ns(before);
        printf("{\"event\":\"held-parent-exit\",\"clock\":\"CLOCK_MONOTONIC\","
               "\"before_ns\":%" PRIu64 ",\"after_ns\":%" PRIu64 "}\n", before, after);
        valid = fflush(stdout) == 0 && !ferror(stdout);
    }
    close(command[1]); close(ack[0]);
    if (valid) _exit(0);  /* I leave my writer to exercise the root's drain bound. */
    stop_owned_child(child);
    return 2;
}
