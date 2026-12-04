#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/event.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* I am an owned control fixture, never the product. Only I reap my child.
 * The Python owner must fail the control on any forced cleanup or bad exit. */
static volatile sig_atomic_t alarm_seen;
static void handled_alarm(int signal_number) { (void)signal_number; alarm_seen = 1; }

static uint64_t now_ns(void) {
    struct timespec ts = {0};
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) abort();
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static bool byte_write(int fd, char value) {
    ssize_t result;
    do { result = write(fd, &value, 1); } while (result < 0 && errno == EINTR);
    return result == 1;
}

static bool byte_read(int fd, char expected) {
    struct pollfd ready = {.fd = fd, .events = POLLIN};
    if (poll(&ready, 1, 2000) != 1 || !(ready.revents & POLLIN)) return false;
    char value = 0;
    ssize_t result;
    do { result = read(fd, &value, 1); } while (result < 0 && errno == EINTR);
    return result == 1 && value == expected;
}

/* I keep a named main-thread frame for the Apple happy-path control. */
__attribute__((noinline)) void nl_owned_identity_spin(int command, int marker) {
    bool announced = false;
    for (;;) {
        char value = 0;
        ssize_t got = read(command, &value, 1);
        if (!got || (got == 1 && value == 'x')) _exit(0);
        if (got == 1 && value == 'h') {
            if (!byte_write(marker, 'h')) _exit(2);
            continue;
        }
        if (got == 1 || (got < 0 && errno != EAGAIN && errno != EINTR)) _exit(2);
        if (alarm_seen && !announced) {
            if (!byte_write(marker, 'a')) _exit(2);
            announced = true;
        }
        struct timespec delay = {0, 1000000};
        (void)nanosleep(&delay, NULL);
    }
}

static void child_run(int command, int marker, const char *kind) {
    char first = 0;
    ssize_t got;
    do { got = read(command, &first, 1); } while (got < 0 && errno == EINTR);
    if (got != 1 || first == 'x') _exit(got < 0 ? 2 : 0);
    if (first != 'g') _exit(2);
    struct sigaction action;
    memset(&action, 0, sizeof action);
    action.sa_handler = !strcmp(kind, "nonfatal") ? handled_alarm : SIG_DFL;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGALRM, &action, NULL)) _exit(2);
    if (fcntl(command, F_SETFL, O_NONBLOCK) < 0) _exit(2);
    if (!strcmp(kind, "alarm") || !strcmp(kind, "nonfatal")) alarm(1);
    if (!byte_write(marker, 'g')) _exit(2);
    nl_owned_identity_spin(command, marker);
    _exit(2);
}

/* I observe NOTE_EXIT without reaping. Zero means no event in a nonblocking
 * probe; minus one means a failed/expired blocking observation. */
static int exit_note(int queue, pid_t child, bool wait) {
    uint64_t before = now_ns(), deadline = before + UINT64_C(2000000000);
    for (;;) {
        uint64_t now = now_ns();
        if (now >= deadline) return -1;
        uint64_t left = wait ? deadline - now : 0;
        struct timespec timeout = {(time_t)(left / UINT64_C(1000000000)),
                                   (long)(left % UINT64_C(1000000000))};
        struct kevent event = {0};
        int count = kevent(queue, NULL, 0, &event, 1, &timeout);
        if (count < 0 && errno == EINTR) continue;
        if (!count && !wait) return 0;
        bool valid = count == 1 && event.ident == (uintptr_t)child &&
            event.filter == EVFILT_PROC && !(event.flags & EV_ERROR) &&
            (event.fflags & NOTE_EXIT);
        printf("{\"event\":\"owned-exit-note\",\"clock\":\"CLOCK_MONOTONIC\","
               "\"before_ns\":%" PRIu64 ",\"after_ns\":%" PRIu64
               ",\"child\":%d,\"count\":%d,\"flags\":%u,\"fflags\":%u,\"valid\":%s}\n",
               before, now_ns(), child, count, (unsigned)event.flags,
               event.fflags, valid ? "true" : "false");
        fflush(stdout);
        return valid ? 1 : -1;
    }
}

int main(int argc, char **argv) {
    if (argc != 2 || (strcmp(argv[1], "live") && strcmp(argv[1], "alarm") &&
                      strcmp(argv[1], "nonfatal"))) return 2;
    if (signal(SIGPIPE, SIG_IGN) == SIG_ERR) return 2;
    int commands[2], markers[2];
    if (pipe(commands)) return 2;
    if (pipe(markers)) { close(commands[0]); close(commands[1]); return 2; }
    int queue = kqueue();
    if (queue < 0) return 2;
    pid_t child = fork();
    if (child < 0) return 2;
    if (!child) {
        close(commands[1]); close(markers[0]); close(queue);
        close(STDIN_FILENO);
        child_run(commands[0], markers[1], argv[1]);
    }
    close(commands[0]); close(markers[1]);
    struct kevent change;
    EV_SET(&change, (uintptr_t)child, EVFILT_PROC, EV_ADD | EV_ENABLE | EV_ONESHOT,
           NOTE_EXIT, 0, NULL);
    bool valid = kevent(queue, &change, 1, NULL, 0, NULL) == 0;
    bool exited = false, reaped = false, forced = false;
    int status = 0;
    if (valid) {
        printf("{\"event\":\"owned-ready\",\"parent\":%d,\"controller\":%d,"
               "\"child\":%d,\"kind\":\"%s\",\"nonfatal_fixture\":%s}\n",
               getpid(), getppid(), child, argv[1], !strcmp(argv[1], "nonfatal") ? "true" : "false");
        valid = fflush(stdout) == 0;
    }
    while (valid) {
        if (!exited) {
            int note = exit_note(queue, child, false);
            if (note < 0) { valid = false; break; }
            exited = note == 1;
        }
        struct pollfd ready = {.fd = STDIN_FILENO, .events = POLLIN};
        int available = poll(&ready, 1, 2);
        if (available < 0 && errno == EINTR) continue;
        if (available < 0) { valid = false; break; }
        if (!available) continue;
        char command = 0;
        ssize_t got = read(STDIN_FILENO, &command, 1);
        if (got < 0 && errno == EINTR) continue;
        if (got != 1 || command == 'q') break;
        if (command == 'g') {
            valid = byte_write(commands[1], 'g') && byte_read(markers[0], 'g');
        } else if (command == 'h') {
            valid = byte_write(commands[1], 'h') && byte_read(markers[0], 'h');
        } else if (command == 'a') {
            valid = !strcmp(argv[1], "nonfatal") && byte_read(markers[0], 'a');
        } else if (command == 'x' || command == 'e') {
            if (command == 'x') valid = byte_write(commands[1], 'x');
            if (valid && !exited) exited = exit_note(queue, child, true) == 1;
            valid = valid && exited;
        } else if (command == 'r' && exited && !reaped) {
            pid_t waited;
            do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
            reaped = waited == child;
            valid = reaped;
        } else valid = false;
        printf("{\"event\":\"owned-command\",\"command\":\"%c\",\"valid\":%s,"
               "\"reaped\":%s,\"wait_status\":%d,\"monotonic_ns\":%" PRIu64 "}\n",
               command, valid ? "true" : "false", reaped ? "true" : "false", status, now_ns());
        if (fflush(stdout)) valid = false;
    }
    if (!reaped) {
        if (!exited) {
            (void)byte_write(commands[1], 'x');
            exited = exit_note(queue, child, true) == 1;
        }
        if (!exited) { forced = true; (void)kill(child, SIGKILL); }
        pid_t waited;
        do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
        reaped = waited == child;
    }
    close(commands[1]); close(markers[0]); close(queue);
    printf("{\"event\":\"owned-finished\",\"valid\":%s,\"forced_cleanup\":%s,"
           "\"reaped\":%s,\"wait_status\":%d}\n", valid ? "true" : "false",
           forced ? "true" : "false", reaped ? "true" : "false", status);
    bool output_ok = fflush(stdout) == 0 && !ferror(stdout);
    return valid && !forced && reaped && output_ok ? 0 : 2;
}
