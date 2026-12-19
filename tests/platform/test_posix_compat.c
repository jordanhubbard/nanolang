/* I check the POSIX behaviour my toolchain relies on (#1685).
 *
 * On Windows this exercises src/platform/windows/nl_posix_compat.c, which the
 * Makefile force-includes; on Linux and macOS the same assertions hold for
 * the native libc, so the test documents one contract for every platform.
 * It needs a POSIX sh on PATH for system(), popen() and spawned shells. */
#include "nanovm/ffi_dispatch_generated.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef _WIN32
extern char **environ;
#endif

static int failures = 0;
static int checks = 0;
#define CHECK(cond, what) do { checks++; if (!(cond)) { failures++; \
    fprintf(stderr, "FAIL %s:%d %s (errno %d: %s)\n", __FILE__, __LINE__, what, errno, strerror(errno)); } } while (0)

static char scratch[1024];

static void path_in(char *out, size_t size, const char *name) {
    snprintf(out, size, "%s/%s", scratch, name);
}

static int write_file(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fputs(text, f);
    return fclose(f);
}

static void test_realpath_and_rename(void) {
    char *here = realpath(".", NULL);
    CHECK(here && strchr(here, '\\') == NULL, "realpath yields a forward-slash path");
    free(here);
    char a[1100], b[1100];
    path_in(a, sizeof a, "a.txt");
    path_in(b, sizeof b, "b.txt");
    CHECK(write_file(a, "new") == 0 && write_file(b, "old") == 0, "write rename fixtures");
    CHECK(rename(a, b) == 0, "rename replaces an existing file");
    FILE *f = fopen(b, "rb");
    char got[8] = {0};
    CHECK(f && fread(got, 1, sizeof got - 1, f) == 3 && strcmp(got, "new") == 0, "renamed content");
    if (f) fclose(f);
    CHECK(access(b, F_OK) == 0 && access(a, F_OK) != 0, "rename moved the file");
}

static void test_memstream_and_getline(void) {
    char *buffer = NULL;
    size_t size = 0;
    FILE *stream = open_memstream(&buffer, &size);
    CHECK(stream != NULL, "open_memstream");
    if (!stream) return;
    fprintf(stream, "line one\nline %d\n", 2);
    CHECK(fclose(stream) == 0, "close memstream");
    CHECK(buffer && size == 16 && strcmp(buffer, "line one\nline 2\n") == 0, "memstream contents");
    free(buffer);

    char path[1100];
    path_in(path, sizeof path, "lines.txt");
    CHECK(write_file(path, "alpha\nbeta\n") == 0, "write getline fixture");
    FILE *in = fopen(path, "rb");
    char *line = NULL;
    size_t capacity = 0;
    CHECK(in && getline(&line, &capacity, in) == 6 && strcmp(line, "alpha\n") == 0, "getline first");
    CHECK(in && getline(&line, &capacity, in) == 5 && strcmp(line, "beta\n") == 0, "getline second");
    CHECK(in && getline(&line, &capacity, in) == -1, "getline end");
    free(line);
    if (in) fclose(in);
}

static void test_positioned_io_and_fcntl(void) {
    char path[1100];
    path_in(path, sizeof path, "io.bin");
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    CHECK(fd >= 0, "open for pread/pwrite");
    if (fd < 0) return;
    CHECK(pwrite(fd, "0123456789", 10, 0) == 10, "pwrite");
    char got[4] = {0};
    CHECK(pread(fd, got, 3, 4) == 3 && memcmp(got, "456", 3) == 0, "pread at offset");
    int copy = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    CHECK(copy >= 3, "F_DUPFD_CLOEXEC honours the floor");
    CHECK(fcntl(copy, F_GETFD) & FD_CLOEXEC, "duplicate is close-on-exec");
    CHECK(dprintf(copy, "%s", "") == 0, "dprintf");
    close(copy);
    CHECK(fsync(fd) == 0, "fsync a file");
    close(fd);
}

static void test_directory_descriptors(void) {
    int dir = open(scratch, O_RDONLY | O_DIRECTORY);
    CHECK(dir >= 0, "open a directory");
    if (dir < 0) return;
    CHECK(mkdirat(dir, "sub", 0700) == 0, "mkdirat");
    int sub = openat(dir, "sub", O_RDONLY | O_DIRECTORY);
    CHECK(sub >= 0, "openat a subdirectory");
    int file = openat(sub, "f.txt", O_WRONLY | O_CREAT | O_EXCL, 0600);
    CHECK(file >= 0 && write(file, "x", 1) == 1, "openat creates a file");
    if (file >= 0) close(file);
    struct stat st;
    CHECK(fstat(sub, &st) == 0 && S_ISDIR(st.st_mode), "fstat a directory descriptor");
    DIR *listing = fdopendir(sub);
    int seen = 0;
    struct dirent *entry;
    while (listing && (entry = readdir(listing)) != NULL)
        if (strcmp(entry->d_name, "f.txt") == 0) seen = 1;
    CHECK(listing && seen, "fdopendir lists the new file");
    CHECK(listing && dirfd(listing) >= 0, "dirfd of an adopted stream");
    if (listing) closedir(listing);
    CHECK(unlinkat(dir, "sub/f.txt", 0) == 0, "unlinkat a file");
    CHECK(unlinkat(dir, "sub", AT_REMOVEDIR) == 0, "unlinkat a directory");
    close(dir);
}

static void test_shell_and_spawn(void) {
    int status = system("exit 3");
    CHECK(status != -1 && WIFEXITED(status) && WEXITSTATUS(status) == 3, "system exit status");
    status = system("test \"$(printf '%s' 'a b')\" = 'a b' 2>/dev/null");
    CHECK(status == 0, "system runs POSIX sh syntax");

    FILE *pipe_in = popen("printf 'abc'", "r");
    char got[8] = {0};
    CHECK(pipe_in && fread(got, 1, sizeof got - 1, pipe_in) == 3 && strcmp(got, "abc") == 0, "popen read");
    CHECK(pipe_in && pclose(pipe_in) == 0, "pclose status");

    int fds[2];
    CHECK(pipe(fds) == 0, "pipe");
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, fds[1], 1);
    char *argv[] = { "sh", "-c", "printf 'spawned %s' \"$0\"; exit 5", "ok", NULL };
    pid_t child = -1;
    CHECK(posix_spawnp(&child, "sh", &actions, NULL, argv, environ) == 0, "posix_spawnp sh");
    posix_spawn_file_actions_destroy(&actions);
    close(fds[1]);
    char out[32] = {0};
    ssize_t total = 0, n;
    while ((n = read(fds[0], out + total, sizeof out - 1 - (size_t)total)) > 0) total += n;
    close(fds[0]);
    CHECK(strcmp(out, "spawned ok") == 0, "spawned child wrote through the redirected pipe");
    CHECK(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 5,
          "waitpid exit status");

    char *sleeper[] = { "sh", "-c", "sleep 30", NULL };
    CHECK(posix_spawnp(&child, "sh", NULL, NULL, sleeper, environ) == 0, "spawn a sleeper");
    CHECK(waitpid(child, &status, WNOHANG) == 0, "WNOHANG reports a running child");
    CHECK(kill(child, SIGKILL) == 0, "kill");
    CHECK(waitpid(child, &status, 0) == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL,
          "killed child reports SIGKILL");
}

static void test_sockets_and_poll(void) {
    int pair[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "socketpair");
    struct pollfd idle = { pair[1], POLLIN, 0 };
    CHECK(poll(&idle, 1, 0) == 0, "poll: nothing to read yet");
    CHECK(send(pair[0], "ping", 4, 0) == 4, "send");
    struct pollfd ready = { pair[1], POLLIN, 0 };
    CHECK(poll(&ready, 1, 2000) == 1 && (ready.revents & POLLIN), "poll: readable");
    char got[8] = {0};
    CHECK(recv(pair[1], got, 4, 0) == 4 && strcmp(got, "ping") == 0, "recv");
    CHECK(write(pair[1], "pong", 4) == 4, "write() on a socket descriptor");
    memset(got, 0, sizeof got);
    CHECK(read(pair[0], got, 4) == 4 && strcmp(got, "pong") == 0, "read() on a socket descriptor");
    close(pair[0]);
    close(pair[1]);

    int fds[2];
    CHECK(pipe(fds) == 0, "pipe for poll");
    struct pollfd p = { fds[0], POLLIN, 0 };
    CHECK(poll(&p, 1, 0) == 0, "poll: empty pipe");
    CHECK(write(fds[1], "z", 1) == 1, "write pipe");
    CHECK(poll(&p, 1, 1000) == 1 && (p.revents & POLLIN), "poll: pipe readable");
    close(fds[1]);
    close(fds[0]);
}

static void test_environment_and_entropy(void) {
    CHECK(setenv("NL_COMPAT_TEST", "value", 1) == 0 && strcmp(getenv("NL_COMPAT_TEST"), "value") == 0, "setenv");
    CHECK(setenv("NL_COMPAT_TEST", "other", 0) == 0 && strcmp(getenv("NL_COMPAT_TEST"), "value") == 0,
          "setenv without overwrite");
    CHECK(unsetenv("NL_COMPAT_TEST") == 0 && getenv("NL_COMPAT_TEST") == NULL, "unsetenv");
    unsigned char a[32] = {0}, b[32] = {0};
    CHECK(getentropy(a, sizeof a) == 0 && getentropy(b, sizeof b) == 0 && memcmp(a, b, sizeof a) != 0,
          "getentropy");
}

#ifdef _WIN32
/* The re-executing fork reaches this same call site in a fresh process. */
static void test_windows_process_group(void) {
    int channel[2];
    int opened = pipe(channel);
    CHECK(opened == 0, "pipe for grouped process");
    if (opened) return;
    pid_t child = nl_win_spawn_shell_group("sleep 30 & printf ready; wait", channel[1], -1, 1);
    close(channel[1]);
    CHECK(child > 0, "start a process in a Windows job");
    if (child > 0) {
        struct pollfd events = {.fd = channel[0], .events = POLLIN};
        char ready[5] = {0};
        size_t received = 0;
        while (received < sizeof ready && poll(&events, 1, 2000) == 1 && (events.revents & POLLIN)) {
            ssize_t bytes = nl_win_read_available(channel[0], ready + received, sizeof ready - received);
            if (bytes <= 0) break;
            received += (size_t)bytes;
        }
        CHECK(received == sizeof ready && memcmp(ready, "ready", sizeof ready) == 0,
              "read pipe data without waiting for child exit");
        CHECK(nl_win_child_running(child) == 1, "observe a running child without reaping");
        CHECK(kill(-child, SIGTERM) == 0, "terminate the Windows job");
        int status = 0;
        CHECK(waitpid(child, &status, 0) == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGTERM,
              "reap and retain the requested termination status");
        CHECK(nl_win_child_running(child) < 0, "observe that the child was reaped");
        CHECK(poll(&events, 1, 2000) == 1 && (events.revents & POLLHUP),
              "descendants do not keep the stdout pipe open");
    }
    close(channel[0]);
}

static void test_reexec_fork(void) {
    int channel[2];
    CHECK(pipe(channel) == 0, "pipe for re-exec fork");
    fflush(NULL);
    pid_t child = nl_win_fork_reexec("posix-compat-test", &channel[1], 1);
    if (child == 0) {
        const char message[] = "from child";
        ssize_t written = write(channel[1], message, sizeof message - 1);
        fflush(NULL);
        _exit(written == (ssize_t)(sizeof message - 1) ? 7 : 1);
    }
    CHECK(child > 0, "re-exec fork started a child");
    close(channel[1]);
    char got[32] = {0};
    ssize_t total = 0, n;
    while ((n = read(channel[0], got + total, sizeof got - 1 - (size_t)total)) > 0) total += n;
    close(channel[0]);
    int status = 0;
    CHECK(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 7,
          "re-exec child exit status");
    CHECK(strcmp(got, "from child") == 0, "re-exec child wrote to the shared descriptor");
}
#endif

static double test_mixed_ffi_value(int64_t integer, double fraction) {
    return integer + fraction;
}

static void test_mixed_ffi_width(void) {
    FfiArgSlot args[] = {{.i = INT64_C(4294967299)}, {.is_float = 1, .f = 0.5}};
    double result = 0.0;
    CHECK(ffi_dispatch_fp((void *)test_mixed_ffi_value, args, 2, &result) &&
          result == 4294967299.5, "mixed FFI keeps all 64 integer bits");
}

int main(void) {
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = "/tmp";
    snprintf(scratch, sizeof scratch, "%s/nl_posix_compat_XXXXXX", tmp);
    if (!mkdtemp(scratch)) {
        fprintf(stderr, "FAIL mkdtemp %s: %s\n", scratch, strerror(errno));
        return 1;
    }
#ifdef _WIN32
    test_reexec_fork();
    test_windows_process_group();
#endif
    test_realpath_and_rename();
    test_memstream_and_getline();
    test_positioned_io_and_fcntl();
    test_directory_descriptors();
    test_shell_and_spawn();
    test_sockets_and_poll();
    test_environment_and_entropy();
    test_mixed_ffi_width();
    char command[1200];
    snprintf(command, sizeof command, "rm -rf '%s'", scratch);
    CHECK(system(command) == 0, "remove scratch directory");
    printf("posix compat: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
