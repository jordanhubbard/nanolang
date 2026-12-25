/* I retain capture errors, interrupted syscalls and descriptor cleanup. */
#define _GNU_SOURCE 1
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
static int mode, calls, temp_calls;
static FILE *controlled_tmpfile(void) {
    ++temp_calls;
    if ((mode == 1 && temp_calls == 1) || (mode == 2 && temp_calls == 2)) {
        errno = EMFILE; return NULL;
    }
    return tmpfile();
}
static pid_t controlled_fork(void) {
    if (mode == 3) { errno = EAGAIN; return -1; }
    return fork();
}
static int controlled_fstat(int fd, struct stat *status) {
    if (mode == 4) { errno = EIO; return -1; }
    int result = fstat(fd, status);
    if (!result && mode == 12) status->st_size = -1;
    return result;
}
static ssize_t controlled_pread(int fd, void *data, size_t size, off_t offset) {
    if (mode == 5 && !calls++) { errno = EINTR; return -1; }
    if (mode == 6) return 0;
    return pread(fd, data, size, offset);
}
static pid_t controlled_waitpid(pid_t child, int *status, int flags) {
    if (mode == 7 && !calls++) { errno = EINTR; return -1; }
    pid_t result = waitpid(child, status, flags);
    if (mode == 8) { errno = ECHILD; return -1; }
    return result;
}
static void *controlled_malloc(size_t size) {
    if (mode == 13 && !calls++) return NULL;
    return malloc(size);
}
#define tmpfile controlled_tmpfile
#define fork controlled_fork
#define fstat controlled_fstat
#define pread controlled_pread
#define waitpid controlled_waitpid
#define malloc controlled_malloc
#include "process_capture_text.h"
#undef tmpfile
#undef fork
#undef fstat
#undef pread
#undef waitpid
#undef malloc

static int descriptors(void) {
    int count = 0;
    for (int fd = 0; fd < 1024; ++fd) count += fcntl(fd, F_GETFD) != -1;
    return count;
}
static void check(int selected, const char *command, int code, const char *out, const char *err) {
    mode = selected; calls = temp_calls = 0;
    int before = descriptors();
    NanoProcessCapture result = nl_process_capture_text(command);
    assert(result.code == code);
    assert(result.out && !strcmp(result.out, out));
    assert(result.err && !strcmp(result.err, err));
    free(result.out); free(result.err);
    assert(descriptors() == before);
    if (selected == 5 || selected == 7 || selected == 13) assert(calls >= 2);
    printf("I pass capture mode %d.\n", selected);
}
int main(void) {
    check(0, "printf out; printf err >&2; exit 7", 7, "out", "err");
    check(1, "exit 0", -1, "", "I could not create capture files");
    check(2, "exit 0", -1, "", "I could not create capture files");
    check(3, "exit 0", -1, "", "I could not start the command");
    const char *read_error = "I could not read captured text (I reject embedded NUL bytes)";
    check(4, "printf out", -1, "", read_error);
    check(5, "printf out", 0, "out", "");
    check(6, "printf out", -1, "", read_error);
    check(7, "printf out", 0, "out", "");
    check(8, "exit 0", -1, "", "I could not wait for the command");
    check(9, "kill -TERM $$", -1, "", "");
    check(10, "printf 'a\\000b'", -1, "", read_error);
    check(11, NULL, -1, "", "I require a command");
    check(12, "printf out", -1, "", read_error);
    check(13, "printf out", -1, "", read_error);
    int saved[3];
    for (int fd = 0; fd < 3; ++fd) { saved[fd] = dup(fd); assert(saved[fd] >= 3); }
    fflush(NULL);
    for (int fd = 0; fd < 3; ++fd) close(fd);
    mode = 0; calls = temp_calls = 0;
    int before = descriptors();
    NanoProcessCapture result = nl_process_capture_text("printf closed-out; printf closed-err >&2; exit 23");
    assert(result.code == 23 && result.out && !strcmp(result.out, "closed-out"));
    assert(result.err && !strcmp(result.err, "closed-err"));
    free(result.out); free(result.err);
    assert(descriptors() == before);
    for (int fd = 0; fd < 3; ++fd) { assert(dup2(saved[fd], fd) == fd); close(saved[fd]); }
    puts("I pass capture with all three standard descriptors closed.");
    return 0;
}
