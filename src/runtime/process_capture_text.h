#ifndef NANO_PROCESS_CAPTURE_TEXT_H
#define NANO_PROCESS_CAPTURE_TEXT_H
/* I share capture semantics while each backend owns its result storage. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <errno.h>

typedef struct { int code; char *out; char *err; } NanoProcessCapture;

static NanoProcessCapture nl_process_capture_error(const char *message) {
    return (NanoProcessCapture){-1, strdup(""), strdup(message)};
}

/* I retain anonymous temporary-file descriptors, never reopen capture paths.
 * Moving them above stderr also handles callers with closed standard fds. */
static int nl_process_capture_file(void) {
    FILE *file = tmpfile();
    if (!file) return -1;
    int fd = fcntl(fileno(file), F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
    fclose(file);
    return fd;
}

static char *nl_process_read_capture(int fd) {
    struct stat st;
    if (fstat(fd, &st) || st.st_size < 0 || (uintmax_t)st.st_size >= SIZE_MAX) return NULL;
    size_t length = (size_t)st.st_size;
    char *text = malloc(length + 1);
    if (!text) return NULL;
    size_t done = 0;
    while (done < length) {
        size_t chunk = length - done;
        if (chunk > 65536) chunk = 65536;
        ssize_t n = pread(fd, text + done, chunk, (off_t)done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { free(text); return NULL; }
        done += (size_t)n;
    }
    if (memchr(text, 0, length)) { free(text); return NULL; }
    text[length] = 0;
    return text;
}

static inline NanoProcessCapture nl_process_capture_text(const char* command) {
    if (!command) return nl_process_capture_error("I require a command");
    int out = nl_process_capture_file(), err = nl_process_capture_file();
    if (out < 0 || err < 0) {
        if (out >= 0) close(out);
        if (err >= 0) close(err);
        return nl_process_capture_error("I could not create capture files");
    }
    pid_t child = fork();
    if (child == 0) {
        if (dup2(out, STDOUT_FILENO) < 0 || dup2(err, STDERR_FILENO) < 0) _exit(127);
        close(out); close(err);
        execl("/bin/sh", "sh", "-c", command, (char *)NULL);
        const char message[] = "I could not execute the shell command.\n";
        ssize_t diagnostic_written = write(STDERR_FILENO, message, sizeof(message) - 1);
        (void)diagnostic_written;
        _exit(127);
    }
    if (child < 0) {
        close(out); close(err);
        return nl_process_capture_error("I could not start the command");
    }
    int status;
    pid_t waited;
    do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    if (waited != child) {
        close(out); close(err);
        return nl_process_capture_error("I could not wait for the command");
    }
    char *stdout_text = nl_process_read_capture(out), *stderr_text = nl_process_read_capture(err);
    close(out); close(err);
    if (!stdout_text || !stderr_text) {
        free(stdout_text); free(stderr_text);
        return nl_process_capture_error("I could not read captured text (I reject embedded NUL bytes)");
    }
    return (NanoProcessCapture){WIFEXITED(status) ? WEXITSTATUS(status) : -1,
                                stdout_text, stderr_text};
}
#endif
