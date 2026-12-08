/* I reject unreadable cache inputs before treating them as reusable records. */
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

enum ProbeMode { ORDINARY, OPEN_INTR, READ_INTR, STAT_ERROR, NOT_REGULAR,
                 NEGATIVE_SIZE, ZERO_SIZE, READ_ERROR, SHORT_READ, GREW, CLOSE_ERROR };
static enum ProbeMode probe_mode;
static bool probe_active, interrupted;
static int probe_fd = -1, opened, closed, reads;
static int input_open(const char *path, int flags, ...);
static int input_fstat(int fd, struct stat *st);
static ssize_t input_read(int fd, void *data, size_t size);
static int input_close(int fd);
#define open input_open
#define fstat input_fstat
#define read input_read
#define close input_close
#include "../src/module_builder.c"
#undef open
#undef fstat
#undef read
#undef close

static int input_open(const char *path, int flags, ...) {
    mode_t mode = 0;
    if (flags & O_CREAT) { va_list ap; va_start(ap, flags); mode = (mode_t)va_arg(ap, int); va_end(ap); }
    if (probe_active && probe_mode == OPEN_INTR && !interrupted) {
        interrupted = true; errno = EINTR; return -1;
    }
    int fd = open(path, flags, mode);
    if (probe_active && fd >= 0) { probe_fd = fd; ++opened; }
    return fd;
}
static int input_fstat(int fd, struct stat *st) {
    if (probe_active && fd == probe_fd && probe_mode == STAT_ERROR) { errno = EIO; return -1; }
    int result = fstat(fd, st);
    if (result == 0 && probe_active && fd == probe_fd) {
        if (probe_mode == NOT_REGULAR) st->st_mode = (st->st_mode & ~S_IFMT) | S_IFDIR;
        if (probe_mode == NEGATIVE_SIZE) st->st_size = -1;
        if (probe_mode == ZERO_SIZE) st->st_size = 0;
        if (probe_mode == GREW) { assert(st->st_size > 1); --st->st_size; }
    }
    return result;
}
static ssize_t input_read(int fd, void *data, size_t size) {
    if (probe_active && fd == probe_fd) {
        ++reads;
        if (probe_mode == READ_INTR && !interrupted) { interrupted = true; errno = EINTR; return -1; }
        if (probe_mode == READ_ERROR) { errno = EIO; return -1; }
        if (probe_mode == SHORT_READ) return 0;
    }
    return read(fd, data, size);
}
static int input_close(int fd) {
    bool tracked = probe_active && fd == probe_fd;
    int result = close(fd);
    if (tracked) {
        ++closed; probe_fd = -1;
        if (probe_mode == CLOSE_ERROR) { assert(result == 0); errno = EIO; return -1; }
    }
    return result;
}
static void write_cache(const char *path, const char *text) {
    FILE *f = fopen(path, "wb"); assert(f);
    assert(fwrite(text, 1, strlen(text), f) == strlen(text)); assert(fclose(f) == 0);
}
static void check_load(const char *module, enum ProbeMode mode, bool expected, bool no_reads) {
    probe_mode = mode; probe_active = true; interrupted = false;
    probe_fd = -1; opened = closed = reads = 0;
    cJSON *record = load_hash_cache(module);
    probe_active = false;
    assert(opened == closed);
    assert((record != NULL) == expected);
    if (no_reads) assert(reads == 0);
    if (mode == OPEN_INTR || mode == READ_INTR) assert(interrupted);
    if (record) { assert(cJSON_GetObjectItem(record, "owner")->valueint == 42); cJSON_Delete(record); }
}
int main(void) {
    const char *temporary = getenv("TMPDIR"); if (!temporary) temporary = "/tmp";
    char module[4096], build[4096], target[4096];
    assert(snprintf(module, sizeof module, "%s/nano-hash-input-XXXXXX", temporary) < (int)sizeof module);
    assert(mkdtemp(module));
    /* I keep this fixture's cache in its private root. */
    assert(unsetenv("NANO_BUILD_CACHE") == 0);
    assert(snprintf(build, sizeof build, "%s/.build", module) < (int)sizeof build);
    assert(mkdir(build, 0700) == 0);
    char *path = hash_cache_path(module); assert(path);
    check_load(module, ORDINARY, false, true);
    write_cache(path, "{\"owner\":42}");
    check_load(module, ORDINARY, true, false);
    check_load(module, OPEN_INTR, true, false);
    check_load(module, READ_INTR, true, false);
    check_load(module, STAT_ERROR, false, true);
    check_load(module, NOT_REGULAR, false, true);
    check_load(module, NEGATIVE_SIZE, false, true);
    check_load(module, ZERO_SIZE, false, true);
    check_load(module, READ_ERROR, false, false);
    check_load(module, SHORT_READ, false, false);
    check_load(module, GREW, false, false);
    check_load(module, CLOSE_ERROR, false, false);
    assert(snprintf(target, sizeof target, "%s/payload.json", module) < (int)sizeof target);
    assert(rename(path, target) == 0); assert(symlink(target, path) == 0);
    check_load(module, ORDINARY, true, false);
    assert(unlink(path) == 0 && rename(target, path) == 0);
    write_cache(path, ""); check_load(module, ORDINARY, false, true);
    write_cache(path, "{"); check_load(module, ORDINARY, false, false);
    assert(unlink(path) == 0 && mkdir(path, 0700) == 0);
    check_load(module, ORDINARY, false, true);
    assert(rmdir(path) == 0 && mkfifo(path, 0600) == 0);
    check_load(module, ORDINARY, false, true);
    assert(unlink(path) == 0);
    free(path); assert(rmdir(build) == 0 && rmdir(module) == 0);
    puts("I passed regular/symlink, directory/FIFO, interrupted/error/short/growing-read and descriptor cleanup controls.");
    return 0;
}
