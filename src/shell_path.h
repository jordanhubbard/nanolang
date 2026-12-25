#ifndef NL_SHELL_PATH_H
#define NL_SHELL_PATH_H
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

/* I preserve paths as one literal shell word; compiler command configuration
 * remains a command fragment for compatibility with wrappers such as ccache. */
static inline char *module_quote_path(const char *path) {
    size_t length = strlen(path);
    if (length > (SIZE_MAX - 3) / 4) return NULL;
    char *quoted = malloc(length * 4 + 3);
    if (!quoted) return NULL;
    char *out = quoted;
    *out++ = '\'';
    for (const char *p = path; *p; p++) {
        if (*p == '\'') {
            memcpy(out, "'\\''", 4);
            out += 4;
        } else {
            *out++ = *p;
        }
    }
    *out++ = '\'';
    *out = '\0';
    return quoted;
}

static inline bool module_append_path_flag(char *buffer, size_t capacity, const char *prefix, const char *path) {
    size_t used = strlen(buffer);
    size_t prefix_length = strlen(prefix);
    if (used >= capacity || prefix_length >= capacity - used - 1) return false;
    char *quoted = module_quote_path(path);
    if (!quoted) return false;
    size_t length = strlen(quoted);
    bool fits = length < capacity - used - prefix_length - 1;
    if (fits) {
        buffer[used++] = ' ';
        memcpy(buffer + used, prefix, prefix_length);
        memcpy(buffer + used + prefix_length, quoted, length + 1);
    }
    free(quoted);
    return fits;
}

static inline bool module_append_include(char *buffer, size_t capacity, const char *path) {
    return module_append_path_flag(buffer, capacity, "-I", path);
}

/* Native Windows (#1685): every C compile of my runtime, module or generated
 * code uses the same POSIX compat layer that built me. I find it beside my
 * own executable (<root>/bin/x.exe -> <root>/src/platform/windows), which is
 * the source tree and the release archive layout alike. Elsewhere I add
 * nothing. */
static inline bool module_platform_compat_dir(char *out, size_t capacity) {
#ifdef _WIN32
    char exe[4096];
    ssize_t length = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (length <= 0 || (size_t)length >= sizeof(exe) - 1) return false;
    exe[length] = '\0';
    for (int level = 0; level < 2; level++) {
        char *slash = strrchr(exe, '/');
        if (!slash) return false;
        *slash = '\0';
    }
    int written = snprintf(out, capacity, "%s/src/platform/windows", exe);
    return written > 0 && (size_t)written < capacity;
#else
    (void)out; (void)capacity;
    return false;
#endif
}

static inline bool module_append_platform_cflags(char *buffer, size_t capacity) {
#ifdef _WIN32
    char dir[4096], include[4200], header[4200];
    if (!module_platform_compat_dir(dir, sizeof(dir))) return false;
    snprintf(include, sizeof(include), "%s/include", dir);
    snprintf(header, sizeof(header), "%s/nl_posix_compat.h", dir);
    return module_append_include(buffer, capacity, include) &&
           module_append_path_flag(buffer, capacity, "-include ", header);
#else
    (void)buffer; (void)capacity;
    return true;
#endif
}

/* I grow the complete link closure without silently dropping later inputs. */
static inline bool module_append_fragment(char **buffer, const char *fragment) {
    size_t used = *buffer ? strlen(*buffer) : 0;
    size_t length = strlen(fragment);
    if (length > SIZE_MAX - used - 2) return false;
    char *grown = realloc(*buffer, used + length + 2);
    if (!grown) return false;
    if (used) grown[used++] = ' ';
    memcpy(grown + used, fragment, length + 1);
    *buffer = grown;
    return true;
}

static inline bool module_append_unique_object(char **buffer, const char *path) {
    char *quoted = module_quote_path(path);
    if (!quoted) return false;
    size_t length = strlen(quoted);
    for (const char *found = *buffer ? strstr(*buffer, quoted) : NULL; found; found = strstr(found + 1, quoted)) {
        if ((found == *buffer || found[-1] == ' ') &&
            (found[length] == '\0' || found[length] == ' ')) {
            free(quoted);
            return true;
        }
    }
    bool appended = module_append_fragment(buffer, quoted);
    free(quoted);
    return appended;
}
#endif
