#ifndef NANOLANG_FFI_PATH_H
#define NANOLANG_FFI_PATH_H

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#if defined(_WIN32)
#define NL_FFI_LIBRARY_EXTENSION "dll"
#elif defined(__APPLE__)
#define NL_FFI_LIBRARY_EXTENSION "dylib"
#else
#define NL_FFI_LIBRARY_EXTENSION "so"
#endif

/* I use the canonical, forward-slash paths produced by realpath. A Windows
 * drive-relative path (C:module.dll) would depend on process state. */
static inline bool nl_ffi_artifact_path(const char *path, size_t length) {
    if (!path || !length) return false;
#ifdef _WIN32
    if (length > 2 && path[0] == '/' && path[1] == '/') return true;
    if (length < 3) return false;
    bool drive = (path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z');
    return drive && path[1] == ':' && path[2] == '/';
#else
    return path[0] == '/';
#endif
}

static inline bool nl_ffi_artifact_absolute(const char *path) {
    return path && nl_ffi_artifact_path(path, strlen(path));
}

#endif
