#ifndef NL_SELF_EXE_H
#define NL_SELF_EXE_H
/* I find my own executable and, from it, my project root.
 *
 * My binaries live at <root>/bin/<name>, and my runtime sources and modules
 * live under <root>. A shell that finds me on PATH passes argv[0] as the bare
 * name ("nanoc"), and realpath() would resolve that against the working
 * directory, so I ask the operating system first: /proc/self/exe on Linux,
 * _NSGetExecutablePath on macOS, or GetModuleFileName on Windows. Only when
 * that fails do I fall back to argv[0], resolved directly when it names a path and searched on PATH when it
 * is a bare name. Every path I return has symlinks resolved, so a symlink to
 * my binary (for example /usr/local/bin/nanoc -> <root>/bin/nanoc_c) still
 * finds <root>. */
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static inline bool nl_self_exe_copy(char *out, size_t out_size, const char *path) {
    size_t n = strlen(path);
    if (n >= out_size) return false;
    memcpy(out, path, n + 1);
    return true;
}

/* I search PATH for a bare command name the way execvp would. */
static inline bool nl_self_exe_search_path(const char *name, char *out, size_t out_size) {
    const char *search = getenv("PATH");
    size_t name_len = strlen(name);
    char candidate[PATH_MAX];
    char resolved[PATH_MAX];
    if (!search || name_len == 0) return false;
    for (const char *part = search; part;) {
        const char *end = strchr(part, ':');
        size_t dir_len = end ? (size_t)(end - part) : strlen(part);
        const char *dir = dir_len ? part : ".";
        if (!dir_len) dir_len = 1;
        if (dir_len + 1 + name_len < sizeof candidate) {
            memcpy(candidate, dir, dir_len);
            candidate[dir_len] = '/';
            memcpy(candidate + dir_len + 1, name, name_len + 1);
            if (access(candidate, X_OK) == 0 && realpath(candidate, resolved) &&
                nl_self_exe_copy(out, out_size, resolved)) {
                return true;
            }
        }
        part = end ? end + 1 : NULL;
    }
    return false;
}

/* I write the canonical path of my running executable into out. */
static inline bool nl_self_exe_path(const char *argv0, char *out, size_t out_size) {
    char candidate[PATH_MAX];
    char resolved[PATH_MAX];
#if defined(__APPLE__)
    uint32_t size = sizeof candidate;
    if (_NSGetExecutablePath(candidate, &size) == 0 && realpath(candidate, resolved) &&
        nl_self_exe_copy(out, out_size, resolved)) {
        return true;
    }
#elif defined(__linux__)
    ssize_t size = readlink("/proc/self/exe", candidate, sizeof candidate - 1);
    if (size > 0 && (size_t)size < sizeof candidate - 1) {
        candidate[size] = '\0';
        if (realpath(candidate, resolved) && nl_self_exe_copy(out, out_size, resolved)) {
            return true;
        }
    }
#elif defined(_WIN32)
    if (nl_win_self_exe(candidate, sizeof candidate) == 0 && realpath(candidate, resolved) &&
        nl_self_exe_copy(out, out_size, resolved)) {
        return true;
    }
#endif
    (void)candidate;
    if (!argv0 || !argv0[0]) return false;
    if (strchr(argv0, '/')) {
        return realpath(argv0, resolved) && nl_self_exe_copy(out, out_size, resolved);
    }
    return nl_self_exe_search_path(argv0, out, out_size);
}

/* I strip "/bin/<name>" from my executable path to find my project root.
 * Returns false (leaving out untouched) when I cannot find my executable. */
static inline bool nl_self_project_root(const char *argv0, char *out, size_t out_size) {
    char exe[PATH_MAX];
    if (!nl_self_exe_path(argv0, exe, sizeof exe)) return false;
    char *slash = strrchr(exe, '/');
    if (!slash) return false;
    *slash = '\0';                      /* <root>/bin/nanoc_c -> <root>/bin */
    slash = strrchr(exe, '/');
    if (!slash) return false;
    if (slash == exe) slash[1] = '\0';  /* /bin -> / */
    else *slash = '\0';                 /* <root>/bin -> <root> */
    return nl_self_exe_copy(out, out_size, exe);
}

/* My binaries' resolve_project_root: my project root, else the working
 * directory, else ".". */
static inline void nl_resolve_project_root(const char *argv0, char *out, size_t out_size) {
    if (out_size == 0) return;
    if (nl_self_project_root(argv0, out, out_size)) return;
    if (getcwd(out, out_size) == NULL) {
        nl_self_exe_copy(out, out_size, ".");
    }
}

#endif /* NL_SELF_EXE_H */
