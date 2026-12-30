/* nl_posix_compat.c -- Win32 implementations behind nl_posix_compat.h.
 *
 * I am compiled only for mingw-w64 targets (see NL_WIN_COMPAT_LIB in
 * Makefile.gnu). Everything here is a real implementation on Win32 or UCRT;
 * where Windows has no equivalent I fail with a POSIX errno instead of
 * pretending to succeed. */
#if defined(_WIN32)

#ifndef NTDDI_VERSION
#define NTDDI_VERSION NTDDI_WIN10_RS5
#endif

/* I need the real CRT names inside this file. */
#undef system
#undef popen
#undef pclose
#undef fclose
#undef fflush
#undef rename
#undef pipe
#undef mkdir
#undef lstat
#undef socket
#undef socketpair
#undef bind
#undef listen
#undef accept
#undef connect
#undef send
#undef recv
#undef setsockopt
#undef getsockopt
#undef shutdown
#undef open
#undef close
#undef fstat
#undef closedir
#undef access

#include <winsock2.h>
#include <ws2tcpip.h>
#include <afunix.h>
#include <windows.h>
#include <bcrypt.h>
#include <stdarg.h>
#include <stddef.h>
#include <ctype.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <sys/file.h>
#include <sys/random.h>
#include <spawn.h>
#include <poll.h>
#include <fnmatch.h>

/* The header redefined these as macros; undo them again after the includes. */
#undef socket
#undef socketpair
#undef bind
#undef listen
#undef accept
#undef connect
#undef send
#undef recv
#undef setsockopt
#undef getsockopt
#undef shutdown
#undef poll
#undef pollfd
#define pollfd nl_posix_pollfd

/* ======================================================================
 * Start-up: binary stdio, TMPDIR, Winsock
 * ====================================================================== */

static void nl_win_set_default_tmpdir(void) {
    const char *existing = getenv("TMPDIR");
    if (existing && *existing) return;
    char buffer[MAX_PATH + 1];
    DWORD length = GetTempPathA((DWORD)sizeof(buffer), buffer);
    if (length == 0 || length >= sizeof(buffer)) return;
    for (DWORD i = 0; i < length; i++) if (buffer[i] == '\\') buffer[i] = '/';
    while (length > 3 && buffer[length - 1] == '/') buffer[--length] = '\0';
    _putenv_s("TMPDIR", buffer);
}

static int nl_win_winsock_ready = 0;
static void nl_win_winsock_start(void) {
    if (nl_win_winsock_ready) return;
    WSADATA data;
    if (WSAStartup(MAKEWORD(2, 2), &data) == 0) nl_win_winsock_ready = 1;
}

/* POSIX programs treat every stream as bytes. I make that true before main so
 * text-mode CRLF translation never changes a module, cache key or receipt. */
static WCHAR nl_win_initial_directory[32768];

__attribute__((constructor)) static void nl_win_posix_compat_init(void) {
    DWORD length = GetCurrentDirectoryW(32768, nl_win_initial_directory);
    if (length == 0 || length >= 32768) nl_win_initial_directory[0] = 0;
    _set_fmode(_O_BINARY);
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stderr), _O_BINARY);
    nl_win_set_default_tmpdir();
}

/* ======================================================================
 * Paths and files
 * ====================================================================== */

static void nl_win_forward_slashes(char *path) {
    for (char *p = path; p && *p; p++) if (*p == '\\') *p = '/';
}

int nl_win_self_exe(char *path, size_t size) {
    DWORD length = GetModuleFileNameA(NULL, path, (DWORD)size);
    if (!length || length >= size) return -1;
    nl_win_forward_slashes(path);
    return 0;
}

char *realpath(const char *path, char *resolved) {
    if (!path) { errno = EINVAL; return NULL; }
    if (!*path) { errno = ENOENT; return NULL; }
    char full[PATH_MAX];
    if (!_fullpath(full, path, sizeof(full))) { errno = ENAMETOOLONG; return NULL; }
    DWORD attributes = GetFileAttributesA(full);
    if (attributes == INVALID_FILE_ATTRIBUTES) {
        /* Windows names programs without .exe (argv[0] "bin/nanoc"); so do I. */
        size_t length = strlen(full);
        if (length + 4 < sizeof(full)) {
            memcpy(full + length, ".exe", 5);
            attributes = GetFileAttributesA(full);
        }
        if (attributes == INVALID_FILE_ATTRIBUTES) { errno = ENOENT; return NULL; }
    }
    /* I canonicalize case and 8.3 names through the opened handle. */
    HANDLE handle = CreateFileA(full, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    char finalized[PATH_MAX];
    const char *chosen = full;
    if (handle != INVALID_HANDLE_VALUE) {
        DWORD n = GetFinalPathNameByHandleA(handle, finalized, (DWORD)sizeof(finalized),
                                            FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
        CloseHandle(handle);
        if (n > 0 && n < sizeof(finalized)) {
            chosen = finalized;
            if (strncmp(chosen, "\\\\?\\UNC\\", 8) == 0) {
                memmove(finalized + 1, finalized + 7, strlen(finalized + 7) + 1);
                finalized[0] = '\\';
            } else if (strncmp(chosen, "\\\\?\\", 4) == 0) {
                chosen = finalized + 4;
            }
        }
    }
    size_t length = strlen(chosen);
    if (length >= PATH_MAX) { errno = ENAMETOOLONG; return NULL; }
    char *out = resolved ? resolved : (char *)malloc(length + 1);
    if (!out) { errno = ENOMEM; return NULL; }
    memmove(out, chosen, length + 1);
    nl_win_forward_slashes(out);
    return out;
}

int nl_win_access(const char *path, int mode) {
    if (!path) { errno = EFAULT; return -1; }
    if (strcmp(path, "/dev/null") == 0) return 0;
    int crt_mode = mode & (R_OK | W_OK);
    if (_access(path, crt_mode) == 0) return 0;
    if ((mode & X_OK) && errno == ENOENT) {
        char with_exe[PATH_MAX];
        if ((size_t)snprintf(with_exe, sizeof(with_exe), "%s.exe", path) < sizeof(with_exe) &&
            _access(with_exe, crt_mode) == 0) return 0;
        errno = ENOENT;
    }
    return -1;
}

/* Linux code finds its own binary through /proc/self/exe; I answer that one
 * name with the module path so those branches work unchanged. */
ssize_t readlink(const char *path, char *buf, size_t size) {
    if (path && strcmp(path, "/proc/self/exe") == 0) {
        char module[PATH_MAX];
        DWORD length = GetModuleFileNameA(NULL, module, (DWORD)sizeof(module));
        if (length == 0 || length >= sizeof(module)) { errno = ENAMETOOLONG; return -1; }
        nl_win_forward_slashes(module);
        size_t copy = length < size ? length : size;
        memcpy(buf, module, copy);
        return (ssize_t)copy;
    }
    errno = GetFileAttributesA(path) == INVALID_FILE_ATTRIBUTES ? ENOENT : EINVAL;
    return -1;
}

int symlink(const char *target, const char *linkpath) {
    (void)target; (void)linkpath;
    errno = EPERM;
    return -1;
}

int link(const char *target, const char *linkpath) {
    if (CreateHardLinkA(linkpath, target, NULL)) return 0;
    DWORD error = GetLastError();
    errno = error == ERROR_ALREADY_EXISTS ? EEXIST :
            error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? ENOENT : EPERM;
    return -1;
}

int nl_win_rename(const char *from, const char *to) {
    if (MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED |
                              MOVEFILE_WRITE_THROUGH)) return 0;
    DWORD error = GetLastError();
    switch (error) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND: errno = ENOENT; break;
    case ERROR_ACCESS_DENIED:
    case ERROR_SHARING_VIOLATION: errno = EACCES; break;
    case ERROR_ALREADY_EXISTS: errno = EEXIST; break;
    case ERROR_DIR_NOT_EMPTY: errno = ENOTEMPTY; break;
    default: errno = EIO; break;
    }
    return -1;
}

char *mkdtemp(char *templ) {
    size_t length = templ ? strlen(templ) : 0;
    if (length < 6 || strcmp(templ + length - 6, "XXXXXX") != 0) { errno = EINVAL; return NULL; }
    static const char alphabet[] = "abcdefghijklmnopqrstuvwxyz0123456789";
    for (int attempt = 0; attempt < 100; attempt++) {
        unsigned char random[6];
        if (getentropy(random, sizeof(random)) != 0) return NULL;
        for (int i = 0; i < 6; i++) templ[length - 6 + i] = alphabet[random[i] % 36];
        if (_mkdir(templ) == 0) return templ;
        if (errno != EEXIST) return NULL;
    }
    errno = EEXIST;
    return NULL;
}

FILE *nl_win_tmpfile(void) {
    char directory[MAX_PATH + 1], path[MAX_PATH + 1];
    DWORD length = GetTempPathA((DWORD)sizeof(directory), directory);
    if (length == 0 || length >= sizeof(directory)) { errno = ENOENT; return NULL; }
    for (int attempt = 0; attempt < 100; ++attempt) {
        unsigned long long random;
        if (getentropy(&random, sizeof random) != 0) return NULL;
        int n = snprintf(path, sizeof path, "%snano-%016llx.tmp", directory, random);
        if (n < 0 || (size_t)n >= sizeof path) { errno = ENAMETOOLONG; return NULL; }
        HANDLE handle = CreateFileA(path, GENERIC_READ | GENERIC_WRITE | DELETE, 0, NULL,
                                    CREATE_NEW, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
        if (handle == INVALID_HANDLE_VALUE) {
            if (GetLastError() == ERROR_FILE_EXISTS) continue;
            errno = EIO;
            return NULL;
        }
        int fd = _open_osfhandle((intptr_t)handle, _O_RDWR | _O_BINARY | _O_NOINHERIT);
        if (fd < 0) { CloseHandle(handle); return NULL; }
        FILE *stream = _fdopen(fd, "w+b");
        if (!stream) _close(fd);
        return stream;
    }
    errno = EEXIST;
    return NULL;
}

int fsync(int fd) {
    HANDLE handle = (HANDLE)_get_osfhandle(fd);
    if (handle == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    if (FlushFileBuffers(handle)) return 0;
    /* Pipes and consoles cannot be flushed; POSIX reports EINVAL for those. */
    errno = GetFileType(handle) == FILE_TYPE_DISK ? EIO : EINVAL;
    return -1;
}

int fdatasync(int fd) { return fsync(fd); }

static ssize_t nl_win_positioned_io(int fd, void *buf, size_t count, off_t offset, int writing) {
    HANDLE handle = (HANDLE)_get_osfhandle(fd);
    if (handle == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    if (offset < 0) { errno = EINVAL; return -1; }
    if (count > 0x7fffffffu) count = 0x7fffffffu;
    OVERLAPPED overlapped;
    memset(&overlapped, 0, sizeof(overlapped));
    unsigned long long position = (unsigned long long)offset;
    overlapped.Offset = (DWORD)(position & 0xffffffffu);
    overlapped.OffsetHigh = (DWORD)(position >> 32);
    DWORD done = 0;
    BOOL ok = writing ? WriteFile(handle, buf, (DWORD)count, &done, &overlapped)
                      : ReadFile(handle, buf, (DWORD)count, &done, &overlapped);
    if (!ok) {
        if (!writing && GetLastError() == ERROR_HANDLE_EOF) return 0;
        errno = EIO;
        return -1;
    }
    return (ssize_t)done;
}

ssize_t pread(int fd, void *buf, size_t count, off_t offset) {
    return nl_win_positioned_io(fd, buf, count, offset, 0);
}

ssize_t pwrite(int fd, const void *buf, size_t count, off_t offset) {
    return nl_win_positioned_io(fd, (void *)buf, count, offset, 1);
}

int nl_win_pipe(int fds[2]) {
    return _pipe(fds, 65536, _O_BINARY | _O_NOINHERIT);
}

#define NL_WIN_MAX_FDS 4096
static unsigned char nl_win_nonblocking[NL_WIN_MAX_FDS];
static int nl_win_nonblocking_get(int fd) {
    return fd >= 0 && fd < NL_WIN_MAX_FDS && nl_win_nonblocking[fd];
}
static void nl_win_nonblocking_set(int fd, int value) {
    if (fd >= 0 && fd < NL_WIN_MAX_FDS) nl_win_nonblocking[fd] = (unsigned char)(value != 0);
}

int fcntl(int fd, int cmd, ...) {
    HANDLE handle = (HANDLE)_get_osfhandle(fd);
    if (handle == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    va_list args;
    va_start(args, cmd);
    int result = 0;
    switch (cmd) {
    case F_GETFD: {
        DWORD flags = 0;
        result = GetHandleInformation(handle, &flags) && !(flags & HANDLE_FLAG_INHERIT) ? FD_CLOEXEC : 0;
        break;
    }
    case F_SETFD: {
        int value = va_arg(args, int);
        SetHandleInformation(handle, HANDLE_FLAG_INHERIT, (value & FD_CLOEXEC) ? 0 : HANDLE_FLAG_INHERIT);
        break;
    }
    case F_GETFL:
        result = nl_win_nonblocking_get(fd) ? O_NONBLOCK : 0;
        break;
    case F_SETFL: {
        int value = va_arg(args, int);
        int wanted = (value & O_NONBLOCK) != 0;
        if (nl_win_is_socket_fd(fd)) {
            u_long mode = wanted ? 1 : 0;
            if (ioctlsocket((SOCKET)_get_osfhandle(fd), FIONBIO, &mode) != 0) {
                errno = EINVAL;
                result = -1;
                break;
            }
        }
        /* Pipes and files keep blocking reads; my callers poll() first. */
        nl_win_nonblocking_set(fd, wanted);
        break;
    }
    case F_DUPFD:
    case F_DUPFD_CLOEXEC: {
        int minimum = va_arg(args, int);
        /* I keep duplicating until the copy clears the floor, as POSIX does. */
        int held[64];
        int held_count = 0;
        result = _dup(fd);
        while (result >= 0 && result < minimum && held_count < 64) {
            held[held_count++] = result;
            result = _dup(fd);
        }
        for (int i = 0; i < held_count; i++) _close(held[i]);
        if (result >= 0 && cmd == F_DUPFD_CLOEXEC) {
            HANDLE copy = (HANDLE)_get_osfhandle(result);
            if (copy != INVALID_HANDLE_VALUE) SetHandleInformation(copy, HANDLE_FLAG_INHERIT, 0);
        }
        break;
    }
    default:
        errno = EINVAL;
        result = -1;
        break;
    }
    va_end(args);
    return result;
}

int flock(int fd, int operation) {
    HANDLE handle = (HANDLE)_get_osfhandle(fd);
    if (handle == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
    OVERLAPPED overlapped;
    memset(&overlapped, 0, sizeof(overlapped));
    if (operation & LOCK_UN) {
        if (UnlockFileEx(handle, 0, MAXDWORD, MAXDWORD, &overlapped)) return 0;
        errno = EINVAL;
        return -1;
    }
    DWORD flags = 0;
    if (operation & LOCK_EX) flags |= LOCKFILE_EXCLUSIVE_LOCK;
    if (operation & LOCK_NB) flags |= LOCKFILE_FAIL_IMMEDIATELY;
    if (LockFileEx(handle, flags, 0, MAXDWORD, MAXDWORD, &overlapped)) return 0;
    errno = GetLastError() == ERROR_LOCK_VIOLATION ? EWOULDBLOCK : EIO;
    return -1;
}

/* ======================================================================
 * Environment, entropy, system facts
 * ====================================================================== */

int setenv(const char *name, const char *value, int overwrite) {
    if (!name || !*name || strchr(name, '=')) { errno = EINVAL; return -1; }
    if (!overwrite && getenv(name)) return 0;
    /* The UCRT cannot hold an empty variable: "" removes it, so an empty
     * value reads back as unset on Windows. */
    if (_putenv_s(name, value ? value : "") != 0) { errno = EINVAL; return -1; }
    return 0;
}

int unsetenv(const char *name) {
    if (!name || !*name || strchr(name, '=')) { errno = EINVAL; return -1; }
    _putenv_s(name, "");
    return 0;
}

int getentropy(void *buffer, size_t length) {
    if (length > 256) { errno = EIO; return -1; }
    if (length == 0) return 0;
    if (BCryptGenRandom(NULL, (PUCHAR)buffer, (ULONG)length, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
        errno = EIO;
        return -1;
    }
    return 0;
}

ssize_t getrandom(void *buffer, size_t length, unsigned int flags) {
    (void)flags;
    if (length > 0x7fffffffu) length = 0x7fffffffu;
    if (length && BCryptGenRandom(NULL, (PUCHAR)buffer, (ULONG)length, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
        errno = EIO;
        return -1;
    }
    return (ssize_t)length;
}

long sysconf(int name) {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    switch (name) {
    case _SC_PAGESIZE: return (long)info.dwPageSize;
    case _SC_NPROCESSORS_ONLN:
    case _SC_NPROCESSORS_CONF: return (long)info.dwNumberOfProcessors;
    case _SC_CLK_TCK: return 100;
    default: errno = EINVAL; return -1;
    }
}

int getpagesize(void) { return (int)sysconf(_SC_PAGESIZE); }

uid_t getuid(void) { return 0; }
uid_t geteuid(void) { return 0; }
gid_t getgid(void) { return 0; }
gid_t getegid(void) { return 0; }
pid_t getppid(void) { return 0; }
pid_t getpgrp(void) { return (pid_t)GetCurrentProcessId(); }
pid_t setsid(void) { return (pid_t)GetCurrentProcessId(); }
int setpgid(pid_t pid, pid_t pgid) { (void)pid; (void)pgid; return 0; }

/* ======================================================================
 * Signals
 * ====================================================================== */

int sigemptyset(sigset_t *set) { if (set) *set = 0; return 0; }
int sigfillset(sigset_t *set) { if (set) *set = ~(sigset_t)0; return 0; }
int sigaddset(sigset_t *set, int sig) {
    if (!set || sig <= 0 || sig >= 64) { errno = EINVAL; return -1; }
    *set |= (sigset_t)1 << sig;
    return 0;
}
int sigdelset(sigset_t *set, int sig) {
    if (!set || sig <= 0 || sig >= 64) { errno = EINVAL; return -1; }
    *set &= ~((sigset_t)1 << sig);
    return 0;
}
int sigprocmask(int how, const sigset_t *set, sigset_t *old) {
    (void)how; (void)set;
    if (old) *old = 0;
    return 0;
}

int sigaction(int sig, const struct sigaction *act, struct sigaction *old) {
    if (old) memset(old, 0, sizeof(*old));
    if (!act) return 0;
    /* The CRT knows SIGINT, SIGILL, SIGFPE, SIGSEGV, SIGTERM, SIGBREAK and
     * SIGABRT. Others have no Windows delivery, so installing is a no-op. */
    switch (sig) {
    case SIGINT: case SIGILL: case SIGFPE: case SIGSEGV: case SIGTERM: case SIGABRT:
#ifdef SIGBREAK
    case SIGBREAK:
#endif
        if (act->sa_flags & SA_SIGINFO) return 0;
        return signal(sig, act->sa_handler) == SIG_ERR ? -1 : 0;
    default:
        return 0;
    }
}

static HANDLE nl_win_alarm_timer = NULL;

static VOID CALLBACK nl_win_alarm_fired(PVOID context, BOOLEAN fired) {
    (void)context; (void)fired;
    /* POSIX default action for SIGALRM terminates the process. */
    fflush(NULL);
    TerminateProcess(GetCurrentProcess(), 128 + SIGALRM);
}

unsigned int nl_win_alarm(unsigned int seconds) {
    if (nl_win_alarm_timer) {
        DeleteTimerQueueTimer(NULL, nl_win_alarm_timer, NULL);
        nl_win_alarm_timer = NULL;
    }
    if (seconds == 0) return 0;
    if (!CreateTimerQueueTimer(&nl_win_alarm_timer, NULL, nl_win_alarm_fired, NULL,
                               seconds * 1000u, 0, WT_EXECUTEONLYONCE)) {
        nl_win_alarm_timer = NULL;
    }
    return 0;
}

/* ======================================================================
 * Processes: spawn, wait, kill
 * ====================================================================== */

static int nl_win_find_shell(char *out, size_t size);

typedef struct {
    pid_t pid;
    HANDLE process;
    HANDLE job;
    int killed_by;
} nl_win_child;

#define NL_WIN_MAX_CHILDREN 256
static nl_win_child nl_win_children[NL_WIN_MAX_CHILDREN];
static SRWLOCK nl_win_children_lock = SRWLOCK_INIT;

static int nl_win_track_child(pid_t pid, HANDLE process, HANDLE job) {
    int tracked = 0;
    AcquireSRWLockExclusive(&nl_win_children_lock);
    for (int i = 0; i < NL_WIN_MAX_CHILDREN; i++) {
        if (!nl_win_children[i].process) {
            nl_win_children[i] = (nl_win_child){pid, process, job, 0};
            tracked = 1;
            break;
        }
    }
    ReleaseSRWLockExclusive(&nl_win_children_lock);
    return tracked;
}

static int nl_win_find_child(pid_t pid) {
    for (int i = 0; i < NL_WIN_MAX_CHILDREN; i++)
        if (nl_win_children[i].process && (pid == -1 || nl_win_children[i].pid == pid)) return i;
    return -1;
}

/* I translate Windows exception exit codes into the POSIX signal a Unix
 * parent would have seen, so callers that print "killed by signal" still do. */
static int nl_win_status_from_exit(DWORD code, int killed_by) {
    if (killed_by) return killed_by & 0x7f;
    switch (code) {
    case 0xC0000005u: /* access violation */
    case 0xC00000FDu: /* stack overflow */
    case 0xC0000006u: return SIGSEGV;
    case 0xC000001Du: return SIGILL;
    case 0xC0000094u:
    case 0xC0000095u:
    case 0xC000008Eu:
    case 0xC0000090u:
    case 0xC0000091u:
    case 0xC0000093u: return SIGFPE;
    case 0xC0000409u: return SIGABRT; /* fast fail / __fastfail */
    case 0x40000015u: return SIGABRT; /* STATUS_FATAL_APP_EXIT from abort() */
    default: break;
    }
    if (code >= 129 && code <= 128 + 31 && code - 128 == SIGALRM) return SIGALRM;
    return (int)((code & 0xffu) << 8);
}

pid_t waitpid(pid_t pid, int *status, int options) {
    int slot;
    for (;;) {
        AcquireSRWLockExclusive(&nl_win_children_lock);
        slot = nl_win_find_child(pid);
        if (slot < 0) {
            ReleaseSRWLockExclusive(&nl_win_children_lock);
            errno = ECHILD;
            return -1;
        }

        if (pid == -1) {
            for (; slot < NL_WIN_MAX_CHILDREN; slot++) {
                HANDLE process = nl_win_children[slot].process;
                if (process && WaitForSingleObject(process, 0) == WAIT_OBJECT_0) break;
            }
        }
        if (slot < NL_WIN_MAX_CHILDREN &&
            WaitForSingleObject(nl_win_children[slot].process, 0) == WAIT_OBJECT_0) break;
        if (options & WNOHANG) {
            ReleaseSRWLockExclusive(&nl_win_children_lock);
            return 0;
        }

        /* I duplicate before unlocking so another waiter can retire the table
         * entry without invalidating this wait. I never reap by stale slot. */
        HANDLE waiting = NULL;
        BOOL copied = pid == -1 ||
            DuplicateHandle(GetCurrentProcess(), nl_win_children[slot].process,
                            GetCurrentProcess(), &waiting, SYNCHRONIZE, FALSE, 0);
        ReleaseSRWLockExclusive(&nl_win_children_lock);
        if (!copied) { errno = EIO; return -1; }
        if (waiting) {
            DWORD ready = WaitForSingleObject(waiting, INFINITE);
            AcquireSRWLockExclusive(&nl_win_children_lock);
            slot = nl_win_find_child(pid);
            CloseHandle(waiting);
            if (ready == WAIT_OBJECT_0 && slot >= 0) break;
            ReleaseSRWLockExclusive(&nl_win_children_lock);
            errno = ready == WAIT_OBJECT_0 ? ECHILD : EIO;
            return -1;
        }
        Sleep(1);
    }

    nl_win_child child = nl_win_children[slot];
    nl_win_children[slot].process = NULL;
    ReleaseSRWLockExclusive(&nl_win_children_lock);
    DWORD code = 0;
    BOOL read_status = GetExitCodeProcess(child.process, &code);
    CloseHandle(child.process);
    if (child.job) CloseHandle(child.job);
    if (!read_status) { errno = EIO; return -1; }
    if (status) *status = nl_win_status_from_exit(code, child.killed_by);
    return child.pid;
}

pid_t wait(int *status) { return waitpid(-1, status, 0); }

int nl_win_child_running(pid_t pid) {
    AcquireSRWLockShared(&nl_win_children_lock);
    int slot = nl_win_find_child(pid);
    DWORD state = slot < 0 ? WAIT_FAILED : WaitForSingleObject(nl_win_children[slot].process, 0);
    ReleaseSRWLockShared(&nl_win_children_lock);
    if (state == WAIT_TIMEOUT) return 1;
    if (state == WAIT_OBJECT_0) return 0;
    errno = ECHILD;
    return -1;
}

int kill(pid_t pid, int sig) {
    if (pid == 0 || pid == -1 || sig < 0) { errno = EINVAL; return -1; }
    AcquireSRWLockExclusive(&nl_win_children_lock);
    int slot = nl_win_find_child(pid < 0 ? -pid : pid);
    nl_win_child *child = slot >= 0 ? &nl_win_children[slot] : NULL;
    if (child && (pid > 0 || child->job)) {
        BOOL ok = TRUE;
        if (sig) {
            DWORD status = 128u + (unsigned)sig;
            ok = pid < 0 ? TerminateJobObject(child->job, status)
                         : TerminateProcess(child->process, status);
            if (ok) child->killed_by = sig;
        }
        ReleaseSRWLockExclusive(&nl_win_children_lock);
        if (!ok) errno = EPERM;
        return ok ? 0 : -1;
    }
    ReleaseSRWLockExclusive(&nl_win_children_lock);
    if (pid < 0) { errno = ESRCH; return -1; }
    HANDLE handle = OpenProcess(sig ? PROCESS_TERMINATE : PROCESS_QUERY_LIMITED_INFORMATION,
                                FALSE, (DWORD)pid);
    if (!handle) { errno = ESRCH; return -1; }
    BOOL ok = !sig || TerminateProcess(handle, 128u + (unsigned)sig);
    CloseHandle(handle);
    if (!ok) errno = EPERM;
    return ok ? 0 : -1;
}

pid_t fork(void) {
    errno = ENOSYS;
    return -1;
}

/* Command lines follow the MSVC CRT argv parsing rules so the child sees the
 * exact argv strings I was given. */
static int nl_win_append(char **buffer, size_t *used, size_t *capacity, const char *text, size_t length) {
    if (*used + length + 1 > *capacity) {
        size_t grown = *capacity ? *capacity : 256;
        while (*used + length + 1 > grown) grown *= 2;
        char *next = (char *)realloc(*buffer, grown);
        if (!next) return -1;
        *buffer = next;
        *capacity = grown;
    }
    memcpy(*buffer + *used, text, length);
    *used += length;
    (*buffer)[*used] = '\0';
    return 0;
}

static char *nl_win_command_line(char *const argv[]) {
    char *line = NULL;
    size_t used = 0, capacity = 0;
    if (nl_win_append(&line, &used, &capacity, "", 0) != 0) return NULL;
    for (int i = 0; argv && argv[i]; i++) {
        const char *arg = argv[i];
        if (i > 0 && nl_win_append(&line, &used, &capacity, " ", 1) != 0) goto fail;
        int needs_quotes = *arg == '\0' || strpbrk(arg, " \t\n\v\"") != NULL;
        if (!needs_quotes) {
            if (nl_win_append(&line, &used, &capacity, arg, strlen(arg)) != 0) goto fail;
            continue;
        }
        if (nl_win_append(&line, &used, &capacity, "\"", 1) != 0) goto fail;
        for (const char *p = arg;; p++) {
            size_t backslashes = 0;
            while (*p == '\\') { backslashes++; p++; }
            if (*p == '\0') {
                for (size_t k = 0; k < backslashes * 2; k++)
                    if (nl_win_append(&line, &used, &capacity, "\\", 1) != 0) goto fail;
                break;
            }
            if (*p == '"') {
                for (size_t k = 0; k < backslashes * 2 + 1; k++)
                    if (nl_win_append(&line, &used, &capacity, "\\", 1) != 0) goto fail;
            } else {
                for (size_t k = 0; k < backslashes; k++)
                    if (nl_win_append(&line, &used, &capacity, "\\", 1) != 0) goto fail;
            }
            if (nl_win_append(&line, &used, &capacity, p, 1) != 0) goto fail;
        }
        if (nl_win_append(&line, &used, &capacity, "\"", 1) != 0) goto fail;
    }
    return line;
fail:
    free(line);
    return NULL;
}

static char *nl_win_environment_block(char *const envp[]) {
    size_t total = 1;
    for (int i = 0; envp && envp[i]; i++) total += strlen(envp[i]) + 1;
    char *block = (char *)malloc(total + 1);
    if (!block) return NULL;
    char *out = block;
    for (int i = 0; envp && envp[i]; i++) {
        size_t length = strlen(envp[i]);
        memcpy(out, envp[i], length + 1);
        out += length + 1;
    }
    *out++ = '\0';
    if (out == block + 1) *out = '\0';
    return block;
}

static int nl_win_file_exists(const char *path) {
    DWORD attributes = GetFileAttributesA(path);
    return attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY);
}

/* I resolve a program the way a POSIX shell would on Windows: as given, then
 * with .exe, and for bare names through PATH (both ; and : separated forms are
 * not mixed: Windows PATH uses ;). */
static int nl_win_resolve_program(const char *file, int search_path, char *out, size_t size) {
    const char *suffixes[] = { "", ".exe", ".cmd", ".bat", NULL };
    int has_separator = strchr(file, '/') || strchr(file, '\\') || strchr(file, ':');
    if (has_separator || !search_path) {
        for (int s = 0; suffixes[s]; s++) {
            if ((size_t)snprintf(out, size, "%s%s", file, suffixes[s]) >= size) continue;
            if (nl_win_file_exists(out)) return 0;
        }
        return -1;
    }
    const char *path = getenv("PATH");
    if (!path) path = "";
    const char *cursor = path;
    while (*cursor) {
        const char *end = strchr(cursor, ';');
        size_t length = end ? (size_t)(end - cursor) : strlen(cursor);
        if (length > 0 && length < size - 1) {
            for (int s = 0; suffixes[s]; s++) {
                if ((size_t)snprintf(out, size, "%.*s/%s%s", (int)length, cursor, file, suffixes[s]) >= size) continue;
                if (nl_win_file_exists(out)) return 0;
            }
        }
        if (!end) break;
        cursor = end + 1;
    }
    return -1;
}

int posix_spawn_file_actions_init(posix_spawn_file_actions_t *actions) {
    memset(actions, 0, sizeof(*actions));
    return 0;
}

int posix_spawn_file_actions_destroy(posix_spawn_file_actions_t *actions) {
    for (int i = 0; i < actions->count; i++) free(actions->actions[i].path);
    memset(actions, 0, sizeof(*actions));
    return 0;
}

static nl_win_spawn_action *nl_win_next_action(posix_spawn_file_actions_t *actions) {
    if (actions->count >= NL_WIN_SPAWN_MAX_ACTIONS) return NULL;
    nl_win_spawn_action *action = &actions->actions[actions->count++];
    memset(action, 0, sizeof(*action));
    return action;
}

int posix_spawn_file_actions_adddup2(posix_spawn_file_actions_t *actions, int fd, int newfd) {
    nl_win_spawn_action *action = nl_win_next_action(actions);
    if (!action) return ENOMEM;
    action->kind = 1; action->fd = fd; action->newfd = newfd;
    return 0;
}

int posix_spawn_file_actions_addopen(posix_spawn_file_actions_t *actions, int fd,
                                     const char *path, int oflag, mode_t mode) {
    nl_win_spawn_action *action = nl_win_next_action(actions);
    if (!action) return ENOMEM;
    action->kind = 2; action->fd = fd; action->oflag = oflag; action->mode = (int)mode;
    action->path = _strdup(path);
    if (!action->path) { actions->count--; return ENOMEM; }
    return 0;
}

int posix_spawn_file_actions_addclose(posix_spawn_file_actions_t *actions, int fd) {
    nl_win_spawn_action *action = nl_win_next_action(actions);
    if (!action) return ENOMEM;
    action->kind = 3; action->fd = fd;
    return 0;
}

int posix_spawn_file_actions_addchdir_np(posix_spawn_file_actions_t *actions, const char *path) {
    nl_win_spawn_action *action = nl_win_next_action(actions);
    if (!action) return ENOMEM;
    action->kind = 4;
    action->path = _strdup(path);
    if (!action->path) { actions->count--; return ENOMEM; }
    return 0;
}

int posix_spawnattr_init(posix_spawnattr_t *attr) { memset(attr, 0, sizeof(*attr)); return 0; }
int posix_spawnattr_destroy(posix_spawnattr_t *attr) { (void)attr; return 0; }
int posix_spawnattr_setflags(posix_spawnattr_t *attr, short flags) { attr->flags = flags; return 0; }
int posix_spawnattr_setpgroup(posix_spawnattr_t *attr, pid_t pgroup) { attr->pgroup = pgroup; return 0; }
int posix_spawnattr_setsigmask(posix_spawnattr_t *attr, const sigset_t *mask) { attr->sigmask = *mask; return 0; }
int posix_spawnattr_setsigdefault(posix_spawnattr_t *attr, const sigset_t *mask) { attr->sigdefault = *mask; return 0; }

static HANDLE nl_win_dup_inheritable(HANDLE source) {
    if (!source || source == INVALID_HANDLE_VALUE) return NULL;
    HANDLE copy = NULL;
    if (!DuplicateHandle(GetCurrentProcess(), source, GetCurrentProcess(), &copy, 0, TRUE,
                         DUPLICATE_SAME_ACCESS)) return NULL;
    return copy;
}

static HANDLE nl_win_open_for_child(const char *path, int oflag) {
    DWORD access = 0;
    switch (oflag & (O_RDONLY | O_WRONLY | O_RDWR)) {
    case O_WRONLY: access = GENERIC_WRITE; break;
    case O_RDWR: access = GENERIC_READ | GENERIC_WRITE; break;
    default: access = GENERIC_READ; break;
    }
    if (oflag & O_APPEND) access = FILE_APPEND_DATA | SYNCHRONIZE | (access & GENERIC_READ);
    DWORD disposition = OPEN_EXISTING;
    if ((oflag & O_CREAT) && (oflag & O_EXCL)) disposition = CREATE_NEW;
    else if ((oflag & O_CREAT) && (oflag & O_TRUNC)) disposition = CREATE_ALWAYS;
    else if (oflag & O_CREAT) disposition = OPEN_ALWAYS;
    else if (oflag & O_TRUNC) disposition = TRUNCATE_EXISTING;
    const char *target = strcmp(path, "/dev/null") == 0 ? "NUL" : path;
    SECURITY_ATTRIBUTES security = { sizeof(security), NULL, TRUE };
    return CreateFileA(target, access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                       &security, disposition, FILE_ATTRIBUTE_NORMAL, NULL);
}

/* I attach the child to its pseudoconsole and retain normal wait/kill ownership. */
int nl_win_spawn_pty(pid_t *pid, const char *file, char *const argv[],
                     char *const envp[], void *console) {
    char program[PATH_MAX];
    if (nl_win_resolve_program(file, 1, program, sizeof(program)) != 0) return ENOENT;
    char *command = nl_win_command_line(argv);
    char *environment = envp ? nl_win_environment_block(envp) : NULL;
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(NULL, 1, 0, &size);
    LPPROC_THREAD_ATTRIBUTE_LIST attributes = malloc(size);
    BOOL initialized = attributes && InitializeProcThreadAttributeList(attributes, 1, 0, &size);
    int result = ENOMEM;
    if (initialized && command && (!envp || environment)) {
        STARTUPINFOEXA startup = {0};
        startup.StartupInfo.cb = sizeof(startup);
        /* I leave all three handles null so the pseudoconsole supplies them.
         * A runner's redirected standard handles would carry the child I/O
         * past my ConPTY pipes. */
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.lpAttributeList = attributes;
        PROCESS_INFORMATION child = {0};
        result = ENOEXEC;
        if (UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE,
                                      console, sizeof(HANDLE), NULL, NULL) &&
            CreateProcessA(program, command, NULL, NULL, FALSE, EXTENDED_STARTUPINFO_PRESENT,
                           environment, NULL, &startup.StartupInfo, &child)) {
            CloseHandle(child.hThread);
            if (nl_win_track_child((pid_t)child.dwProcessId, child.hProcess, NULL)) {
                *pid = (pid_t)child.dwProcessId;
                result = 0;
            } else {
                TerminateProcess(child.hProcess, 127);
                CloseHandle(child.hProcess);
                result = EAGAIN;
            }
        }
    }
    if (initialized) DeleteProcThreadAttributeList(attributes);
    free(attributes);
    free(environment);
    free(command);
    return result;
}

/* I assign a suspended child before it can start descendants. */
static HANDLE nl_win_start_job(const PROCESS_INFORMATION *info) {
    HANDLE job = CreateJobObjectA(NULL, NULL);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {0};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (job && SetInformationJobObject(job, JobObjectExtendedLimitInformation,
                                        &limits, sizeof limits) &&
        AssignProcessToJobObject(job, info->hProcess) &&
        ResumeThread(info->hThread) != (DWORD)-1) return job;
    if (job) CloseHandle(job);
    return NULL;
}

static int nl_win_spawn(pid_t *pid, const char *file, int search_path,
                        const posix_spawn_file_actions_t *actions,
                        char *const argv[], char *const envp[], int grouped) {
    char program[PATH_MAX];
    if (nl_win_resolve_program(file, search_path, program, sizeof(program)) != 0) return ENOENT;
    HANDLE std_handles[3];
    for (int i = 0; i < 3; i++) {
        HANDLE source = (HANDLE)_get_osfhandle(i);
        std_handles[i] = source == INVALID_HANDLE_VALUE ? NULL : nl_win_dup_inheritable(source);
    }
    const char *directory = NULL;
    int result = 0;
    for (int a = 0; actions && a < actions->count && result == 0; a++) {
        const nl_win_spawn_action *action = &actions->actions[a];
        if (action->kind == 4) { directory = action->path; continue; }
        int target = action->kind == 1 ? action->newfd : action->fd;
        if (target < 0 || target > 2) continue; /* Only stdio crosses CreateProcess. */
        HANDLE replacement = NULL;
        if (action->kind == 1) {
            if (action->fd >= 0 && action->fd <= 2 && std_handles[action->fd]) {
                replacement = nl_win_dup_inheritable(std_handles[action->fd]);
            } else {
                HANDLE source = (HANDLE)_get_osfhandle(action->fd);
                if (source == INVALID_HANDLE_VALUE) { result = EBADF; break; }
                replacement = nl_win_dup_inheritable(source);
            }
            if (!replacement) { result = EBADF; break; }
        } else if (action->kind == 2) {
            replacement = nl_win_open_for_child(action->path, action->oflag);
            if (replacement == INVALID_HANDLE_VALUE) { result = ENOENT; break; }
        }
        if (std_handles[target]) CloseHandle(std_handles[target]);
        std_handles[target] = replacement;
    }
    char *command_line = NULL;
    char *environment = NULL;
    const char *extension = strrchr(program, '.');
    int is_script = extension && (_stricmp(extension, ".cmd") == 0 || _stricmp(extension, ".bat") == 0);
    if (result == 0) {
        command_line = nl_win_command_line(argv);
        if (!command_line) result = ENOMEM;
    }
    if (result == 0 && envp) {
        extern char **environ;
        if (envp != environ) {
            environment = nl_win_environment_block(envp);
            if (!environment) result = ENOMEM;
        }
    }
    if (result == 0) {
        STARTUPINFOA startup;
        PROCESS_INFORMATION info;
        memset(&startup, 0, sizeof(startup));
        memset(&info, 0, sizeof(info));
        startup.cb = sizeof(startup);
        startup.dwFlags = STARTF_USESTDHANDLES;
        startup.hStdInput = std_handles[0];
        startup.hStdOutput = std_handles[1];
        startup.hStdError = std_handles[2];
        /* Only the three stdio handles are inherited, never stray descriptors. */
        HANDLE inherit[3];
        DWORD inherit_count = 0;
        for (int i = 0; i < 3; i++) {
            int duplicate = 0;
            for (DWORD j = 0; j < inherit_count; j++) if (inherit[j] == std_handles[i]) duplicate = 1;
            if (std_handles[i] && !duplicate) inherit[inherit_count++] = std_handles[i];
        }
        STARTUPINFOEXA extended;
        memset(&extended, 0, sizeof(extended));
        extended.StartupInfo = startup;
        extended.StartupInfo.cb = sizeof(extended);
        SIZE_T attribute_size = 0;
        InitializeProcThreadAttributeList(NULL, 1, 0, &attribute_size);
        LPPROC_THREAD_ATTRIBUTE_LIST attributes = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attribute_size);
        BOOL initialized = attributes &&
            InitializeProcThreadAttributeList(attributes, 1, 0, &attribute_size);
        BOOL have_list = initialized && inherit_count &&
            UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                      inherit, inherit_count * sizeof(HANDLE), NULL, NULL);
        if (have_list) extended.lpAttributeList = attributes;
        char *script_line = NULL;
        const char *application = program;
        if (is_script) {
            /* Batch files must run through cmd.exe. */
            size_t length = strlen(command_line) + 16;
            script_line = (char *)malloc(length);
            if (script_line) snprintf(script_line, length, "cmd.exe /c %s", command_line);
            application = NULL;
        }
        BOOL created = (!inherit_count || have_list) && (!is_script || script_line) &&
            CreateProcessA(application, script_line ? script_line : command_line, NULL, NULL,
                                      inherit_count ? TRUE : FALSE,
                                      (extended.lpAttributeList ? EXTENDED_STARTUPINFO_PRESENT : 0) |
                                      (grouped ? CREATE_SUSPENDED : 0),
                                      environment, directory, &extended.StartupInfo, &info);
        DWORD error = GetLastError();
        free(script_line);
        if (initialized) DeleteProcThreadAttributeList(attributes);
        free(attributes);
        if (!created) {
            result = error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? ENOENT :
                     error == ERROR_ACCESS_DENIED ? EACCES : ENOEXEC;
        } else {
            HANDLE job = grouped ? nl_win_start_job(&info) : NULL;
            if (grouped && !job) result = EACCES;
            if (!result && !nl_win_track_child((pid_t)info.dwProcessId, info.hProcess, job))
                result = EAGAIN;
            if (result) {
                TerminateProcess(info.hProcess, 127);
                CloseHandle(info.hProcess);
                if (job) CloseHandle(job);
            } else if (pid) {
                *pid = (pid_t)info.dwProcessId;
            }
            CloseHandle(info.hThread);
        }
    }
    for (int i = 0; i < 3; i++) if (std_handles[i]) CloseHandle(std_handles[i]);
    free(command_line);
    free(environment);
    return result;
}

int posix_spawn(pid_t *pid, const char *path, const posix_spawn_file_actions_t *actions,
                const posix_spawnattr_t *attr, char *const argv[], char *const envp[]) {
    (void)attr;
    return nl_win_spawn(pid, path, 0, actions, argv, envp, 0);
}

int posix_spawnp(pid_t *pid, const char *file, const posix_spawn_file_actions_t *actions,
                 const posix_spawnattr_t *attr, char *const argv[], char *const envp[]) {
    (void)attr;
    return nl_win_spawn(pid, file, 1, actions, argv, envp, 0);
}

int nl_win_spawn_group(pid_t *pid, const char *path, const posix_spawn_file_actions_t *actions,
                       char *const argv[]) {
    return nl_win_spawn(pid, path, 0, actions, argv, NULL, 1);
}

/* ======================================================================
 * Re-executing fork for supervised children
 * ====================================================================== */

#define NL_WIN_REEXEC_ROLE "NL_WIN_REEXEC_ROLE"
#define NL_WIN_REEXEC_FDS "NL_WIN_REEXEC_FDS"

static void nl_win_reexec_adopt(void) {
    const char *map = getenv(NL_WIN_REEXEC_FDS);
    char *copy = map ? _strdup(map) : NULL;
    _putenv_s(NL_WIN_REEXEC_ROLE, "");
    _putenv_s(NL_WIN_REEXEC_FDS, "");
    if (!copy) return;
    fflush(NULL);
    char *cursor = copy;
    while (cursor && *cursor) {
        char *next = strchr(cursor, ';');
        if (next) *next++ = '\0';
        int fd = -1;
        unsigned long long handle = 0;
        if (sscanf(cursor, "%d=%llu", &fd, &handle) == 2 && fd >= 0) {
            int adopted = _open_osfhandle((intptr_t)handle, _O_BINARY);
            if (adopted >= 0 && adopted != fd) {
                _dup2(adopted, fd);
                _close(adopted);
            }
            if (fd == 1) SetStdHandle(STD_OUTPUT_HANDLE, (HANDLE)_get_osfhandle(1));
            if (fd == 2) SetStdHandle(STD_ERROR_HANDLE, (HANDLE)_get_osfhandle(2));
        }
        cursor = next;
    }
    free(copy);
}

int nl_win_is_reexec_role(const char *role) {
    const char *current = getenv(NL_WIN_REEXEC_ROLE);
    return role && *role && current && strcmp(current, role) == 0;
}

static pid_t nl_win_reexec(const char *role, const int *share, int share_count, void **owned_job) {
    if (!role || !*role || share_count < 0 || share_count > 16) { errno = EINVAL; return -1; }
    const char *current = getenv(NL_WIN_REEXEC_ROLE);
    if (current && strcmp(current, role) == 0) {
        nl_win_reexec_adopt();
        return 0;
    }
    WCHAR module[32768];
    DWORD module_length = GetModuleFileNameW(NULL, module, 32768);
    if (module_length == 0 || module_length >= 32768) { errno = ENOEXEC; return -1; }
    const WCHAR *original = GetCommandLineW();
    size_t command_length = wcslen(original);
    WCHAR *command_line = (WCHAR *)malloc((command_length + 1) * sizeof(WCHAR));
    if (!command_line) { errno = ENOMEM; return -1; }
    memcpy(command_line, original, (command_length + 1) * sizeof(WCHAR));

    int fds[18];
    int fd_count = 0;
    fds[fd_count++] = 1;
    fds[fd_count++] = 2;
    for (int i = 0; i < share_count; i++) {
        int duplicate = 0;
        for (int j = 0; j < fd_count; j++) if (fds[j] == share[i]) duplicate = 1;
        if (!duplicate) fds[fd_count++] = share[i];
    }
    HANDLE inherited[20];
    int inherited_count = 0;
    char map[1024];
    size_t used = 0;
    map[0] = '\0';
    int result = 0;
    for (int i = 0; i < fd_count; i++) {
        HANDLE source = (HANDLE)_get_osfhandle(fds[i]);
        if (source == INVALID_HANDLE_VALUE) continue;
        HANDLE copy = nl_win_dup_inheritable(source);
        if (!copy) { result = EBADF; break; }
        inherited[inherited_count++] = copy;
        int n = snprintf(map + used, sizeof(map) - used, "%s%d=%llu", used ? ";" : "", fds[i],
                         (unsigned long long)(uintptr_t)copy);
        if (n < 0 || (size_t)n >= sizeof(map) - used) { result = E2BIG; break; }
        used += (size_t)n;
    }
    SECURITY_ATTRIBUTES security = { sizeof(security), NULL, TRUE };
    HANDLE null_out = result ? INVALID_HANDLE_VALUE :
        CreateFileA("NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &security, OPEN_EXISTING, 0, NULL);
    HANDLE child_stdin = NULL;
    if (!result && null_out == INVALID_HANDLE_VALUE) result = EIO;
    if (!result) {
        HANDLE source = (HANDLE)_get_osfhandle(0);
        child_stdin = source == INVALID_HANDLE_VALUE ? NULL : nl_win_dup_inheritable(source);
        if (!child_stdin) {
            child_stdin = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &security,
                                      OPEN_EXISTING, 0, NULL);
            if (child_stdin == INVALID_HANDLE_VALUE) child_stdin = NULL;
        }
        if (child_stdin) inherited[inherited_count++] = child_stdin;
        inherited[inherited_count++] = null_out;
    }
    pid_t pid = -1;
    if (!result) {
        _putenv_s(NL_WIN_REEXEC_ROLE, role);
        _putenv_s(NL_WIN_REEXEC_FDS, map);
        STARTUPINFOEXW extended;
        memset(&extended, 0, sizeof(extended));
        extended.StartupInfo.cb = sizeof(extended);
        extended.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        extended.StartupInfo.hStdInput = child_stdin;
        extended.StartupInfo.hStdOutput = null_out;
        extended.StartupInfo.hStdError = null_out;
        SIZE_T attribute_size = 0;
        InitializeProcThreadAttributeList(NULL, 1, 0, &attribute_size);
        LPPROC_THREAD_ATTRIBUTE_LIST attributes = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attribute_size);
        BOOL initialized = attributes && InitializeProcThreadAttributeList(attributes, 1, 0, &attribute_size);
        BOOL have_list = initialized &&
            UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                      (SIZE_T)inherited_count * sizeof(HANDLE), NULL, NULL);
        if (have_list) extended.lpAttributeList = attributes;
        PROCESS_INFORMATION info;
        memset(&info, 0, sizeof(info));
        fflush(NULL);
        BOOL created = have_list && CreateProcessW(module, command_line, NULL, NULL, TRUE,
                                      EXTENDED_STARTUPINFO_PRESENT | (owned_job ? CREATE_SUSPENDED : 0),
                                      NULL, nl_win_initial_directory[0] ? nl_win_initial_directory : NULL,
                                      &extended.StartupInfo, &info);
        DWORD error = GetLastError();
        if (initialized) DeleteProcThreadAttributeList(attributes);
        free(attributes);
        _putenv_s(NL_WIN_REEXEC_ROLE, "");
        _putenv_s(NL_WIN_REEXEC_FDS, "");
        if (!created) {
            result = error == ERROR_ACCESS_DENIED ? EACCES : ENOEXEC;
        } else {
            HANDLE job = owned_job ? nl_win_start_job(&info) : NULL;
            CloseHandle(info.hThread);
            if ((owned_job && !job) || !nl_win_track_child((pid_t)info.dwProcessId, info.hProcess, NULL)) {
                TerminateProcess(info.hProcess, 127);
                CloseHandle(info.hProcess);
                if (job) CloseHandle(job);
                result = EAGAIN;
            } else if (owned_job) {
                *owned_job = job;
            }
            pid = (pid_t)info.dwProcessId;
        }
    }
    for (int i = 0; i < inherited_count; i++) CloseHandle(inherited[i]);
    free(command_line);
    if (result) { errno = result; return -1; }
    return pid;
}

pid_t nl_win_fork_reexec(const char *role, const int *share, int share_count) {
    return nl_win_reexec(role, share, share_count, NULL);
}

pid_t nl_win_fork_reexec_group(const char *role, const int *share, int share_count, void **job) {
    *job = NULL;
    return nl_win_reexec(role, share, share_count, job);
}

static JOBOBJECT_BASIC_PROCESS_ID_LIST *nl_win_job_processes(HANDLE job,
                                                            ULONGLONG start,
                                                            unsigned timeout_ms) {
    const size_t offset = offsetof(JOBOBJECT_BASIC_PROCESS_ID_LIST, ProcessIdList);
    const DWORD max_capacity = (MAXDWORD - offset) / sizeof(ULONG_PTR);
    DWORD capacity = 8;
    do {
        if (capacity > max_capacity) break;
        size_t size = offset + (size_t)capacity * sizeof(ULONG_PTR);
        JOBOBJECT_BASIC_PROCESS_ID_LIST *members = calloc(1, size);
        if (!members) break;
        if (QueryInformationJobObject(job, JobObjectBasicProcessIdList,
                                      members, (DWORD)size, NULL)) return members;
        DWORD error = GetLastError();
        DWORD assigned = members->NumberOfAssignedProcesses;
        free(members);
        if (error != ERROR_MORE_DATA || capacity > MAXDWORD / 2) break;
        capacity = assigned > capacity ? assigned : capacity * 2;
    } while (GetTickCount64() - start < timeout_ms);
    return NULL;
}

int nl_win_stop_reexec_group(void *job, pid_t child, pid_t *waited, int *status,
                             unsigned timeout_ms) {
    /* I retain process handles before termination so I can wait for inherited
     * handles to close even after those processes disappear from job accounting. */
    ULONGLONG start = GetTickCount64();
    JOBOBJECT_BASIC_PROCESS_ID_LIST *members = nl_win_job_processes(job, start, timeout_ms);
    BOOL drained = members != NULL;
    if (members) {
        for (DWORD i = 0; i < members->NumberOfProcessIdsInList; ++i) {
            DWORD pid = (DWORD)members->ProcessIdList[i];
            members->ProcessIdList[i] = 0;
            HANDLE process = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION,
                                         FALSE, pid);
            if (!process) {
                if (GetLastError() != ERROR_INVALID_PARAMETER) drained = FALSE;
                continue;
            }
            BOOL in_job = FALSE;
            if (!IsProcessInJob(process, job, &in_job)) drained = FALSE;
            if (in_job) members->ProcessIdList[i] = (ULONG_PTR)process;
            else CloseHandle(process);
        }
    }
    if (!TerminateJobObject(job, 128u + SIGKILL)) drained = FALSE;
    if (members) {
        for (DWORD i = 0; i < members->NumberOfProcessIdsInList; ++i) {
            HANDLE process = (HANDLE)members->ProcessIdList[i];
            if (!process) continue;
            ULONGLONG elapsed = GetTickCount64() - start;
            DWORD remaining = elapsed < timeout_ms ? timeout_ms - (DWORD)elapsed : 0;
            if (WaitForSingleObject(process, remaining) != WAIT_OBJECT_0) drained = FALSE;
            CloseHandle(process);
        }
        free(members);
    }
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION info;
    int result = -1;
    while (drained && QueryInformationJobObject(job, JobObjectBasicAccountingInformation,
                                                &info, sizeof info, NULL)) {
        if (info.ActiveProcesses == 0) {
            result = 0;
            break;
        }
        if (GetTickCount64() - start >= timeout_ms) break;
        Sleep(1);
    }
    if (!CloseHandle(job)) result = -1;
    /* I use only the time left after draining the job to reap the worker. */
    while (*waited == 0) {
        *waited = waitpid(child, status, WNOHANG);
        if (*waited != 0 || GetTickCount64() - start >= timeout_ms) break;
        Sleep(1);
    }
    return result;
}

pid_t nl_win_spawn_shell_group(const char *command, int stdout_fd, int stderr_fd, int grouped) {
    char shell[PATH_MAX];
    if (!command) { errno = EINVAL; return -1; }
    if (nl_win_find_shell(shell, sizeof(shell)) != 0) { errno = ENOENT; return -1; }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (stdout_fd >= 0) posix_spawn_file_actions_adddup2(&actions, stdout_fd, 1);
    if (stderr_fd >= 0) posix_spawn_file_actions_adddup2(&actions, stderr_fd, 2);
    char *argv[] = { shell, (char *)"-c", (char *)command, NULL };
    fflush(NULL);
    pid_t child = -1;
    int error = nl_win_spawn(&child, shell, 0, &actions, argv, NULL, grouped);
    posix_spawn_file_actions_destroy(&actions);
    if (error) { errno = error; return -1; }
    return child;
}

pid_t nl_win_spawn_shell(const char *command, int stdout_fd, int stderr_fd) {
    return nl_win_spawn_shell_group(command, stdout_fd, stderr_fd, 0);
}

/* ======================================================================
 * system() and popen() through a POSIX shell
 * ====================================================================== */

static int nl_win_find_shell(char *out, size_t size) {
    const char *configured = getenv("NANO_SH");
    if (configured && *configured && nl_win_resolve_program(configured, 1, out, size) == 0) return 0;
    if (nl_win_resolve_program("sh", 1, out, size) == 0) return 0;
    const char *candidates[] = {
        "C:/msys64/usr/bin/sh.exe",
        "C:/Program Files/Git/usr/bin/sh.exe",
        "C:/Program Files/Git/bin/sh.exe",
        NULL
    };
    for (int i = 0; candidates[i]; i++) {
        if (nl_win_file_exists(candidates[i])) {
            snprintf(out, size, "%s", candidates[i]);
            return 0;
        }
    }
    return -1;
}

int nl_win_system(const char *command) {
    char shell[PATH_MAX];
    if (!command) return nl_win_find_shell(shell, sizeof(shell)) == 0 ? 1 : system(NULL);
    fflush(NULL);
    if (nl_win_find_shell(shell, sizeof(shell)) != 0) return system(command);
    char *argv[] = { shell, (char *)"-c", (char *)command, NULL };
    pid_t child = 0;
    int error = nl_win_spawn(&child, shell, 0, NULL, argv, NULL, 0);
    if (error != 0) { errno = error; return -1; }
    int status = 0;
    if (waitpid(child, &status, 0) < 0) return -1;
    return status;
}

typedef struct {
    FILE *stream;
    pid_t pid;
} nl_win_popen_entry;

#define NL_WIN_MAX_POPEN 64
static nl_win_popen_entry nl_win_popen_table[NL_WIN_MAX_POPEN];

FILE *nl_win_popen(const char *command, const char *mode) {
    if (!command || !mode || (mode[0] != 'r' && mode[0] != 'w')) { errno = EINVAL; return NULL; }
    char shell[PATH_MAX];
    if (nl_win_find_shell(shell, sizeof(shell)) != 0) return _popen(command, mode);
    int fds[2];
    if (_pipe(fds, 65536, _O_BINARY | _O_NOINHERIT) != 0) return NULL;
    int reading = mode[0] == 'r';
    int child_end = reading ? fds[1] : fds[0];
    int parent_end = reading ? fds[0] : fds[1];
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, child_end, reading ? 1 : 0);
    char *argv[] = { shell, (char *)"-c", (char *)command, NULL };
    fflush(NULL);
    pid_t child = 0;
    int error = nl_win_spawn(&child, shell, 0, &actions, argv, NULL, 0);
    posix_spawn_file_actions_destroy(&actions);
    _close(child_end);
    if (error != 0) { _close(parent_end); errno = error; return NULL; }
    FILE *stream = _fdopen(parent_end, reading ? "rb" : "wb");
    if (!stream) { _close(parent_end); waitpid(child, NULL, 0); return NULL; }
    for (int i = 0; i < NL_WIN_MAX_POPEN; i++) {
        if (!nl_win_popen_table[i].stream) {
            nl_win_popen_table[i].stream = stream;
            nl_win_popen_table[i].pid = child;
            return stream;
        }
    }
    fclose(stream);
    waitpid(child, NULL, 0);
    errno = EMFILE;
    return NULL;
}

int nl_win_pclose(FILE *stream) {
    for (int i = 0; i < NL_WIN_MAX_POPEN; i++) {
        if (nl_win_popen_table[i].stream == stream) {
            pid_t child = nl_win_popen_table[i].pid;
            nl_win_popen_table[i].stream = NULL;
            fclose(stream);
            int status = 0;
            if (waitpid(child, &status, 0) < 0) return -1;
            return status;
        }
    }
    return _pclose(stream);
}

/* ======================================================================
 * open_memstream
 * ====================================================================== */

typedef struct {
    FILE *stream;
    char **bufp;
    size_t *sizep;
} nl_win_memstream;

#define NL_WIN_MAX_MEMSTREAMS 64
static nl_win_memstream nl_win_memstreams[NL_WIN_MAX_MEMSTREAMS];
static SRWLOCK nl_win_memstream_lock = SRWLOCK_INIT;

static int nl_win_memstream_publish(nl_win_memstream *entry) {
    FILE *stream = entry->stream;
    if (fflush(stream) != 0) return -1;
    long end = ftell(stream);
    if (end < 0) return -1;
    char *buffer = (char *)malloc((size_t)end + 1);
    if (!buffer) return -1;
    if (fseek(stream, 0, SEEK_SET) != 0) { free(buffer); return -1; }
    size_t got = fread(buffer, 1, (size_t)end, stream);
    buffer[got] = '\0';
    fseek(stream, end, SEEK_SET);
    free(*entry->bufp);
    *entry->bufp = buffer;
    *entry->sizep = got;
    return got == (size_t)end ? 0 : -1;
}

FILE *open_memstream(char **bufp, size_t *sizep) {
    if (!bufp || !sizep) { errno = EINVAL; return NULL; }
    FILE *stream = nl_win_tmpfile();
    if (!stream) return NULL;
    *bufp = NULL;
    *sizep = 0;
    AcquireSRWLockExclusive(&nl_win_memstream_lock);
    for (int i = 0; i < NL_WIN_MAX_MEMSTREAMS; i++) {
        if (!nl_win_memstreams[i].stream) {
            nl_win_memstreams[i].stream = stream;
            nl_win_memstreams[i].bufp = bufp;
            nl_win_memstreams[i].sizep = sizep;
            ReleaseSRWLockExclusive(&nl_win_memstream_lock);
            return stream;
        }
    }
    ReleaseSRWLockExclusive(&nl_win_memstream_lock);
    fclose(stream);
    errno = EMFILE;
    return NULL;
}

static int nl_win_memstream_slot(FILE *stream) {
    if (!stream) return -1;
    for (int i = 0; i < NL_WIN_MAX_MEMSTREAMS; i++)
        if (nl_win_memstreams[i].stream == stream) return i;
    return -1;
}

int nl_win_fflush(FILE *stream) {
    AcquireSRWLockExclusive(&nl_win_memstream_lock);
    int slot = nl_win_memstream_slot(stream);
    int rc = slot >= 0 ? nl_win_memstream_publish(&nl_win_memstreams[slot]) : fflush(stream);
    ReleaseSRWLockExclusive(&nl_win_memstream_lock);
    return rc;
}

int nl_win_fclose(FILE *stream) {
    AcquireSRWLockExclusive(&nl_win_memstream_lock);
    int slot = nl_win_memstream_slot(stream);
    int published = 0;
    if (slot >= 0) {
        published = nl_win_memstream_publish(&nl_win_memstreams[slot]);
        nl_win_memstreams[slot].stream = NULL;
    }
    ReleaseSRWLockExclusive(&nl_win_memstream_lock);
    int closed = fclose(stream);
    return published != 0 ? EOF : closed;
}

/* ======================================================================
 * poll
 * ====================================================================== */

ssize_t nl_win_read_available(int fd, void *buffer, size_t count) {
    HANDLE pipe = (HANDLE)_get_osfhandle(fd);
    DWORD available = 0;
    if (!PeekNamedPipe(pipe, NULL, 0, NULL, &available, NULL)) return -1;
    if (count > available) count = available;
    return count ? _read(fd, buffer, (unsigned)count) : 0;
}

static short nl_win_poll_one(struct pollfd *entry) {
    short revents = 0;
    if (entry->fd < 0) return 0;
    if (nl_win_is_socket_fd(entry->fd)) {
        /* My POLL* values are Winsock's, so WSAPoll needs no translation. */
        WSAPOLLFD w;
        w.fd = (SOCKET)_get_osfhandle(entry->fd);
        w.events = (SHORT)(entry->events & (POLLIN | POLLOUT | POLLPRI));
        w.revents = 0;
        if (WSAPoll(&w, 1, 0) > 0) revents = w.revents;
        return revents;
    }
    HANDLE handle = (HANDLE)_get_osfhandle(entry->fd);
    if (handle == INVALID_HANDLE_VALUE) return POLLNVAL;
    DWORD type = GetFileType(handle);
    if (type == FILE_TYPE_PIPE) {
        DWORD available = 0;
        if (!PeekNamedPipe(handle, NULL, 0, NULL, &available, NULL)) {
            DWORD error = GetLastError();
            if (error == ERROR_BROKEN_PIPE || error == ERROR_PIPE_NOT_CONNECTED) {
                revents |= POLLHUP;
            } else if (entry->events & POLLOUT) {
                /* A write end cannot be peeked; it is writable. */
                revents |= POLLOUT;
            } else {
                revents |= POLLERR;
            }
        } else {
            if (available > 0 && (entry->events & POLLIN)) revents |= POLLIN;
            if (entry->events & POLLOUT) revents |= POLLOUT;
        }
        return revents;
    }
    if (type == FILE_TYPE_CHAR) {
        if (entry->events & POLLOUT) revents |= POLLOUT;
        if (entry->events & POLLIN) {
            DWORD events = 0;
            if (!GetNumberOfConsoleInputEvents(handle, &events) || events > 0) revents |= POLLIN;
        }
        return revents;
    }
    return (short)(entry->events & (POLLIN | POLLOUT));
}

int nl_posix_poll(struct pollfd *fds, nfds_t nfds, int timeout) {
    ULONGLONG started = GetTickCount64();
    for (;;) {
        int ready = 0;
        for (nfds_t i = 0; i < nfds; i++) {
            fds[i].revents = nl_win_poll_one(&fds[i]);
            if (fds[i].revents) ready++;
        }
        if (ready > 0 || timeout == 0) return ready;
        if (timeout > 0 && GetTickCount64() - started >= (ULONGLONG)timeout) return 0;
        Sleep(1);
    }
}

/* ======================================================================
 * Memory mappings
 * ====================================================================== */

static DWORD nl_win_page_protection(int prot) {
    if (prot & PROT_EXEC) return (prot & PROT_WRITE) ? PAGE_EXECUTE_READWRITE :
                                  (prot & PROT_READ) ? PAGE_EXECUTE_READ : PAGE_EXECUTE;
    if (prot & PROT_WRITE) return PAGE_READWRITE;
    if (prot & PROT_READ) return PAGE_READONLY;
    return PAGE_NOACCESS;
}

void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    (void)offset;
    if (!(flags & MAP_ANONYMOUS) || fd != -1) { errno = ENODEV; return MAP_FAILED; }
    if (length == 0) { errno = EINVAL; return MAP_FAILED; }
    void *mapped = VirtualAlloc((flags & MAP_FIXED) ? addr : NULL, length, MEM_RESERVE | MEM_COMMIT,
                                nl_win_page_protection(prot));
    if (!mapped) { errno = ENOMEM; return MAP_FAILED; }
    return mapped;
}

int munmap(void *addr, size_t length) {
    (void)length;
    if (!VirtualFree(addr, 0, MEM_RELEASE)) { errno = EINVAL; return -1; }
    return 0;
}

int mprotect(void *addr, size_t length, int prot) {
    DWORD old = 0;
    if (!VirtualProtect(addr, length, nl_win_page_protection(prot), &old)) { errno = EACCES; return -1; }
    return 0;
}

int msync(void *addr, size_t length, int flags) {
    (void)addr; (void)length; (void)flags;
    return 0;
}

int shm_open(const char *name, int oflag, mode_t mode) {
    (void)name; (void)oflag; (void)mode;
    errno = ENOSYS;
    return -1;
}

int shm_unlink(const char *name) {
    (void)name;
    errno = ENOSYS;
    return -1;
}

/* ======================================================================
 * fnmatch (*, ?, [...] with FNM_PATHNAME and FNM_NOESCAPE)
 * ====================================================================== */

int fnmatch(const char *pattern, const char *string, int flags) {
    const char *p = pattern, *s = string;
    const char *star_p = NULL, *star_s = NULL;
    while (*s) {
        if (*p == '*') {
            star_p = ++p;
            star_s = s;
            continue;
        }
        if (*p == '?' && !((flags & FNM_PATHNAME) && *s == '/')) { p++; s++; continue; }
        if (*p == '[') {
            const char *q = p + 1;
            int negate = *q == '!' || *q == '^';
            if (negate) q++;
            int matched = 0;
            int first = 1;
            while (*q && (first || *q != ']')) {
                first = 0;
                char low = *q, high = *q;
                if (q[1] == '-' && q[2] && q[2] != ']') { high = q[2]; q += 2; }
                if ((unsigned char)*s >= (unsigned char)low && (unsigned char)*s <= (unsigned char)high) matched = 1;
                q++;
            }
            if (*q == ']' && matched != negate && !((flags & FNM_PATHNAME) && *s == '/')) {
                p = q + 1;
                s++;
                continue;
            }
        } else {
            char expected = *p;
            if (expected == '\\' && !(flags & FNM_NOESCAPE) && p[1]) expected = *++p;
            if (expected && expected == *s) { p++; s++; continue; }
        }
        if (star_p && !((flags & FNM_PATHNAME) && *star_s == '/')) {
            p = star_p;
            s = ++star_s;
            continue;
        }
        return FNM_NOMATCH;
    }
    while (*p == '*') p++;
    return *p ? FNM_NOMATCH : 0;
}

/* ======================================================================
 * Sockets as CRT descriptors
 * ====================================================================== */

static int nl_win_errno_from_wsa(int error) {
    switch (error) {
    case WSAEWOULDBLOCK: return EWOULDBLOCK;
    case WSAEINPROGRESS: return EINPROGRESS;
    case WSAEALREADY: return EALREADY;
    case WSAECONNREFUSED: return ECONNREFUSED;
    case WSAECONNRESET: return ECONNRESET;
    case WSAECONNABORTED: return ECONNABORTED;
    case WSAETIMEDOUT: return ETIMEDOUT;
    case WSAEADDRINUSE: return EADDRINUSE;
    case WSAEADDRNOTAVAIL: return EADDRNOTAVAIL;
    case WSAENOTCONN: return ENOTCONN;
    case WSAEAFNOSUPPORT: return EAFNOSUPPORT;
    case WSAEINVAL: return EINVAL;
    case WSAEINTR: return EINTR;
    case WSAEMFILE: return EMFILE;
    case WSAENETUNREACH: return ENETUNREACH;
    case WSAEHOSTUNREACH: return EHOSTUNREACH;
    case WSAEACCES: return EACCES;
    default: return EIO;
    }
}

static int nl_win_socket_error(void) {
    errno = nl_win_errno_from_wsa(WSAGetLastError());
    return -1;
}

static SOCKET nl_win_socket_of(int fd) {
    intptr_t handle = _get_osfhandle(fd);
    return handle == (intptr_t)INVALID_HANDLE_VALUE ? INVALID_SOCKET : (SOCKET)handle;
}

int nl_win_is_socket_fd(int fd) {
    if (!nl_win_winsock_ready) return 0;
    SOCKET s = nl_win_socket_of(fd);
    if (s == INVALID_SOCKET) return 0;
    int type = 0;
    int length = (int)sizeof(type);
    return getsockopt(s, SOL_SOCKET, SO_TYPE, (char *)&type, &length) == 0;
}

static int nl_win_wrap_socket(SOCKET s) {
    if (s == INVALID_SOCKET) return nl_win_socket_error();
    int fd = _open_osfhandle((intptr_t)s, _O_RDWR | _O_BINARY);
    if (fd < 0) { closesocket(s); errno = EMFILE; return -1; }
    return fd;
}

int nl_win_socket(int domain, int type, int protocol) {
    nl_win_winsock_start();
    int base_type = type & ~(SOCK_CLOEXEC | SOCK_NONBLOCK);
    /* Non-overlapped sockets let the CRT read() and write() them directly. */
    SOCKET s = WSASocketW(domain, base_type, protocol, NULL, 0, WSA_FLAG_NO_HANDLE_INHERIT);
    return nl_win_wrap_socket(s);
}

int nl_win_socketpair(int domain, int type, int protocol, int fds[2]) {
    (void)domain; (void)protocol;
    nl_win_winsock_start();
    int base_type = type & ~(SOCK_CLOEXEC | SOCK_NONBLOCK);
    if (base_type != SOCK_STREAM) { errno = EOPNOTSUPP; return -1; }
    SOCKET listener = WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, NULL, 0, WSA_FLAG_NO_HANDLE_INHERIT);
    if (listener == INVALID_SOCKET) return nl_win_socket_error();
    struct sockaddr_in address;
    memset(&address, 0, sizeof(address));
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int length = (int)sizeof(address);
    SOCKET client = INVALID_SOCKET, server = INVALID_SOCKET;
    if (bind(listener, (struct sockaddr *)&address, length) != 0 ||
        getsockname(listener, (struct sockaddr *)&address, &length) != 0 ||
        listen(listener, 1) != 0) goto fail;
    client = WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, NULL, 0, WSA_FLAG_NO_HANDLE_INHERIT);
    if (client == INVALID_SOCKET) goto fail;
    if (connect(client, (struct sockaddr *)&address, length) != 0) goto fail;
    server = accept(listener, NULL, NULL);
    if (server == INVALID_SOCKET) goto fail;
    closesocket(listener);
    {
        int nodelay = 1;
        setsockopt(client, IPPROTO_TCP, TCP_NODELAY, (const char *)&nodelay, sizeof(nodelay));
        setsockopt(server, IPPROTO_TCP, TCP_NODELAY, (const char *)&nodelay, sizeof(nodelay));
    }
    fds[0] = nl_win_wrap_socket(client);
    if (fds[0] < 0) { closesocket(server); return -1; }
    fds[1] = nl_win_wrap_socket(server);
    if (fds[1] < 0) { _close(fds[0]); return -1; }
    return 0;
fail:
    nl_win_socket_error();
    if (client != INVALID_SOCKET) closesocket(client);
    if (server != INVALID_SOCKET) closesocket(server);
    closesocket(listener);
    return -1;
}

int nl_win_bind(int fd, const struct sockaddr *addr, socklen_t len) {
    return bind(nl_win_socket_of(fd), addr, len) == 0 ? 0 : nl_win_socket_error();
}

int nl_win_listen(int fd, int backlog) {
    return listen(nl_win_socket_of(fd), backlog) == 0 ? 0 : nl_win_socket_error();
}

int nl_win_accept(int fd, struct sockaddr *addr, socklen_t *len) {
    SOCKET s = accept(nl_win_socket_of(fd), addr, len);
    return nl_win_wrap_socket(s);
}

int nl_win_connect(int fd, const struct sockaddr *addr, socklen_t len) {
    return connect(nl_win_socket_of(fd), addr, len) == 0 ? 0 : nl_win_socket_error();
}

ssize_t nl_win_send(int fd, const void *buf, size_t len, int flags) {
    if (len > 0x7fffffffu) len = 0x7fffffffu;
    int sent = send(nl_win_socket_of(fd), (const char *)buf, (int)len, flags);
    return sent == SOCKET_ERROR ? nl_win_socket_error() : sent;
}

ssize_t nl_win_recv(int fd, void *buf, size_t len, int flags) {
    if (len > 0x7fffffffu) len = 0x7fffffffu;
    int got = recv(nl_win_socket_of(fd), (char *)buf, (int)len, flags);
    return got == SOCKET_ERROR ? nl_win_socket_error() : got;
}

int nl_win_setsockopt(int fd, int level, int name, const void *value, socklen_t len) {
    return setsockopt(nl_win_socket_of(fd), level, name, (const char *)value, len) == 0 ? 0 : nl_win_socket_error();
}

int nl_win_getsockopt(int fd, int level, int name, void *value, socklen_t *len) {
    return getsockopt(nl_win_socket_of(fd), level, name, (char *)value, len) == 0 ? 0 : nl_win_socket_error();
}

int nl_win_shutdown(int fd, int how) {
    return shutdown(nl_win_socket_of(fd), how) == 0 ? 0 : nl_win_socket_error();
}

/* ======================================================================
 * Directory descriptors and the *at() family
 * ====================================================================== */

typedef struct {
    int fd;
    char *path;
    DIR *dir; /* set when fdopendir() adopted the descriptor */
} nl_win_dirfd;

#define NL_WIN_MAX_DIRFDS 256
static nl_win_dirfd nl_win_dirfds[NL_WIN_MAX_DIRFDS];
static SRWLOCK nl_win_dirfd_lock = SRWLOCK_INIT;

static int nl_win_dirfd_slot(int fd) {
    if (fd < 0) return -1;
    for (int i = 0; i < NL_WIN_MAX_DIRFDS; i++)
        if (nl_win_dirfds[i].path && nl_win_dirfds[i].fd == fd) return i;
    return -1;
}

static char *nl_win_dirfd_path_copy(int fd) {
    AcquireSRWLockShared(&nl_win_dirfd_lock);
    int slot = nl_win_dirfd_slot(fd);
    char *copy = slot >= 0 ? _strdup(nl_win_dirfds[slot].path) : NULL;
    ReleaseSRWLockShared(&nl_win_dirfd_lock);
    return copy;
}

static int nl_win_is_absolute(const char *path) {
    return path[0] == '/' || path[0] == '\\' || (isalpha((unsigned char)path[0]) && path[1] == ':');
}

/* I resolve name against a directory descriptor; the caller frees. */
static char *nl_win_at_path(int dirfd, const char *path) {
    if (!path) { errno = EFAULT; return NULL; }
    if (dirfd == AT_FDCWD || nl_win_is_absolute(path)) {
        char *copy = _strdup(path);
        if (!copy) errno = ENOMEM;
        return copy;
    }
    char *base = nl_win_dirfd_path_copy(dirfd);
    if (!base) { errno = _get_osfhandle(dirfd) == -1 ? EBADF : ENOTDIR; return NULL; }
    size_t length = strlen(base) + strlen(path) + 2;
    char *joined = (char *)malloc(length);
    if (joined) snprintf(joined, length, "%s/%s", base, path);
    else errno = ENOMEM;
    free(base);
    return joined;
}

static int nl_win_is_directory(const char *path) {
    DWORD attributes = GetFileAttributesA(path);
    return attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY);
}

static int nl_win_open_directory(const char *path, int flags) {
    char full[PATH_MAX];
    if (!_fullpath(full, path, sizeof(full))) { errno = ENAMETOOLONG; return -1; }
    nl_win_forward_slashes(full);
    int fd = _open("NUL", _O_RDONLY | _O_BINARY | ((flags & O_CLOEXEC) ? _O_NOINHERIT : 0));
    if (fd < 0) return -1;
    char *copy = _strdup(full);
    if (!copy) { _close(fd); errno = ENOMEM; return -1; }
    AcquireSRWLockExclusive(&nl_win_dirfd_lock);
    int stored = 0;
    for (int i = 0; i < NL_WIN_MAX_DIRFDS; i++) {
        if (!nl_win_dirfds[i].path) {
            nl_win_dirfds[i].fd = fd;
            nl_win_dirfds[i].path = copy;
            nl_win_dirfds[i].dir = NULL;
            stored = 1;
            break;
        }
    }
    ReleaseSRWLockExclusive(&nl_win_dirfd_lock);
    if (!stored) { free(copy); _close(fd); errno = EMFILE; return -1; }
    return fd;
}

int nl_win_open(const char *path, int flags, ...) {
    int mode = 0;
    if (flags & O_CREAT) {
        va_list args;
        va_start(args, flags);
        mode = va_arg(args, int);
        va_end(args);
    }
    if (!path) { errno = EFAULT; return -1; }
    if (strcmp(path, "/dev/null") == 0) path = "NUL";
    if (nl_win_is_directory(path)) {
        if ((flags & (O_WRONLY | O_RDWR)) || (flags & O_CREAT && flags & O_EXCL)) {
            errno = (flags & O_EXCL) ? EEXIST : EISDIR;
            return -1;
        }
        return nl_win_open_directory(path, flags);
    }
    if (flags & O_DIRECTORY) {
        errno = GetFileAttributesA(path) == INVALID_FILE_ATTRIBUTES ? ENOENT : ENOTDIR;
        return -1;
    }
    int crt_mode = (mode & 0200) ? (_S_IREAD | _S_IWRITE) : _S_IREAD;
    return _open(path, (flags & ~O_NONBLOCK) | _O_BINARY, crt_mode);
}

/* I validate the opened handle without following its final reparse point. */
int nl_win_open_regular_nofollow(const char *path) {
    HANDLE handle = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                NULL, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (handle == INVALID_HANDLE_VALUE) { errno = EIO; return -1; }
    BY_HANDLE_FILE_INFORMATION info;
    if (GetFileType(handle) != FILE_TYPE_DISK || !GetFileInformationByHandle(handle, &info) ||
        (info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY))) {
        CloseHandle(handle);
        errno = EINVAL;
        return -1;
    }
    int fd = _open_osfhandle((intptr_t)handle, _O_RDONLY | _O_BINARY | _O_NOINHERIT);
    if (fd < 0) CloseHandle(handle);
    return fd;
}

int nl_win_close(int fd) {
    DIR *adopted = NULL;
    char *path = NULL;
    AcquireSRWLockExclusive(&nl_win_dirfd_lock);
    int slot = nl_win_dirfd_slot(fd);
    if (slot >= 0) {
        path = nl_win_dirfds[slot].path;
        adopted = nl_win_dirfds[slot].dir;
        nl_win_dirfds[slot].path = NULL;
        nl_win_dirfds[slot].dir = NULL;
    }
    ReleaseSRWLockExclusive(&nl_win_dirfd_lock);
    free(path);
    (void)adopted;
    nl_win_nonblocking_set(fd, 0);
    if (slot < 0 && nl_win_is_socket_fd(fd)) {
        /* Winsock must release the socket before the CRT forgets its handle. */
        SOCKET s = (SOCKET)_get_osfhandle(fd);
        closesocket(s);
        _close(fd); /* reports EBADF for the already-closed handle; ignored */
        return 0;
    }
    return _close(fd);
}

int nl_win_fstat(int fd, struct stat *st) {
    char *path = nl_win_dirfd_path_copy(fd);
    if (path) {
        int rc = stat(path, st);
        free(path);
        return rc;
    }
    return fstat(fd, st);
}

int nl_win_directory_identity(const char *path, uint64_t *device, uint64_t *inode) {
    HANDLE handle = CreateFileA(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (handle == INVALID_HANDLE_VALUE) return -1;
    BY_HANDLE_FILE_INFORMATION info;
    BOOL found = GetFileInformationByHandle(handle, &info);
    CloseHandle(handle);
    if (!found || !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return -1;
    *device = info.dwVolumeSerialNumber;
    *inode = ((uint64_t)info.nFileIndexHigh << 32) | info.nFileIndexLow;
    return 0;
}

int nl_win_file_identity(const char *path, uint64_t *device, uint64_t *inode) {
    HANDLE handle = CreateFileA(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (handle == INVALID_HANDLE_VALUE) {
        DWORD error = GetLastError();
        return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? 0 : -1;
    }
    BY_HANDLE_FILE_INFORMATION info;
    BOOL ok = GetFileInformationByHandle(handle, &info);
    CloseHandle(handle);
    if (!ok) return -1;
    *device = info.dwVolumeSerialNumber;
    *inode = ((uint64_t)info.nFileIndexHigh << 32) | info.nFileIndexLow;
    return 1;
}

int openat(int dirfd, const char *path, int flags, ...) {
    int mode = 0;
    if (flags & O_CREAT) {
        va_list args;
        va_start(args, flags);
        mode = va_arg(args, int);
        va_end(args);
    }
    char *full = nl_win_at_path(dirfd, path);
    if (!full) return -1;
    int fd = nl_win_open(full, flags, mode);
    int saved = errno;
    free(full);
    errno = saved;
    return fd;
}

int unlinkat(int dirfd, const char *path, int flags) {
    char *full = nl_win_at_path(dirfd, path);
    if (!full) return -1;
    int rc = (flags & AT_REMOVEDIR) ? _rmdir(full) : _unlink(full);
    if (rc != 0 && !(flags & AT_REMOVEDIR) && errno == EACCES) {
        /* Read-only files refuse deletion on Windows; POSIX only asks the
         * directory. I clear the attribute and retry once. */
        SetFileAttributesA(full, FILE_ATTRIBUTE_NORMAL);
        rc = _unlink(full);
    }
    int saved = errno;
    free(full);
    errno = saved;
    return rc;
}

int mkdirat(int dirfd, const char *path, mode_t mode) {
    (void)mode;
    char *full = nl_win_at_path(dirfd, path);
    if (!full) return -1;
    int rc = _mkdir(full);
    int saved = errno;
    free(full);
    errno = saved;
    return rc;
}

int fstatat(int dirfd, const char *path, struct stat *st, int flags) {
    (void)flags;
    char *full = nl_win_at_path(dirfd, path);
    if (!full) return -1;
    int rc = stat(full, st);
    int saved = errno;
    free(full);
    errno = saved;
    return rc;
}

int renameat(int fromfd, const char *from, int tofd, const char *to) {
    char *source = nl_win_at_path(fromfd, from);
    if (!source) return -1;
    char *target = nl_win_at_path(tofd, to);
    if (!target) { free(source); return -1; }
    int rc = nl_win_rename(source, target);
    int saved = errno;
    free(source);
    free(target);
    errno = saved;
    return rc;
}

DIR *fdopendir(int fd) {
    char *path = nl_win_dirfd_path_copy(fd);
    if (!path) { errno = _get_osfhandle(fd) == -1 ? EBADF : ENOTDIR; return NULL; }
    DIR *dir = opendir(path);
    free(path);
    if (!dir) return NULL;
    AcquireSRWLockExclusive(&nl_win_dirfd_lock);
    int slot = nl_win_dirfd_slot(fd);
    if (slot >= 0) nl_win_dirfds[slot].dir = dir;
    ReleaseSRWLockExclusive(&nl_win_dirfd_lock);
    return dir;
}

int dirfd(DIR *dir) {
    if (!dir) { errno = EINVAL; return -1; }
    AcquireSRWLockShared(&nl_win_dirfd_lock);
    int found = -1;
    for (int i = 0; i < NL_WIN_MAX_DIRFDS; i++)
        if (nl_win_dirfds[i].path && nl_win_dirfds[i].dir == dir) { found = nl_win_dirfds[i].fd; break; }
    ReleaseSRWLockShared(&nl_win_dirfd_lock);
    if (found >= 0) return found;
    /* A plain opendir() stream: mingw keeps the search pattern "path\*". */
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s", dir->dd_name);
    size_t length = strlen(path);
    if (length >= 2 && path[length - 1] == '*' && (path[length - 2] == '\\' || path[length - 2] == '/'))
        path[length - 2] = '\0';
    int fd = nl_win_open_directory(path, O_CLOEXEC);
    if (fd < 0) return -1;
    AcquireSRWLockExclusive(&nl_win_dirfd_lock);
    int slot = nl_win_dirfd_slot(fd);
    if (slot >= 0) nl_win_dirfds[slot].dir = dir;
    ReleaseSRWLockExclusive(&nl_win_dirfd_lock);
    return fd;
}

int nl_win_closedir(DIR *dir) {
    int owned_fd = -1;
    AcquireSRWLockShared(&nl_win_dirfd_lock);
    for (int i = 0; i < NL_WIN_MAX_DIRFDS; i++)
        if (nl_win_dirfds[i].path && nl_win_dirfds[i].dir == dir) { owned_fd = nl_win_dirfds[i].fd; break; }
    ReleaseSRWLockShared(&nl_win_dirfd_lock);
    int rc = closedir(dir);
    /* POSIX: the descriptor given to fdopendir() belongs to the stream. */
    if (owned_fd >= 0) nl_win_close(owned_fd);
    return rc;
}

/* ======================================================================
 * Lines, descriptor printf, signal sets
 * ====================================================================== */

ssize_t getdelim(char **line, size_t *capacity, int delimiter, FILE *stream) {
    if (!line || !capacity || !stream) { errno = EINVAL; return -1; }
    size_t used = 0;
    if (!*line || *capacity == 0) {
        size_t initial = 128;
        char *buffer = (char *)realloc(*line, initial);
        if (!buffer) { errno = ENOMEM; return -1; }
        *line = buffer;
        *capacity = initial;
    }
    int c;
    while ((c = fgetc(stream)) != EOF) {
        if (used + 2 > *capacity) {
            size_t grown = *capacity * 2;
            char *buffer = (char *)realloc(*line, grown);
            if (!buffer) { errno = ENOMEM; return -1; }
            *line = buffer;
            *capacity = grown;
        }
        (*line)[used++] = (char)c;
        if (c == delimiter) break;
    }
    (*line)[used] = '\0';
    if (used == 0) return -1;
    return (ssize_t)used;
}

ssize_t getline(char **line, size_t *capacity, FILE *stream) {
    return getdelim(line, capacity, '\n', stream);
}

int vdprintf(int fd, const char *format, va_list args) {
    va_list copy;
    va_copy(copy, args);
    int length = vsnprintf(NULL, 0, format, copy);
    va_end(copy);
    if (length < 0) return -1;
    char *buffer = (char *)malloc((size_t)length + 1);
    if (!buffer) { errno = ENOMEM; return -1; }
    vsnprintf(buffer, (size_t)length + 1, format, args);
    int written = 0;
    while (written < length) {
        int n = _write(fd, buffer + written, (unsigned)(length - written));
        if (n <= 0) { free(buffer); return -1; }
        written += n;
    }
    free(buffer);
    return length;
}

int dprintf(int fd, const char *format, ...) {
    va_list args;
    va_start(args, format);
    int rc = vdprintf(fd, format, args);
    va_end(args);
    return rc;
}

int sigismember(const sigset_t *set, int sig) {
    if (!set || sig <= 0 || sig >= 64) { errno = EINVAL; return -1; }
    return (*set & ((sigset_t)1 << sig)) ? 1 : 0;
}

/* No asynchronous POSIX signal is ever pending on Windows. */
int sigpending(sigset_t *set) { if (set) *set = 0; return 0; }
int sigwait(const sigset_t *set, int *sig) { (void)set; if (sig) *sig = 0; return EINVAL; }
int pthread_sigmask(int how, const sigset_t *set, sigset_t *old) { return sigprocmask(how, set, old); }

#endif /* _WIN32 */
