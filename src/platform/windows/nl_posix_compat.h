/* nl_posix_compat.h -- the POSIX surface I need on native Windows (mingw-w64).
 *
 * My Makefile force-includes this header (-include) only when the target C
 * compiler reports a mingw/windows triple, so Linux and macOS builds never see
 * it. It is self-guarded as well: on any non-Windows target it is empty.
 *
 * I keep <windows.h> out of this header on purpose. Its macros (min, max, near,
 * far, ERROR, IN, OUT, TokenType, interface, ...) collide with my own names, so
 * every Win32 call lives in nl_posix_compat.c and I only declare the POSIX
 * shapes here.
 *
 * What is genuinely implemented (not stubbed): realpath, setenv/unsetenv,
 * getentropy, open_memstream, pread/pwrite, fsync, rename-over-existing,
 * mkdtemp, posix_spawn/posix_spawnp (stdio redirection), waitpid/kill,
 * alarm, pipe, system/popen through a POSIX sh, sysconf page size.
 *
 * What is refused with an honest errno: fork (ENOSYS) and Unix-domain or
 * shared-memory facilities that Windows does not offer in POSIX form. Callers
 * that need process isolation take a Windows path instead of fork. */
#ifndef NL_POSIX_COMPAT_H
#define NL_POSIX_COMPAT_H

#if defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN 1
#endif
#ifndef NOMINMAX
#define NOMINMAX 1
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <signal.h>
#include <fcntl.h>
#include <io.h>
#include <direct.h>
#include <process.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <time.h>
#include <dirent.h>
#include <stdarg.h>
#include <pthread.h>
#include <pthread_signal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- process identity and signals ---------------------------------------- */
#ifndef SIGHUP
#define SIGHUP 1
#endif
#ifndef SIGQUIT
#define SIGQUIT 3
#endif
#ifndef SIGTRAP
#define SIGTRAP 5
#endif
#ifndef SIGBUS
#define SIGBUS 7
#endif
#ifndef SIGKILL
#define SIGKILL 9
#endif
#ifndef SIGUSR1
#define SIGUSR1 10
#endif
#ifndef SIGUSR2
#define SIGUSR2 12
#endif
#ifndef SIGPIPE
#define SIGPIPE 13
#endif
#ifndef SIGALRM
#define SIGALRM 14
#endif
#ifndef SIGCHLD
#define SIGCHLD 17
#endif
#ifndef SIGCONT
#define SIGCONT 18
#endif
#ifndef SIGSTOP
#define SIGSTOP 19
#endif
#ifndef SIGXCPU
#define SIGXCPU 24
#endif

#ifndef _POSIX
typedef _sigset_t sigset_t;
#endif
#ifndef SIG_BLOCK
#define SIG_BLOCK 0
#define SIG_UNBLOCK 1
#define SIG_SETMASK 2
#endif
int sigemptyset(sigset_t *set);
int sigfillset(sigset_t *set);
int sigaddset(sigset_t *set, int sig);
int sigdelset(sigset_t *set, int sig);
int sigprocmask(int how, const sigset_t *set, sigset_t *old);
int sigismember(const sigset_t *set, int sig);
int sigpending(sigset_t *set);
int sigwait(const sigset_t *set, int *sig);
/* winpthreads defines pthread_sigmask as a macro that drops its arguments. */
#undef pthread_sigmask
int pthread_sigmask(int how, const sigset_t *set, sigset_t *old);

#ifndef SA_RESTART
#define SA_RESTART 0x10000000
#endif
#ifndef SA_NOCLDSTOP
#define SA_NOCLDSTOP 1
#endif
#ifndef SA_SIGINFO
#define SA_SIGINFO 4
#endif
#ifndef SA_RESETHAND
#define SA_RESETHAND 0x80000000
#endif
typedef struct { int si_signo; int si_code; int si_pid; void *si_addr; } siginfo_t;
struct sigaction {
    union {
        void (*sa_handler)(int);
        void (*sa_sigaction)(int, siginfo_t *, void *);
    };
    sigset_t sa_mask;
    int sa_flags;
};
int sigaction(int sig, const struct sigaction *act, struct sigaction *old);

/* Windows has no fork(); fork() fails with ENOSYS.
 *
 * Where I fork only to isolate and supervise work in a child (shadow tests),
 * nl_win_fork_reexec() gives the same shape: the parent starts a fresh copy of
 * this program with the same command line and working directory, and that
 * copy returns 0 from the same call site. The child's stdout and stderr stay
 * on NUL until that point, so it repeats no output, and the descriptors in
 * share[] (plus 1 and 2) are rebound to the parent's handles under the same
 * numbers. Each call site passes its own role name. */
pid_t fork(void);
pid_t nl_win_fork_reexec(const char *role, const int *share, int share_count);
/* I give the caller job ownership independently of waitpid's worker ownership. */
pid_t nl_win_fork_reexec_group(const char *role, const int *share, int share_count, void **job);
/* I terminate, drain and close the caller's job, including on failure. If
 * *waited is zero, I reap the worker with the time left in the same budget. */
int nl_win_stop_reexec_group(void *job, pid_t child, pid_t *waited, int *status,
                             unsigned timeout_ms);
int nl_win_is_reexec_role(const char *role);
/* fork()+execl("/bin/sh", "sh", "-c", command) with stdout/stderr redirected
 * to the given descriptors (-1 inherits). */
pid_t nl_win_spawn_shell(const char *command, int stdout_fd, int stderr_fd);
pid_t nl_win_spawn_shell_group(const char *command, int stdout_fd, int stderr_fd, int grouped);
int nl_win_spawn_pty(pid_t *pid, const char *file, char *const argv[],
                     char *const envp[], void *console);
int nl_win_child_running(pid_t pid);
ssize_t nl_win_read_available(int fd, void *buffer, size_t count);
int kill(pid_t pid, int sig);
/* I keep the compatibility symbol distinct from alarms in static libraries. */
unsigned int nl_win_alarm(unsigned int seconds);
#define alarm(seconds) nl_win_alarm(seconds)
pid_t setsid(void);
int setpgid(pid_t pid, pid_t pgid);
pid_t getppid(void);
pid_t getpgrp(void);
typedef unsigned int uid_t;
typedef unsigned int gid_t;
uid_t getuid(void);
uid_t geteuid(void);
gid_t getgid(void);
gid_t getegid(void);

/* ---- file system ---------------------------------------------------------- */
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
#ifndef S_IFLNK
#define S_IFLNK 0120000
#endif
#ifndef S_ISLNK
#define S_ISLNK(m) 0
#endif
#ifndef S_IFSOCK
#define S_IFSOCK 0140000
#endif
#ifndef S_ISSOCK
#define S_ISSOCK(m) 0
#endif
#ifndef S_ISUID
#define S_ISUID 04000
#define S_ISGID 02000
#define S_ISVTX 01000
#endif
#ifndef S_IRWXU
#define S_IRWXU 0700
#define S_IRWXG 0070
#define S_IRWXO 0007
#endif
#ifndef S_IRGRP
#define S_IRGRP 0040
#define S_IWGRP 0020
#define S_IXGRP 0010
#define S_IROTH 0004
#define S_IWOTH 0002
#define S_IXOTH 0001
#endif
#ifndef S_IRUSR
#define S_IRUSR 0400
#define S_IWUSR 0200
#define S_IXUSR 0100
#endif

/* Windows has no symbolic link semantics I rely on; lstat is stat there. */
#define lstat(path, buf) stat((path), (buf))
#define fchmod(fd, mode) (((void)(fd)), ((void)(mode)), 0)
#define chown(path, uid, gid) (((void)(path)), ((void)(uid)), ((void)(gid)), 0)
#define fchown(fd, uid, gid) (((void)(fd)), ((void)(uid)), ((void)(gid)), 0)
/* mingw-w64 mkdir takes no mode; POSIX callers always pass one. */
#define mkdir(path, mode) (((void)(mode)), _mkdir(path))

char *realpath(const char *path, char *resolved);
/* access(X_OK) is EINVAL in the UCRT; I answer it as "exists". */
int nl_win_access(const char *path, int mode);
#undef access
#define access(path, mode) nl_win_access((path), (mode))
ssize_t readlink(const char *path, char *buf, size_t size);
int symlink(const char *target, const char *linkpath);
int link(const char *target, const char *linkpath);
char *mkdtemp(char *templ);
FILE *nl_win_tmpfile(void);
int fsync(int fd);
int fdatasync(int fd);
ssize_t pread(int fd, void *buf, size_t count, off_t offset);
ssize_t pwrite(int fd, const void *buf, size_t count, off_t offset);
int nl_win_rename(const char *from, const char *to);
#define rename(from, to) nl_win_rename((from), (to))
int nl_win_pipe(int fds[2]);
#define pipe(fds) nl_win_pipe(fds)
int nl_win_open_regular_nofollow(const char *path);

/* A bit the UCRT never uses. nl_win_open strips it; fcntl(F_SETFL) applies
 * it to sockets through FIONBIO. */
#ifndef O_NONBLOCK
#define O_NONBLOCK 0x01000000
#endif
#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC _O_NOINHERIT
#endif
#ifndef O_DIRECTORY
#define O_DIRECTORY 0
#endif
#ifndef O_NOCTTY
#define O_NOCTTY 0
#endif
#ifndef O_SYNC
#define O_SYNC 0
#endif
#ifndef F_GETFD
#define F_GETFD 1
#define F_SETFD 2
#define F_GETFL 3
#define F_SETFL 4
#define F_DUPFD 0
#endif
#ifndef F_DUPFD_CLOEXEC
#define F_DUPFD_CLOEXEC 1030
#endif
#ifndef FD_CLOEXEC
#define FD_CLOEXEC 1
#endif
int fcntl(int fd, int cmd, ...);

/* Directory descriptors. Windows cannot open a directory as a CRT
 * descriptor, so I back each one with a NUL handle (a real, closable fd) and
 * remember the directory path beside it. The *at() family resolves relative
 * names against that path. */
#define AT_FDCWD (-100)
#define AT_REMOVEDIR 0x200
#define AT_SYMLINK_NOFOLLOW 0x100
int nl_win_open(const char *path, int flags, ...);
int nl_win_close(int fd);
int nl_win_fstat(int fd, struct stat *st);
int nl_win_directory_identity(const char *path, uint64_t *device, uint64_t *inode);
int nl_win_file_identity(const char *path, uint64_t *device, uint64_t *inode);
int nl_win_self_exe(char *path, size_t size);
int openat(int dirfd, const char *path, int flags, ...);
int unlinkat(int dirfd, const char *path, int flags);
int mkdirat(int dirfd, const char *path, mode_t mode);
int fstatat(int dirfd, const char *path, struct stat *st, int flags);
int renameat(int fromfd, const char *from, int tofd, const char *to);
DIR *fdopendir(int fd);
int dirfd(DIR *dir);
int nl_win_closedir(DIR *dir);
#define open(...) nl_win_open(__VA_ARGS__)
#define close(fd) nl_win_close(fd)
#undef fstat
#define fstat(fd, st) nl_win_fstat((fd), (st))
#define closedir(dir) nl_win_closedir(dir)

/* ---- environment, entropy, memory ---------------------------------------- */
int setenv(const char *name, const char *value, int overwrite);
int unsetenv(const char *name);
int getentropy(void *buffer, size_t length);
#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE 30
#define _SC_PAGE_SIZE _SC_PAGESIZE
#define _SC_NPROCESSORS_ONLN 84
#define _SC_NPROCESSORS_CONF 83
#define _SC_CLK_TCK 2
#endif
long sysconf(int name);
int getpagesize(void);

/* ---- streams --------------------------------------------------------------- */
ssize_t getdelim(char **line, size_t *capacity, int delimiter, FILE *stream);
ssize_t getline(char **line, size_t *capacity, FILE *stream);
int dprintf(int fd, const char *format, ...) __attribute__((format(printf, 2, 3)));
int vdprintf(int fd, const char *format, va_list args);
FILE *open_memstream(char **bufp, size_t *sizep);
int nl_win_fclose(FILE *stream);
int nl_win_fflush(FILE *stream);
/* I leave std::fclose and std::fflush to the C++ library. C++ callers that
 * open my memory streams call nl_win_fclose and nl_win_fflush explicitly. */
#ifndef __cplusplus
#define fclose(stream) nl_win_fclose(stream)
#define fflush(stream) nl_win_fflush(stream)
#endif

/* system() and popen() run POSIX shell command lines (single quotes,
 * 2>/dev/null, &&). I route them through sh (NANO_SH, then sh on PATH) and
 * only fall back to cmd.exe when no POSIX shell exists. */
int nl_win_system(const char *command);
FILE *nl_win_popen(const char *command, const char *mode);
int nl_win_pclose(FILE *stream);
#undef popen
#undef pclose
#define system(command) nl_win_system(command)
#define popen(command, mode) nl_win_popen((command), (mode))
#define pclose(stream) nl_win_pclose(stream)

#include <pthread_time.h>

#ifdef __cplusplus
}
#endif

#endif /* _WIN32 */
#endif /* NL_POSIX_COMPAT_H */
