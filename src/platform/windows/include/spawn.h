/* spawn.h for native Windows: posix_spawn on CreateProcess.
 * File actions may redirect, open or close descriptors 0, 1 and 2; that is the
 * subset my process helpers use. Attributes are accepted; process groups and
 * signal masks have no Windows meaning and are ignored. */
#ifndef NL_WIN_SPAWN_H
#define NL_WIN_SPAWN_H
#include <sys/types.h>
#include <signal.h>
#define NL_WIN_SPAWN_MAX_ACTIONS 16
typedef struct {
    int kind; /* 1 dup2, 2 open, 3 close, 4 chdir */
    int fd;
    int newfd;
    int oflag;
    int mode;
    char *path;
} nl_win_spawn_action;
typedef struct {
    int count;
    nl_win_spawn_action actions[NL_WIN_SPAWN_MAX_ACTIONS];
} posix_spawn_file_actions_t;
typedef struct {
    short flags;
    pid_t pgroup;
    sigset_t sigmask;
    sigset_t sigdefault;
} posix_spawnattr_t;
#define POSIX_SPAWN_RESETIDS 0x01
#define POSIX_SPAWN_SETPGROUP 0x02
#define POSIX_SPAWN_SETSIGDEF 0x04
#define POSIX_SPAWN_SETSIGMASK 0x08
#define POSIX_SPAWN_SETSCHEDPARAM 0x10
#define POSIX_SPAWN_SETSCHEDULER 0x20
#define POSIX_SPAWN_SETSID 0x80
int posix_spawn(pid_t *pid, const char *path, const posix_spawn_file_actions_t *actions,
                const posix_spawnattr_t *attr, char *const argv[], char *const envp[]);
int posix_spawnp(pid_t *pid, const char *file, const posix_spawn_file_actions_t *actions,
                 const posix_spawnattr_t *attr, char *const argv[], char *const envp[]);
/* I start this child in a job that can be terminated through kill(-pid, sig). */
int nl_win_spawn_group(pid_t *pid, const char *path, const posix_spawn_file_actions_t *actions,
                       char *const argv[]);
int posix_spawn_file_actions_init(posix_spawn_file_actions_t *actions);
int posix_spawn_file_actions_destroy(posix_spawn_file_actions_t *actions);
int posix_spawn_file_actions_adddup2(posix_spawn_file_actions_t *actions, int fd, int newfd);
int posix_spawn_file_actions_addopen(posix_spawn_file_actions_t *actions, int fd,
                                     const char *path, int oflag, mode_t mode);
int posix_spawn_file_actions_addclose(posix_spawn_file_actions_t *actions, int fd);
int posix_spawn_file_actions_addchdir_np(posix_spawn_file_actions_t *actions, const char *path);
int posix_spawnattr_init(posix_spawnattr_t *attr);
int posix_spawnattr_destroy(posix_spawnattr_t *attr);
int posix_spawnattr_setflags(posix_spawnattr_t *attr, short flags);
int posix_spawnattr_setpgroup(posix_spawnattr_t *attr, pid_t pgroup);
int posix_spawnattr_setsigmask(posix_spawnattr_t *attr, const sigset_t *mask);
int posix_spawnattr_setsigdefault(posix_spawnattr_t *attr, const sigset_t *mask);
#endif
