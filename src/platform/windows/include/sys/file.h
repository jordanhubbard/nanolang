/* sys/file.h for native Windows: advisory whole-file locks on LockFileEx. */
#ifndef NL_WIN_SYS_FILE_H
#define NL_WIN_SYS_FILE_H
#define LOCK_SH 1
#define LOCK_EX 2
#define LOCK_NB 4
#define LOCK_UN 8
int flock(int fd, int operation);
#endif
