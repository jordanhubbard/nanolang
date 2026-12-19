/* sys/mman.h for native Windows: anonymous private or shared mappings on
 * VirtualAlloc. File-backed mappings are refused with ENODEV. */
#ifndef NL_WIN_SYS_MMAN_H
#define NL_WIN_SYS_MMAN_H
#include <sys/types.h>
#define PROT_NONE 0
#define PROT_READ 1
#define PROT_WRITE 2
#define PROT_EXEC 4
#define MAP_SHARED 0x01
#define MAP_PRIVATE 0x02
#define MAP_FIXED 0x10
#define MAP_ANONYMOUS 0x20
#define MAP_ANON MAP_ANONYMOUS
#define MAP_FAILED ((void *)-1)
#define MS_ASYNC 1
#define MS_SYNC 4
void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset);
int munmap(void *addr, size_t length);
int mprotect(void *addr, size_t length, int prot);
int msync(void *addr, size_t length, int flags);
int shm_open(const char *name, int oflag, mode_t mode);
int shm_unlink(const char *name);
#endif
