#ifndef NANO_EVAL_PROCESS_H
#define NANO_EVAL_PROCESS_H

#include <stdint.h>
#include <sys/types.h>

#ifdef _WIN32
#define NE_EXE ".exe"
#else
#define NE_EXE ""
#endif

int ne_find_program(const char *env, const char *fallback, char *path, size_t size);
int ne_spawn(char *const argv[], pid_t *pid, int *input, int *output);
void ne_terminate(pid_t pid);
int ne_wait_until(pid_t pid, int *status, int64_t deadline);

#endif
