#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <time.h>

/* I export these clocks for FFI lookup in both the interpreter and NanoVM. */
int64_t nl_timing_get_microseconds(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_REALTIME, &now)) return -1;
    return (int64_t)now.tv_sec * 1000000 + now.tv_nsec / 1000;
}

int64_t nl_timing_get_nanoseconds(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) return -1;
    return (int64_t)now.tv_sec * 1000000000 + now.tv_nsec;
}

int64_t nl_get_time_ms(void) {
    int64_t us = nl_timing_get_microseconds();
    return us < 0 ? -1 : us / 1000;
}
