#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <libproc.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/proc.h>
#include <sys/proc_info.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

/* I refuse to compile this ARM64-only observer against a different ABI. */
#if !defined(__APPLE__) || !defined(__aarch64__)
#error I require Darwin ARM64 for this observer
#endif
typedef char nl_identity_bsd_size[(sizeof(struct proc_bsdinfo) == 136) ? 1 : -1];
typedef char nl_identity_path_size[(PROC_PIDPATHINFO_MAXSIZE == 4096) ? 1 : -1];
typedef char nl_identity_state_values[(SRUN == 2 && SSLEEP == 3 && SZOMB == 5 && SSTOP == 4) ? 1 : -1];
typedef char nl_identity_absence_errno[(ESRCH == 3) ? 1 : -1];

/* I collect raw identity reads only. I never signal, suspend or reap a PID.
 * My exit status describes API/clock collection, never target liveness or
 * descriptive-stack acceptance. My consumer must validate every field. */
static bool monotonic(uint64_t *result) {
    struct timespec value = {0};
    if (clock_gettime(CLOCK_MONOTONIC, &value) || value.tv_sec < 0 ||
        value.tv_nsec < 0 || value.tv_nsec >= 1000000000L) return false;
    *result = (uint64_t)value.tv_sec * UINT64_C(1000000000) + (uint64_t)value.tv_nsec;
    return true;
}

static void bsd_json(const struct proc_bsdinfo *value, int result, int error) {
    printf("{\"result\":%d,\"errno\":%d,\"expected_size\":%zu,"
           "\"pid\":%u,\"ppid\":%u,\"status\":%u,"
           "\"start_seconds\":%" PRIu64 ",\"start_microseconds\":%" PRIu64 "}",
           result, error, sizeof *value, value->pbi_pid, value->pbi_ppid,
           value->pbi_status, (uint64_t)value->pbi_start_tvsec,
           (uint64_t)value->pbi_start_tvusec);
}

static bool query(pid_t pid) {
    struct proc_bsdinfo first = {0}, second = {0};
    struct rusage_info_v0 usage = {0};
    char path[PROC_PIDPATHINFO_MAXSIZE] = {0};
    uint64_t before = 0, after = 0;
    bool before_ok = monotonic(&before);
    errno = 0;
    int first_result = proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &first, sizeof first);
    int first_error = errno;
    errno = 0;
    int usage_result = proc_pid_rusage(pid, RUSAGE_INFO_V0, (rusage_info_t *)&usage);
    int usage_error = errno;
    errno = 0;
    int path_result = proc_pidpath(pid, path, sizeof path);
    int path_error = errno;
    errno = 0;
    int second_result = proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &second, sizeof second);
    int second_error = errno;
    bool after_ok = monotonic(&after);
    size_t length = 0;
    while (length < sizeof path && path[length]) ++length;
    printf("{\"pid\":%d,\"clock\":\"CLOCK_MONOTONIC\",\"before_ok\":%s,"
           "\"after_ok\":%s,\"before_ns\":%" PRIu64 ",\"after_ns\":%" PRIu64
           ",\"first_bsd\":", pid, before_ok ? "true" : "false",
           after_ok ? "true" : "false", before, after);
    bsd_json(&first, first_result, first_error);
    printf(",\"usage\":{\"result\":%d,\"errno\":%d,\"start_absolute\":%" PRIu64
           ",\"exit_absolute\":%" PRIu64 "},\"path\":{\"result\":%d,\"errno\":%d,"
           "\"capacity\":%zu,\"nul_terminated\":%s,\"bytes_hex\":\"",
           usage_result, usage_error, usage.ri_proc_start_abstime, usage.ri_proc_exit_abstime,
           path_result, path_error, sizeof path, length < sizeof path ? "true" : "false");
    for (size_t i = 0; i < length; ++i) printf("%02x", (unsigned)(unsigned char)path[i]);
    printf("\"},\"second_bsd\":");
    bsd_json(&second, second_result, second_error);
    printf("}");
    return before_ok && after_ok && before < after &&
           first_result == (int)sizeof first && second_result == (int)sizeof second &&
           !usage_result && path_result > 0 && length < sizeof path;
}

static bool parse_pid(const char *text, pid_t *pid) {
    if (!*text) return false;
    for (const char *p = text; *p; ++p) if (*p < '0' || *p > '9') return false;
    errno = 0;
    char *end = NULL;
    long value = strtol(text, &end, 10);
    if (errno || !end || *end || value <= 0 || value > INT_MAX) return false;
    *pid = (pid_t)value;
    return true;
}

int main(int argc, char **argv) {
    pid_t parent, child;
    if (argc != 3 || !parse_pid(argv[1], &parent) || !parse_pid(argv[2], &child) ||
        parent == child) return 2;
    uint64_t before = 0, after = 0;
    bool before_ok = monotonic(&before);
    printf("{\"kind\":\"raw_darwin_parent_child_identity\",\"clock\":\"CLOCK_MONOTONIC\","
           "\"helper_pid\":%d,\"helper_ppid\":%d,\"before_ok\":%s,"
           "\"before_ns\":%" PRIu64 ",\"state_constants\":{\"SRUN\":%d,\"SSLEEP\":%d,"
           "\"SZOMB\":%d,\"SSTOP\":%d},\"parent\":",
           getpid(), getppid(), before_ok ? "true" : "false", before,
           SRUN, SSLEEP, SZOMB, SSTOP);
    bool parent_ok = query(parent);
    printf(",\"child\":");
    bool child_ok = query(child);
    bool after_ok = monotonic(&after);
    printf(",\"after_ok\":%s,\"after_ns\":%" PRIu64 "}\n",
           after_ok ? "true" : "false", after);
    bool output_ok = fflush(stdout) == 0 && !ferror(stdout);
    return before_ok && after_ok && before < after && parent_ok && child_ok && output_ok ? 0 : 2;
}
