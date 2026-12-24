#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "nano_eval_freeze.h"
#include "nano_eval_ipc.h"
#include "nano_eval_process.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int write_file(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    if (!f) {
        return -1;
    }
    if (fputs(text, f) == EOF) {
        fclose(f);
        return -1;
    }
    if (fclose(f) != 0) {
        return -1;
    }
    return 0;
}

static int run_timeout(char *const argv[], int timeout_sec, char *out, size_t outn) {
    pid_t pid;
    int output;
    size_t got = 0;
    int status;
    int64_t deadline = ne_now_ms() + timeout_sec * 1000;
    out[0] = '\0';
    if (ne_spawn(argv, &pid, NULL, &output) != 0) {
        snprintf(out, outn, "I could not start the child.");
        return -1;
    }

    /* I keep draining after the diagnostic buffer fills, under the same
     * deadline as the child wait. */
    char discarded[4096];
    ssize_t n;
    do {
        size_t space = outn - got - 1;
        n = ne_read_until(output, space ? out + got : discarded,
                          space ? space : sizeof(discarded), deadline);
        if (n > 0 && space) got += (size_t)n;
    } while (n > 0);
    out[got] = '\0';

    int error = n < 0 ? errno : 0;
    close(output);
    if (!error && ne_wait_until(pid, &status, deadline) != 0) error = errno;
    if (error) {
        ne_terminate(pid);
        if (error == ETIMEDOUT) return -2;
        if (!out[0]) snprintf(out, outn, "I could not supervise the child: %s.", strerror(error));
        return -1;
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return 0;
    if (!out[0]) {
        if (WIFEXITED(status)) {
            snprintf(out, outn, "I exited with status %d.", WEXITSTATUS(status));
        } else if (WIFSIGNALED(status)) {
            snprintf(out, outn, "I was killed by signal %d.", WTERMSIG(status));
        }
    }
    return -3;
}

static int fn_name_from_extract(const char *src, char *name, size_t n) {
    const char *p;
    size_t i = 0;
    if (!src || strncmp(src, "fn ", 3) != 0) {
        return -1;
    }
    p = src + 3;
    while (*p && (isalnum((unsigned char)*p) || *p == '_') && i + 1 < n) {
        name[i++] = *p++;
    }
    name[i] = '\0';
    return i > 0 ? 0 : -1;
}

int nano_eval_freeze_defun(const char *source, int64_t point, char *out, size_t outn) {
    char extract[65536];
    char module[70000];
    char name[64];
    char virt[512];
    char vm[512];
    char directory[PATH_MAX];
    char nano_path[sizeof(directory) + sizeof("/freeze.nano")];
    char nvm_path[sizeof(directory) + sizeof("/freeze.nvm")];
    char captured[4096];
    int rc;
    char *argv_virt[8];
    char *argv_vm[4];
    if (!source || !out || outn == 0) {
        return -1;
    }
    out[0] = '\0';
    if (nano_eval_extract_defun(source, point, extract, sizeof(extract)) != 0) {
        snprintf(out, outn, "I cannot find a top-level fn at point.");
        return -1;
    }
    if (nano_eval_source_has_ed(extract)) {
        snprintf(out, outn, "I refuse to freeze a fn that calls ed_*. Frozen v1 is pure.");
        return -1;
    }
    if (fn_name_from_extract(extract, name, sizeof(name)) != 0) {
        snprintf(out, outn, "I cannot read the fn name.");
        return -1;
    }
    if (strstr(extract, "shadow ") == NULL) {
        snprintf(module, sizeof(module),
                 "%s\n\nshadow %s {\n    assert true\n}\n\nfn main() -> int {\n    return 0\n}\n\nshadow main {\n    assert true\n}\n",
                 extract, name);
    } else {
        snprintf(module, sizeof(module),
                 "%s\n\nfn main() -> int {\n    return 0\n}\n\nshadow main {\n    assert true\n}\n",
                 extract);
    }
    if (ne_find_program("NANO_VIRT", "bin/nano_virt" NE_EXE, virt, sizeof(virt)) != 0) {
        snprintf(out, outn, "I cannot find nano_virt. Build it first.");
        return -1;
    }
    if (ne_find_program("NANO_VM", "bin/nano_vm" NE_EXE, vm, sizeof(vm)) != 0) {
        snprintf(out, outn, "I cannot find nano_vm. Build it first.");
        return -1;
    }
    const char *tmp = getenv("TMPDIR");
#ifndef _WIN32
    if (!tmp || !*tmp) tmp = "/tmp";
#endif
    int length = tmp ? snprintf(directory, sizeof(directory), "%s/nano-freeze-XXXXXX", tmp) : -1;
    if (length < 0 || (size_t)length >= sizeof(directory) || !mkdtemp(directory)) {
        snprintf(out, outn, "I cannot create a temporary freeze directory.");
        return -1;
    }
    snprintf(nano_path, sizeof(nano_path), "%s/freeze.nano", directory);
    snprintf(nvm_path, sizeof(nvm_path), "%s/freeze.nvm", directory);
    if (write_file(nano_path, module) != 0) {
        snprintf(out, outn, "I cannot write the freeze source.");
        rc = -1;
        goto cleanup;
    }
    argv_virt[0] = virt;
    argv_virt[1] = nano_path;
    argv_virt[2] = "--emit-nvm";
    argv_virt[3] = "-o";
    argv_virt[4] = nvm_path;
    argv_virt[5] = NULL;
    rc = run_timeout(argv_virt, 30, captured, sizeof(captured));
    if (rc != 0) {
        if (rc == -2) {
            snprintf(out, outn, "I timed out compiling the frozen fn.");
        } else {
            snprintf(out, outn, "I cannot compile the frozen fn: %s", captured);
        }
        goto cleanup;
    }
    argv_vm[0] = vm;
    argv_vm[1] = nvm_path;
    argv_vm[2] = NULL;
    rc = run_timeout(argv_vm, 10, captured, sizeof(captured));
    if (rc == -2) {
        snprintf(out, outn, "I timed out running the frozen fn.");
        goto cleanup;
    }
    if (rc != 0) {
        if (captured[0]) {
            snprintf(out, outn, "The frozen child failed: %s", captured);
        } else {
            snprintf(out, outn, "The frozen child crashed. I am still here.");
        }
        goto cleanup;
    }
    if (captured[0]) {
        snprintf(out, outn, "%s", captured);
    } else {
        snprintf(out, outn, "froze %s", name);
    }
cleanup:
    unlink(nano_path);
    unlink(nvm_path);
    rmdir(directory);
    return rc == 0 ? 0 : -1;
}
