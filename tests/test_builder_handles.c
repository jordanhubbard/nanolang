/* I check that every nl_sb_* entry point validates builder kind and liveness
 * before it touches builder memory (issue #1192).  Each negative case runs in a
 * forked child so a sanitizer report or crash in one case is attributed to it
 * and cannot hide the next one. */
#include "../modules/std/collections/collections.h"
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int failures = 0;

/* I exercise every entry point on one handle the provider must refuse.  The
 * refusal contract matches the existing NULL contract: no-ops, zero lengths
 * and an owned empty string. */
static void refuse_all(void *h) {
    nl_sb_append(h, "x");
    nl_sb_append_char(h, 'y');
    nl_sb_clear(h);
    assert(nl_sb_length(h) == 0);
    assert(nl_sb_capacity(h) == 0);
    char *s = (char *)nl_sb_to_string(h);
    assert(s && s[0] == '\0');
    free(s);
    nl_sb_free(h);
}

static void in_child(const char *name, void (*fn)(void)) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); exit(2); }
    if (pid == 0) { alarm(20); fn(); _exit(0); }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) { perror("waitpid"); exit(2); }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        printf("PASS %s\n", name);
    } else {
        printf("FAIL %s (status=0x%x)\n", name, status);
        failures++;
    }
}

static void case_valid_control(void) {
    void *sb = nl_sb_new();
    assert(sb);
    assert(nl_sb_length(sb) == 0);
    assert(nl_sb_capacity(sb) == 256);
    nl_sb_append(sb, "Hello");
    nl_sb_append_char(sb, ' ');
    nl_sb_append(sb, "World");
    assert(nl_sb_length(sb) == 11);
    char *s = (char *)nl_sb_to_string(sb);
    assert(strcmp(s, "Hello World") == 0);
    free(s);
    nl_sb_clear(sb);
    assert(nl_sb_length(sb) == 0);
    s = (char *)nl_sb_to_string(sb);
    assert(strcmp(s, "") == 0);
    free(s);
    nl_sb_free(sb);
}

static void case_null(void) { refuse_all(NULL); }

static void case_stale(void) {
    void *sb = nl_sb_new();
    nl_sb_append(sb, "gone");
    nl_sb_free(sb);
    refuse_all(sb); /* includes a second free */
}

static void case_repeated_free(void) {
    void *sb = nl_sb_with_capacity(32);
    nl_sb_free(sb);
    nl_sb_free(sb);
    nl_sb_free(sb);
}

static void case_wrong_kind_map(void) {
    void *hm = nl_hm_new();
    nl_hm_put(hm, "k", "v");
    refuse_all(hm);
    /* The map is untouched and still owned by its own family. */
    assert(nl_hm_size(hm) == 1);
    assert(strcmp(nl_hm_get(hm, "k"), "v") == 0);
    nl_hm_free(hm);
}

static void case_wrong_kind_set(void) {
    void *set = nl_set_new();
    nl_set_add(set, "a");
    refuse_all(set);
    assert(nl_set_size(set) == 1 && nl_set_has(set, "a"));
    nl_set_free(set);
}

static void case_unknown(void) {
    static char not_a_builder[64];
    refuse_all(not_a_builder);
    void *heap = malloc(64);
    memset(heap, 0x41, 64);
    refuse_all(heap);
    free(heap);
    /* Forged identities, including ones that look like future handles. */
    void *sb = nl_sb_new();
    uintptr_t raw = (uintptr_t)sb;
    refuse_all((void *)(raw + ((uintptr_t)1 << 20)));
    refuse_all((void *)(raw ^ 1u));
    refuse_all((void *)(uintptr_t)1);
    refuse_all((void *)UINTPTR_MAX);
    assert(nl_sb_length(sb) == 0);
    nl_sb_free(sb);
}

static void case_non_recycled(void) {
    void *first = nl_sb_new();
    nl_sb_free(first);
    for (int i = 0; i < 1000; ++i) {
        void *next = nl_sb_new();
        assert(next && next != first);
        nl_sb_append(first, "must not land");
        assert(nl_sb_length(next) == 0);
        assert(nl_sb_length(first) == 0);
        nl_sb_free(next);
    }
}

static void case_alias_before_free(void) {
    void *sb = nl_sb_new();
    void *alias = sb; /* the StringBuilder record copies the same identity */
    nl_sb_append(sb, "ab");
    nl_sb_append(alias, "cd");
    assert(nl_sb_length(sb) == 4 && nl_sb_length(alias) == 4);
    char *s = (char *)nl_sb_to_string(alias);
    assert(strcmp(s, "abcd") == 0);
    free(s);
    nl_sb_free(alias);
    refuse_all(sb); /* freeing one alias retires all of them */
}

static void case_snapshot(void) {
    void *sb = nl_sb_new();
    nl_sb_append(sb, "one");
    char *a = (char *)nl_sb_to_string(sb);
    char *b = (char *)nl_sb_to_string(sb);
    assert(a != b);
    nl_sb_append(sb, "two");
    nl_sb_clear(sb);
    nl_sb_free(sb);
    assert(strcmp(a, "one") == 0 && strcmp(b, "one") == 0);
    nl_sb_to_string__nano_string_release_v1(a);
    free(b);
}

static void case_independent(void) {
    enum { N = 64 };
    void *h[N];
    for (int i = 0; i < N; ++i) {
        h[i] = nl_sb_new();
        for (int j = 0; j <= i; ++j) nl_sb_append_char(h[i], 'a' + (i % 26));
    }
    for (int i = 0; i < N; i += 2) nl_sb_free(h[i]);
    for (int i = 0; i < N; ++i) {
        if (i % 2 == 0) {
            assert(nl_sb_length(h[i]) == 0);
        } else {
            assert(nl_sb_length(h[i]) == i + 1);
            char *s = (char *)nl_sb_to_string(h[i]);
            assert((int)strlen(s) == i + 1 && s[0] == 'a' + (i % 26));
            free(s);
        }
    }
    for (int i = 1; i < N; i += 2) nl_sb_free(h[i]);
}

static void case_allocation_and_growth(void) {
    void *small = nl_sb_with_capacity(0);
    assert(nl_sb_capacity(small) == 16);
    nl_sb_free(small);
    void *neg = nl_sb_with_capacity(-5);
    assert(nl_sb_capacity(neg) == 16);
    nl_sb_free(neg);
    void *exact = nl_sb_with_capacity(1024);
    assert(nl_sb_capacity(exact) == 1024);
    nl_sb_free(exact);
    /* An unsatisfiable capacity is refused with a NULL identity. */
    assert(nl_sb_with_capacity(INT64_MAX) == NULL);

    void *sb = nl_sb_with_capacity(16);
    for (int i = 0; i < 15; ++i) nl_sb_append_char(sb, 'x');
    assert(nl_sb_capacity(sb) == 16); /* 15 bytes + NUL fit exactly */
    nl_sb_append_char(sb, 'y');
    assert(nl_sb_capacity(sb) == 32 && nl_sb_length(sb) == 16);
    char big[5000];
    memset(big, 'z', sizeof big - 1);
    big[sizeof big - 1] = '\0';
    nl_sb_append(sb, big);
    assert(nl_sb_length(sb) == 16 + 4999);
    assert(nl_sb_capacity(sb) >= nl_sb_length(sb) + 1);
    char *s = (char *)nl_sb_to_string(sb);
    assert(strncmp(s, "xxxxxxxxxxxxxxxy", 16) == 0 && s[16 + 4998] == 'z');
    assert(s[16 + 4999] == '\0');
    free(s);
    nl_sb_append(sb, NULL); /* NULL text stays a no-op */
    assert(nl_sb_length(sb) == 16 + 4999);
    nl_sb_free(sb);
}

static void *thread_body(void *arg) {
    int tag = (int)(intptr_t)arg;
    for (int round = 0; round < 200; ++round) {
        void *sb = nl_sb_with_capacity(16);
        assert(sb);
        for (int i = 0; i < 40; ++i) nl_sb_append_char(sb, 'a' + tag);
        assert(nl_sb_length(sb) == 40);
        char *s = (char *)nl_sb_to_string(sb);
        for (int i = 0; i < 40; ++i) assert(s[i] == 'a' + tag);
        free(s);
        nl_sb_free(sb);
        assert(nl_sb_length(sb) == 0);
    }
    return NULL;
}

static void case_threads(void) {
    enum { T = 4 };
    pthread_t th[T];
    for (int i = 0; i < T; ++i)
        assert(pthread_create(&th[i], NULL, thread_body, (void *)(intptr_t)i) == 0);
    for (int i = 0; i < T; ++i) assert(pthread_join(th[i], NULL) == 0);
}

#ifdef NL_SB_TEST_ID_LIMIT
/* Built with a tiny identity space: exhaustion refuses new builders instead
 * of recycling a retired identity. */
static void case_identity_exhaustion(void) {
    void *seen[NL_SB_TEST_ID_LIMIT];
    for (int i = 0; i < NL_SB_TEST_ID_LIMIT; ++i) {
        seen[i] = nl_sb_new();
        assert(seen[i]);
        nl_sb_free(seen[i]);
    }
    assert(nl_sb_new() == NULL);
    assert(nl_sb_with_capacity(64) == NULL);
    for (int i = 0; i < NL_SB_TEST_ID_LIMIT; ++i) refuse_all(seen[i]);
}
#endif

static const struct { const char *name; void (*fn)(void); } cases[] = {
    {"valid_control", case_valid_control},
    {"null", case_null},
    {"stale", case_stale},
    {"repeated_free", case_repeated_free},
    {"wrong_kind_map", case_wrong_kind_map},
    {"wrong_kind_set", case_wrong_kind_set},
    {"unknown", case_unknown},
    {"non_recycled", case_non_recycled},
    {"alias_before_free", case_alias_before_free},
    {"snapshot", case_snapshot},
    {"independent", case_independent},
    {"allocation_and_growth", case_allocation_and_growth},
    {"threads", case_threads},
};

int main(void) {
#ifdef NL_SB_TEST_ID_LIMIT
    /* The tiny identity space is only meaningful for the exhaustion case;
     * the full suite runs in the ordinary builds. */
    (void)cases;
    in_child("identity_exhaustion", case_identity_exhaustion);
#else
    for (size_t i = 0; i < sizeof cases / sizeof *cases; ++i)
        in_child(cases[i].name, cases[i].fn);
#endif
    printf("%s (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
