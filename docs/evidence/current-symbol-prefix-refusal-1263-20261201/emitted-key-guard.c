/* I exercise the original emitted prefix function, not the full fixture entry. */
static int retained_fixture_entry(int, char **) __attribute__((unused));
#define main retained_fixture_entry
#include "candidate-output.c"
#undef main
#include <assert.h>
int main(int argc, char **argv) {
    assert(argc == 2);
    nrec_t symbol = {0};
    symbol.n = 1;
    symbol.k[0] = 8;
    symbol.vk[0] = 5;
    symbol.s[0] = "chosen";
    int refused = 0;
    if (strcmp(argv[1], "present") == 0) {
        /* I retain the boxed string field that the optional join requires. */
    } else if (strcmp(argv[1], "direct-string") == 0) {
        symbol.k[0] = 1;
    } else if (strcmp(argv[1], "absent") == 0) {
        symbol.vk[0] = 0;
        symbol.s[0] = NULL;
        refused = 1;
    } else if (strcmp(argv[1], "wrong-tag") == 0) {
        symbol.vk[0] = 1;
        symbol.f[0] = 42;
        symbol.s[0] = NULL;
        refused = 1;
    } else return 64;
    nrarr_t symbols = nrarr_new();
    symbols = nrarr_push(symbols, symbol);
    nl_tc_global_prefix_begin(symbols);
    if (refused) return 65;
    assert(nl_tc_global_prefix_last("chosen") == 0);
    assert(nl_tc_global_prefix_last("missing") == -1);
    nrec_release_snapshots();
    nmap_release_owned();
    nrarr_release_owned();
    nsarr_release_owned();
    narr_release_owned();
    nstr_release_owned();
    puts("I retain the present key through the emitted prefix function.");
    return 0;
}
