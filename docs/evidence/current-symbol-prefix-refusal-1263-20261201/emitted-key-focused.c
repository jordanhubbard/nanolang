/* I exercise the original emitted prefix function, not the full fixture entry. */
#include "focused-emitted-prefix.c"
#include <assert.h>
int main(int argc, char **argv) {
    (void)nf64_to_i64;
    (void)nhost_bytes_from_string;
    (void)nvalue_array_slice;
    (void)nrec_array_storage;
    (void)nvalue_require_record;
    (void)nparse_binary64;
    (void)nano_rt_f64_format;
    (void)nano_rt_f64_add;
    (void)nrec_f64;
    (void)narr_lit;
    (void)nmap_owned_new;
    (void)nmap_owned_new_pair;
    (void)nvalue_numeric;
    (void)nvalue_compare;
    (void)nvalue_require_int_array;
    (void)nmap_has;
    (void)nroot_reset;
    (void)nagg_add;
    (void)nf64_print;
    (void)nsarr_new;
    (void)narr_new;
    (void)nrarr_new;
    (void)nrarr_get;
    (void)nsarr_push;
    (void)narr_push;
    (void)nrec_snapshot;
    (void)nrec_field_storage_matches;
    (void)nstr_copy;
    (void)nstr_from_i64;
    (void)nvalue_array_print;
    (void)nrarr_push;
    (void)nhost_walk_3;
    (void)nhost_artifact_4;
    (void)nhost_artifact_5;
    (void)nhost_artifact_6;
    (void)nhost_artifact_7;
    (void)nhost_artifact_8;
    (void)nhost_artifact_9;
    (void)nhost_artifact_10;
    (void)nhost_artifact_11;
    (void)nhost_artifact_12;
    (void)nhost_artifact_13;
    (void)nhost_artifact_14;
    (void)nhost_artifact_15;
    (void)nhost_artifact_16;
    (void)nsarr_lit;
    (void)nstr_from_f64;
    (void)nstr_starts_with;
    (void)nstr_char_at;
    (void)nstr_substr;
    (void)nstr_concat;
    (void)nmap_delete;
    (void)nmap_len;
    (void)nmap_set;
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
