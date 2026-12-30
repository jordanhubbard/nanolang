/*
 * NanoVM Value operations
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L  /* For strdup() */
#endif

#include "value.h"
#include "heap.h"
#include "../binary64_format.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================
 * Printing
 * ======================================================================== */

static void print_value(NanoValue v, FILE *out, VmRecordLabels lookup,
                        const void *context, bool record_field);

static bool print_record(NanoValue v, FILE *out, VmRecordLabels lookup, const void *context) {
    const char *labels = lookup ? lookup(context, v) : NULL;
    if (!labels || !*labels) return false;
    bool is_union = v.tag == TAG_UNION;
    uint32_t count = is_union ? v.as.uval->field_count : v.as.sval->field_count;
    const NanoValue *fields = is_union ? v.as.uval->fields : v.as.sval->fields;

    const char *first_space = strchr(labels, ' ');
    const char *field = first_space;
    for (uint32_t i = 0; i < count; ++i) {
        if (!field || !field[1] || field[1] == ' ') return false;
        field = strchr(field + 1, ' ');
    }
    if (field) return false;

    if (!count) {
        fputs(labels, out);
        if (!is_union) fputs(" {}", out);
        return true;
    }
    fwrite(labels, 1, (size_t)(first_space - labels), out);
    fputs(" { ", out);
    field = first_space + 1;
    for (uint32_t i = 0; i < count; ++i) {
        if (i) fputs(", ", out);
        size_t length = strcspn(field, " ");
        fwrite(field, 1, length, out);
        fputs(": ", out);
        print_value(fields[i], out, lookup, context, true);
        field += length + 1;
    }
    fputs(" }", out);
    return true;
}

static void print_value(NanoValue v, FILE *out, VmRecordLabels lookup,
                        const void *context, bool record_field) {
    switch (v.tag) {
        case TAG_VOID:
            fprintf(out, "void");
            break;
        case TAG_INT:
            fprintf(out, "%lld", (long long)v.as.i64);
            break;
        case TAG_U8:
            fprintf(out, "%u", v.as.u8);
            break;
        case TAG_FLOAT: {
            if (record_field) {
                char text[64];
                nano_rt_f64_display(text, sizeof(text), v.as.f64);
                fputs(text, out);
                break;
            }
            /* Print without trailing zeros, but always with at least one decimal */
            double d = v.as.f64;
            const char *special = nano_rt_f64_nonfinite(d);
            if (special) {
                fputs(special, out);
            } else if (d >= -1e15 && d <= 1e15 && d == (long long)d) {
                fprintf(out, "%.1f", d);
            } else {
                fprintf(out, "%g", d);
            }
            break;
        }
        case TAG_BOOL:
            fprintf(out, "%s", v.as.boolean ? "true" : "false");
            break;
        case TAG_STRING:
            if (v.as.string) {
                fprintf(out, "%s", vmstring_cstr(v.as.string));
            } else {
                fprintf(out, "null");
            }
            break;
        case TAG_BSTRING:
            if (v.as.bstring) {
                fprintf(out, "bstring(%u)", v.as.bstring->length);
            } else {
                fprintf(out, "null");
            }
            break;
        case TAG_ENUM:
            fprintf(out, "enum(%d)", v.as.enum_val);
            break;
        case TAG_ARRAY:
            if (v.as.array) {
                fprintf(out, "[");
                for (uint32_t i = 0; i < v.as.array->length; i++) {
                    if (i > 0) fprintf(out, ", ");
                    NanoValue item = vm_array_get(v.as.array, i);
                    bool quote = record_field && item.tag == TAG_STRING;
                    if (quote) fputc('"', out);
                    print_value(item, out, lookup, context, record_field);
                    if (quote) fputc('"', out);
                }
                fprintf(out, "]");
            } else {
                fprintf(out, "[]");
            }
            break;
        case TAG_STRUCT:
            if (v.as.sval) {
                if (print_record(v, out, lookup, context)) break;
                fprintf(out, "{");
                for (uint32_t i = 0; i < v.as.sval->field_count; i++) {
                    if (i > 0) fprintf(out, ", ");
                    if (v.as.sval->field_names && v.as.sval->field_names[i]) {
                        fprintf(out, "%s: ", vmstring_cstr(v.as.sval->field_names[i]));
                    }
                    print_value(v.as.sval->fields[i], out, lookup, context, record_field);
                }
                fprintf(out, "}");
            } else {
                fprintf(out, "{}");
            }
            break;
        case TAG_UNION:
            if (v.as.uval) {
                if (print_record(v, out, lookup, context)) break;
                fprintf(out, "variant(%u", v.as.uval->variant);
                for (uint32_t i = 0; i < v.as.uval->field_count; i++) {
                    fprintf(out, ", ");
                    print_value(v.as.uval->fields[i], out, lookup, context, record_field);
                }
                fprintf(out, ")");
            } else {
                fprintf(out, "union(null)");
            }
            break;
        case TAG_TUPLE:
            if (v.as.tuple) {
                fprintf(out, "(");
                for (uint32_t i = 0; i < v.as.tuple->count; i++) {
                    if (i > 0) fprintf(out, ", ");
                    print_value(v.as.tuple->elements[i], out, lookup, context, record_field);
                }
                fprintf(out, ")");
            } else {
                fprintf(out, "()");
            }
            break;
        case TAG_HASHMAP:
            fprintf(out, "hashmap(...)");
            break;
        case TAG_FUNCTION:
            fprintf(out, "fn(%u)", v.as.fn_idx);
            break;
        case TAG_CLOSURE:
            fprintf(out, "closure(%u)", v.as.closure ? v.as.closure->fn_idx : 0);
            break;
        case TAG_OPAQUE:
            fprintf(out, "opaque(%u)", v.as.proxy_id);
            break;
        default:
            fprintf(out, "unknown(%u)", v.tag);
            break;
    }
}

void val_print_with_records(NanoValue v, FILE *out, VmRecordLabels labels, const void *context) {
    print_value(v, out, labels, context, false);
}

void val_print(NanoValue v, FILE *out) {
    val_print_with_records(v, out, NULL, NULL);
}

void val_println(NanoValue v) {
    val_print(v, stdout);
    printf("\n");
}

/* ========================================================================
 * Comparison
 * ======================================================================== */

bool val_equal(NanoValue a, NanoValue b) {
    /* I accept the language's zero spelling for an opaque null, not arbitrary
     * integer-to-pointer equality. No pointer representation cast is needed. */
    if (a.tag == TAG_OPAQUE && b.tag == TAG_INT)
        return a.as.obj == NULL && b.as.i64 == 0;
    if (a.tag == TAG_INT && b.tag == TAG_OPAQUE)
        return a.as.i64 == 0 && b.as.obj == NULL;
    /* Allow enum ↔ int comparison (enum values are integers) */
    if (a.tag == TAG_ENUM && b.tag == TAG_INT)
        return (int64_t)a.as.enum_val == b.as.i64;
    if (a.tag == TAG_INT && b.tag == TAG_ENUM)
        return a.as.i64 == (int64_t)b.as.enum_val;
    /* Allow int ↔ float cross-type comparison */
    if (a.tag == TAG_INT && b.tag == TAG_FLOAT)
        return (double)a.as.i64 == b.as.f64;
    if (a.tag == TAG_FLOAT && b.tag == TAG_INT)
        return a.as.f64 == (double)b.as.i64;
    if (a.tag != b.tag) return false;
    switch (a.tag) {
        case TAG_VOID:   return true;
        case TAG_INT:    return a.as.i64 == b.as.i64;
        case TAG_U8:     return a.as.u8 == b.as.u8;
        case TAG_FLOAT:  return a.as.f64 == b.as.f64;
        case TAG_BOOL:   return a.as.boolean == b.as.boolean;
        case TAG_ENUM:   return a.as.enum_val == b.as.enum_val;
        case TAG_FUNCTION:
            return a.owner_module == b.owner_module && a.as.fn_idx == b.as.fn_idx;
        case TAG_STRING:
            if (a.as.string == b.as.string) return true;
            if (!a.as.string || !b.as.string) return false;
            return vmstring_equal(a.as.string, b.as.string);
        case TAG_BSTRING:
            return vm_bstring_equal(a.as.bstring, b.as.bstring);
        default:
            /* Heap objects: pointer equality */
            return a.as.obj == b.as.obj;
    }
}

int val_compare(NanoValue a, NanoValue b) {
    if (a.tag == TAG_FUNCTION && b.tag == TAG_FUNCTION) {
        if (a.owner_module != b.owner_module)
            return a.owner_module < b.owner_module ? -1 : 1;
        return a.as.fn_idx < b.as.fn_idx ? -1 : a.as.fn_idx > b.as.fn_idx ? 1 : 0;
    }
    /* Cross-type comparisons */
    if (a.tag == TAG_ENUM && b.tag == TAG_INT) {
        int64_t av = (int64_t)a.as.enum_val;
        return av < b.as.i64 ? -1 : av > b.as.i64 ? 1 : 0;
    }
    if (a.tag == TAG_INT && b.tag == TAG_ENUM) {
        int64_t bv = (int64_t)b.as.enum_val;
        return a.as.i64 < bv ? -1 : a.as.i64 > bv ? 1 : 0;
    }
    if (a.tag == TAG_INT && b.tag == TAG_FLOAT) {
        double da = (double)a.as.i64;
        return da < b.as.f64 ? -1 : da > b.as.f64 ? 1 : 0;
    }
    if (a.tag == TAG_FLOAT && b.tag == TAG_INT) {
        double db = (double)b.as.i64;
        return a.as.f64 < db ? -1 : a.as.f64 > db ? 1 : 0;
    }
    if (a.tag != b.tag) return (int)a.tag - (int)b.tag;
    switch (a.tag) {
        case TAG_U8:
            return (int)a.as.u8 - (int)b.as.u8;
        case TAG_INT:
            if (a.as.i64 < b.as.i64) return -1;
            if (a.as.i64 > b.as.i64) return 1;
            return 0;
        case TAG_FLOAT:
            if (a.as.f64 < b.as.f64) return -1;
            if (a.as.f64 > b.as.f64) return 1;
            return 0;
        case TAG_BOOL:
            return (int)a.as.boolean - (int)b.as.boolean;
        case TAG_STRING:
            if (a.as.string == b.as.string) return 0;
            if (!a.as.string) return -1;
            if (!b.as.string) return 1;
            return vmstring_compare(a.as.string, b.as.string);
        default:
            return 0;
    }
}

bool val_truthy(NanoValue v) {
    switch (v.tag) {
        case TAG_VOID:   return false;
        case TAG_INT:    return v.as.i64 != 0;
        case TAG_U8:     return v.as.u8 != 0;
        case TAG_FLOAT:  return v.as.f64 != 0.0;
        case TAG_BOOL:   return v.as.boolean;
        case TAG_STRING: return v.as.string != NULL;
        case TAG_BSTRING: return v.as.bstring != NULL;
        default:         return v.as.obj != NULL;
    }
}

char *val_to_cstring(NanoValue v) {
    char buf[256];
    switch (v.tag) {
        case TAG_VOID:
            return strdup("void");
        case TAG_INT:
            snprintf(buf, sizeof(buf), "%lld", (long long)v.as.i64);
            return strdup(buf);
        case TAG_FLOAT:
            nano_rt_f64_format(buf, sizeof(buf), v.as.f64);
            return strdup(buf);
        case TAG_BOOL:
            return strdup(v.as.boolean ? "true" : "false");
        case TAG_STRING:
            if (v.as.string) return strdup(vmstring_cstr(v.as.string));
            return strdup("null");
        default:
            snprintf(buf, sizeof(buf), "<%s>", isa_tag_name(v.tag));
            return strdup(buf);
    }
}
