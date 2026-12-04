/* I record existing checker results without another lexical lookup. */
#include "observer_log.h"
#include <errno.h>
#include <inttypes.h>

static FILE *stream;
static uint64_t sequence;
static bool completed;

static void fail(void) {
    fputs("I refuse an incomplete parser type observation.\n", stderr);
    exit(86);
}

static void ready(void) {
    if (stream || completed) return;
    const char *path = getenv("NANO_CALLER_TYPE_LOG");
    if (!path || !*path) fail();
    stream = fopen(path, "wx");
    if (!stream) fail();
    fprintf(stream, "{\"channel\":\"header\",\"format\":1,"
            "\"TYPE_STRUCT\":%d,\"TYPE_LIST_GENERIC\":%d,\"TYPE_INT\":%d,"
            "\"TYPE_BORROW_SHARED\":%d,\"TYPE_BORROW_MUT\":%d,"
            "\"AST_IDENTIFIER\":%d,\"AST_FIELD_ACCESS\":%d}\n",
            TYPE_STRUCT, TYPE_LIST_GENERIC, TYPE_INT, TYPE_BORROW_SHARED,
            TYPE_BORROW_MUT, AST_IDENTIFIER, AST_FIELD_ACCESS);
    if (ferror(stream)) fail();
}

/* NULL and empty strings have different representations. */
static void hex(const char *text) {
    if (!text) { fputs("null", stream); return; }
    fputc('"', stream);
    for (const unsigned char *p = (const unsigned char *)text; *p; ++p)
        fprintf(stream, "%02x", (unsigned)*p);
    fputc('"', stream);
}

static void info(const TypeInfo *type, unsigned depth) {
    if (!type) { fputs("null", stream); return; }
    /* This observer bound refuses observation; it is not a compiler limit. */
    if (depth > 128 || type->type_param_count < 0 ||
        (type->type_param_count && !type->type_params)) fail();
    fprintf(stream, "{\"base\":%d,\"name_hex\":", type->base_type);
    hex(type->generic_name);
    fputs(",\"parameters\":[", stream);
    for (int i = 0; i < type->type_param_count; ++i) {
        if (i) fputc(',', stream);
        info(type->type_params[i], depth + 1);
    }
    fputs("]}", stream);
}

static void begin(const char *channel, const ASTNode *node, Environment *env) {
    if (!node || sequence == UINT64_MAX) fail();
    fprintf(stream, "{\"channel\":\"%s\",\"sequence\":%" PRIu64
            ",\"line\":%d,\"column\":%d,\"node_kind\":%d,\"file_hex\":",
            channel, ++sequence, node->line, node->column, node->type);
    hex(env_current_file(env));
}

static void finish(void) {
    fputs("}\n", stream);
    if (ferror(stream)) fail();
}

void nq_identifier(const ASTNode *node, Environment *env, const Symbol *symbol) {
    if (completed) return;
    ready();
    if (!node || node->type != AST_IDENTIFIER) fail();
    begin("identifier", node, env);
    fputs(",\"name_hex\":", stream); hex(node->as.identifier);
    fprintf(stream, ",\"resolved\":%s", symbol ? "true" : "false");
    if (symbol) {
        fprintf(stream, ",\"raw_type\":%d,\"definition_line\":%d,"
                "\"definition_column\":%d,\"struct_name_hex\":",
                symbol->type, symbol->def_line, symbol->def_column);
        hex(symbol->struct_type_name);
        fputs(",\"type_info\":", stream); info(symbol->type_info, 0);
    }
    finish();
}

void nq_field(const ASTNode *node, Environment *env, const char *name,
              const StructDef *record, int index) {
    if (completed) return;
    ready();
    if (!node || node->type != AST_FIELD_ACCESS || !record ||
        index < 0 || index >= record->field_count ||
        !record->field_names || !record->field_types) fail();
    begin("struct-field", node, env);
    fputs(",\"struct_name_hex\":", stream); hex(name);
    fputs(",\"definition_name_hex\":", stream); hex(record->name);
    fputs(",\"definition_original_name_hex\":", stream); hex(record->original_name);
    fputs(",\"definition_module_hex\":", stream); hex(record->module_name);
    fprintf(stream, ",\"field_index\":%d,\"raw_type\":%d,\"field_name_hex\":",
            index, record->field_types[index]);
    hex(record->field_names[index]);
    const ASTNode *receiver = node->as.field_access.object;
    fprintf(stream, ",\"receiver_kind\":%d,\"receiver_line\":%d,\"receiver_column\":%d,"
            "\"receiver_name_hex\":", receiver ? (int)receiver->type : -1,
            receiver ? receiver->line : -1, receiver ? receiver->column : -1);
    hex(receiver && receiver->type == AST_IDENTIFIER ? receiver->as.identifier : NULL);
    fputs(",\"fields\":[", stream);
    for (int i = 0; i < record->field_count; ++i) {
        if (i) fputc(',', stream);
        fputs("{\"name_hex\":", stream); hex(record->field_names[i]);
        fprintf(stream, ",\"raw_type\":%d,\"type_name_hex\":", record->field_types[i]);
        hex(record->field_type_names ? record->field_type_names[i] : NULL);
        fputs(",\"type_info\":", stream);
        info(record->field_type_info ? record->field_type_info[i] : NULL, 0);
        fputc('}', stream);
    }
    fputs("]", stream);
    finish();
}

void nq_complete(void) {
    if (completed) fail();
    ready();
    fprintf(stream, "{\"channel\":\"first-typecheck-complete\",\"records\":%" PRIu64 "}\n",
            sequence);
    if (fflush(stream) || ferror(stream)) fail();
    if (fclose(stream)) fail();
    stream = NULL;
    completed = true;
}
