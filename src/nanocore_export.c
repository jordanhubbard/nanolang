/*
 * NanoCore AST → S-expression Exporter
 *
 * Converts NanoLang AST nodes (that are within the NanoCore subset) to
 * S-expression format that can be evaluated by the Coq-extracted
 * reference interpreter (tools/nanocore_ref/nanocore-ref).
 *
 * The S-expression format maps directly to Syntax.v:
 *   (EInt 42)
 *   (EBinOp OpAdd (EInt 1) (EInt 2))
 *   (ELet "x" (EInt 42) (EBinOp OpAdd (EVar "x") (EInt 1)))
 */

#include "nanocore_export.h"
#include "nanocore_subset.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <unistd.h>

/* ── Dynamic string buffer ────────────────────────────────────────────── */

typedef struct {
    char *data;
    size_t len;
    size_t cap;
    bool failed;
} SBuf;

static SBuf sbuf_new(void) {
    SBuf b = { .data = malloc(256), .len = 0, .cap = 256, .failed = false };
    if (!b.data) b.failed = true;
    else b.data[0] = '\0';
    return b;
}

static bool sbuf_ensure(SBuf *b, size_t extra) {
    if (b->failed) return false;
    if (b->len == SIZE_MAX || extra > SIZE_MAX - b->len - 1) {
        b->failed = true;
        return false;
    }
    size_t needed = b->len + extra + 1;
    if (needed <= b->cap) return true;
    size_t capacity = b->cap;
    while (capacity < needed) {
        if (capacity > SIZE_MAX / 2) { capacity = needed; break; }
        capacity *= 2;
    }
    char *grown = realloc(b->data, capacity);
    if (!grown) { b->failed = true; return false; }
    b->data = grown;
    b->cap = capacity;
    return true;
}

static void sbuf_append(SBuf *b, const char *s) {
    if (b->failed) return;
    if (!s) { b->failed = true; return; }
    size_t n = strlen(s);
    if (!sbuf_ensure(b, n)) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void sbuf_appendf(SBuf *b, const char *fmt, ...) {
    if (b->failed) return;
    if (!fmt) { b->failed = true; return; }
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) { b->failed = true; return; }
    if (!sbuf_ensure(b, (size_t)n)) return;
    va_start(ap, fmt);
    int written = vsnprintf(b->data + b->len, (size_t)n + 1, fmt, ap);
    va_end(ap);
    if (written != n) { b->failed = true; return; }
    b->len += (size_t)n;
}

static char *sbuf_finish(SBuf *b) {
    if (b->failed) { free(b->data); b->data = NULL; return NULL; }
    return b->data;  /* I transfer the allocation to my caller. */
}

/* ── Operator mapping ─────────────────────────────────────────────────── */

static const char *binop_name(TokenType op) {
    switch (op) {
        case TOKEN_PLUS:    return "OpAdd";
        case TOKEN_MINUS:   return "OpSub";
        case TOKEN_STAR:    return "OpMul";
        case TOKEN_SLASH:   return "OpDiv";
        case TOKEN_PERCENT: return "OpMod";
        case TOKEN_EQ:      return "OpEq";
        case TOKEN_NE:      return "OpNe";
        case TOKEN_LT:      return "OpLt";
        case TOKEN_LE:      return "OpLe";
        case TOKEN_GT:      return "OpGt";
        case TOKEN_GE:      return "OpGe";
        case TOKEN_AND:     return "OpAnd";
        case TOKEN_OR:      return "OpOr";
        default:            return NULL;
    }
}

static const char *unop_name(TokenType op) {
    switch (op) {
        case TOKEN_MINUS:   return "OpNeg";
        case TOKEN_NOT:     return "OpNot";
        default:            return NULL;
    }
}

/* ── Type mapping ─────────────────────────────────────────────────────── */

static void emit_type(SBuf *b, Type t) {
    switch (t) {
        case TYPE_INT:     sbuf_append(b, "TInt"); break;
        case TYPE_BOOL:    sbuf_append(b, "TBool"); break;
        case TYPE_STRING:  sbuf_append(b, "TString"); break;
        case TYPE_VOID:    sbuf_append(b, "TUnit"); break;
        default:           sbuf_append(b, "TUnit"); break;  /* fallback */
    }
}

/* ── String escaping for S-expressions ────────────────────────────────── */

static void emit_string(SBuf *b, const char *s) {
    sbuf_append(b, "\"");
    for (const char *p = s; *p; p++) {
        switch (*p) {
            case '"':  sbuf_append(b, "\\\""); break;
            case '\\': sbuf_append(b, "\\\\"); break;
            case '\n': sbuf_append(b, "\\n"); break;
            case '\t': sbuf_append(b, "\\t"); break;
            default:
                if (!sbuf_ensure(b, 1)) return;
                b->data[b->len++] = *p;
                b->data[b->len] = '\0';
                break;
        }
    }
    sbuf_append(b, "\"");
}

/* ── Recursive AST → S-expression emitter ─────────────────────────────── */

/* Returns false if the node is outside NanoCore */
static bool emit_expr(SBuf *b, ASTNode *node, Environment *env);

/* I emit a block as nested NanoCore terms.  A block-level let scopes over the
 * rest of its block, so I emit (ELet x value rest) rather than a sequence whose
 * later statements could not see x (#1287).  Other statements become ESeq. */
static bool emit_block(SBuf *b, ASTNode **stmts, int count, Environment *env) {
    if (count == 0) {
        sbuf_append(b, "(EUnit)");
        return true;
    }
    ASTNode *first = stmts[0];
    if (first && first->type == AST_LET && count > 1) {
        sbuf_append(b, "(ELet ");
        emit_string(b, first->as.let.name);
        sbuf_append(b, " ");
        if (!emit_expr(b, first->as.let.value, env)) return false;
        sbuf_append(b, " ");
        if (!emit_block(b, stmts + 1, count - 1, env)) return false;
        sbuf_append(b, ")");
        return true;
    }
    if (count == 1) {
        return emit_expr(b, first, env);
    }
    sbuf_append(b, "(ESeq ");
    if (!emit_expr(b, first, env)) return false;
    sbuf_append(b, " ");
    if (!emit_block(b, stmts + 1, count - 1, env)) return false;
    sbuf_append(b, ")");
    return true;
}

static bool emit_expr(SBuf *b, ASTNode *node, Environment *env) {
    if (!node) {
        sbuf_append(b, "(EUnit)");
        return true;
    }

    switch (node->type) {

        /* ── Literals ── */
        case AST_NUMBER:
            sbuf_appendf(b, "(EInt %lld)", node->as.number);
            return true;

        case AST_BOOL:
            sbuf_appendf(b, "(EBool %s)", node->as.bool_val ? "true" : "false");
            return true;

        case AST_STRING:
            sbuf_append(b, "(EString ");
            emit_string(b, node->as.string_val);
            sbuf_append(b, ")");
            return true;

        /* ── Variables ── */
        case AST_IDENTIFIER:
            sbuf_append(b, "(EVar ");
            emit_string(b, node->as.identifier);
            sbuf_append(b, ")");
            return true;

        /* ── Prefix operators: EBinOp / EUnOp ── */
        case AST_PREFIX_OP: {
            int argc = node->as.prefix_op.arg_count;
            TokenType op = node->as.prefix_op.op;

            if (argc == 2) {
                /* String concatenation uses the same + operator */
                const char *opname = binop_name(op);
                if (!opname) return false;
                /* Check if this is string concatenation (OpAdd on strings maps to OpStrCat) */
                /* We emit OpAdd and let the evaluator handle it based on types.
                 * But the Coq model has separate OpStrCat... We detect at export time
                 * by checking if both args are string-typed. For now, just emit OpAdd
                 * and the evaluator will dispatch correctly for int+int. For string+string
                 * we need OpStrCat. */
                /* Simple heuristic: if op is TOKEN_PLUS and either arg is AST_STRING, use OpStrCat */
                bool is_strcat = false;
                if (op == TOKEN_PLUS) {
                    ASTNode *a1 = node->as.prefix_op.args[0];
                    ASTNode *a2 = node->as.prefix_op.args[1];
                    if ((a1 && a1->type == AST_STRING) || (a2 && a2->type == AST_STRING)) {
                        is_strcat = true;
                    }
                }
                sbuf_appendf(b, "(EBinOp %s ", is_strcat ? "OpStrCat" : opname);
                if (!emit_expr(b, node->as.prefix_op.args[0], env)) return false;
                sbuf_append(b, " ");
                if (!emit_expr(b, node->as.prefix_op.args[1], env)) return false;
                sbuf_append(b, ")");
                return true;
            } else if (argc == 1) {
                const char *uopname = unop_name(op);
                if (!uopname) return false;
                sbuf_appendf(b, "(EUnOp %s ", uopname);
                if (!emit_expr(b, node->as.prefix_op.args[0], env)) return false;
                sbuf_append(b, ")");
                return true;
            }
            return false;
        }

        /* ── Function calls: EApp / built-in EUnOp ── */
        case AST_CALL: {
            const char *name = node->as.call.name;

            /* NanoCore builtins map to unary operators */
            if (name && strcmp(name, "str_length") == 0 && node->as.call.arg_count == 1) {
                sbuf_append(b, "(EUnOp OpStrLen ");
                if (!emit_expr(b, node->as.call.args[0], env)) return false;
                sbuf_append(b, ")");
                return true;
            }
            if (name && strcmp(name, "array_length") == 0 && node->as.call.arg_count == 1) {
                sbuf_append(b, "(EUnOp OpArrayLen ");
                if (!emit_expr(b, node->as.call.args[0], env)) return false;
                sbuf_append(b, ")");
                return true;
            }
            if (name && strcmp(name, "char_at") == 0 && node->as.call.arg_count == 2) {
                sbuf_append(b, "(EStrIndex ");
                if (!emit_expr(b, node->as.call.args[0], env)) return false;
                sbuf_append(b, " ");
                if (!emit_expr(b, node->as.call.args[1], env)) return false;
                sbuf_append(b, ")");
                return true;
            }
            if (name && strcmp(name, "array_push") == 0 && node->as.call.arg_count == 2) {
                sbuf_append(b, "(EArrayPush ");
                if (!emit_expr(b, node->as.call.args[0], env)) return false;
                sbuf_append(b, " ");
                if (!emit_expr(b, node->as.call.args[1], env)) return false;
                sbuf_append(b, ")");
                return true;
            }

            /* Regular function call: EApp */
            if (name) {
                /* Named function call: (EApp (EVar "name") arg)
                 * Multi-arg calls need currying: (EApp (EApp (EVar "f") a1) a2) */
                if (node->as.call.arg_count == 0) {
                    /* Zero-arg call: (EApp (EVar "f") (EUnit)) */
                    sbuf_append(b, "(EApp (EVar ");
                    emit_string(b, name);
                    sbuf_append(b, ") (EUnit))");
                    return true;
                }
                /* Build nested application */
                for (int i = 0; i < node->as.call.arg_count; i++) {
                    sbuf_append(b, "(EApp ");
                }
                sbuf_append(b, "(EVar ");
                emit_string(b, name);
                sbuf_append(b, ")");
                for (int i = 0; i < node->as.call.arg_count; i++) {
                    sbuf_append(b, " ");
                    if (!emit_expr(b, node->as.call.args[i], env)) return false;
                    sbuf_append(b, ")");
                }
                return true;
            }

            /* Expression call: (EApp func_expr args...) */
            if (node->as.call.func_expr) {
                for (int i = 0; i < node->as.call.arg_count; i++) {
                    sbuf_append(b, "(EApp ");
                }
                if (!emit_expr(b, node->as.call.func_expr, env)) return false;
                for (int i = 0; i < node->as.call.arg_count; i++) {
                    sbuf_append(b, " ");
                    if (!emit_expr(b, node->as.call.args[i], env)) return false;
                    sbuf_append(b, ")");
                }
                return true;
            }
            return false;
        }

        /* ── Array literal: EArray ── */
        case AST_ARRAY_LITERAL:
            sbuf_append(b, "(EArray");
            for (int i = 0; i < node->as.array_literal.element_count; i++) {
                sbuf_append(b, " ");
                if (!emit_expr(b, node->as.array_literal.elements[i], env)) return false;
            }
            sbuf_append(b, ")");
            return true;

        /* ── Let binding: ELet ── */
        case AST_LET:
            sbuf_append(b, "(ELet ");
            emit_string(b, node->as.let.name);
            sbuf_append(b, " ");
            if (!emit_expr(b, node->as.let.value, env)) return false;
            /* NanoCore ELet has body; in NanoLang, let is a statement.
             * We'll handle this in block context where the rest of the block is the body. */
            sbuf_append(b, " (EUnit))");  /* placeholder body */
            return true;

        /* ── Mutable assignment: ESet ── */
        case AST_SET:
            sbuf_append(b, "(ESet ");
            emit_string(b, node->as.set.name);
            sbuf_append(b, " ");
            if (!emit_expr(b, node->as.set.value, env)) return false;
            sbuf_append(b, ")");
            return true;

        /* ── If/else: EIf ── */
        case AST_IF:
            sbuf_append(b, "(EIf ");
            if (!emit_expr(b, node->as.if_stmt.condition, env)) return false;
            sbuf_append(b, " ");
            if (!emit_expr(b, node->as.if_stmt.then_branch, env)) return false;
            sbuf_append(b, " ");
            if (node->as.if_stmt.else_branch) {
                if (!emit_expr(b, node->as.if_stmt.else_branch, env)) return false;
            } else {
                sbuf_append(b, "(EUnit)");
            }
            sbuf_append(b, ")");
            return true;

        /* ── While loop: EWhile ── */
        case AST_WHILE:
            sbuf_append(b, "(EWhile ");
            if (!emit_expr(b, node->as.while_stmt.condition, env)) return false;
            sbuf_append(b, " ");
            if (!emit_expr(b, node->as.while_stmt.body, env)) return false;
            sbuf_append(b, ")");
            return true;

        /* ── Block/sequence: ESeq ── */
        case AST_BLOCK:
            return emit_block(b, node->as.block.statements, node->as.block.count, env);

        /* ── Function definition: ELam / EFix ── */
        case AST_FUNCTION: {
            if (node->as.function.is_extern) return false;
            /* Single-parameter functions become ELam, multi-param become nested ELam */
            /* If function has a name and body references it, it's EFix */
            /* For now, emit as ELam (non-recursive) for single param */
            if (node->as.function.param_count == 0) {
                sbuf_append(b, "(ELam \"_\" TUnit ");
                if (!emit_expr(b, node->as.function.body, env)) return false;
                sbuf_append(b, ")");
                return true;
            }
            /* Build nested lambdas from right to left */
            for (int i = 0; i < node->as.function.param_count; i++) {
                sbuf_append(b, "(ELam ");
                emit_string(b, node->as.function.params[i].name);
                sbuf_append(b, " ");
                emit_type(b, node->as.function.params[i].type);
                sbuf_append(b, " ");
            }
            if (!emit_expr(b, node->as.function.body, env)) return false;
            for (int i = 0; i < node->as.function.param_count; i++) {
                sbuf_append(b, ")");
            }
            return true;
        }

        /* ── Return: just emit the value ── */
        case AST_RETURN:
            if (node->as.return_stmt.value) {
                return emit_expr(b, node->as.return_stmt.value, env);
            }
            sbuf_append(b, "(EUnit)");
            return true;

        /* ── Struct literal: ERecord ── */
        case AST_STRUCT_LITERAL:
            sbuf_append(b, "(ERecord");
            for (int i = 0; i < node->as.struct_literal.field_count; i++) {
                sbuf_append(b, " (");
                emit_string(b, node->as.struct_literal.field_names[i]);
                sbuf_append(b, " ");
                if (!emit_expr(b, node->as.struct_literal.field_values[i], env)) return false;
                sbuf_append(b, ")");
            }
            sbuf_append(b, ")");
            return true;

        /* ── Field access: EField ── */
        case AST_FIELD_ACCESS:
            sbuf_append(b, "(EField ");
            if (!emit_expr(b, node->as.field_access.object, env)) return false;
            sbuf_append(b, " ");
            emit_string(b, node->as.field_access.field_name);
            sbuf_append(b, ")");
            return true;

        /* ── Union construction: EConstruct ── */
        case AST_UNION_CONSTRUCT:
            sbuf_append(b, "(EConstruct ");
            emit_string(b, node->as.union_construct.variant_name);
            sbuf_append(b, " ");
            if (node->as.union_construct.field_count > 0) {
                /* Emit first field value as payload */
                if (!emit_expr(b, node->as.union_construct.field_values[0], env)) return false;
            } else {
                sbuf_append(b, "(EUnit)");
            }
            /* Type annotation (simplified) */
            sbuf_append(b, " (TVariant))");
            return true;

        /* ── Match expression: EMatch ── */
        case AST_MATCH:
            /* My core match representation requires a payload binder. */
            for (int i = 0; i < node->as.match_expr.arm_count; i++)
                if (node->as.match_expr.pattern_bindings[i] &&
                    !node->as.match_expr.pattern_bindings[i][0]) return false;
            for (int i = 0; i < node->as.match_expr.arm_count; i++)
                if (node->as.match_expr.guard_exprs &&
                    node->as.match_expr.guard_exprs[i])
                    return false;
            sbuf_append(b, "(EMatch ");
            if (!emit_expr(b, node->as.match_expr.expr, env)) return false;
            for (int i = 0; i < node->as.match_expr.arm_count; i++) {
                sbuf_append(b, " (");
                emit_string(b, node->as.match_expr.pattern_variants[i]);
                sbuf_append(b, " ");
                emit_string(b, node->as.match_expr.pattern_bindings[i]);
                sbuf_append(b, " ");
                if (!emit_expr(b, node->as.match_expr.arm_bodies[i], env)) return false;
                sbuf_append(b, ")");
            }
            sbuf_append(b, ")");
            return true;

        /* ── Print: outside NanoCore but we can skip it ── */
        case AST_PRINT:
            /* Evaluate the expression but discard (side-effect not modeled) */
            sbuf_append(b, "(EUnit)");
            return true;

        /* ── Assert: outside NanoCore ── */
        case AST_ASSERT:
            sbuf_append(b, "(EUnit)");
            return true;

        default:
            return false;
    }
}

/* ── Public API ───────────────────────────────────────────────────────── */

char *nanocore_export_sexpr(ASTNode *node, Environment *env) {
    if (!node) return NULL;

    SBuf b = sbuf_new();
    if (!emit_expr(&b, node, env)) {
        free(b.data);
        return NULL;
    }
    return sbuf_finish(&b);
}

/* I keep process transport separate from the expression buffer above. */
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdint.h>
#include <sys/wait.h>

static bool reference_pipe(int descriptors[2]) {
    if (pipe(descriptors) != 0) return false;
    for (int i = 0; i < 2; ++i) {
        if (descriptors[i] <= STDERR_FILENO) {
            int moved = fcntl(descriptors[i], F_DUPFD, STDERR_FILENO + 1);
            if (moved < 0) goto fail;
            close(descriptors[i]);
            descriptors[i] = moved;
        }
        if (fcntl(descriptors[i], F_SETFD, FD_CLOEXEC) < 0) goto fail;
    }
    return true;
fail:
    close(descriptors[0]);
    close(descriptors[1]);
    descriptors[0] = descriptors[1] = -1;
    return false;
}

static bool reference_wait(pid_t *child) {
    int status = 0;
    pid_t result;
    do { result = waitpid(*child, &status, 0); } while (result < 0 && errno == EINTR);
    *child = -1;
    return result > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

char *nanocore_reference_eval(const char *sexpr, const char *compiler_path) {
    if (!sexpr) return NULL;
    extern char **environ;
    char *adjacent = NULL, *result = NULL, *answer = NULL;
    const char *program = "nanocore-ref";
    int input[2] = {-1, -1}, output[2] = {-1, -1};
    pid_t child = -1, writer = -1;
    posix_spawn_file_actions_t actions;
    bool have_actions = false, ok = false;
    size_t length = 0, capacity = 256, input_length = strlen(sexpr);

    const char *slash = compiler_path ? strrchr(compiler_path, '/') : NULL;
    if (slash) {
        size_t directory = (size_t)(slash - compiler_path);
        const char suffix[] = "/nanocore-ref";
        if (directory > SIZE_MAX - sizeof suffix) goto cleanup;
        adjacent = malloc(directory + sizeof suffix);
        if (!adjacent) goto cleanup;
        memcpy(adjacent, compiler_path, directory);
        memcpy(adjacent + directory, suffix, sizeof suffix);
        if (access(adjacent, X_OK) == 0) program = adjacent;
    }
    result = malloc(capacity);
    if (!result || !reference_pipe(input) || !reference_pipe(output)) goto cleanup;
    if (posix_spawn_file_actions_init(&actions) != 0) goto cleanup;
    have_actions = true;
    if (posix_spawn_file_actions_adddup2(&actions, input[0], STDIN_FILENO) != 0 ||
        posix_spawn_file_actions_adddup2(&actions, output[1], STDOUT_FILENO) != 0 ||
        posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0) != 0 ||
        posix_spawn_file_actions_addclose(&actions, input[0]) != 0 ||
        posix_spawn_file_actions_addclose(&actions, input[1]) != 0 ||
        posix_spawn_file_actions_addclose(&actions, output[0]) != 0 ||
        posix_spawn_file_actions_addclose(&actions, output[1]) != 0) goto cleanup;
    char *const args[] = {(char *)program, NULL};
    pid_t spawned;
    if (posix_spawnp(&spawned, program, &actions, NULL, args, environ) != 0) goto cleanup;
    child = spawned;
    posix_spawn_file_actions_destroy(&actions);
    have_actions = false;
    close(input[0]); input[0] = -1;
    close(output[1]); output[1] = -1;

    writer = fork();
    if (writer < 0) goto cleanup;
    if (writer == 0) {
        /* I use only async-signal-safe operations after fork. A closed input
         * produces SIGPIPE or a checked write error in this writer alone. */
        close(output[0]);
        for (int part = 0; part < 2; ++part) {
            const char *text = part ? "\n" : sexpr;
            size_t remaining = part ? 1 : input_length;
            while (remaining) {
                ssize_t written = write(input[1], text, remaining);
                if (written < 0 && errno == EINTR) continue;
                if (written <= 0) { close(input[1]); _exit(1); }
                text += written;
                remaining -= (size_t)written;
            }
        }
        close(input[1]);
        _exit(0);
    }
    close(input[1]); input[1] = -1;
    for (;;) {
        char buffer[4096];
        ssize_t count = read(output[0], buffer, sizeof buffer);
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) goto cleanup;
        if (!count) break;
        if ((size_t)count > SIZE_MAX - length - 1) goto cleanup;
        size_t needed = length + (size_t)count + 1;
        if (needed > capacity) {
            size_t grown = capacity;
            while (grown < needed) {
                if (grown > SIZE_MAX / 2) { grown = needed; break; }
                grown *= 2;
            }
            char *resized = realloc(result, grown);
            if (!resized) goto cleanup;
            result = resized;
            capacity = grown;
        }
        memcpy(result + length, buffer, (size_t)count);
        length += (size_t)count;
    }
    close(output[0]); output[0] = -1;
    if (!reference_wait(&writer) || !reference_wait(&child)) goto cleanup;
    ok = true;

cleanup:
    if (have_actions) posix_spawn_file_actions_destroy(&actions);
    for (int i = 0; i < 2; ++i) {
        if (input[i] >= 0) close(input[i]);
        if (output[i] >= 0) close(output[i]);
    }
    if (writer > 0) { kill(writer, SIGKILL); (void)reference_wait(&writer); }
    if (child > 0) { kill(child, SIGKILL); (void)reference_wait(&child); }
    if (ok) {
        while (length && (result[length - 1] == '\n' || result[length - 1] == '\r')) --length;
        result[length] = '\0';
        if (length) { answer = result; result = NULL; }
    }
    free(result);
    free(adjacent);
    return answer;
}
