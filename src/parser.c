#include "nanolang.h"
#include "colors.h"
#include "diag_id.h"
#include "string_literal_decode.h"
#include "utf8.h"
#include <stdarg.h>
#include <stdint.h>
#include <limits.h>
#include <errno.h>

/* Maximum recursion depth to prevent stack overflow */
#define MAX_RECURSION_DEPTH 1000

/* When true, parse_program accepts expressions/statements at top level (REPL mode) */
static bool g_parse_repl_mode = false;

#define MAX_PARSER_ERRORS 20

static const char *s_parser_last_id = NULL;

const char *parser_last_error_id(void) {
    return s_parser_last_id ? s_parser_last_id : NL_DIAG_PARSE_FAILED;
}

/* Forward declarations */
static Type parse_type_with_element(Stage1Parser *p, Type *element_type_out, char **type_param_name_out, FunctionSignature **fn_sig_out, TypeInfo **type_info_out);

static void parser_error(Stage1Parser *p, int line, int column, const char *fmt, ...) __attribute__((format(printf, 4, 5)));
static void parser_error(Stage1Parser *p, int line, int column, const char *fmt, ...) {
    if (p->error_count > MAX_PARSER_ERRORS) {
        return;
    }
    if (line == p->last_error_line && column == p->last_error_column && fmt == p->last_error_message) {
        return;
    }
    p->error_count++;
    p->last_error_line = line;
    p->last_error_column = column;
    p->last_error_message = fmt;
    s_parser_last_id = NL_DIAG_PARSE_EVENT;
    if (p->error_count > MAX_PARSER_ERRORS) {
        fprintf(stderr, "... stopping after %d errors\n", MAX_PARSER_ERRORS);
        return;
    }
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
}

/* Helper functions */
static char *join_qualified_type_name(const char *owner, const char *name) {
    if (!owner || !name) return NULL;
    size_t owner_len = strlen(owner);
    size_t name_len = strlen(name);
    if (name_len > SIZE_MAX - 2 || owner_len > SIZE_MAX - name_len - 2) return NULL;
    char *qualified = malloc(owner_len + name_len + 2);
    if (!qualified) return NULL;
    memcpy(qualified, owner, owner_len);
    qualified[owner_len] = '.';
    memcpy(qualified + owner_len + 1, name, name_len + 1);
    return qualified;
}

/* I retain every identifier in a re-exported call path. Zero means an
 * expression rather than a name; negative means allocation/size failure. */
static int qualified_call_path(const ASTNode *node, char **out) {
    const ASTNode *base = node;
    size_t length = 0;
    while (base && base->type == AST_FIELD_ACCESS) {
        size_t field = strlen(base->as.field_access.field_name);
        if (field == SIZE_MAX || length > SIZE_MAX - field - 1) return -1;
        length += field + 1;
        base = base->as.field_access.object;
    }
    if (!base || base->type != AST_IDENTIFIER) return 0;
    size_t prefix = strlen(base->as.identifier);
    if (prefix == SIZE_MAX || length > SIZE_MAX - prefix - 1) return -1;
    length += prefix;
    char *name = malloc(length + 1);
    if (!name) return -1;
    name[length] = '\0';
    for (const ASTNode *part = node; part != base; part = part->as.field_access.object) {
        size_t field = strlen(part->as.field_access.field_name);
        length -= field;
        memcpy(name + length, part->as.field_access.field_name, field);
        name[--length] = '.';
    }
    memcpy(name, base->as.identifier, prefix);
    *out = name;
    return 1;
}

static Token *current_token(Stage1Parser *p) {
    if (!p) {
        return NULL;
    }
    
    /* Validate parser state - check for corruption */
    if (!p->tokens) {
        return NULL;
    }
    
    if (p->count <= 0 || p->count > 1000000) {  /* Sanity check: reasonable token count */
        return NULL;
    }
    
    if (p->pos < 0 || p->pos > p->count) {
        /* Invalid position - clamp it */
        if (p->pos < 0) {
            p->pos = 0;
        } else {
            p->pos = p->count - 1;
        }
    }
    
    /* Ensure pos is within bounds */
    int safe_pos = p->pos;
    if (safe_pos < 0) {
        safe_pos = 0;
    }
    if (safe_pos >= p->count) {
        safe_pos = p->count - 1;
    }
    
    /* Validate token pointer is within reasonable bounds */
    Token *tok = &p->tokens[safe_pos];
    /* Only check for NULL/zero page - don't assume architecture-specific address ranges */
    /* ARM64 can have addresses above 0x7fffffffffff in user space */
    if ((uintptr_t)tok < 0x1000) {
        /* Token pointer is in NULL or zero page (invalid memory) */
        return NULL;
    }
    
    return tok;
}

static Token *peek_token(Stage1Parser *p, int offset) {
    if (!p || !p->tokens || p->count <= 0) {
        return NULL;
    }
    int pos = p->pos + offset;
    if (pos < 0) {
        pos = 0;
    }
    if (pos < p->count) {
        return &p->tokens[pos];
    }
    /* Return last token (EOF) if out of bounds */
    return &p->tokens[p->count - 1];
}

static void advance(Stage1Parser *p) {
    if (p->pos < p->count - 1) {
        p->pos++;
    }
}

static bool match(Stage1Parser *p, TokenType type) {
    Token *tok = current_token(p);
    if (!tok) {
        return false;
    }
    return tok->token_type == (int)type;
}

static bool expect(Stage1Parser *p, TokenType type, const char *msg) {
    if (!match(p, type)) {
        Token *tok = current_token(p);
        if (!tok || !p || p->count == 0) {
            parser_error(p, 0, 0, "%sError:%s Stage1Parser state invalid\n", CSTART_ERROR, CEND);
            return false;
        }
        const char *msg_safe = msg ? msg : "(null message)";
        const char *token_name = token_type_name(tok->token_type);
        const char *token_name_safe = token_name ? token_name : "UNKNOWN";
        parser_error(p, tok->line, tok->column, "%sError at line %d, column %d:%s %s (got %s)\n",
                CSTART_ERROR, tok->line, tok->column, CEND, msg_safe, token_name_safe);
        return false;
    }
    advance(p);
    return true;
}

/* Add a hoisted lambda function node to the parser's deferred list */
static void add_lambda_function(Stage1Parser *p, ASTNode *fn_node) {
    if (p->lambda_count >= p->lambda_capacity) {
        p->lambda_capacity *= 2;
        p->lambda_functions = realloc(p->lambda_functions, sizeof(ASTNode*) * p->lambda_capacity);
    }
    p->lambda_functions[p->lambda_count++] = fn_node;
}

/* Forward declarations */
static ASTNode *parse_statement(Stage1Parser *p);
static ASTNode *parse_expression(Stage1Parser *p);
static ASTNode *parse_block(Stage1Parser *p);
static bool parse_record_bindings(Stage1Parser *p, ASTNode ***items, int *count, int *capacity);
static ASTNode *parse_struct_def(Stage1Parser *p);
static ASTNode *parse_enum_def(Stage1Parser *p);
static ASTNode *parse_union_def(Stage1Parser *p);
static ASTNode *parse_effect_decl(Stage1Parser *p, bool is_pub);
static ASTNode *parse_handle_expr(Stage1Parser *p);
static ASTNode *parse_function(Stage1Parser *p, bool is_extern, bool is_pub);
static ASTNode *parse_opaque_type(Stage1Parser *p);
static ASTNode *parse_match_expr(Stage1Parser *p);

/* Create AST nodes */
static ASTNode *create_node(ASTNodeType type, int line, int column) {
    ASTNode *node = calloc(1, sizeof(ASTNode));  /* Use calloc to zero-initialize */
    node->type = type;
    node->line = line;
    node->column = column;
    return node;
}

/* Forward declaration for function signature parsing */
static FunctionSignature *parse_function_signature(Stage1Parser *p);

/* Parse function signature: fn(int, string) -> bool */
static FunctionSignature *parse_function_signature(Stage1Parser *p) {
    Token *tok = current_token(p);
    if (!tok) {
        parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) in function signature\n");
        return NULL;
    }
    
    /* Expect 'fn' */
    if (tok->token_type != TOKEN_FN) {
        parser_error(p, tok->line, tok->column, "Error at line %d, column %d: Expected 'fn' for function type\n",
                tok->line, tok->column);
        return NULL;
    }
    advance(p);  /* consume 'fn' */
    
    /* Expect '(' */
    tok = current_token(p);
    if (!tok) {
        parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) after 'fn'\n");
        return NULL;
    }
    if (tok->token_type != TOKEN_LPAREN) {
        parser_error(p, tok->line, tok->column, "Error at line %d, column %d: Expected '(' after 'fn'\n",
                tok->line, tok->column);
        return NULL;
    }
    advance(p);  /* consume '(' */
    
    /* Allocate signature */
    FunctionSignature *sig = calloc(1, sizeof(FunctionSignature));
    sig->param_count = 0;
    sig->param_types = NULL;
    sig->param_struct_names = NULL;
    sig->return_type = TYPE_UNKNOWN;
    sig->return_struct_name = NULL;
    sig->return_fn_sig = NULL;
    
    /* Parse parameter types */
    tok = current_token(p);
    if (!tok) {
        parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) before parameter types\n");
        free_function_signature(sig);
        return NULL;
    }
    
    if (tok->token_type != TOKEN_RPAREN) {
        /* Parse comma-separated types */
        while (1) {
            char *struct_name = NULL;
            FunctionSignature *nested_fn_sig = NULL;
            TypeInfo *param_info = NULL;
            Type borrow_type=TYPE_UNKNOWN;
            if(match(p,TOKEN_AMPERSAND)) {
                advance(p);borrow_type=TYPE_BORROW_SHARED;
                if(match(p,TOKEN_MUT)){advance(p);borrow_type=TYPE_BORROW_MUT;}
            }
            Type param_type = parse_type_with_element(p, NULL, &struct_name, &nested_fn_sig, &param_info);
            if(param_type!=TYPE_UNKNOWN && borrow_type!=TYPE_UNKNOWN) {
                if(!param_info){param_info=calloc(1,sizeof *param_info);param_info->base_type=param_type;
                    param_info->generic_name=struct_name?strdup(struct_name):NULL;}
                if(nested_fn_sig){param_info->fn_sig=nested_fn_sig;nested_fn_sig=NULL;}
                TypeInfo *wrapper=calloc(1,sizeof *wrapper);wrapper->base_type=borrow_type;
                wrapper->element_type=param_info;param_info=wrapper;param_type=borrow_type;
            }
            
            if (param_type == TYPE_UNKNOWN) {
                /* Error already reported */
                free(struct_name);
                free_payload_type_info(param_info);
                free_function_signature(nested_fn_sig);
                free_function_signature(sig);
                return NULL;
            }
            
            /* Grow arrays */
            sig->param_count++;
            sig->param_types = realloc(sig->param_types, 
                                      sizeof(Type) * sig->param_count);
            sig->param_struct_names = realloc(sig->param_struct_names,
                                             sizeof(char*) * sig->param_count);
            
            sig->param_types[sig->param_count - 1] = param_type;
            sig->param_struct_names[sig->param_count - 1] = struct_name;  /* May be NULL */
            sig->param_type_info = realloc(sig->param_type_info, sizeof(TypeInfo*) * sig->param_count);
            if (!param_info) {
                param_info = calloc(1, sizeof(TypeInfo));
                param_info->base_type = param_type;
                param_info->generic_name = struct_name ? strdup(struct_name) : NULL;
            }
            sig->param_type_info[sig->param_count - 1] = param_info;
            
            if(nested_fn_sig)param_info->fn_sig=nested_fn_sig;
            
            tok = current_token(p);
            if (!tok) {
                parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) in parameter list\n");
                free_function_signature(sig);
                return NULL;
            }
            
            if (tok->token_type == TOKEN_COMMA) {
                advance(p);  /* consume ',' */
            } else {
                break;
            }
        }
    }
    
    /* Expect ')' */
    tok = current_token(p);
    if (!tok) {
        parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) before ')'\n");
        free_function_signature(sig);
        return NULL;
    }
    if (tok->token_type != TOKEN_RPAREN) {
        parser_error(p, tok->line, tok->column, "Error at line %d, column %d: Expected ')' in function type\n",
                tok->line, tok->column);
        free_function_signature(sig);
        return NULL;
    }
    advance(p);  /* consume ')' */
    
    /* Expect '->' */
    tok = current_token(p);
    if (!tok) {
        parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) before '->'\n");
        free_function_signature(sig);
        return NULL;
    }
    if (tok->token_type != TOKEN_ARROW) {
        parser_error(p, tok->line, tok->column, "Error at line %d, column %d: Expected '->' in function type\n",
                tok->line, tok->column);
        free_function_signature(sig);
        return NULL;
    }
    advance(p);  /* consume '->' */
    
    /* Parse return type */
    char *return_struct_name = NULL;
    FunctionSignature *return_fn_sig = NULL;
    sig->return_type = parse_type_with_element(p, NULL, &return_struct_name, &return_fn_sig, &sig->return_type_info);
    if (!sig->return_type_info) {
        sig->return_type_info = calloc(1, sizeof(TypeInfo));
        sig->return_type_info->base_type = sig->return_type;
        sig->return_type_info->generic_name = return_struct_name ? strdup(return_struct_name) : NULL;
    }
    sig->return_struct_name = return_struct_name;  /* May be NULL */
    sig->return_fn_sig = return_fn_sig;  /* Store function signature for function return types */
    if (return_fn_sig && !sig->return_type_info->fn_sig)
        sig->return_type_info->fn_sig = copy_function_signature(return_fn_sig);
    
    if (sig->return_type == TYPE_UNKNOWN) {
        /* Error already reported */
        free_function_signature(sig);
        return NULL;
    }
    
    return sig;
}

/* Parse type annotation - currently unused but kept for API consistency */
/*
static Type parse_type(Stage1Parser *p) {
    return parse_type_with_element(p, NULL, NULL, NULL, NULL);
}
*/

/* Parse type annotation with optional element_type output (for arrays) and type_param_name for generics */
static Type parse_type_with_element(Stage1Parser *p, Type *element_type_out, char **type_param_name_out, FunctionSignature **fn_sig_out, TypeInfo **type_info_out) {
    Type type = TYPE_UNKNOWN;
    Token *tok = current_token(p);

    switch (tok->token_type) {
        case TOKEN_AMPERSAND:
            parser_error(p, tok->line, tok->column, "I support borrow annotations only on named parameters until ownership lowering lands\n");
            return TYPE_UNKNOWN;
        case TOKEN_TYPE_INT: type = TYPE_INT; break;
        case TOKEN_TYPE_U8: type = TYPE_U8; break;
        case TOKEN_TYPE_FLOAT: type = TYPE_FLOAT; break;
        case TOKEN_TYPE_BOOL: type = TYPE_BOOL; break;
        case TOKEN_TYPE_STRING: type = TYPE_STRING; break;
        case TOKEN_TYPE_BSTRING: type = TYPE_BSTRING; break;
        case TOKEN_TYPE_VOID: type = TYPE_VOID; break;
        case TOKEN_OPAQUE: type = TYPE_OPAQUE; break;
        
        case TOKEN_FN: {
            /* Function type: fn(type1, type2) -> return_type */
            FunctionSignature *sig = parse_function_signature(p);
            if (sig) {
                if (fn_sig_out) {
                    *fn_sig_out = sig;
                } else if (type_info_out) {
                    TypeInfo *info = calloc(1, sizeof *info);
                    if (!info) { free_function_signature(sig); return TYPE_UNKNOWN; }
                    info->base_type = TYPE_FUNCTION;
                    info->fn_sig = sig;
                    *type_info_out = info;
                } else {
                    free_function_signature(sig);
                }
                return TYPE_FUNCTION;
            }
            return TYPE_UNKNOWN;
        }
        case TOKEN_IDENTIFIER:
            /* Check for list types (legacy names) */
            if (strcmp(tok->value, "list_int") == 0) {
                type = TYPE_LIST_INT;
                advance(p);
                return type;
            } else if (strcmp(tok->value, "list_string") == 0) {
                type = TYPE_LIST_STRING;
                advance(p);
                return type;
            } else if (strcmp(tok->value, "list_token") == 0) {
                type = TYPE_LIST_TOKEN;
                advance(p);
                return type;
            }
            
            /* Check for generic type syntax: List<T>, Result<T,E>, etc. */
            {
                char *type_name = strdup(tok->value);
                advance(p);  /* consume type name */

                /* I retain every qualifier through re-exported type paths. */
                while (current_token(p)->token_type == TOKEN_DOT) {
                    advance(p);  /* consume '.' */
                    Token *type_tok = current_token(p);
                    if (type_tok->token_type != TOKEN_IDENTIFIER) {
                        parser_error(p, type_tok->line, type_tok->column, "Error at line %d, column %d: Expected type name after '.'\n",
                                type_tok->line, type_tok->column);
                        free(type_name);
                        return TYPE_UNKNOWN;
                    }
                    /* Build qualified name: Module.Type */
                    char *qualified_name = join_qualified_type_name(type_name, type_tok->value);
                    if (!qualified_name) {
                        free(type_name);
                        parser_error(p, type_tok->line, type_tok->column, "I cannot allocate a qualified type name\n");
                        return TYPE_UNKNOWN;
                    }
                    free(type_name);
                    type_name = qualified_name;
                    advance(p);  /* consume type name */
                }
                
                /* Check if this is a generic type (followed by '<') */
                if (current_token(p)->token_type == TOKEN_LT) {
                    advance(p);  /* consume '<' */
                    
                    /* Special handling for List<T> for backward compatibility */
                    if (strcmp(type_name, "List") == 0) {
                        /* Parse single type parameter */
                    Token *type_param_tok = current_token(p);
                    if (type_param_tok->token_type == TOKEN_TYPE_INT) {
                        type = TYPE_LIST_INT;
                        advance(p);
                    } else if (type_param_tok->token_type == TOKEN_TYPE_U8) {
                        type = TYPE_LIST_INT;
                        advance(p);
                    } else if (type_param_tok->token_type == TOKEN_TYPE_STRING) {
                        type = TYPE_LIST_STRING;
                        advance(p);
                    } else if (type_param_tok->token_type == TOKEN_TYPE_BOOL) {
                        /* Boolean lists carry a distinct element type across the
                         * native runtime, NanoVM and interpreter. */
                        type = TYPE_LIST_BOOL;
                        advance(p);
                    } else if (type_param_tok->token_type == TOKEN_IDENTIFIER) {
                        /* Generic list with user-defined type: List<Point>, List<Player>, etc. */
                        type = TYPE_LIST_GENERIC;
                        /* Store type parameter name for later use */
                        if (type_param_name_out) {
                            *type_param_name_out = strdup(type_param_tok->value);
                        }
                        advance(p);
                    } else {
                        parser_error(p, type_param_tok->line, type_param_tok->column, "Error at line %d, column %d: Expected type parameter after 'List<'\n",
                                type_param_tok->line, type_param_tok->column);
                            free(type_name);
                        return TYPE_UNKNOWN;
                    }
                    
                    if (current_token(p)->token_type != TOKEN_GT) {
                        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected '>' after List type parameter\n",
                                current_token(p)->line, current_token(p)->column);
                            free(type_name);
                        return TYPE_UNKNOWN;
                    }
                    advance(p);  /* consume '>' */
                        free(type_name);
                    return type;
                }

                    /* HashMap<K, V> (core generic type) */
                    if (strcmp(type_name, "HashMap") == 0) {
                        if (type_info_out) {
                            TypeInfo *info = calloc(1, sizeof(TypeInfo));
                            if (!info) {
                                parser_error(p, 0, 0, "Error: Out of memory allocating HashMap TypeInfo\n");
                                free(type_name);
                                return TYPE_UNKNOWN;
                            }
                            info->base_type = TYPE_HASHMAP;
                            info->generic_name = type_name;  /* Transfer ownership */
                            info->type_param_count = 0;

                            int capacity = 2;
                            info->type_params = malloc(sizeof(TypeInfo*) * capacity);
                            if (!info->type_params) {
                                parser_error(p, 0, 0, "Error: Out of memory allocating HashMap type params\n");
                                free(info->generic_name);
                                free(info);
                                return TYPE_UNKNOWN;
                            }

                            /* Parse exactly 2 type parameters: K, V */
                            while (!match(p, TOKEN_GT) && !match(p, TOKEN_EOF)) {
                                if (info->type_param_count >= capacity) {
                                    parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: HashMap expects exactly 2 type parameters\n",
                                            current_token(p)->line, current_token(p)->column);
                                    /* Cleanup */
                                    for (int i = 0; i < info->type_param_count; i++) {
                                        free(info->type_params[i]);
                                    }
                                    free(info->type_params);
                                    free(info->generic_name);
                                    free(info);
                                    return TYPE_UNKNOWN;
                                }

                                TypeInfo *param_info = calloc(1, sizeof(TypeInfo));
                                if (!param_info) {
                                    parser_error(p, 0, 0, "Error: Out of memory allocating HashMap param TypeInfo\n");
                                    for (int i = 0; i < info->type_param_count; i++) {
                                        free(info->type_params[i]);
                                    }
                                    free(info->type_params);
                                    free(info->generic_name);
                                    free(info);
                                    return TYPE_UNKNOWN;
                                }

                                Token *param_tok = current_token(p);
                                if (param_tok->token_type == TOKEN_TYPE_INT) {
                                    param_info->base_type = TYPE_INT;
                                    advance(p);
                                } else if (param_tok->token_type == TOKEN_TYPE_U8) {
                                    param_info->base_type = TYPE_U8;
                                    advance(p);
                                } else if (param_tok->token_type == TOKEN_TYPE_STRING) {
                                    param_info->base_type = TYPE_STRING;
                                    advance(p);
                                } else if (param_tok->token_type == TOKEN_TYPE_BOOL) {
                                    param_info->base_type = TYPE_BOOL;
                                    advance(p);
                                } else if (param_tok->token_type == TOKEN_TYPE_FLOAT) {
                                    param_info->base_type = TYPE_FLOAT;
                                    advance(p);
                                } else if (param_tok->token_type == TOKEN_IDENTIFIER) {
                                    param_info->base_type = TYPE_STRUCT;
                                    param_info->generic_name = strdup(param_tok->value);
                                    advance(p);
                                } else if (param_tok->token_type == TOKEN_ARRAY) {
                                    /* Support array<T> as a type parameter */
                                    param_info->base_type = TYPE_ARRAY;
                                    advance(p);
                                    if (!expect(p, TOKEN_LT, "Expected '<' after 'array' in HashMap type parameter")) {
                                        free(param_info);
                                        for (int i = 0; i < info->type_param_count; i++) {
                                            free(info->type_params[i]);
                                        }
                                        free(info->type_params);
                                        free(info->generic_name);
                                        free(info);
                                        return TYPE_UNKNOWN;
                                    }

                                    TypeInfo *elem_info = calloc(1, sizeof(TypeInfo));
                                    if (!elem_info) {
                                        parser_error(p, 0, 0, "Error: Out of memory allocating array elem TypeInfo\n");
                                        free(param_info);
                                        for (int i = 0; i < info->type_param_count; i++) {
                                            free(info->type_params[i]);
                                        }
                                        free(info->type_params);
                                        free(info->generic_name);
                                        free(info);
                                        return TYPE_UNKNOWN;
                                    }

                                    Token *elem_tok = current_token(p);
                                    if (elem_tok->token_type == TOKEN_TYPE_INT) {
                                        elem_info->base_type = TYPE_INT;
                                        advance(p);
                                    } else if (elem_tok->token_type == TOKEN_TYPE_U8) {
                                        elem_info->base_type = TYPE_U8;
                                        advance(p);
                                    } else if (elem_tok->token_type == TOKEN_TYPE_STRING) {
                                        elem_info->base_type = TYPE_STRING;
                                        advance(p);
                                    } else if (elem_tok->token_type == TOKEN_TYPE_BOOL) {
                                        elem_info->base_type = TYPE_BOOL;
                                        advance(p);
                                    } else if (elem_tok->token_type == TOKEN_TYPE_FLOAT) {
                                        elem_info->base_type = TYPE_FLOAT;
                                        advance(p);
                                    } else if (elem_tok->token_type == TOKEN_IDENTIFIER) {
                                        elem_info->base_type = TYPE_STRUCT;
                                        elem_info->generic_name = strdup(elem_tok->value);
                                        advance(p);
                                    } else {
                                        parser_error(p, elem_tok->line, elem_tok->column, "Error at line %d, column %d: Expected array element type in HashMap type parameter\n",
                                                elem_tok->line, elem_tok->column);
                                        if (elem_info->generic_name) free(elem_info->generic_name);
                                        free(elem_info);
                                        free(param_info);
                                        for (int i = 0; i < info->type_param_count; i++) {
                                            free(info->type_params[i]);
                                        }
                                        free(info->type_params);
                                        free(info->generic_name);
                                        free(info);
                                        return TYPE_UNKNOWN;
                                    }

                                    if (!expect(p, TOKEN_GT, "Expected '>' after array element type in HashMap type parameter")) {
                                        if (elem_info->generic_name) free(elem_info->generic_name);
                                        free(elem_info);
                                        free(param_info);
                                        for (int i = 0; i < info->type_param_count; i++) {
                                            free(info->type_params[i]);
                                        }
                                        free(info->type_params);
                                        free(info->generic_name);
                                        free(info);
                                        return TYPE_UNKNOWN;
                                    }

                                    param_info->element_type = elem_info;
                                } else {
                                    parser_error(p, param_tok->line, param_tok->column, "Error at line %d, column %d: Expected HashMap type parameter\n",
                                            param_tok->line, param_tok->column);
                                    free(param_info);
                                    for (int i = 0; i < info->type_param_count; i++) {
                                        free(info->type_params[i]);
                                    }
                                    free(info->type_params);
                                    free(info->generic_name);
                                    free(info);
                                    return TYPE_UNKNOWN;
                                }

                                info->type_params[info->type_param_count++] = param_info;

                                if (match(p, TOKEN_COMMA)) {
                                    advance(p);
                                } else if (!match(p, TOKEN_GT)) {
                                    parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected ',' or '>' in HashMap type parameters\n",
                                            current_token(p)->line, current_token(p)->column);
                                    for (int i = 0; i < info->type_param_count; i++) {
                                        free(info->type_params[i]);
                                    }
                                    free(info->type_params);
                                    free(info->generic_name);
                                    free(info);
                                    return TYPE_UNKNOWN;
                                }
                            }

                            if (!expect(p, TOKEN_GT, "Expected '>' after HashMap type parameters")) {
                                for (int i = 0; i < info->type_param_count; i++) {
                                    free(info->type_params[i]);
                                }
                                free(info->type_params);
                                free(info->generic_name);
                                free(info);
                                return TYPE_UNKNOWN;
                            }

                            if (info->type_param_count != 2) {
                                parser_error(p, tok->line, tok->column, "Error at line %d, column %d: HashMap expects exactly 2 type parameters\n",
                                        tok->line, tok->column);
                                for (int i = 0; i < info->type_param_count; i++) {
                                    free(info->type_params[i]);
                                }
                                free(info->type_params);
                                free(info->generic_name);
                                free(info);
                                return TYPE_UNKNOWN;
                            }

                            *type_info_out = info;
                            return TYPE_HASHMAP;
                        } else {
                            /* No type_info_out provided: consume params and return TYPE_HASHMAP */
                            while (!match(p, TOKEN_GT) && !match(p, TOKEN_EOF)) {
                                advance(p);
                            }
                            if (!expect(p, TOKEN_GT, "Expected '>' after HashMap type parameters")) {
                                free(type_name);
                                return TYPE_UNKNOWN;
                            }
                            free(type_name);
                            return TYPE_HASHMAP;
                        }
                    }
                    
                    /* I retain complete nested arguments using the same type parser. */
                    TypeInfo *info = calloc(1, sizeof(TypeInfo));
                    if (!info) { free(type_name); return TYPE_UNKNOWN; }
                    info->base_type = TYPE_UNION;
                    info->generic_name = type_name;
                    int capacity = 4;
                    info->type_params = calloc((size_t)capacity, sizeof(TypeInfo*));
                    if (!info->type_params) { free_payload_type_info(info); return TYPE_UNKNOWN; }
                    while (!match(p, TOKEN_GT) && !match(p, TOKEN_EOF)) {
                        if (info->type_param_count == capacity) {
                            capacity *= 2;
                            TypeInfo **grown = realloc(info->type_params, sizeof(TypeInfo*) * (size_t)capacity);
                            if (!grown) { free_payload_type_info(info); return TYPE_UNKNOWN; }
                            info->type_params = grown;
                        }
                        TypeInfo *argument = NULL;
                        char *argument_name = NULL;
                        FunctionSignature *signature = NULL;
                        if (++p->recursion_depth > MAX_RECURSION_DEPTH) {
                            --p->recursion_depth;
                            parser_error(p, tok->line, tok->column, "I cannot parse generic arguments beyond my nesting limit\n");
                            free_payload_type_info(info);
                            return TYPE_UNKNOWN;
                        }
                        Type argument_type = parse_type_with_element(p, NULL, &argument_name, &signature, &argument);
                        --p->recursion_depth;
                        if (argument_type == TYPE_UNKNOWN) {
                            free(argument_name);
                            free_function_signature(signature);
                            free_payload_type_info(argument);
                            free_payload_type_info(info);
                            return TYPE_UNKNOWN;
                        }
                        if (!argument) {
                            argument = calloc(1, sizeof(TypeInfo));
                            if (!argument) {
                                free(argument_name);
                                free_function_signature(signature);
                                free_payload_type_info(info);
                                return TYPE_UNKNOWN;
                            }
                            argument->base_type = argument_type;
                            argument->generic_name = argument_name;
                            argument->fn_sig = signature;
                        } else {
                            free(argument_name);
                            free_function_signature(signature);
                        }
                        info->type_params[info->type_param_count++] = argument;
                        if (match(p, TOKEN_COMMA)) advance(p);
                        else if (!match(p, TOKEN_GT)) {
                            parser_error(p, current_token(p)->line, current_token(p)->column,
                                         "I require ',' or '>' after a generic type argument\n");
                            free_payload_type_info(info);
                            return TYPE_UNKNOWN;
                        }
                    }
                    if (!expect(p, TOKEN_GT, "Expected '>' after generic type parameters")) {
                        free_payload_type_info(info);
                        return TYPE_UNKNOWN;
                    }
                    if (type_info_out) *type_info_out = info;
                    else free_payload_type_info(info);
                    return TYPE_UNION;
                }

                /* Not a generic type - just a regular struct/union */
            if (type_param_name_out) {
                    *type_param_name_out = type_name;  /* Transfer ownership */
                } else {
                    free(type_name);
            }
            type = TYPE_STRUCT;
            return type;
            }
        case TOKEN_ARRAY:
            /* Parse array<element_type> */
            advance(p);  /* consume 'array' */
            if (current_token(p)->token_type != TOKEN_LT) {
                parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected '<' after 'array'\n", 
                        current_token(p)->line, current_token(p)->column);
                return TYPE_UNKNOWN;
            }
            advance(p);  /* consume '<' */
            
            /* Parse element type - save struct name if it's array<StructName> */
            TypeInfo *nested_info = NULL;
            Type element_type = parse_type_with_element(p, NULL, type_param_name_out, NULL,
                                                       type_info_out ? &nested_info : NULL);
            if (element_type == TYPE_UNKNOWN) {
                free_type_info(nested_info);
                return TYPE_UNKNOWN;
            }
            
            if (current_token(p)->token_type != TOKEN_GT) {
                parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected '>' after array element type\n", 
                        current_token(p)->line, current_token(p)->column);
                free_type_info(nested_info);
                return TYPE_UNKNOWN;
            }
            advance(p);  /* consume '>' */
            
            /* Store element_type if output parameter provided */
            if (element_type_out) {
                *element_type_out = element_type;
            }
            
            /* Populate TypeInfo for arrays if requested */
            if (type_info_out) {
                TypeInfo *info = calloc(1, sizeof(TypeInfo));
                info->base_type = TYPE_ARRAY;
                
                TypeInfo *elem_info = nested_info ? nested_info : calloc(1, sizeof(TypeInfo));
                elem_info->base_type = element_type;
                if (!elem_info->generic_name && type_param_name_out && *type_param_name_out) {
                    elem_info->generic_name = strdup(*type_param_name_out);
                }
                
                info->element_type = elem_info;
                *type_info_out = info;
            }
            
            type = TYPE_ARRAY;
            return type;
        case TOKEN_LPAREN: {
            /* Parse tuple type: (Type1, Type2, Type3) */
            advance(p);  /* consume '(' */
            
            /* Parse tuple element types */
            int capacity = 4;
            int count = 0;
            Type *tuple_types = malloc(sizeof(Type) * capacity);
            char **tuple_type_names = malloc(sizeof(char*) * capacity);
            TypeInfo **tuple_elements = calloc((size_t)capacity, sizeof(TypeInfo *));
            
            /* Parse first type */
            if (!match(p, TOKEN_RPAREN)) {
                do {
                    if (count >= capacity) {
                        capacity *= 2;
                        tuple_types = realloc(tuple_types, sizeof(Type) * capacity);
                        tuple_type_names = realloc(tuple_type_names, sizeof(char*) * capacity);
                        tuple_elements = realloc(tuple_elements, sizeof(TypeInfo *) * capacity);
                    }
                    
                    char *elem_type_name = NULL;
                    TypeInfo *elem_type_info = NULL;
                    FunctionSignature *signature = NULL;
                    Type elem_type = parse_type_with_element(p, NULL, &elem_type_name, &signature, &elem_type_info);
                    if (elem_type == TYPE_UNKNOWN) {
                        if (!elem_type_info || signature != elem_type_info->fn_sig) free_function_signature(signature);
                        free_payload_type_info(elem_type_info);
                        free(elem_type_name);
                        for (int e = 0; e < count; ++e) free_payload_type_info(tuple_elements[e]);
                        free(tuple_elements);
                        free(tuple_types);
                        for (int i = 0; i < count; i++) {
                            if (tuple_type_names[i]) free(tuple_type_names[i]);
                        }
                        free(tuple_type_names);
                        return TYPE_UNKNOWN;
                    }
                    
                    if (!elem_type_info) {
                        elem_type_info = calloc(1, sizeof *elem_type_info);
                        elem_type_info->base_type = elem_type;
                        elem_type_info->generic_name = elem_type_name ? strdup(elem_type_name) : NULL;
                    }
                    if (!elem_type_info->fn_sig) elem_type_info->fn_sig = signature;
                    else if (signature != elem_type_info->fn_sig) free_function_signature(signature);
                    tuple_elements[count] = elem_type_info;
                    tuple_types[count] = elem_type;
                    tuple_type_names[count] = elem_type_name;  /* May be NULL for primitive types */
                    count++;
                    
                    if (match(p, TOKEN_COMMA)) {
                        advance(p);  /* consume ',' */
                    } else {
                        break;
                    }
                } while (!match(p, TOKEN_RPAREN) && !match(p, TOKEN_EOF));
            }
            
            if (!expect(p, TOKEN_RPAREN, "Expected ')' after tuple types")) {
                for (int e = 0; e < count; ++e) free_payload_type_info(tuple_elements[e]);
                free(tuple_elements);
                free(tuple_types);
                for (int i = 0; i < count; i++) {
                    if (tuple_type_names[i]) free(tuple_type_names[i]);
                }
                free(tuple_type_names);
                return TYPE_UNKNOWN;
            }
            
            /* Create TypeInfo for tuple if output parameter provided */
            if (type_info_out) {
                /* Must zero-init so unused pointer fields (e.g., generic_name) are NULL. */
                TypeInfo *info = calloc(1, sizeof(TypeInfo));
                info->base_type = TYPE_TUPLE;
                info->tuple_elements = tuple_elements;
                info->tuple_types = tuple_types;
                info->tuple_type_names = tuple_type_names;
                info->tuple_element_count = count;
                *type_info_out = info;
            } else {
                /* Free if not needed */
                for (int e = 0; e < count; ++e) free_payload_type_info(tuple_elements[e]);
                free(tuple_elements);
                free(tuple_types);
                for (int i = 0; i < count; i++) {
                    if (tuple_type_names[i]) free(tuple_type_names[i]);
                }
                free(tuple_type_names);
            }
            
            return TYPE_TUPLE;
        }
        case TOKEN_LBRACE: {
            advance(p);
            TypeInfo *info = calloc(1, sizeof(*info));
            if (!info) return TYPE_UNKNOWN;
            info->base_type = TYPE_OPEN_RECORD;
            int capacity = 4;
            info->row_field_names = calloc(capacity, sizeof(char*));
            info->row_field_types = calloc(capacity, sizeof(Type));
            info->row_field_type_names = calloc(capacity, sizeof(char*));
            info->row_field_type_info = calloc(capacity, sizeof(TypeInfo*));
            if (!info->row_field_names || !info->row_field_types ||
                !info->row_field_type_names || !info->row_field_type_info) goto row_error;
            while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_BAR) && !match(p, TOKEN_EOF)) {
                if (!match(p, TOKEN_IDENTIFIER)) goto row_error;
                int field = info->row_field_count;
                for (int previous = 0; previous < field; ++previous) {
                    if (!strcmp(info->row_field_names[previous], current_token(p)->value)) {
                        parser_error(p, tok->line, tok->column, "I require distinct row field names\n");
                        goto row_error;
                    }
                }
                if (field == capacity) {
                    capacity *= 2;
                    char **names = realloc(info->row_field_names, capacity * sizeof(char*));
                    if (!names) goto row_error;
                    info->row_field_names = names;
                    Type *types = realloc(info->row_field_types, capacity * sizeof(Type));
                    if (!types) goto row_error;
                    info->row_field_types = types;
                    char **type_names = realloc(info->row_field_type_names, capacity * sizeof(char*));
                    if (!type_names) goto row_error;
                    info->row_field_type_names = type_names;
                    TypeInfo **annotations = realloc(info->row_field_type_info, capacity * sizeof(TypeInfo*));
                    if (!annotations) goto row_error;
                    info->row_field_type_info = annotations;
                }
                info->row_field_names[field] = strdup(current_token(p)->value);
                info->row_field_type_names[field] = NULL;
                info->row_field_type_info[field] = NULL;
                info->row_field_count++;
                if (!info->row_field_names[field]) goto row_error;
                advance(p);
                if (!expect(p, TOKEN_COLON, "I require ':' after a row field name")) goto row_error;
                FunctionSignature *signature = NULL;
                info->row_field_types[field] = parse_type_with_element(p, NULL,
                    &info->row_field_type_names[field], &signature, &info->row_field_type_info[field]);
                if (info->row_field_types[field] == TYPE_UNKNOWN) {
                    if (!info->row_field_type_info[field] || info->row_field_type_info[field]->fn_sig != signature)
                        free_function_signature(signature);
                    goto row_error;
                }
                if (!info->row_field_type_info[field]) {
                    info->row_field_type_info[field] = calloc(1, sizeof(TypeInfo));
                    if (!info->row_field_type_info[field]) { free_function_signature(signature); goto row_error; }
                    info->row_field_type_info[field]->base_type = info->row_field_types[field];
                    info->row_field_type_info[field]->generic_name = info->row_field_type_names[field]
                        ? strdup(info->row_field_type_names[field]) : NULL;
                    info->row_field_type_info[field]->fn_sig = signature;
                }
                if (match(p, TOKEN_COMMA)) advance(p);
            }
            if (match(p, TOKEN_BAR)) {
                advance(p);
                if (!match(p, TOKEN_IDENTIFIER)) goto row_error;
                info->row_var_name = strdup(current_token(p)->value);
                info->is_open_row = true;
                advance(p);
            }
            if (!expect(p, TOKEN_RBRACE, "I require '}' after a row type")) goto row_error;
            if (type_info_out) *type_info_out = info;
            else free_type_info(info);
            return TYPE_OPEN_RECORD;
row_error:
            free_type_info(info);
            return TYPE_UNKNOWN;
        }
        default:
            parser_error(p, tok->line, tok->column, "Error at line %d, column %d: Expected type annotation\n", tok->line, tok->column);
            return TYPE_UNKNOWN;
    }
    
    /* For simple types (int, float, etc.), we need to advance past the type token */
    if (type != TYPE_UNKNOWN) {
        advance(p);
    }
    
    return type;
}

/* I release complete or zero-initialized partial parameter entries. */
static void free_parser_parameters(Parameter *params, int count) {
    for (int i = 0; i < count; ++i) {
        free(params[i].name);
        free(params[i].struct_type_name);
        if (params[i].fn_sig &&
            (!params[i].type_info || params[i].type_info->fn_sig != params[i].fn_sig))
            free_function_signature(params[i].fn_sig);
        free_type_info(params[i].type_info);
    }
    free(params);
}

/* Parse function parameters */
static bool parse_parameters(Stage1Parser *p, Parameter **params, int *param_count) {
    int capacity = 4;
    int count = 0;
    Parameter *param_list = malloc(sizeof(Parameter) * capacity);

    if (!match(p, TOKEN_RPAREN)) {
        do {
            if (count >= capacity) {
                capacity *= 2;
                param_list = realloc(param_list, sizeof(Parameter) * capacity);
            }

            memset(&param_list[count], 0, sizeof param_list[count]);
            /* Parameter name */
            if (!match(p, TOKEN_IDENTIFIER)) {
                Token *tok = current_token(p);
                parser_error(p, tok->line, tok->column, "Error at line %d, column %d: Expected parameter name\n", tok->line, tok->column);
                free_parser_parameters(param_list, count);
                return false;
            }
            param_list[count].name = strdup(current_token(p)->value);
            advance(p);

            /* Colon */
            if (!expect(p, TOKEN_COLON, "Expected ':' after parameter name")) {
                free_parser_parameters(param_list, count + 1);
                return false;
            }

            Type borrow_type = TYPE_UNKNOWN;
            if (match(p, TOKEN_AMPERSAND)) {
                advance(p);
                borrow_type = TYPE_BORROW_SHARED;
                if (match(p, TOKEN_MUT)) { advance(p); borrow_type = TYPE_BORROW_MUT; }
            }

            /* Parse type with element_type support for arrays and generics */
            Type element_type = TYPE_UNKNOWN;
            char *type_param_name = NULL;
            FunctionSignature *fn_sig = NULL;
            TypeInfo *type_info = NULL;
            param_list[count].type = parse_type_with_element(p, &element_type, &type_param_name, &fn_sig, &type_info);
            param_list[count].struct_type_name = type_param_name;  /* Store generic type param here */
            param_list[count].element_type = element_type;
            param_list[count].fn_sig = fn_sig;  /* Store function signature if it's a function type */
            if (borrow_type != TYPE_UNKNOWN) {
                TypeInfo *underlying = type_info;
                if (!underlying) {
                    underlying = calloc(1, sizeof(*underlying));
                    if (!underlying) abort();
                    underlying->base_type = param_list[count].type;
                    underlying->generic_name = type_param_name ? strdup(type_param_name) : NULL;
                    underlying->fn_sig = copy_function_signature(fn_sig);
                }
                type_info = calloc(1, sizeof(*type_info));
                if (!type_info) abort();
                type_info->base_type = borrow_type;
                type_info->element_type = underlying;
                param_list[count].type = borrow_type;
            } else if (!type_info && param_list[count].type == TYPE_FUNCTION && fn_sig) {
                /* I keep one owned description of a callback parameter. The
                 * direct alias remains for established consumers, while the
                 * TypeInfo wrapper lets later environments retain the complete
                 * signature instead of quietly degrading it to `fn` alone. */
                type_info = calloc(1, sizeof(*type_info));
                if (!type_info) abort();
                type_info->base_type = TYPE_FUNCTION;
                type_info->fn_sig = fn_sig;
            }
            param_list[count].type_info = type_info;  /* Retain the borrow and referent separately. */
            
            count++;

            if (match(p, TOKEN_COMMA)) {
                advance(p);
            } else {
                break;
            }
        } while (true);
    }

    *params = param_list;
    *param_count = count;
    return true;
}

/* Helper: Check if token type is an infix binary operator */
static bool is_infix_binary_op(TokenType type) {
    return (type == TOKEN_PLUS || type == TOKEN_MINUS ||
            type == TOKEN_STAR || type == TOKEN_SLASH ||
            type == TOKEN_PERCENT ||
            type == TOKEN_EQ || type == TOKEN_NE ||
            type == TOKEN_LT || type == TOKEN_LE ||
            type == TOKEN_GT || type == TOKEN_GE ||
            type == TOKEN_AND || type == TOKEN_OR);
}

/* I publish an argument list only after every argument and its delimiter parse. */
static ASTNode **parse_prefix_arguments(Stage1Parser *p, int *arg_count) {
    int capacity = 4;
    int count = 0;
    ASTNode **args = malloc(sizeof(*args) * capacity);
    *arg_count = 0;
    if (!args) {
        parser_error(p, 0, 0, "I cannot allocate prefix arguments.\n");
        return NULL;
    }
    while (!match(p, TOKEN_RPAREN) && !match(p, TOKEN_EOF)) {
        if (count == capacity) {
            if (capacity > INT_MAX / 2 || (size_t)capacity > SIZE_MAX / 2 / sizeof(*args)) {
                parser_error(p, 0, 0, "I cannot represent this many prefix arguments.\n");
                goto fail;
            }
            int next_capacity = capacity * 2;
            ASTNode **grown = realloc(args, sizeof(*args) * (size_t)next_capacity);
            if (!grown) {
                parser_error(p, 0, 0, "I cannot grow prefix arguments.\n");
                goto fail;
            }
            args = grown;
            capacity = next_capacity;
        }
        int start = p->pos;
        ASTNode *arg = parse_expression(p);
        if (!arg) goto fail;
        if (p->pos <= start) {
            free_ast(arg);
            parser_error(p, 0, 0, "I cannot parse a prefix argument without advancing.\n");
            goto fail;
        }
        args[count++] = arg;
    }
    if (!expect(p, TOKEN_RPAREN, "Expected ')' after prefix arguments")) goto fail;
    *arg_count = count;
    return args;
fail:
    for (int i = 0; i < count; i++) free_ast(args[i]);
    free(args);
    return NULL;
}

/* Parse prefix operation: (op arg1 arg2 ...) */
static ASTNode *parse_prefix_op(Stage1Parser *p) {
    Token *tok = current_token(p);
    int line = tok->line;
    int column = tok->column;

    if (!expect(p, TOKEN_LPAREN, "Expected '('")) {
        return NULL;
    }

    /* Get operator */
    tok = current_token(p);
    TokenType op = tok->token_type;

    /* Check if it's a valid operator or function call */
    bool is_operator = (op == TOKEN_PLUS || op == TOKEN_MINUS || op == TOKEN_STAR ||
                        op == TOKEN_SLASH || op == TOKEN_PERCENT ||
                        op == TOKEN_EQ || op == TOKEN_NE ||
                        op == TOKEN_LT || op == TOKEN_LE ||
                        op == TOKEN_GT || op == TOKEN_GE ||
                        op == TOKEN_AND || op == TOKEN_OR || op == TOKEN_NOT);

    if (is_operator) {
        advance(p);

        /* Parse arguments */
        int count = 0;
        ASTNode **args = parse_prefix_arguments(p, &count);
        if (!args) return NULL;

        ASTNode *node = create_node(AST_PREFIX_OP, line, column);
        node->as.prefix_op.op = op;
        node->as.prefix_op.args = args;
        node->as.prefix_op.arg_count = count;
        return node;
    } else if (match(p, TOKEN_IDENTIFIER)) {
        /* Check if this is union construction (Identifier.Variant) or function call */
        /* Peek ahead to see if next token is DOT - if so, it's union construction not a function call */
        Token *next_tok = peek_token(p, 1);
        if (next_tok && next_tok->token_type == TOKEN_DOT) {
            /* This is union construction like (Result.Ok {...}), not a function call */
            /* Parse it as a parenthesized expression */
            ASTNode *expr = parse_expression(p);
            if (!expect(p, TOKEN_RPAREN, "Expected ')' after expression")) {
                if (expr) free_ast(expr);
                return NULL;
            }
            return expr;
        }
        
        /* It's a function call */
        char *func_name = strdup(tok->value ? tok->value : "unknown");
        advance(p);

        int count = 0;
        ASTNode **args = parse_prefix_arguments(p, &count);
        if (!args) {
            free(func_name);
            return NULL;
        }

        ASTNode *node = create_node(AST_CALL, line, column);
        node->as.call.name = func_name;
        node->as.call.func_expr = NULL;
        node->as.call.args = args;
        node->as.call.arg_count = count;
        node->as.call.return_struct_type_name = NULL;  /* Will be set by type checker if needed */
        return node;
    } else {
        parser_error(p, line, column, "Error at line %d, column %d: Invalid prefix operation\n", line, column);
        return NULL;
    }
}

/* Helper function to parse generic type arguments: <T, E, ...>
 * Returns a TypeInfo structure with the parsed type parameters.
 * Assumes the '<' has NOT been consumed yet.
 * Returns NULL on error.
 */
static TypeInfo *parse_generic_type_args(Stage1Parser *p, const char *base_name) {
    if (!match(p, TOKEN_LT)) {
        return NULL;  /* No generic args */
    }
    
    advance(p);  /* consume '<' */
    
    /* Allocate TypeInfo for the generic type */
    TypeInfo *type_info = calloc(1, sizeof(TypeInfo));
    if (!type_info) {
        parser_error(p, 0, 0, "Error: Failed to allocate memory for TypeInfo\n");
        return NULL;
    }
    
    type_info->base_type = TYPE_GENERIC;
    type_info->generic_name = strdup(base_name);
    
    /* Parse type parameters */
    int capacity = 4;
    int count = 0;
    TypeInfo **type_params = malloc(sizeof(TypeInfo*) * capacity);
    
    while (!match(p, TOKEN_GT) && !match(p, TOKEN_EOF)) {
        if (count >= capacity) {
            capacity *= 2;
            type_params = realloc(type_params, sizeof(TypeInfo*) * capacity);
        }
        
        /* Parse a type parameter */
        TypeInfo *param_type_info = NULL;
        char *param_name = NULL;
        FunctionSignature *param_signature = NULL;
        Type param_type = parse_type_with_element(p, NULL, &param_name, &param_signature, &param_type_info);
        
        if (param_type == TYPE_UNKNOWN) {
            free(param_name);
            free_function_signature(param_signature);
            free_payload_type_info(param_type_info);
            parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Failed to parse generic type parameter\n",
                    current_token(p)->line, current_token(p)->column);
            /* Cleanup */
            for (int i = 0; i < count; i++) {
                free_payload_type_info(type_params[i]);
            }
            free(type_params);
            free(type_info->generic_name);
            free(type_info);
            return NULL;
        }
        
        /* Create TypeInfo for this parameter if not already created */
        if (!param_type_info) {
            param_type_info = calloc(1, sizeof(TypeInfo));
            param_type_info->base_type = param_type;
            /* I retain nominal names and signatures in explicit constructor arguments. */
            param_type_info->generic_name = param_name;
            param_type_info->fn_sig = param_signature;
        } else {
            free(param_name);
            free_function_signature(param_signature);
        }
        
        type_params[count++] = param_type_info;
        
        /* Optional comma between parameters */
        if (match(p, TOKEN_COMMA)) {
            advance(p);
        }
    }
    
    if (!expect(p, TOKEN_GT, "Expected '>' after generic type parameters")) {
        /* Cleanup */
        for (int i = 0; i < count; i++) {
            free_payload_type_info(type_params[i]);
        }
        free(type_params);
        free(type_info->generic_name);
        free(type_info);
        return NULL;
    }
    
    type_info->type_params = type_params;
    type_info->type_param_count = count;
    
    return type_info;
}

static ASTNode *parse_primary(Stage1Parser *p);

/* I share perform syntax between expression and statement positions. */
static ASTNode *parse_perform(Stage1Parser *p, bool allow_bare_argument) {
    Token *start = current_token(p);
    ASTNode *node = create_node(AST_EFFECT_OP, start->line, start->column);
    advance(p);
    if (!match(p, TOKEN_IDENTIFIER)) goto malformed;
    node->as.effect_op.effect_name = strdup(current_token(p)->value);
    advance(p);
    if (!expect(p, TOKEN_DOT, "I require '.' after the performed effect name.")) goto failed;
    if (!match(p, TOKEN_IDENTIFIER)) goto malformed;
    node->as.effect_op.op_name = strdup(current_token(p)->value);
    advance(p);
    while (match(p, TOKEN_DOT)) {
        size_t length = strlen(node->as.effect_op.effect_name) + strlen(node->as.effect_op.op_name) + 2;
        char *qualified = malloc(length);
        if (!qualified) goto failed;
        snprintf(qualified, length, "%s.%s", node->as.effect_op.effect_name, node->as.effect_op.op_name);
        free(node->as.effect_op.effect_name);
        node->as.effect_op.effect_name = qualified;
        advance(p);
        if (!match(p, TOKEN_IDENTIFIER)) goto malformed;
        free(node->as.effect_op.op_name);
        node->as.effect_op.op_name = strdup(current_token(p)->value);
        advance(p);
    }
    bool parenthesized = match(p, TOKEN_LPAREN);
    if (!parenthesized && !allow_bare_argument) return node;
    if (parenthesized) advance(p);
    int capacity = 0;
    while (!match(p, TOKEN_RPAREN) && !match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
        if (node->as.effect_op.arg_count == capacity) {
            if (capacity > INT_MAX / 2) goto failed;
            int next = capacity ? capacity * 2 : 4;
            ASTNode **args = realloc(node->as.effect_op.args, sizeof(*args) * (size_t)next);
            if (!args) goto failed;
            node->as.effect_op.args = args;
            capacity = next;
        }
        ASTNode *arg = parenthesized ? parse_expression(p) : parse_primary(p);
        if (!arg) goto failed;
        node->as.effect_op.args[node->as.effect_op.arg_count++] = arg;
        if (!parenthesized) break;
        if (match(p, TOKEN_COMMA)) advance(p);
    }
    if (parenthesized && !expect(p, TOKEN_RPAREN, "I require ')' after perform arguments.")) goto failed;
    return node;
malformed:
    parser_error(p, node->line, node->column, "I require an effect and operation name after perform.\n");
failed:
    free_ast(node);
    return NULL;
}

/* Parse primary expression */
static ASTNode *parse_primary(Stage1Parser *p) {
    Token *tok = current_token(p);
    if (!tok) {
        parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token)\n");
        return NULL;
    }
    ASTNode *node;

    switch (tok->token_type) {
        case TOKEN_AMPERSAND: {
            int mode = 1;
            advance(p);
            if (match(p, TOKEN_MUT)) { mode = 2; advance(p); }
            ASTNode *place = parse_primary(p);
            if (!place) return NULL;
            while (match(p, TOKEN_DOT)) {
                Token *dot = current_token(p);
                advance(p);
                Token *field = current_token(p);
                if (!field || field->token_type != TOKEN_IDENTIFIER) {
                    parser_error(p, dot->line, dot->column, "I require a named record field in a borrowed place\n");
                    free_ast(place);
                    return NULL;
                }
                ASTNode *projection = create_node(AST_FIELD_ACCESS, dot->line, dot->column);
                projection->as.field_access.object = place;
                projection->as.field_access.field_name = strdup(field->value);
                advance(p);
                place = projection;
            }
            ASTNode *borrow = create_node(AST_CALL, tok->line, tok->column);
            borrow->as.call.name = strdup("<borrow>");
            borrow->as.call.borrow_mode = mode;
            borrow->as.call.arg_count = 1;
            borrow->as.call.args = malloc(sizeof(ASTNode *));
            if (!borrow->as.call.args) abort();
            borrow->as.call.args[0] = place;
            return borrow;
        }
        case TOKEN_NOT: {
            /* Unary not: not expr */
            int line = tok->line;
            int column = tok->column;
            advance(p);  /* consume 'not' */
            ASTNode *operand = parse_primary(p);
            if (!operand) return NULL;
            ASTNode *not_node = create_node(AST_PREFIX_OP, line, column);
            not_node->as.prefix_op.op = TOKEN_NOT;
            not_node->as.prefix_op.args = malloc(sizeof(ASTNode*));
            not_node->as.prefix_op.args[0] = operand;
            not_node->as.prefix_op.arg_count = 1;
            return not_node;
        }

        case TOKEN_MINUS: {
            /* Unary minus: -expr */
            int line = tok->line;
            int column = tok->column;
            advance(p);  /* consume '-' */
            Token *operand_token = current_token(p);
            if (operand_token && operand_token->token_type == TOKEN_NUMBER &&
                strcmp(operand_token->value, "9223372036854775808") == 0) {
                node = create_node(AST_NUMBER, line, column);
                node->as.number = INT64_MIN;
                advance(p);
                return node;
            }
            ASTNode *operand = parse_primary(p);
            if (!operand) return NULL;
            ASTNode *neg_node = create_node(AST_PREFIX_OP, line, column);
            neg_node->as.prefix_op.op = TOKEN_MINUS;
            neg_node->as.prefix_op.args = malloc(sizeof(ASTNode*));
            neg_node->as.prefix_op.args[0] = operand;
            neg_node->as.prefix_op.arg_count = 1;
            return neg_node;
        }

        case TOKEN_NUMBER:
            node = create_node(AST_NUMBER, tok->line, tok->column);
            node->as.number = atoll(tok->value);
            advance(p);
            return node;

        case TOKEN_FLOAT:
            node = create_node(AST_FLOAT, tok->line, tok->column);
            node->as.float_val = atof(tok->value);
            advance(p);
            return node;

        case TOKEN_STRING:
            node = create_node(AST_STRING, tok->line, tok->column);
            node->as.string_val = strdup(tok->value);
            advance(p);
            return node;

        case TOKEN_TRUE:
            node = create_node(AST_BOOL, tok->line, tok->column);
            node->as.bool_val = true;
            advance(p);
            return node;

        case TOKEN_FALSE:
            node = create_node(AST_BOOL, tok->line, tok->column);
            node->as.bool_val = false;
            advance(p);
            return node;

        case TOKEN_LBRACKET: {
            /* Array literal: [1, 2, 3] */
            int line = tok->line;
            int column = tok->column;
            advance(p);  /* consume '[' */
            
            int capacity = 4;
            int count = 0;
            ASTNode **elements = malloc(sizeof(ASTNode*) * capacity);
            
            /* Parse array elements */
            while (!match(p, TOKEN_RBRACKET) && !match(p, TOKEN_EOF)) {
                if (count >= capacity) {
                    capacity *= 2;
                    elements = realloc(elements, sizeof(ASTNode*) * capacity);
                }
                elements[count++] = parse_expression(p);
                
                /* Check for comma or end of array */
                if (match(p, TOKEN_COMMA)) {
                    advance(p);
                } else if (!match(p, TOKEN_RBRACKET)) {
                    parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected ',' or ']' in array literal\n",
                            current_token(p)->line, current_token(p)->column);
                    free(elements);
                    return NULL;
                }
            }
            
            if (!expect(p, TOKEN_RBRACKET, "Expected ']' at end of array literal")) {
                free(elements);
                return NULL;
            }
            
            node = create_node(AST_ARRAY_LITERAL, line, column);
            node->as.array_literal.elements = elements;
            node->as.array_literal.element_count = count;
            node->as.array_literal.element_type = TYPE_UNKNOWN;  /* Will be inferred by type checker */
            return node;
        }

        case TOKEN_FN: {
            /* Lambda expression: fn(params) -> return_type { body } */
            int lam_line = tok->line;
            int lam_col  = tok->column;

            /* Next token must be '(' for anonymous lambda */
            Token *after_fn = peek_token(p, 1);
            if (!after_fn || after_fn->token_type != TOKEN_LPAREN) {
                parser_error(p, lam_line, lam_col,
                    "Error at line %d, column %d: Expected '(' for lambda expression (use 'fn name(...)' for named functions)\n",
                    lam_line, lam_col);
                return NULL;
            }

            advance(p);  /* consume 'fn' */

            /* Generate unique name from source position */
            char lambda_name[64];
            snprintf(lambda_name, sizeof(lambda_name), "__lambda_%d_%d", lam_line, lam_col);

            /* Parse parameters: ( params ) */
            if (!expect(p, TOKEN_LPAREN, "Expected '(' for lambda parameters")) return NULL;
            Parameter *lam_params = NULL;
            int lam_param_count = 0;
            if (!parse_parameters(p, &lam_params, &lam_param_count)) return NULL;
            if (!expect(p, TOKEN_RPAREN, "Expected ')' after lambda parameters")) {
                free(lam_params);
                return NULL;
            }

            /* Parse return type: -> type */
            if (!expect(p, TOKEN_ARROW, "Expected '->' after lambda parameters")) {
                free(lam_params);
                return NULL;
            }
            char *lam_ret_struct = NULL;
            FunctionSignature *lam_ret_fn_sig = NULL;
            TypeInfo *lam_ret_type_info = NULL;
            Type lam_ret_elem = TYPE_UNKNOWN;
            Type lam_ret_type = parse_type_with_element(p, &lam_ret_elem, &lam_ret_struct,
                                                         &lam_ret_fn_sig, &lam_ret_type_info);

            /* Parse body: { stmts } */
            ASTNode *lam_body = parse_block(p);
            if (!lam_body) {
                free(lam_params);
                if (lam_ret_struct) free(lam_ret_struct);
                return NULL;
            }

            /* Build AST_FUNCTION node */
            ASTNode *lam_node = create_node(AST_FUNCTION, lam_line, lam_col);
            lam_node->as.function.name                  = strdup(lambda_name);
            lam_node->as.function.params                = lam_params;
            lam_node->as.function.param_count           = lam_param_count;
            lam_node->as.function.return_type           = lam_ret_type;
            lam_node->as.function.return_element_type   = lam_ret_elem;
            lam_node->as.function.return_struct_type_name = lam_ret_struct;
            lam_node->as.function.return_fn_sig         = lam_ret_fn_sig;
            lam_node->as.function.return_type_info      = lam_ret_type_info;
            lam_node->as.function.body                  = lam_body;
            lam_node->as.function.is_extern             = false;
            lam_node->as.function.is_anonymous          = true;
            lam_node->as.function.is_pub                = false;

            /* Hoist to program level (appended after full parse) */
            add_lambda_function(p, lam_node);

            /* Return identifier expression that names the lambda */
            ASTNode *id_node = create_node(AST_IDENTIFIER, lam_line, lam_col);
            id_node->as.identifier = strdup(lambda_name);
            id_node->lambda_definition = lam_node;
            return id_node;
        }

        case TOKEN_AWAIT: {
            /* await expression: await <expr> */
            int await_line = tok->line;
            int await_col  = tok->column;
            advance(p);  /* consume 'await' */
            ASTNode *inner = parse_primary(p);
            if (!inner) return NULL;
            ASTNode *await_node = create_node(AST_AWAIT, await_line, await_col);
            await_node->as.await_expr.expr = inner;
            return await_node;
        }

        case TOKEN_UNSAFE: {
            /* Unsafe block as expression: unsafe { expr } */
            int line = tok->line;
            int column = tok->column;
            advance(p);  /* consume 'unsafe' */

            /* Expect opening brace */
            if (!expect(p, TOKEN_LBRACE, "Expected '{' after 'unsafe'")) {
                return NULL;
            }

            /* Parse statements in the unsafe block */
            int capacity = 8;
            int count = 0;
            ASTNode **statements = malloc(sizeof(ASTNode*) * capacity);

            while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
                if (count >= capacity) {
                    capacity *= 2;
                    statements = realloc(statements, sizeof(ASTNode*) * capacity);
                }

                if (parse_record_bindings(p, &statements, &count, &capacity)) continue;
                ASTNode *stmt = parse_statement(p);
                if (stmt) {
                    statements[count++] = stmt;
                } else {
                    /* Parsing failed - advance to avoid infinite loop */
                    advance(p);
                }
            }

            Token *scope_end = current_token(p);
            if (!expect(p, TOKEN_RBRACE, "Expected '}' after unsafe block")) {
                free(statements);
                return NULL;
            }

            node = create_node(AST_UNSAFE_BLOCK, line, column);
            node->scope_end_line = scope_end->line;
            node->scope_end_column = scope_end->column;
            node->as.unsafe_block.statements = statements;
            node->as.unsafe_block.count = count;
            return node;
        }

        case TOKEN_LBRACE: {
            /* Check if this is an anonymous struct literal: { field: value, ... } */
            /* We need to distinguish from code blocks */
            /* Look ahead to see if pattern looks like { identifier : expression, ... } */
            Token *first_tok = peek_token(p, 1);
            Token *second_tok = peek_token(p, 2);
            
            /* Heuristic: if we see IDENTIFIER followed by COLON, it's likely a struct literal.
             * Also detect {..base, ...} spread syntax. */
            bool looks_like_spread = first_tok && second_tok &&
                first_tok->token_type == TOKEN_DOT &&
                second_tok->token_type == TOKEN_DOT;
            /* I am in an expression here; statement blocks have their own parser. */
            bool looks_like_empty_record = first_tok && first_tok->token_type == TOKEN_RBRACE;
            bool looks_like_struct_literal = looks_like_empty_record || looks_like_spread ||
                (first_tok && second_tok && first_tok->token_type == TOKEN_IDENTIFIER &&
                 second_tok->token_type == TOKEN_COLON);
            
            if (looks_like_struct_literal) {
                /* Parse anonymous struct literal, possibly with spread: {..base, field: val} */
                int line = tok->line;
                int column = tok->column;
                advance(p);  /* consume '{' */

                /* Detect and consume spread prefix: ..identifier */
                ASTNode *spread_src = NULL;
                if (looks_like_spread) {
                    advance(p);  /* consume first '.' */
                    advance(p);  /* consume second '.' */
                    spread_src = parse_expression(p);
                    if (match(p, TOKEN_COMMA)) advance(p);
                }

                int capacity = 4;
                int count = 0;
                char **field_names = malloc(sizeof(char*) * capacity);
                ASTNode **field_values = malloc(sizeof(ASTNode*) * capacity);

                while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
                    if (count >= capacity) {
                        capacity *= 2;
                        field_names = realloc(field_names, sizeof(char*) * capacity);
                        field_values = realloc(field_values, sizeof(ASTNode*) * capacity);
                    }

                    /* Parse field name */
                    if (!match(p, TOKEN_IDENTIFIER)) {
                        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected field name in anonymous struct literal\n",
                                current_token(p)->line, current_token(p)->column);
                        break;
                    }
                    field_names[count] = strdup(current_token(p)->value);
                    advance(p);

                    /* Expect ':' */
                    if (!expect(p, TOKEN_COLON, "Expected ':' after field name in struct literal")) {
                        free(field_names[count]);
                        break;
                    }

                    /* Parse field value */
                    field_values[count] = parse_expression(p);
                    if (!field_values[count]) {
                        free(field_names[count]);
                        break;
                    }
                    count++;

                    /* Check for comma (optional before '}') */
                    if (match(p, TOKEN_COMMA)) {
                        advance(p);
                    }
                }

                if (!expect(p, TOKEN_RBRACE, "Expected '}' after struct literal fields")) {
                    for (int i = 0; i < count; i++) {
                        free(field_names[i]);
                        free_ast(field_values[i]);
                    }
                    free(field_names);
                    free(field_values);
                    free_ast(spread_src);
                    return NULL;
                }

                node = create_node(AST_STRUCT_LITERAL, line, column);
                node->as.struct_literal.struct_name = NULL;  /* Anonymous - will be inferred by typechecker */
                node->as.struct_literal.field_names = field_names;
                node->as.struct_literal.field_values = field_values;
                node->as.struct_literal.field_count = count;
                node->as.struct_literal.spread_source = spread_src;
                return node;
            }
            
            /* Otherwise, this is an unexpected '{' in expression context */
            Token *current_tok = current_token(p);
            if (!current_tok) {
                parser_error(p, 0, 0, "Error: Unexpected LBRACE in NULL token state\n");
                return NULL;
            }
            const char *type_name = token_type_name(current_tok->token_type);
            parser_error(p, current_tok->line, current_tok->column, "Error at line %d, column %d: Unexpected token in expression: %s (type=%d)\n",
                    current_tok->line, current_tok->column, 
                    type_name ? type_name : "UNKNOWN", 
                    current_tok->token_type);
            return NULL;
        }

        case TOKEN_IDENTIFIER:
        case TOKEN_SET: {
            /* Handle `perform Effect.op arg` as a contextual keyword */
            if (tok->value && strcmp(tok->value, "perform") == 0) {
                return parse_perform(p, true);
            }

            /* I recognize the complete owner/type/variant path before fields. */
            int name_end = 0;
            while (peek_token(p, name_end + 1) && peek_token(p, name_end + 2) &&
                   peek_token(p, name_end + 1)->token_type == TOKEN_DOT &&
                   peek_token(p, name_end + 2)->token_type == TOKEN_IDENTIFIER)
                name_end += 2;
            Token *last_name = peek_token(p, name_end);
            Token *brace = peek_token(p, name_end + 1);
            Token *after_brace = peek_token(p, name_end + 2);
            bool looks_like_struct = last_name && last_name->value &&
                last_name->value[0] >= 'A' && last_name->value[0] <= 'Z';
            bool looks_like_code_block = after_brace && (
                after_brace->token_type == TOKEN_IF || after_brace->token_type == TOKEN_RETURN ||
                after_brace->token_type == TOKEN_LET || after_brace->token_type == TOKEN_WHILE ||
                after_brace->token_type == TOKEN_FOR);
            bool has_lbrace = brace && brace->token_type == TOKEN_LBRACE;

            /* Dotted uppercase literals are parsed as struct literals first.
             * The typechecker resolves `Union.Variant { ... }` by checking
             * whether the prefix names a known union; otherwise it can still
             * resolve `Module.Struct { ... }` through module namespaces.
             */
            bool is_union_construct = false;

            if (has_lbrace && looks_like_struct && !looks_like_code_block && !is_union_construct) {
                /* Parse struct literal */
                int line = tok->line;
                int column = tok->column;
                char *struct_name = strdup(tok->value);
                advance(p);  /* consume struct name */
                
                while (match(p, TOKEN_DOT)) {
                    advance(p);
                    Token *part = current_token(p);
                    size_t size = strlen(struct_name) + strlen(part->value) + 2;
                    char *qualified = malloc(size);
                    if (!qualified) { free(struct_name); return NULL; }
                    snprintf(qualified, size, "%s.%s", struct_name, part->value);
                    free(struct_name); struct_name = qualified;
                    advance(p);
                }

                advance(p);  /* consume '{' */
                
                int capacity = 4;
                int count = 0;
                char **field_names = malloc(sizeof(char*) * capacity);
                ASTNode **field_values = malloc(sizeof(ASTNode*) * capacity);
                
                while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
                    if (count >= capacity) {
                        capacity *= 2;
                        field_names = realloc(field_names, sizeof(char*) * capacity);
                        field_values = realloc(field_values, sizeof(ASTNode*) * capacity);
                    }
                    
                    /* Parse field name */
                    if (!match(p, TOKEN_IDENTIFIER)) {
                        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected field name in struct literal\n",
                                current_token(p)->line, current_token(p)->column);
                        break;
                    }
                    field_names[count] = strdup(current_token(p)->value);
                    advance(p);
                    
                    /* Expect colon */
                    if (!expect(p, TOKEN_COLON, "Expected ':' after field name")) {
                        break;
                    }
                    
                    /* Parse field value */
                    field_values[count] = parse_expression(p);
                    count++;
                    
                    /* Optional comma */
                    if (match(p, TOKEN_COMMA)) {
                        advance(p);
                    }
                }
                
                if (!expect(p, TOKEN_RBRACE, "Expected '}' at end of struct literal")) {
                    free(struct_name);
                    for (int i = 0; i < count; i++) {
                        free(field_names[i]);
                        free_ast(field_values[i]);
                    }
                    free(field_names);
                    free(field_values);
                    return NULL;
                }
                
                node = create_node(AST_STRUCT_LITERAL, line, column);
                node->as.struct_literal.struct_name = struct_name;
                node->as.struct_literal.field_names = field_names;
                node->as.struct_literal.field_values = field_values;
                node->as.struct_literal.field_count = count;
                return node;
            } else {
                /* Check for qualified name: module::symbol or std::io::read_file */
                int line = tok->line;
                int column = tok->column;
                
                /* Collect all name parts separated by :: */
                int capacity = 4;
                int count = 0;
                char **name_parts = malloc(sizeof(char*) * capacity);
                
                name_parts[count++] = strdup(tok->value);
                advance(p);
                
                /* Check for :: */
                while (match(p, TOKEN_DOUBLE_COLON)) {
                    advance(p);  /* consume :: */
                    
                    if (!(match(p, TOKEN_IDENTIFIER) || match(p, TOKEN_SET))) {
                        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected identifier after '::'\n",
                                current_token(p)->line, current_token(p)->column);
                        for (int i = 0; i < count; i++) {
                            free(name_parts[i]);
                        }
                        free(name_parts);
                        return NULL;
                    }
                    
                    if (count >= capacity) {
                        capacity *= 2;
                        name_parts = realloc(name_parts, sizeof(char*) * capacity);
                    }
                    name_parts[count++] = strdup(current_token(p)->value);
                    advance(p);
                }
                
                if (count == 1) {
                    /* Simple identifier - check for generic type args: Type<T, E> */
                    /* This is needed for generic union construction: Result<int, string>.Ok { ... } */
                    TypeInfo *generic_type_info = NULL;
                    
                    /* Check if followed by '<' for generic type instantiation.
                     * Only try this for uppercase identifiers (type names) to avoid
                     * ambiguity with infix '<' operator on variables. */
                    int qualified_end = 0;
                    while (peek_token(p, qualified_end) && peek_token(p, qualified_end + 1) &&
                           peek_token(p, qualified_end)->token_type == TOKEN_DOT &&
                           peek_token(p, qualified_end + 1)->token_type == TOKEN_IDENTIFIER)
                        qualified_end += 2;
                    Token *last_part = qualified_end ? peek_token(p, qualified_end - 1) : NULL;
                    if (last_part && last_part->value[0] >= 'A' && last_part->value[0] <= 'Z' &&
                        peek_token(p, qualified_end) && peek_token(p, qualified_end)->token_type == TOKEN_LT) {
                        while (match(p, TOKEN_DOT)) {
                            advance(p);
                            Token *part = current_token(p);
                            size_t size = strlen(name_parts[0]) + strlen(part->value) + 2;
                            char *qualified = malloc(size);
                            if (!qualified) { free(name_parts[0]); free(name_parts); return NULL; }
                            snprintf(qualified, size, "%s.%s", name_parts[0], part->value);
                            free(name_parts[0]); name_parts[0] = qualified;
                            advance(p);
                        }
                    }
                    const char *type_start = strrchr(name_parts[0], '.');
                    type_start = type_start ? type_start + 1 : name_parts[0];
                    bool looks_like_type = type_start[0] >= 'A' && type_start[0] <= 'Z';
                    if (looks_like_type && match(p, TOKEN_LT)) {
                        generic_type_info = parse_generic_type_args(p, name_parts[0]);
                        if (!generic_type_info) {
                            /* Error already reported by parse_generic_type_args */
                            free(name_parts[0]);
                            free(name_parts);
                            return NULL;
                        }
                    }
                    
                    node = create_node(AST_IDENTIFIER, line, column);
                    node->as.identifier = name_parts[0];
                    free(name_parts);
                    
                    /* If we parsed generic args, we need to pass this info to parse_postfix.
                     * We'll store it in the node temporarily. However, AST_IDENTIFIER doesn't
                     * have a field for TypeInfo. We need a different approach.
                     * 
                     * Solution: Create a new AST node type or use a wrapper.
                     * For now, let's use a different approach: store the TypeInfo in the
                     * Stage1Parser struct as temporary state, and parse_postfix will check for it.
                     */
                    
                    /* Actually, let's use a cleaner approach: if we have generic type args,
                     * we'll handle the complete union construction here if followed by .Variant.
                     * Otherwise, it's an error (generic types in expressions must be for union construction).
                     */
                    if (generic_type_info) {
                        /* Must be followed by .Variant for union construction */
                        if (!match(p, TOKEN_DOT)) {
                            parser_error(p, line, column, "Error at line %d, column %d: Generic type instantiation '%s<...>' must be followed by '.Variant' for union construction\n",
                                    line, column, node->as.identifier);
                            free(node->as.identifier);
                            free(node);
                            /* TODO: free generic_type_info */
                            return NULL;
                        }
                        
                        advance(p);  /* consume '.' */
                        
                        if (!match(p, TOKEN_IDENTIFIER)) {
                            parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected variant name after '.'\n",
                                    current_token(p)->line, current_token(p)->column);
                            free(node->as.identifier);
                            free(node);
                            /* TODO: free generic_type_info */
                            return NULL;
                        }
                        
                        char *variant_name = strdup(current_token(p)->value);
                        advance(p);
                        
                        /* Expect '{' for variant fields */
                        if (!expect(p, TOKEN_LBRACE, "Expected '{' after variant name")) {
                            free(node->as.identifier);
                            free(node);
                            free(variant_name);
                            /* TODO: free generic_type_info */
                            return NULL;
                        }
                        
                        /* Parse variant fields */
                        int field_capacity = 4;
                        int field_count = 0;
                        char **field_names = malloc(sizeof(char*) * field_capacity);
                        ASTNode **field_values = malloc(sizeof(ASTNode*) * field_capacity);
                        
                        while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
                            if (field_count >= field_capacity) {
                                field_capacity *= 2;
                                field_names = realloc(field_names, sizeof(char*) * field_capacity);
                                field_values = realloc(field_values, sizeof(ASTNode*) * field_capacity);
                            }
                            
                            /* Parse field name */
                            if (!match(p, TOKEN_IDENTIFIER)) {
                                parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected field name in union construction\n",
                                        current_token(p)->line, current_token(p)->column);
                                break;
                            }
                            field_names[field_count] = strdup(current_token(p)->value);
                            advance(p);
                            
                            /* Expect colon */
                            if (!expect(p, TOKEN_COLON, "Expected ':' after field name")) {
                                break;
                            }
                            
                            /* Parse field value */
                            field_values[field_count] = parse_expression(p);
                            field_count++;
                            
                            /* Optional comma */
                            if (match(p, TOKEN_COMMA)) {
                                advance(p);
                            }
                        }
                        
                        if (!expect(p, TOKEN_RBRACE, "Expected '}' after union fields")) {
                            for (int i = 0; i < field_count; i++) {
                                free(field_names[i]);
                                free_ast(field_values[i]);
                            }
                            free(field_names);
                            free(field_values);
                            free(node->as.identifier);
                            free(node);
                            free(variant_name);
                            /* TODO: free generic_type_info */
                            return NULL;
                        }
                        
                        /* Create union construction node */
                        char *union_name = node->as.identifier;
                        free(node);  /* Free the temporary identifier node */
                        
                        node = create_node(AST_UNION_CONSTRUCT, line, column);
                        node->as.union_construct.union_name = union_name;
                        node->as.union_construct.variant_name = variant_name;
                        node->as.union_construct.field_names = field_names;
                        node->as.union_construct.field_values = field_values;
                        node->as.union_construct.field_count = field_count;
                        node->as.union_construct.type_info = generic_type_info;
                        
                        return node;
                    }
                } else {
                    /* Qualified name */
                    node = create_node(AST_QUALIFIED_NAME, line, column);
                    node->as.qualified_name.name_parts = name_parts;
                    node->as.qualified_name.part_count = count;
                }
                return node;
            }
        }

        case TOKEN_LPAREN: {
            /* Could be:
             * 1. Prefix operation: (+ a b), (func arg1 arg2)
             * 2. Tuple literal: (value, value, ...)
             * 3. Parenthesized expression: (expr)
             * 
             * Strategy: Peek ahead to distinguish. If next token is an operator or looks like
             * a function call pattern, parse as prefix op. Otherwise, parse first element
             * and check for comma to distinguish tuple vs parenthesized expr.
             */
            int line = tok->line;
            int column = tok->column;
            
            /* Peek at next token after '(' */
            Token *next = peek_token(p, 1);
            if (!next) {
                parser_error(p, line, column, "Error at line %d, column %d: Unexpected end of input after '('\n",
                        line, column);
                return NULL;
            }
            
            /* Check for empty tuple: () */
            if (next->token_type == TOKEN_RPAREN) {
                advance(p);  /* consume '(' */
                advance(p);  /* consume ')' */
                node = create_node(AST_TUPLE_LITERAL, line, column);
                node->as.tuple_literal.elements = NULL;
                node->as.tuple_literal.element_count = 0;
                node->as.tuple_literal.element_types = NULL;
                return node;
            }
            
            /* If next token is an operator (+, -, *, /, %, ==, !=, <, >, etc.),
             * parse as prefix operation. Note: We can't reliably distinguish function calls
             * from tuple literals by looking at the first identifier, so we handle both
             * by parsing the first element and checking what follows. */
            bool is_operator = (next->token_type == TOKEN_PLUS || next->token_type == TOKEN_MINUS ||
                               next->token_type == TOKEN_STAR || next->token_type == TOKEN_SLASH ||
                               next->token_type == TOKEN_PERCENT ||
                               next->token_type == TOKEN_EQ || next->token_type == TOKEN_NE ||
                               next->token_type == TOKEN_LT || next->token_type == TOKEN_GT ||
                               next->token_type == TOKEN_LE || next->token_type == TOKEN_GE ||
                               next->token_type == TOKEN_AND || next->token_type == TOKEN_OR ||
                               next->token_type == TOKEN_NOT);
            
            if (is_operator) {
                /* Parse as prefix operation */
                return parse_prefix_op(p);
            }
            
            /* Otherwise, could be:
             * - Function call: (func arg1 arg2)
             * - Tuple literal: (value, value, ...)
             * - Parenthesized expression: (expr)
             */
            advance(p);  /* consume '(' */
            
            ASTNode *first_expr = parse_expression(p);
            if (!first_expr) {
                parser_error(p, line, column, "Error at line %d, column %d: Failed to parse expression after '('\n",
                        line, column);
                return NULL;
            }
            
            /* Check what follows the first expression */
            if (match(p, TOKEN_COMMA)) {
                /* It's a tuple literal: (expr, expr, ...) */
                int capacity = 4;
                int count = 1;
                ASTNode **elements = malloc(sizeof(ASTNode*) * capacity);
                elements[0] = first_expr;
                
                /* Parse remaining elements */
                while (match(p, TOKEN_COMMA)) {
                    advance(p);  /* consume ',' */
                    
                    /* Allow trailing comma before ) */
                    if (match(p, TOKEN_RPAREN)) {
                        break;
                    }
                    
                    if (count >= capacity) {
                        capacity *= 2;
                        elements = realloc(elements, sizeof(ASTNode*) * capacity);
                    }
                    
                    elements[count] = parse_expression(p);
                    if (!elements[count]) {
                        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Failed to parse tuple element\n",
                                current_token(p)->line, current_token(p)->column);
                        for (int i = 0; i < count; i++) {
                            free_ast(elements[i]);
                        }
                        free(elements);
                        return NULL;
                    }
                    count++;
                }
                
                if (!expect(p, TOKEN_RPAREN, "Expected ')' at end of tuple literal")) {
                    for (int i = 0; i < count; i++) {
                        free_ast(elements[i]);
                    }
                    free(elements);
                    return NULL;
                }
                
                node = create_node(AST_TUPLE_LITERAL, line, column);
                node->as.tuple_literal.elements = elements;
                node->as.tuple_literal.element_count = count;
                node->as.tuple_literal.element_types = NULL;  /* Filled by type checker */
                return node;
            } else if (match(p, TOKEN_RPAREN)) {
                /* Could be:
                 * 1. Function call with zero arguments: (funcname)
                 * 2. Parenthesized expression: (expr)
                 * 
                 * If first_expr is an identifier, treat it as a function call with zero arguments.
                 * This ensures (main) calls main() instead of returning the function value.
                 */
                if (first_expr->type == AST_IDENTIFIER && first_expr->lambda_definition) {
                    /* I preserve the anonymous declaration on its callee expression. */
                    advance(p);
                    ASTNode *call = create_node(AST_CALL, line, column);
                    call->as.call.func_expr = first_expr;
                    return call;
                } else if (first_expr->type == AST_IDENTIFIER) {
                    /* Treat as function call with zero arguments */
                    advance(p);  /* consume ')' */
                    
                    ASTNode *node = create_node(AST_CALL, line, column);
                    node->as.call.name = first_expr->as.identifier;  /* Steal the string */
                    node->as.call.func_expr = NULL;
                    node->as.call.args = NULL;  /* Zero arguments */
                    node->as.call.arg_count = 0;
                    node->as.call.return_struct_type_name = NULL;  /* Will be set by type checker if needed */
                    
                    /* Free the identifier node shell (but not the string, we stole it) */
                    free(first_expr);
                    return node;
                } else if (first_expr->type == AST_FIELD_ACCESS) {
                    /* Module.function call with zero arguments - use AST_MODULE_QUALIFIED_CALL */
                    char *module = NULL;
                    int path = qualified_call_path(first_expr->as.field_access.object, &module);
                    if (path < 0) {
                        parser_error(p, line, column, "I cannot allocate a qualified call path\n");
                        free_ast(first_expr);
                        return NULL;
                    }
                    if (path > 0) {
                        char *field = first_expr->as.field_access.field_name;
                        
                        advance(p);  /* consume ')' */
                        
                        ASTNode *node = create_node(AST_MODULE_QUALIFIED_CALL, line, column);
                        node->as.module_qualified_call.module_alias = module;
                        node->as.module_qualified_call.function_name = strdup(field);
                        node->as.module_qualified_call.args = NULL;
                        node->as.module_qualified_call.arg_count = 0;
                        node->as.module_qualified_call.return_struct_type_name = NULL;
                        node->as.module_qualified_call.checked_signature = NULL;
                        
                        /* Free the field_access node */
                        free_ast(first_expr);
                        return node;
                    } else {
                        /* Parenthesized expression: (expr) */
                        advance(p);  /* consume ')' */
                        return first_expr;
                    }
                } else {
                    /* Parenthesized expression: (expr) */
                    advance(p);  /* consume ')' */
                    return first_expr;
                }
            } else {
                /* It's a function call: (func arg1 arg2 ...) */
                /* First expression could be:
                 * 1. Identifier: (func arg1 arg2) - regular function call
                 * 2. Function call: ((func_call) arg1 arg2) - function returning function
                 */
                char *func_name = NULL;
                ASTNode *func_expr = NULL;
                
                bool is_module_qualified = false;
                char *module_alias = NULL;
                char *qualified_func_name = NULL;
                
                if (first_expr->type == AST_IDENTIFIER && first_expr->lambda_definition) {
                    func_expr = first_expr;
                } else if (first_expr->type == AST_IDENTIFIER) {
                    /* Regular function call */
                    func_name = first_expr->as.identifier;
                } else if (first_expr->type == AST_FIELD_ACCESS) {
                    /* Module.function call - use AST_MODULE_QUALIFIED_CALL */
                    int path = qualified_call_path(first_expr->as.field_access.object, &module_alias);
                    if (path > 0) {
                        char *field = first_expr->as.field_access.field_name;
                        
                        /* Mark as module-qualified for later processing */
                        is_module_qualified = true;
                        qualified_func_name = strdup(field);
                        
                        /* Free the field_access node */
                        free_ast(first_expr);
                        first_expr = NULL;
                    } else {
                        parser_error(p, line, column, "%s\n", path < 0 ?
                                "I cannot allocate a qualified call path" :
                                "I require a named qualified call path");
                        free_ast(first_expr);
                        return NULL;
                    }
                } else if (first_expr->type == AST_CALL) {
                    /* Function call returning function: ((func_call) arg1 arg2) */
                    func_expr = first_expr;
                } else {
                    parser_error(p, line, column, "Error at line %d, column %d: Function call requires identifier or function call as first element\n",
                            line, column);
                    free_ast(first_expr);
                    return NULL;
                }
                
                /* Parse arguments */
                int capacity = 4;
                int count = 0;
                ASTNode **args = malloc(sizeof(ASTNode*) * capacity);
                
                while (!match(p, TOKEN_RPAREN) && !match(p, TOKEN_EOF)) {
                    if (count >= capacity) {
                        capacity *= 2;
                        args = realloc(args, sizeof(ASTNode*) * capacity);
                    }
                    
                    args[count] = parse_expression(p);
                    if (!args[count]) {
                        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Failed to parse function argument\n",
                                current_token(p)->line, current_token(p)->column);
                        for (int i = 0; i < count; i++) {
                            free_ast(args[i]);
                        }
                        free(args);
                        if (func_name) free(func_name);
                        if (func_expr) free_ast(func_expr);
                        if (module_alias) free(module_alias);
                        if (qualified_func_name) free(qualified_func_name);
                        if (first_expr && first_expr->type == AST_IDENTIFIER) {
                            free(first_expr);  /* Don't use free_ast - we already extracted the identifier */
                        }
                        return NULL;
                    }
                    count++;
                }
                
                if (!expect(p, TOKEN_RPAREN, "Expected ')' at end of function call")) {
                    for (int i = 0; i < count; i++) {
                        free_ast(args[i]);
                    }
                    free(args);
                    if (func_name) free(func_name);
                    if (func_expr) free_ast(func_expr);
                    if (module_alias) free(module_alias);
                    if (qualified_func_name) free(qualified_func_name);
                    if (first_expr && first_expr->type == AST_IDENTIFIER) {
                        free(first_expr);
                    }
                    return NULL;
                }
                
                /* Create function call node */
                if (is_module_qualified) {
                    /* Create module-qualified call node */
                    node = create_node(AST_MODULE_QUALIFIED_CALL, line, column);
                    node->as.module_qualified_call.module_alias = module_alias;
                    node->as.module_qualified_call.function_name = qualified_func_name;
                    node->as.module_qualified_call.args = args;
                    node->as.module_qualified_call.arg_count = count;
                    node->as.module_qualified_call.return_struct_type_name = NULL;
                    node->as.module_qualified_call.checked_signature = NULL;
                } else {
                    /* Create regular call node */
                    node = create_node(AST_CALL, line, column);
                    if (func_name) {
                        node->as.call.name = func_name;
                        node->as.call.func_expr = NULL;
                        /* Free the first_expr struct but keep the identifier */
                        free(first_expr);  /* Don't use free_ast - we're using the identifier */
                    } else {
                        node->as.call.name = NULL;
                        node->as.call.func_expr = func_expr;
                        /* func_expr is already first_expr, don't free it again */
                    }
                    node->as.call.args = args;
                    node->as.call.arg_count = count;
                    node->as.call.return_struct_type_name = NULL;  /* Will be set by type checker if needed */
                }
                
                return node;
            }
        }

        default: {
            /* Re-read token to ensure it's still valid (might have been corrupted during recursion) */
            Token *current_tok = current_token(p);
            if (!current_tok) {
                parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) in parse_primary default case\n");
                return NULL;
            }
            /* Safety check: validate token values are reasonable */
            if (current_tok->line < 0 || current_tok->line > 1000000 || 
                current_tok->column < 0 || current_tok->column > 1000000) {
                parser_error(p, current_tok->line, current_tok->column, "Error: Invalid token state in parse_primary (possible memory corruption at line %d, column %d)\n",
                        current_tok->line, current_tok->column);
                return NULL;
            }
            const char *type_name = token_type_name(current_tok->token_type);
            
            /* Debug: Special handling for ELSE token to understand flow */
            if (type_name && strcmp(type_name, "ELSE") == 0) {
                // fprintf(stderr, "DEBUG: parse_primary encountered token that names as ELSE (type=%d, TOKEN_ELSE=%d) at line %d, column %d\n",
                //         current_tok->token_type, TOKEN_ELSE, current_tok->line, current_tok->column);
                // fprintf(stderr, "DEBUG: Token value: '%s'\n", current_tok->value ? current_tok->value : "(null)");
                // fprintf(stderr, "DEBUG: This means parse_expression was called, which called parse_primary\n");
                // fprintf(stderr, "DEBUG: ELSE should never reach parse_primary - it should be handled in parse_if_expression\n");
            }
            
            parser_error(p, current_tok->line, current_tok->column, "Error at line %d, column %d: Unexpected token in expression: %s (type=%d)\n",
                    current_tok->line, current_tok->column, type_name ? type_name : "UNKNOWN", current_tok->token_type);
            return NULL;
        }
    }
}

/* Parse if expression */
/* Parse cond expression: (cond (pred1 val1) (pred2 val2) ... (else valN)) */
static ASTNode *parse_cond_expression(Stage1Parser *p) {
    Token *tok = current_token(p);
    if (!tok) {
        parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) in parse_cond_expression\n");
        return NULL;
    }
    int line = tok->line;
    int column = tok->column;
    
    if (!expect(p, TOKEN_COND, "Expected 'cond'")) {
        return NULL;
    }
    
    /* Allocate arrays for conditions and values (start with capacity for 8 clauses) */
    int capacity = 8;
    ASTNode **conditions = (ASTNode **)malloc(capacity * sizeof(ASTNode *));
    ASTNode **values = (ASTNode **)malloc(capacity * sizeof(ASTNode *));
    int clause_count = 0;
    
    /* Parse clauses until we hit '(else' */
    while (true) {
        Token *current = current_token(p);
        if (!current) {
            parser_error(p, 0, 0, "Error: Unexpected end of input in cond expression\n");
            free(conditions);
            free(values);
            return NULL;
        }
        
        /* Expect opening paren for clause */
        if (!expect(p, TOKEN_LPAREN, "Expected '(' for cond clause or else clause")) {
            free(conditions);
            free(values);
            return NULL;
        }
        
        /* Check if this is the else clause */
        Token *next = current_token(p);
        if (next && next->token_type == TOKEN_ELSE) {
            /* This is the else clause - consume 'else' and break */
            advance(p);  /* consume 'else' */
            break;
        }
        
        /* Parse condition */
        ASTNode *condition = parse_expression(p);
        if (!condition) {
            parser_error(p, 0, 0, "Error: Failed to parse condition in cond clause at line %d\n", line);
            free(conditions);
            free(values);
            return NULL;
        }
        
        /* Parse value */
        ASTNode *value = parse_expression(p);
        if (!value) {
            parser_error(p, 0, 0, "Error: Failed to parse value in cond clause at line %d\n", line);
            free(conditions);
            free(values);
            return NULL;
        }
        
        /* Expect closing paren */
        if (!expect(p, TOKEN_RPAREN, "Expected ')' after cond clause")) {
            free(conditions);
            free(values);
            return NULL;
        }
        
        /* Grow arrays if needed */
        if (clause_count >= capacity) {
            capacity *= 2;
            conditions = (ASTNode **)realloc(conditions, capacity * sizeof(ASTNode *));
            values = (ASTNode **)realloc(values, capacity * sizeof(ASTNode *));
        }
        
        /* Store clause */
        conditions[clause_count] = condition;
        values[clause_count] = value;
        clause_count++;
    }
    
    /* Parse else value (we've already consumed 'else') */
    ASTNode *else_value = parse_expression(p);
    if (!else_value) {
        parser_error(p, 0, 0, "Error: Failed to parse else value in cond expression at line %d\n", line);
        free(conditions);
        free(values);
        return NULL;
    }
    
    /* Expect closing paren for else clause */
    if (!expect(p, TOKEN_RPAREN, "Expected ')' after else clause")) {
        free(conditions);
        free(values);
        return NULL;
    }
    
    /* Create AST node */
    ASTNode *node = create_node(AST_COND, line, column);
    node->as.cond_expr.conditions = conditions;
    node->as.cond_expr.values = values;
    node->as.cond_expr.clause_count = clause_count;
    node->as.cond_expr.else_value = else_value;
    
    return node;
}

static ASTNode *parse_if_expression(Stage1Parser *p) {
    Token *tok = current_token(p);
    if (!tok) {
        parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) in parse_if_expression\n");
        return NULL;
    }
    int line = tok->line;
    int column = tok->column;
    
    // static int if_depth = 0;  /* Track nesting depth for debug */
    // if_depth++;

    if (!expect(p, TOKEN_IF, "Expected 'if'")) {
        // if_depth--;
        return NULL;
    }

    ASTNode *condition = parse_expression(p);
    if (!condition) {
        // fprintf(stderr, "DEBUG [if_depth=%d]: Failed to parse condition at line %d\n", if_depth, line);
        // if_depth--;
        return NULL;
    }

    ASTNode *then_branch = parse_block(p);
    if (!then_branch) {
        // fprintf(stderr, "DEBUG [if_depth=%d]: Failed to parse then_branch at line %d\n", if_depth, line);
        /* Error recovery: if then_branch failed, try to consume ELSE and else_branch
         * to get back to a consistent state */
        if (match(p, TOKEN_ELSE)) {
            advance(p);  /* consume ELSE */
            parse_block(p);  /* consume else_branch (ignore result) */
        }
        // if_depth--;
        return NULL;
    }
    
    /* Debug: Check current token after then_branch */
    // Token *after_then = current_token(p);
    // fprintf(stderr, "DEBUG [if_depth=%d]: After then_branch, current token is %s at line %d, column %d\n",
    //         if_depth, after_then ? token_type_name(after_then->type) : "NULL",
    //         after_then ? after_then->line : 0, after_then ? after_then->column : 0);

    /* Check for optional 'else' or 'else if' clause */
    ASTNode *else_branch = NULL;
    Token *current = current_token(p);
    if (current && current->token_type == TOKEN_ELSE) {
        advance(p);  /* consume 'else' */

        /* Check for 'else if' - parse as nested if expression */
        Token *next = current_token(p);
        if (next && next->token_type == TOKEN_IF) {
            else_branch = parse_if_expression(p);
        } else {
            else_branch = parse_block(p);
        }
        if (!else_branch) {
            // fprintf(stderr, "DEBUG [if_depth=%d]: Failed to parse else_branch at line %d\n", if_depth, line);
            // if_depth--;
            return NULL;
        }
    }

    ASTNode *node = create_node(AST_IF, line, column);
    node->as.if_stmt.condition = condition;
    node->as.if_stmt.then_branch = then_branch;
    node->as.if_stmt.else_branch = else_branch;  /* Can be NULL for standalone if */
    // if_depth--;
    return node;
}

/* Parse expression */
static ASTNode *parse_expression(Stage1Parser *p) {
    /* Recursion depth guard */
    p->recursion_depth++;
    if (p->recursion_depth > MAX_RECURSION_DEPTH) {
        Token *tok = current_token(p);
        parser_error(p, tok ? tok->line : 0, tok ? tok->column : 0, "Error at line %d, column %d: Expression recursion depth exceeded maximum (%d). Possible infinite recursion or extremely nested expression.\n",
                tok ? tok->line : 0, tok ? tok->column : 0, MAX_RECURSION_DEPTH);
        p->recursion_depth--;
        return NULL;
    }
    
    if (match(p, TOKEN_IF)) {
        ASTNode *result = parse_if_expression(p);
        p->recursion_depth--;
        return result;
    }
    
    if (match(p, TOKEN_COND)) {
        ASTNode *result = parse_cond_expression(p);
        p->recursion_depth--;
        return result;
    }
    
    if (match(p, TOKEN_MATCH)) {
        ASTNode *result = parse_match_expr(p);
        p->recursion_depth--;
        return result;
    }

    if (match(p, TOKEN_HANDLE)) {
        ASTNode *result = parse_handle_expr(p);
        p->recursion_depth--;
        return result;
    }
    
    /* Parse primary expression */
    ASTNode *expr = parse_primary(p);
    if (!expr) {
        p->recursion_depth--;
        return NULL;
    }
    
    /* Outer loop handles both postfix (dot-access) and infix binary operators.
     * For each iteration: first consume all dot-access on expr, then check
     * for infix binary operator. If found, parse right operand and loop again.
     */
    for (;;) {
        /* Handle field access or union construction:
         * - obj.field -> field access
         * - UnionName.Variant { ... } -> union construction
         * - tuple.0, tuple.1 -> tuple index access
         */
        while (match(p, TOKEN_DOT)) {
            Token *dot_tok = current_token(p);
            if (!dot_tok) {
                parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) in field access\n");
                p->recursion_depth--;
                return expr;
            }
            int line = dot_tok->line;
            int column = dot_tok->column;
            advance(p);  /* consume '.' */

            /* Check if this is a tuple index: tuple.0, tuple.1, etc. */
            if (match(p, TOKEN_NUMBER)) {
                Token *num_tok = current_token(p);
                int index = (int)atoll(num_tok->value);
                advance(p);  /* consume number */

                /* Create tuple index node */
                ASTNode *index_node = create_node(AST_TUPLE_INDEX, line, column);
                index_node->as.tuple_index.tuple = expr;
                index_node->as.tuple_index.index = index;
                expr = index_node;
                continue;
            }

            if (!match(p, TOKEN_IDENTIFIER)) {
                Token *err_tok = current_token(p);
                if (err_tok) {
                    parser_error(p, err_tok->line, err_tok->column, "Error at line %d, column %d: Expected field name, variant name, or tuple index after '.'\n",
                            err_tok->line, err_tok->column);
                } else {
                    parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) after '.'\n");
                }
                p->recursion_depth--;
                return expr;
            }

            Token *field_tok = current_token(p);
            if (!field_tok || !field_tok->value) {
                parser_error(p, field_tok ? field_tok->line : 0, field_tok ? field_tok->column : 0, "Error at line %d, column %d: Invalid field/variant token\n",
                        field_tok ? field_tok->line : 0, field_tok ? field_tok->column : 0);
                return expr;
            }
            char *field_or_variant = strdup(field_tok->value);
            if (!field_or_variant) {
                parser_error(p, 0, 0, "Error: Failed to allocate memory for field/variant name\n");
                return expr;
            }
            advance(p);

            /* Check if this is union construction: UnionName.Variant { ... } */
            /* Union names should start with uppercase by convention, and we need both
             * the union name and variant name to be identifiers (not field access) */
            bool looks_like_union = (expr->type == AST_IDENTIFIER &&
                                     expr->as.identifier &&
                                     expr->as.identifier[0] >= 'A' &&
                                     expr->as.identifier[0] <= 'Z' &&
                                     field_or_variant &&
                                     field_or_variant[0] >= 'A' &&
                                     field_or_variant[0] <= 'Z');

            if (match(p, TOKEN_LBRACE) && looks_like_union) {
                /* This is union construction */
                char *union_name = expr->as.identifier;
                char *variant_name = field_or_variant;

                advance(p);  /* consume '{' */

                /* Parse variant fields */
                int capacity = 4;
                int count = 0;
                char **field_names = malloc(sizeof(char*) * capacity);
                ASTNode **field_values = malloc(sizeof(ASTNode*) * capacity);

                while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
                    if (count >= capacity) {
                        capacity *= 2;
                        field_names = realloc(field_names, sizeof(char*) * capacity);
                        field_values = realloc(field_values, sizeof(ASTNode*) * capacity);
                    }

                    /* Parse field name */
                    if (!match(p, TOKEN_IDENTIFIER)) {
                        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected field name in union construction\n",
                                current_token(p)->line, current_token(p)->column);
                        break;
                    }
                    field_names[count] = strdup(current_token(p)->value);
                    advance(p);

                    /* Expect colon */
                    if (!expect(p, TOKEN_COLON, "Expected ':' after field name")) {
                        break;
                    }

                    /* Parse field value */
                    field_values[count] = parse_expression(p);
                    count++;

                    /* Optional comma */
                    if (match(p, TOKEN_COMMA)) {
                        advance(p);
                    }
                }

                if (!expect(p, TOKEN_RBRACE, "Expected '}' after union fields")) {
                    free(union_name);
                    free(variant_name);
                    for (int i = 0; i < count; i++) {
                        free(field_names[i]);
                        free_ast(field_values[i]);
                    }
                    free(field_names);
                    free(field_values);
                    return NULL;
                }

                /* Create union construction node */
                ASTNode *union_construct = create_node(AST_UNION_CONSTRUCT, line, column);
                union_construct->as.union_construct.union_name = strdup(union_name);
                union_construct->as.union_construct.variant_name = variant_name;
                union_construct->as.union_construct.field_names = field_names;
                union_construct->as.union_construct.field_values = field_values;
                union_construct->as.union_construct.field_count = count;

                /* Free the original identifier node */
                free_ast(expr);
                expr = union_construct;
            } else {
                /* Regular field access */
                ASTNode *field_access = create_node(AST_FIELD_ACCESS, line, column);
                field_access->as.field_access.object = expr;
                field_access->as.field_access.field_name = field_or_variant;
                expr = field_access;
            }
        }

        /* Check for ? try-propagate operator: expr? */
        if (match(p, TOKEN_QUESTION)) {
            Token *q_tok = current_token(p);
            int q_line = q_tok->line;
            int q_col = q_tok->column;
            advance(p);  /* consume '?' */

            ASTNode *try_node = create_node(AST_PREFIX_OP, q_line, q_col);
            try_node->as.prefix_op.op = TOKEN_QUESTION;
            try_node->as.prefix_op.args = malloc(sizeof(ASTNode*));
            try_node->as.prefix_op.args[0] = expr;
            try_node->as.prefix_op.arg_count = 1;
            expr = try_node;
            continue;
        }

        /* Check for pipe operator: lhs |> f  desugars to  (f lhs) */
        if (match(p, TOKEN_PIPE)) {
            Token *pipe_tok = current_token(p);
            int pipe_line = pipe_tok->line;
            int pipe_col = pipe_tok->column;
            advance(p);  /* consume |> */

            ASTNode *rhs = parse_primary(p);
            if (!rhs) {
                parser_error(p, pipe_line, pipe_col, "Error at line %d, column %d: Expected function name after '|>'\n",
                        pipe_line, pipe_col);
                p->recursion_depth--;
                return expr;
            }
            if (rhs->type != AST_IDENTIFIER) {
                parser_error(p, pipe_line, pipe_col, "Error at line %d, column %d: Pipe operator '|>' requires a function name on the right-hand side\n",
                        pipe_line, pipe_col);
                free_ast(rhs);
                p->recursion_depth--;
                return expr;
            }

            /* Build call node: (rhs expr) */
            ASTNode *call_node = create_node(AST_CALL, pipe_line, pipe_col);
            call_node->as.call.name = strdup(rhs->as.identifier);
            call_node->as.call.func_expr = NULL;
            call_node->as.call.args = malloc(sizeof(ASTNode*));
            call_node->as.call.args[0] = expr;
            call_node->as.call.arg_count = 1;
            call_node->as.call.return_struct_type_name = NULL;
            free_ast(rhs);
            expr = call_node;
            continue;
        }

        /* Check for postfix ? try operator */
        if (match(p, TOKEN_QUESTION)) {
            Token *q_tok = current_token(p);
            int q_line = q_tok ? q_tok->line : expr->line;
            int q_col  = q_tok ? q_tok->column : expr->column;
            advance(p);  /* consume '?' */
            ASTNode *try_node = create_node(AST_TRY_OP, q_line, q_col);
            try_node->as.try_op.operand = expr;
            try_node->as.try_op.union_type_name = NULL;
            try_node->as.try_op.ok_field_name = NULL;
            expr = try_node;
            continue;
        }

        /* Check for infix binary operator: expr op primary */
        {
            Token *cur = current_token(p);
            if (cur && is_infix_binary_op(cur->token_type)) {
                TokenType op = cur->token_type;
                int op_line = cur->line;
                int op_col = cur->column;
                advance(p);  /* consume operator */

                ASTNode *right = parse_primary(p);
                if (!right) {
                    parser_error(p, op_line, op_col, "Error at line %d, column %d: Expected expression after operator\n",
                            op_line, op_col);
                    p->recursion_depth--;
                    return expr;
                }

                /* Create binary operation node (reuses AST_PREFIX_OP) */
                ASTNode *bin_node = create_node(AST_PREFIX_OP, op_line, op_col);
                bin_node->as.prefix_op.op = op;
                bin_node->as.prefix_op.args = malloc(sizeof(ASTNode*) * 2);
                bin_node->as.prefix_op.args[0] = expr;
                bin_node->as.prefix_op.args[1] = right;
                bin_node->as.prefix_op.arg_count = 2;
                expr = bin_node;
                continue;  /* loop back for more dot-access or infix ops */
            }
        }

        break;  /* no more postfix or infix operators */
    }

    p->recursion_depth--;
    return expr;
}

/* Parse block */
/* I lower a complete owned pattern into one evaluated temporary and projections.
 * Only parser-created nodes carry the ownership markers; names cannot forge them. */
static bool parse_record_bindings(Stage1Parser *p, ASTNode ***items, int *count, int *capacity) {
    int offset = 1;
    if (!match(p, TOKEN_LET)) return false;
    Token *next = peek_token(p, offset);
    bool is_mut = next && next->token_type == TOKEN_MUT;
    if (is_mut) offset++;
    Token *type = peek_token(p, offset);
    if (!type || type->token_type != TOKEN_IDENTIFIER) return false;
    int after_type = offset + 1;
    size_t type_length = strlen(type->value);
    while (peek_token(p, after_type) && peek_token(p, after_type)->token_type == TOKEN_DOT) {
        Token *part = peek_token(p, after_type + 1);
        if (!part || part->token_type != TOKEN_IDENTIFIER) return false;
        type_length += strlen(part->value) + 1;
        after_type += 2;
    }
    Token *brace = peek_token(p, after_type);
    if (!brace || brace->token_type != TOKEN_LBRACE) return false;
    char *pattern_type = malloc(type_length + 1);
    if (!pattern_type) { fprintf(stderr, "I cannot allocate an owned pattern type.\n"); exit(1); }
    strcpy(pattern_type, type->value);
    for (int i = offset + 1; i < after_type; i += 2) {
        strcat(pattern_type, ".");
        strcat(pattern_type, peek_token(p, i + 1)->value);
    }
    Token *start = current_token(p);
    char temporary[64];
    snprintf(temporary, sizeof temporary, "__owned$%d", p->pos);
    ASTNode *owner = create_node(AST_LET, start->line, start->column);
    owner->as.let.name = strdup(temporary);
    owner->as.let.var_type = TYPE_STRUCT;
    owner->as.let.type_name = pattern_type;
    owner->as.let.is_destructure = true;
    owner->as.let.is_generated = true;
    for (int i = 0; i <= after_type; i++) advance(p);
    while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
        if (!match(p, TOKEN_IDENTIFIER)) {
            parser_error(p, start->line, start->column, "I require every field name in an owned record pattern.\n");
            free_ast(owner);
            return true;
        }
        int n = owner->as.let.destructure_count;
        char **names = realloc(owner->as.let.destructure_names, sizeof(*names) * (size_t)(n + 1));
        if (!names) { fprintf(stderr, "I cannot allocate an owned record pattern.\n"); exit(1); }
        owner->as.let.destructure_names = names;
        names[n] = strdup(current_token(p)->value);
        if (!names[n]) { fprintf(stderr, "I cannot allocate an owned field name.\n"); exit(1); }
        owner->as.let.destructure_count++;
        advance(p);
        if (!match(p, TOKEN_RBRACE) && !expect(p, TOKEN_COMMA, "I require ',' between owned field names")) {
            free_ast(owner);
            return true;
        }
    }
    if (!expect(p, TOKEN_RBRACE, "I require '}' after the owned pattern") ||
        !expect(p, TOKEN_ASSIGN, "I require '=' after the owned pattern")) {
        free_ast(owner);
        return true;
    }
    owner->as.let.value = parse_expression(p);
    if (!owner->as.let.value) { free_ast(owner); return true; }
    int needed = *count + owner->as.let.destructure_count + 1;
    if (needed > *capacity) {
        ASTNode **grown = realloc(*items, sizeof(**items) * (size_t)needed);
        if (!grown) { fprintf(stderr, "I cannot allocate owned pattern bindings.\n"); exit(1); }
        *items = grown;
        *capacity = needed;
    }
    (*items)[(*count)++] = owner;
    for (int i = 0; i < owner->as.let.destructure_count; i++) {
        ASTNode *ref = create_node(AST_IDENTIFIER, start->line, start->column);
        ref->as.identifier = strdup(temporary);
        ASTNode *field = create_node(AST_FIELD_ACCESS, start->line, start->column);
        field->as.field_access.object = ref;
        field->as.field_access.field_name = strdup(owner->as.let.destructure_names[i]);
        ASTNode *binding = create_node(AST_LET, start->line, start->column);
        binding->as.let.name = strdup(owner->as.let.destructure_names[i]);
        binding->as.let.var_type = TYPE_UNKNOWN;
        binding->as.let.element_type = TYPE_UNKNOWN;
        binding->as.let.is_mut = is_mut;
        binding->as.let.is_destructure_projection = true;
        binding->as.let.value = field;
        (*items)[(*count)++] = binding;
    }
    return true;
}

static ASTNode *parse_block(Stage1Parser *p) {
    /* Recursion depth guard */
    p->recursion_depth++;
    if (p->recursion_depth > MAX_RECURSION_DEPTH) {
        Token *tok = current_token(p);
        parser_error(p, tok ? tok->line : 0, tok ? tok->column : 0, "Error at line %d, column %d: Block recursion depth exceeded maximum (%d). Possible infinite recursion or extremely nested blocks.\n",
                tok ? tok->line : 0, tok ? tok->column : 0, MAX_RECURSION_DEPTH);
        p->recursion_depth--;
        return NULL;
    }
    
    Token *tok = current_token(p);
    if (!tok) {
        parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) in parse_block\n");
        p->recursion_depth--;
        return NULL;
    }
    int line = tok->line;
    int column = tok->column;

    if (!expect(p, TOKEN_LBRACE, "Expected '{'")) {
        p->recursion_depth--;
        return NULL;
    }
    
    /* Debug: Track block boundaries */
    // static int block_count = 0;
    // int my_block_id = ++block_count;
    // fprintf(stderr, "DEBUG: [block_%d depth=%d] Started parsing block at line %d\n", 
    //         my_block_id, p->recursion_depth, line);

    int capacity = 8;
    int count = 0;
    ASTNode **statements = malloc(sizeof(ASTNode*) * capacity);

    int consecutive_failures = 0;
    int last_pos = -1;
    
    while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
        /* Check for infinite loop */
        if (p->pos == last_pos) {
            consecutive_failures++;
            if (consecutive_failures > 10) {
                Token *err_tok = current_token(p);
                parser_error(p, err_tok ? err_tok->line : 0, err_tok ? err_tok->column : 0, "Error: Stage1Parser stuck in infinite loop in block at line %d, column %d. Aborting.\n",
                        err_tok ? err_tok->line : 0, err_tok ? err_tok->column : 0);
                free(statements);
                p->recursion_depth--;
                return NULL;
            }
        } else {
            consecutive_failures = 0;
            last_pos = p->pos;
        }
        
        if (count >= capacity) {
            capacity *= 2;
            statements = realloc(statements, sizeof(ASTNode*) * capacity);
        }

        if (parse_record_bindings(p, &statements, &count, &capacity)) continue;
        /* Check for tuple destructuring: let [mut] (names) = expr */
        bool is_tuple_destr = false;
        bool td_is_mut = false;
        if (match(p, TOKEN_LET)) {
            Token *td_next1 = peek_token(p, 1);
            Token *td_next2 = peek_token(p, 2);
            if (td_next1 && td_next1->token_type == TOKEN_LPAREN) {
                is_tuple_destr = true;
                td_is_mut = false;
            } else if (td_next1 && td_next1->token_type == TOKEN_MUT &&
                       td_next2 && td_next2->token_type == TOKEN_LPAREN) {
                is_tuple_destr = true;
                td_is_mut = true;
            }
        }

        if (is_tuple_destr) {
            Token *td_tok = current_token(p);
            int td_line = td_tok->line, td_col = td_tok->column;
            advance(p);  /* consume 'let' */
            if (td_is_mut) advance(p);  /* consume 'mut' */
            advance(p);  /* consume '(' */

            /* Parse comma-separated binding names */
            char *td_names[32];
            int td_n = 0;
            while (!match(p, TOKEN_RPAREN) && !match(p, TOKEN_EOF) && td_n < 32) {
                if (!match(p, TOKEN_IDENTIFIER)) break;
                td_names[td_n++] = strdup(current_token(p)->value);
                advance(p);
                if (match(p, TOKEN_COMMA)) advance(p);
            }
            if (!expect(p, TOKEN_RPAREN, "Expected ')' in tuple destructuring")) {
                for (int i = 0; i < td_n; i++) free(td_names[i]);
                break;
            }
            if (!expect(p, TOKEN_ASSIGN, "Expected '=' in tuple destructuring")) {
                for (int i = 0; i < td_n; i++) free(td_names[i]);
                break;
            }
            ASTNode *td_rhs = parse_expression(p);
            if (!td_rhs) {
                for (int i = 0; i < td_n; i++) free(td_names[i]);
                break;
            }

            /* Generate unique temp name */
            char temp_name[64];
            snprintf(temp_name, sizeof(temp_name), "__td%d", count);

            /* Ensure capacity for N+1 extra statements */
            while (count + td_n + 1 >= capacity) {
                capacity *= 2;
                statements = realloc(statements, sizeof(ASTNode*) * capacity);
            }

            /* Emit: let __tdN = rhs (inferred type) */
            ASTNode *temp_let = create_node(AST_LET, td_line, td_col);
            temp_let->as.let.name = strdup(temp_name);
            temp_let->as.let.is_generated = true;
            temp_let->as.let.var_type = TYPE_UNKNOWN;
            temp_let->as.let.type_name = NULL;
            temp_let->as.let.element_type = TYPE_UNKNOWN;
            temp_let->as.let.fn_sig = NULL;
            temp_let->as.let.type_info = NULL;
            temp_let->as.let.is_mut = false;
            temp_let->as.let.value = td_rhs;
            statements[count++] = temp_let;

            /* Emit: let nameK = __tdN.K for each binding */
            for (int k = 0; k < td_n; k++) {
                ASTNode *tuple_ref = create_node(AST_IDENTIFIER, td_line, td_col);
                tuple_ref->as.identifier = strdup(temp_name);

                ASTNode *tuple_idx = create_node(AST_TUPLE_INDEX, td_line, td_col);
                tuple_idx->as.tuple_index.tuple = tuple_ref;
                tuple_idx->as.tuple_index.index = k;

                ASTNode *binding_let = create_node(AST_LET, td_line, td_col);
                binding_let->as.let.name = td_names[k];  /* ownership transferred */
                binding_let->as.let.var_type = TYPE_UNKNOWN;
                binding_let->as.let.type_name = NULL;
                binding_let->as.let.element_type = TYPE_UNKNOWN;
                binding_let->as.let.fn_sig = NULL;
                binding_let->as.let.type_info = NULL;
                binding_let->as.let.is_mut = td_is_mut;
                binding_let->as.let.value = tuple_idx;
                statements[count++] = binding_let;
            }
        } else {

        ASTNode *stmt = parse_statement(p);
        if (stmt) {
            statements[count++] = stmt;
        } else {
            /* Parsing failed - check if next token is closing brace */
            /* If so, this might be the end of our block */
            Token *next_tok = current_token(p);
            if (next_tok && next_tok->token_type == TOKEN_RBRACE) {
                /* Hit closing brace - this ends our block */
                break;
            }
            /* Parsing failed - advance to avoid infinite loop */
            advance(p);
        }
        }  /* end else (not tuple_destr) */
    }

    // Token *end_tok = current_token(p);
    // fprintf(stderr, "DEBUG: [block_%d depth=%d] Expecting closing '}' at line %d\n",
    //         my_block_id, p->recursion_depth, end_tok ? end_tok->line : 0);
    
    Token *scope_end = current_token(p);
    if (!expect(p, TOKEN_RBRACE, "Expected '}'")) {
        for (int i = 0; i < count; ++i) free_ast(statements[i]);
        free(statements);
        p->recursion_depth--;
        return NULL;
    }

    // fprintf(stderr, "DEBUG: [block_%d depth=%d] Finished parsing block, consumed %d statements\n",
    //         my_block_id, p->recursion_depth, count);

    ASTNode *node = create_node(AST_BLOCK, line, column);
    node->scope_end_line = scope_end->line;
    node->scope_end_column = scope_end->column;
    node->as.block.statements = statements;
    node->as.block.count = count;
    p->recursion_depth--;
    return node;
}

/* Parse statement */
static ASTNode *parse_statement(Stage1Parser *p) {
    Token *tok = current_token(p);
    if (!tok) {
        parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) in parse_statement\n");
        return NULL;
    }
    ASTNode *node;

    Token *following = peek_token(p, 1);
    bool is_flow = tok->token_type == TOKEN_IDENTIFIER && !strcmp(tok->value, "flow") &&
                   following && following->token_type == TOKEN_LBRACE;
    switch (is_flow ? TOKEN_PAR : tok->token_type) {
        case TOKEN_LET: {
            int line = tok->line;
            int column = tok->column;
            advance(p);

            /* Check if variable should be mutable
             * Syntax: let x = ... (immutable by default, safe)
             *         let mut x = ... (explicitly mutable)
             * For practical algorithms, most variables need to be mutable,
             * so we encourage using 'mut' explicitly for clarity. */
            bool is_mut = false;
            if (match(p, TOKEN_MUT)) {
                is_mut = true;
                advance(p);
            }

            if (!match(p, TOKEN_IDENTIFIER)) {
                parser_error(p, line, column, "Error at line %d, column %d: Expected variable name\n", line, column);
                return NULL;
            }
            char *name = strdup(current_token(p)->value);
            advance(p);

            /* Type annotation is optional: let x = expr  (inferred) or let x: T = expr */
            Type type = TYPE_UNKNOWN;
            char *type_name = NULL;
            Type element_type = TYPE_UNKNOWN;
            char *type_param_name = NULL;
            FunctionSignature *fn_sig = NULL;
            TypeInfo *type_info = NULL;

            {
                Token *peek = current_token(p);
                bool inferred = (peek && peek->token_type == TOKEN_ASSIGN);

                if (!inferred) {
                    if (!expect(p, TOKEN_COLON, "Expected ':' after variable name")) {
                        free(name);
                        return NULL;
                    }

                    /* Capture type name if it's a struct/union type (identifier) */
                    Token *type_token = current_token(p);
                    if (type_token->token_type == TOKEN_IDENTIFIER) {
                        /* I retain the declaring-module qualifier. */
                        Token *dot = peek_token(p, 1);
                        Token *rhs = peek_token(p, 2);
                        if (dot && rhs && dot->token_type == TOKEN_DOT && rhs->token_type == TOKEN_IDENTIFIER) {
                            type_name = join_qualified_type_name(type_token->value, rhs->value);
                            if (!type_name) {
                                free(name);
                                parser_error(p, type_token->line, type_token->column, "I cannot allocate a qualified local type\n");
                                return NULL;
                            }
                        } else {
                            type_name = strdup(type_token->value);
                        }
                    }

                    type = parse_type_with_element(p, &element_type, &type_param_name, &fn_sig, &type_info);

                    if (type == TYPE_LIST_GENERIC && type_param_name) {
                        if (type_name) free(type_name);
                        type_name = type_param_name;
                    } else if (type == TYPE_STRUCT && type_param_name) {
                        if (type_name) free(type_name);
                        type_name = type_param_name;
                    }

                    if (type == TYPE_ARRAY && element_type == TYPE_STRUCT && type_param_name) {
                        if (type_name) free(type_name);
                        type_name = type_param_name;
                    }

                    if (type_info && type_info->generic_name) {
                        if (type_name) free(type_name);
                        type_name = strdup(type_info->generic_name);
                    }
                }
            }

            if (!expect(p, TOKEN_ASSIGN, "Expected '=' in let statement")) {
                free(name);
                if (type_name) free(type_name);
                return NULL;
            }

            ASTNode *value = parse_expression(p);

            node = create_node(AST_LET, line, column);
            node->as.let.name = name;
            node->as.let.var_type = type;
            node->as.let.type_name = type_name;  /* For structs or generic type params */
            node->as.let.element_type = element_type;
            node->as.let.fn_sig = fn_sig;  /* For function types */
            node->as.let.type_info = type_info;  /* For generic types like Result<int, string> */
            node->as.let.is_mut = is_mut;
            node->as.let.value = value;
            return node;
        }

        case TOKEN_SET: {
            int line = tok->line;
            int column = tok->column;
            advance(p);

            if (!match(p, TOKEN_IDENTIFIER)) {
                parser_error(p, line, column, "Error at line %d, column %d: Expected variable name\n", line, column);
                return NULL;
            }
            char *name = strdup(current_token(p)->value);
            advance(p);

            char *field_name = NULL;
            if (match(p, TOKEN_DOT)) {
                advance(p);
                if (!match(p, TOKEN_IDENTIFIER)) {
                    free(name);
                    parser_error(p, line, column, "I require a named field after '.' in assignment\n");
                    return NULL;
                }
                field_name = strdup(current_token(p)->value);
                advance(p);
            }
            ASTNode *value = parse_expression(p);

            node = create_node(AST_SET, line, column);
            node->as.set.name = name;
            node->as.set.field_name = field_name;
            node->as.set.value = value;
            return node;
        }

        case TOKEN_WHILE: {
            int line = tok->line;
            int column = tok->column;
            advance(p);

            ASTNode *condition = parse_expression(p);
            ASTNode *body = parse_block(p);

            node = create_node(AST_WHILE, line, column);
            node->as.while_stmt.condition = condition;
            node->as.while_stmt.body = body;
            return node;
        }

        case TOKEN_FOR: {
            int line = tok->line;
            int column = tok->column;
            advance(p);

            if (!match(p, TOKEN_IDENTIFIER)) {
                parser_error(p, line, column, "Error at line %d, column %d: Expected loop variable\n", line, column);
                return NULL;
            }
            char *var_name = strdup(current_token(p)->value);
            advance(p);

            if (!expect(p, TOKEN_IN, "Expected 'in' in for loop")) {
                free(var_name);
                return NULL;
            }

            ASTNode *range_expr = parse_expression(p);
            if (!range_expr) {
                parser_error(p, line, column, "Error at line %d, column %d: Invalid range expression in for loop\n", line, column);
                free(var_name);
                return NULL;
            }

            ASTNode *body = parse_block(p);
            if (!body) {
                parser_error(p, line, column, "Error at line %d, column %d: Invalid body in for loop\n", line, column);
                free(var_name);
                free_ast(range_expr);
                return NULL;
            }

            node = create_node(AST_FOR, line, column);
            node->as.for_stmt.var_name = var_name;
            node->as.for_stmt.range_expr = range_expr;
            node->as.for_stmt.body = body;
            return node;
        }

        case TOKEN_RETURN: {
            int line = tok->line;
            int column = tok->column;
            advance(p);

            ASTNode *value = NULL;
            if (!match(p, TOKEN_RBRACE)) {
                value = parse_expression(p);
            }

            node = create_node(AST_RETURN, line, column);
            node->as.return_stmt.value = value;
            return node;
        }

        case TOKEN_BREAK: {
            int line = tok->line;
            int column = tok->column;
            advance(p);

            node = create_node(AST_BREAK, line, column);
            return node;
        }

        case TOKEN_CONTINUE: {
            int line = tok->line;
            int column = tok->column;
            advance(p);

            node = create_node(AST_CONTINUE, line, column);
            return node;
        }

        /* TOKEN_PRINT case removed - print is now a regular built-in function */

        case TOKEN_ASSERT: {
            int line = tok->line;
            int column = tok->column;
            advance(p);

            ASTNode *condition = parse_expression(p);

            node = create_node(AST_ASSERT, line, column);
            node->as.assert.condition = condition;
            return node;
        }

        case TOKEN_UNSAFE: {
            int line = tok->line;
            int column = tok->column;
            advance(p);

            /* Expect opening brace */
            if (!expect(p, TOKEN_LBRACE, "Expected '{' after 'unsafe'")) {
                return NULL;
            }

            /* Parse statements in the unsafe block */
            int capacity = 8;
            int count = 0;
            ASTNode **statements = malloc(sizeof(ASTNode*) * capacity);

            while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
                if (count >= capacity) {
                    capacity *= 2;
                    statements = realloc(statements, sizeof(ASTNode*) * capacity);
                }

                if (parse_record_bindings(p, &statements, &count, &capacity)) continue;
                ASTNode *stmt = parse_statement(p);
                if (stmt) {
                    statements[count++] = stmt;
                } else {
                    /* Parsing failed - advance to avoid infinite loop */
                    advance(p);
                }
            }

            Token *scope_end = current_token(p);
            if (!expect(p, TOKEN_RBRACE, "Expected '}' after unsafe block")) {
                free(statements);
                return NULL;
            }

            node = create_node(AST_UNSAFE_BLOCK, line, column);
            node->scope_end_line = scope_end->line;
            node->scope_end_column = scope_end->column;
            node->as.unsafe_block.statements = statements;
            node->as.unsafe_block.count = count;
            return node;
        }

        case TOKEN_PAR: {
            int line = tok->line;
            int column = tok->column;
            advance(p);

            /* Check for par-let syntax: par-let x=e1\ny=e2\nin body
             * Lexed as: TOKEN_PAR TOKEN_MINUS TOKEN_LET bindings... TOKEN_IN body */
            if (!is_flow && match(p, TOKEN_MINUS)) {
                Token *next_after_minus = peek_token(p, 1);
                if (next_after_minus && next_after_minus->token_type == TOKEN_LET) {
                    advance(p); /* consume '-' */
                    advance(p); /* consume 'let' */

                    int capacity = 8, count = 0;
                    char **names = malloc(sizeof(char *) * capacity);
                    ASTNode **values = malloc(sizeof(ASTNode *) * capacity);

                    while (!match(p, TOKEN_IN) && !match(p, TOKEN_EOF)) {
                        if (count >= capacity) {
                            capacity *= 2;
                            names = realloc(names, sizeof(char *) * capacity);
                            values = realloc(values, sizeof(ASTNode *) * capacity);
                        }
                        if (!match(p, TOKEN_IDENTIFIER)) {
                            parser_error(p, line, column,
                                "Error at line %d, column %d: Expected identifier in par-let binding\n",
                                line, column);
                            for (int i = 0; i < count; i++) { free(names[i]); free_ast(values[i]); }
                            free(names); free(values);
                            return NULL;
                        }
                        char *bname = strdup(current_token(p)->value);
                        advance(p);
                        if (!expect(p, TOKEN_ASSIGN, "Expected '=' in par-let binding")) {
                            free(bname);
                            for (int i = 0; i < count; i++) { free(names[i]); free_ast(values[i]); }
                            free(names); free(values);
                            return NULL;
                        }
                        ASTNode *val = parse_expression(p);
                        names[count] = bname;
                        values[count] = val;
                        count++;
                    }

                    if (!expect(p, TOKEN_IN, "Expected 'in' after par-let bindings")) {
                        for (int i = 0; i < count; i++) { free(names[i]); free_ast(values[i]); }
                        free(names); free(values);
                        return NULL;
                    }

                    ASTNode *body = parse_expression(p);

                    node = create_node(AST_PAR_LET, line, column);
                    node->as.par_let.names = names;
                    node->as.par_let.values = values;
                    node->as.par_let.count = count;
                    node->as.par_let.body = body;
                    node->as.par_let.independent = NULL; /* set by par_let_pass */
                    return node;
                }
            }

            if (!expect(p, TOKEN_LBRACE, is_flow ? "Expected '{' after 'flow'" : "Expected '{' after 'par'")) {
                return NULL;
            }

            int capacity = 8;
            int count = 0;
            ASTNode **bindings = malloc(sizeof(ASTNode*) * capacity);

            while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
                if (count >= capacity) {
                    capacity *= 2;
                    bindings = realloc(bindings, sizeof(ASTNode*) * capacity);
                }
                ASTNode *stmt = parse_statement(p);
                if (stmt) {
                    bindings[count++] = stmt;
                } else {
                    advance(p);
                }
            }

            if (!expect(p, TOKEN_RBRACE, is_flow ? "Expected '}' after flow block" : "Expected '}' after par block")) {
                for (int i = 0; i < count; i++) free_ast(bindings[i]);
                free(bindings);
                return NULL;
            }

            node = create_node(AST_PAR_BLOCK, line, column);
            node->as.par_block.bindings = bindings;
            node->as.par_block.count = count;
            node->as.par_block.is_flow = is_flow;
            return node;
        }

        case TOKEN_IF: {
            /* IF statement: if (condition) { ... } else { ... } */
            /* Parse as if-expression (same AST structure) */
            return parse_if_expression(p);
        }

        case TOKEN_ELSE: {
            /* ELSE token encountered outside of IF context */
            parser_error(p, tok->line, tok->column, "Error at line %d, column %d: 'else' without matching 'if'\n",
                    tok->line, tok->column);
            return NULL;
        }

        case TOKEN_FN: {
            /* Nested function definition (for closures) */
            return parse_function(p, false, false);
        }

        default: {
            /* Special handling for print/println statements: print expr or println expr */
            if (tok->token_type == TOKEN_IDENTIFIER) {
                /* ── perform Effect.op(arg) ───────────────────────────── */
                if (strcmp(tok->value, "perform") == 0) {
                    return parse_perform(p, false);
                }

                /* ── handle expr with { Effect.op(binding) -> body } ── */
                if (strcmp(tok->value, "handle") == 0) {
                    int line   = tok->line;
                    int column = tok->column;
                    advance(p);  /* consume "handle" */

                    ASTNode *body = parse_expression(p);
                    if (!body) {
                        parser_error(p, line, column,
                            "Error at line %d, column %d: Expected expression after 'handle'\n",
                            line, column);
                        return NULL;
                    }

                    /* "with" keyword */
                    if (!match(p, TOKEN_IDENTIFIER) ||
                        strcmp(current_token(p)->value, "with") != 0) {
                        parser_error(p, line, column,
                            "Error at line %d, column %d: Expected 'with' after handle expression\n",
                            line, column);
                        free_ast(body);
                        return NULL;
                    }
                    advance(p);  /* consume "with" */

                    if (!expect(p, TOKEN_LBRACE, "Expected '{' after 'with'")) {
                        free_ast(body);
                        return NULL;
                    }

                    int hcap = 4, hcount = 0;
                    char     *effect_name   = NULL;
                    char    **hop_names     = malloc(sizeof(char *)    * (size_t)hcap);
                    char    **hparam_names  = calloc((size_t)hcap, sizeof(char *));
                    ASTNode **hbodies       = malloc(sizeof(ASTNode *) * (size_t)hcap);

                    while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
                        if (hcount >= hcap) {
                            hcap *= 2;
                            hop_names    = realloc(hop_names,    sizeof(char *)    * (size_t)hcap);
                            hparam_names = realloc(hparam_names, sizeof(char *)    * (size_t)hcap);
                            hbodies      = realloc(hbodies,      sizeof(ASTNode *) * (size_t)hcap);
                        }

                        /* Effect.op(binding) -> body */
                        if (!match(p, TOKEN_IDENTIFIER)) {
                            parser_error(p, current_token(p)->line, current_token(p)->column,
                                "Error at line %d, column %d: Expected effect name in handler arm\n",
                                current_token(p)->line, current_token(p)->column);
                            break;
                        }
                        char *arm_eff = strdup(current_token(p)->value);
                        advance(p);

                        if (!effect_name)
                            effect_name = arm_eff;
                        else
                            free(arm_eff);

                        if (!expect(p, TOKEN_DOT, "Expected '.' in handler arm")) break;

                        if (!match(p, TOKEN_IDENTIFIER)) {
                            parser_error(p, current_token(p)->line, current_token(p)->column,
                                "Error at line %d, column %d: Expected operation name in handler arm\n",
                                current_token(p)->line, current_token(p)->column);
                            break;
                        }
                        hop_names[hcount] = strdup(current_token(p)->value);
                        advance(p);

                        /* (binding) */
                        hparam_names[hcount] = NULL;
                        if (match(p, TOKEN_LPAREN)) {
                            advance(p);  /* consume ( */
                            if (match(p, TOKEN_IDENTIFIER)) {
                                hparam_names[hcount] = strdup(current_token(p)->value);
                                advance(p);
                            }
                            if (!expect(p, TOKEN_RPAREN, "Expected ')' after binding name")) break;
                        }

                        if (!expect(p, TOKEN_ARROW, "Expected '->' in handler arm")) break;

                        /* arm body */
                        ASTNode *arm_body;
                        if (match(p, TOKEN_LBRACE))
                            arm_body = parse_block(p);
                        else
                            arm_body = parse_expression(p);
                        hbodies[hcount] = arm_body;
                        hcount++;

                        if (match(p, TOKEN_COMMA)) advance(p);
                    }

                    if (!expect(p, TOKEN_RBRACE, "Expected '}' after handler arms")) {
                        if (effect_name) free(effect_name);
                        for (int i = 0; i < hcount; i++) {
                            free(hop_names[i]);
                            if (hparam_names[i]) free(hparam_names[i]);
                            if (hbodies[i]) free_ast(hbodies[i]);
                        }
                        free(hop_names); free(hparam_names); free(hbodies);
                        free_ast(body);
                        return NULL;
                    }

                    ASTNode *hnd = create_node(AST_EFFECT_HANDLER, line, column);
                    hnd->as.effect_handler.body               = body;
                    hnd->as.effect_handler.effect_name        = effect_name;
                    hnd->as.effect_handler.handler_op_names   = hop_names;
                    hnd->as.effect_handler.handler_param_names = hparam_names;
                    hnd->as.effect_handler.handler_bodies     = hbodies;
                    hnd->as.effect_handler.handler_count      = hcount;
                    return hnd;
                }

                if (strcmp(tok->value, "print") == 0 || strcmp(tok->value, "println") == 0) {
                    int line = tok->line;
                    int column = tok->column;
                    bool is_println = (strcmp(tok->value, "println") == 0);
                    advance(p);  /* consume 'print' or 'println' */
                    
                    /* Parse the expression to print */
                    ASTNode *expr = parse_expression(p);
                    if (!expr) {
                        parser_error(p, line, column, "Error at line %d, column %d: Expected expression after '%s'\n",
                                line, column, is_println ? "println" : "print");
                        return NULL;
                    }
                    
                    /* Create AST_PRINT node */
                    ASTNode *node = create_node(AST_PRINT, line, column);
                    node->as.print.expr = expr;
                    node->as.print.is_println = is_println;
                    return node;
                }
            }
            
            /* Try to parse as expression statement */
            /* Debug: Check if this is being called with ELSE token */
            if (tok->token_type == TOKEN_ELSE) {
                // fprintf(stderr, "DEBUG: parse_statement default case hit with ELSE token at line %d, column %d\n",
                //         tok->line, tok->column);
                // fprintf(stderr, "DEBUG: This suggests switch statement didn't match TOKEN_ELSE case\n");
            }
            return parse_expression(p);
        }
    }
}

/* Parse struct definition */
static ASTNode *parse_struct_def(Stage1Parser *p) {
    int line = current_token(p)->line;
    int column = current_token(p)->column;
    
    if (!expect(p, TOKEN_STRUCT, "Expected 'struct'")) {
        return NULL;
    }
    
    /* Get struct name */
    if (!match(p, TOKEN_IDENTIFIER)) {
        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected struct name\n", 
                current_token(p)->line, current_token(p)->column);
        return NULL;
    }
    char *struct_name = strdup(current_token(p)->value);
    advance(p);
    
    /* Expect opening brace */
    if (!expect(p, TOKEN_LBRACE, "Expected '{' after struct name")) {
        free(struct_name);
        return NULL;
    }
    
    /* Parse fields */
    int capacity = 8;
    int count = 0;
    char **field_names = malloc(sizeof(char*) * capacity);
    Type *field_types = malloc(sizeof(Type) * capacity);
    TypeInfo **field_type_info = calloc((size_t)capacity, sizeof(TypeInfo*));
    char **field_type_names = malloc(sizeof(char*) * capacity);
    Type *field_element_types = calloc(capacity, sizeof(Type));  /* Track element types for arrays */
    
    while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
        if (count >= capacity) {
            capacity *= 2;
            field_names = realloc(field_names, sizeof(char*) * capacity);
            field_types = realloc(field_types, sizeof(Type) * capacity);
            field_type_info = realloc(field_type_info, sizeof(TypeInfo*) * capacity);
            field_type_names = realloc(field_type_names, sizeof(char*) * capacity);
            field_element_types = realloc(field_element_types, sizeof(Type) * capacity);
            /* Initialize new slots */
            for (int i = count; i < capacity; i++) {
                field_element_types[i] = TYPE_UNKNOWN;
                field_type_info[i] = NULL;
            }
        }
        
        /* Parse field name */
        if (!match(p, TOKEN_IDENTIFIER)) {
            parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected field name\n",
                    current_token(p)->line, current_token(p)->column);
            break;
        }
        field_names[count] = strdup(current_token(p)->value);
        advance(p);
        
        /* Expect colon */
        if (!expect(p, TOKEN_COLON, "Expected ':' after field name")) {
            break;
        }
        
        /* Parse field type and capture type name for struct/union/enum types */
        char *type_name = NULL;
        Type element_type = TYPE_UNKNOWN;
        field_types[count] = parse_type_with_element(p, &element_type, &type_name, NULL, &field_type_info[count]);
        field_type_names[count] = type_name;  /* May be NULL for non-struct types */
        field_element_types[count] = element_type;  /* Capture element type for arrays */
        count++;
        
        /* Optional comma */
        if (match(p, TOKEN_COMMA)) {
            advance(p);
        }
    }
    
    /* Expect closing brace */
    if (!expect(p, TOKEN_RBRACE, "Expected '}' after struct fields")) {
        free(struct_name);
        for (int i = 0; i < count; i++) {
            free(field_names[i]);
            free_payload_type_info(field_type_info[i]);
            if (field_type_names[i]) free(field_type_names[i]);
        }
        free(field_names);
        free(field_types);
        free(field_type_info);
        free(field_type_names);
        free(field_element_types);
        return NULL;
    }
    
    /* Create AST node */
    ASTNode *node = create_node(AST_STRUCT_DEF, line, column);
    node->as.struct_def.name = struct_name;
    node->as.struct_def.field_names = field_names;
    node->as.struct_def.field_types = field_types;
    node->as.struct_def.field_type_info = field_type_info;
    node->as.struct_def.field_type_names = field_type_names;
    node->as.struct_def.field_element_types = field_element_types;
    node->as.struct_def.field_count = count;
    node->as.struct_def.is_resource = false;  /* Default to non-resource, will be set by caller if needed */
    
    return node;
}

/* Parse enum definition */
static ASTNode *parse_enum_def(Stage1Parser *p) {
    int line = current_token(p)->line;
    int column = current_token(p)->column;
    
    if (!expect(p, TOKEN_ENUM, "Expected 'enum'")) {
        return NULL;
    }
    
    /* Get enum name */
    if (!match(p, TOKEN_IDENTIFIER)) {
        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected enum name\n",
                current_token(p)->line, current_token(p)->column);
        return NULL;
    }
    char *enum_name = strdup(current_token(p)->value);
    advance(p);
    
    /* Expect opening brace */
    if (!expect(p, TOKEN_LBRACE, "Expected '{' after enum name")) {
        free(enum_name);
        return NULL;
    }
    
    /* Parse variants */
    int capacity = 8;
    int count = 0;
    char **variant_names = malloc(sizeof(char*) * capacity);
    long long *variant_values = malloc(sizeof *variant_values * capacity);
    long long next_auto_value = 0;
    bool auto_overflow = false;
    
    while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
        if (count >= capacity) {
            capacity *= 2;
            variant_names = realloc(variant_names, sizeof(char*) * capacity);
            variant_values = realloc(variant_values, sizeof *variant_values * capacity);
        }
        
        /* Parse variant name */
        if (!match(p, TOKEN_IDENTIFIER)) {
            parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected variant name\n",
                    current_token(p)->line, current_token(p)->column);
            break;
        }
        Token *tok = current_token(p);
        if (!tok || !tok->value) {
            parser_error(p, tok ? tok->line : 0, tok ? tok->column : 0, "Error at line %d, column %d: Invalid token (NULL value)\n",
                    tok ? tok->line : 0, tok ? tok->column : 0);
            break;
        }
        variant_names[count] = strdup(tok->value);
        if (!variant_names[count]) {
            parser_error(p, 0, 0, "Error: Failed to allocate memory for variant name\n");
            free(enum_name);
            for (int i = 0; i < count; i++) {
                free(variant_names[i]);
            }
            free(variant_names);
            free(variant_values);
            return NULL;
        }
        advance(p);
        
        /* I retain signed64 values before any enum/list lowering. */
        long long value = 0;
        if (match(p, TOKEN_ASSIGN)) {
            advance(p);
            Token *number = current_token(p);
            if (!match(p, TOKEN_NUMBER) || !number || !number->value) {
                parser_error(p, number ? number->line : line, number ? number->column : column,
                             "I require an integer enum value.\n");
            } else {
                char *end = NULL;
                errno = 0;
                value = strtoll(number->value, &end, 10);
                if (errno == ERANGE || end == number->value || !end || *end) {
                    parser_error(p, number->line, number->column,
                                 "I require an enum value in my signed64 range.\n");
                    value = 0;
                }
                advance(p);
            }
        } else if (auto_overflow) {
            parser_error(p, tok->line, tok->column,
                         "I cannot infer an enum successor beyond my signed64 range.\n");
        } else {
            value = next_auto_value;
        }
        variant_values[count] = value;
        auto_overflow = value == LLONG_MAX;
        next_auto_value = auto_overflow ? LLONG_MAX : value + 1;

        count++;
        
        /* Optional comma */
        if (match(p, TOKEN_COMMA)) {
            advance(p);
        }
    }
    
    /* Expect closing brace */
    if (!expect(p, TOKEN_RBRACE, "Expected '}' after enum variants")) {
        free(enum_name);
        for (int i = 0; i < count; i++) {
            free(variant_names[i]);
        }
        free(variant_names);
        free(variant_values);
        return NULL;
    }
    
    /* Create AST node */
    ASTNode *node = create_node(AST_ENUM_DEF, line, column);
    node->as.enum_def.name = enum_name;
    node->as.enum_def.variant_names = variant_names;
    node->as.enum_def.variant_values = variant_values;
    node->as.enum_def.variant_count = count;
    
    return node;
}

/* Parse opaque type declaration: opaque type TypeName */
static ASTNode *parse_opaque_type(Stage1Parser *p) {
    int line = current_token(p)->line;
    int column = current_token(p)->column;
    
    if (!expect(p, TOKEN_OPAQUE, "Expected 'opaque'")) {
        return NULL;
    }
    
    /* Expect "type" keyword (using identifier since "type" is not a token) */
    if (!match(p, TOKEN_IDENTIFIER)) {
        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected 'type' after 'opaque'\n",
                current_token(p)->line, current_token(p)->column);
        return NULL;
    }
    
    if (strcmp(current_token(p)->value, "type") != 0) {
        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected 'type' after 'opaque', got '%s'\n",
                current_token(p)->line, current_token(p)->column, current_token(p)->value);
        return NULL;
    }
    advance(p);  /* Skip "type" */
    
    /* Get type name */
    if (!match(p, TOKEN_IDENTIFIER)) {
        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected type name after 'opaque type'\n",
                current_token(p)->line, current_token(p)->column);
        return NULL;
    }
    char *type_name = strdup(current_token(p)->value);
    advance(p);
    
    /* Create AST node */
    ASTNode *node = create_node(AST_OPAQUE_TYPE, line, column);
    node->as.opaque_type.name = type_name;
    
    return node;
}

/* Parse effect declaration:
 *   effect IO {
 *     print : string -> void
 *     read  : void -> string
 *   }
 */
static ASTNode *parse_effect_decl(Stage1Parser *p, bool is_pub) {
    int line = current_token(p)->line;
    int column = current_token(p)->column;

    if (!expect(p, TOKEN_EFFECT, "Expected 'effect'")) return NULL;

    if (!match(p, TOKEN_IDENTIFIER)) {
        parser_error(p, current_token(p)->line, current_token(p)->column,
            "Error at line %d, column %d: Expected effect name after 'effect'\n",
            current_token(p)->line, current_token(p)->column);
        return NULL;
    }
    char *effect_name = strdup(current_token(p)->value);
    advance(p);

    if (!expect(p, TOKEN_LBRACE, "Expected '{' in effect declaration")) {
        free(effect_name);
        return NULL;
    }

    int capacity = 8;
    char **op_names = malloc(sizeof(char*) * capacity);
    Parameter **op_params = malloc(sizeof(Parameter*) * capacity);
    int *op_param_counts = malloc(sizeof(int) * capacity);
    Type *op_return_types = malloc(sizeof(Type) * capacity);
    TypeInfo **op_return_type_infos = malloc(sizeof(*op_return_type_infos) * capacity);
    char **op_return_type_names = malloc(sizeof(char*) * capacity);
    int op_count = 0;

    while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
        if (op_count >= capacity) {
            capacity *= 2;
            op_names = realloc(op_names, sizeof(char*) * capacity);
            op_params = realloc(op_params, sizeof(Parameter*) * capacity);
            op_param_counts = realloc(op_param_counts, sizeof(int) * capacity);
            op_return_types = realloc(op_return_types, sizeof(Type) * capacity);
            op_return_type_infos = realloc(op_return_type_infos, sizeof(*op_return_type_infos) * capacity);
            op_return_type_names = realloc(op_return_type_names, sizeof(char*) * capacity);
        }

        /* op_name : type1 -> type2 */
        if (!match(p, TOKEN_IDENTIFIER)) {
            parser_error(p, current_token(p)->line, current_token(p)->column,
                "Error at line %d, column %d: Expected operation name in effect body\n",
                current_token(p)->line, current_token(p)->column);
            goto effect_error;
        }
        op_names[op_count] = strdup(current_token(p)->value);
        advance(p);

        if (!expect(p, TOKEN_COLON, "Expected ':' after effect operation name")) {
            goto effect_error;
        }

        /* Parse parameter types until '->' */
        int param_cap = 4;
        Parameter *params = malloc(sizeof(Parameter) * param_cap);
        int param_count = 0;

        /* Parse type(s) before '->' */
        while (!match(p, TOKEN_ARROW) && !match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
            if (param_count >= param_cap) {
                param_cap *= 2;
                params = realloc(params, sizeof(Parameter) * param_cap);
            }
            char *type_name_str = NULL;
            FunctionSignature *fn_sig = NULL;
            TypeInfo *type_info = NULL;
            Type element_type = TYPE_UNKNOWN;
            int type_start = p->pos;
            Type param_type = parse_type_with_element(p, &element_type, &type_name_str, &fn_sig, &type_info);
            /* A refused type consumes nothing; looping on it grows params without bound. */
            if (param_type == TYPE_UNKNOWN && p->pos == type_start) {
                for (int q = 0; q < param_count; q++) free(params[q].struct_type_name);
                free(params);
                goto effect_error;
            }
            if (param_type == TYPE_FUNCTION && fn_sig && !type_info) {
                type_info = calloc(1, sizeof(*type_info));
                if (!type_info) {
                    fprintf(stderr, "I cannot allocate an effect parameter signature.\n");
                    exit(EXIT_FAILURE);
                }
                type_info->base_type = TYPE_FUNCTION;
                type_info->fn_sig = fn_sig;
            }
            params[param_count].name = NULL;  /* effect ops don't name params in signature */
            params[param_count].type = param_type;
            params[param_count].struct_type_name = type_name_str;
            params[param_count].element_type = element_type;
            params[param_count].fn_sig = fn_sig;
            params[param_count].type_info = type_info;
            param_count++;
            /* Optional comma between params */
            if (match(p, TOKEN_COMMA)) advance(p);
        }

        /* If the only param is void, treat as zero params */
        if (param_count == 1 && params[0].type == TYPE_VOID) {
            free(params);
            params = NULL;
            param_count = 0;
        }

        op_params[op_count] = params;
        op_param_counts[op_count] = param_count;

        /* Consume '->' */
        if (!expect(p, TOKEN_ARROW, "Expected '->' in effect operation signature")) {
            goto effect_error;
        }

        /* Parse return type */
        char *ret_name = NULL;
        FunctionSignature *ret_sig = NULL;
        TypeInfo *ret_info = NULL;
        Type ret_type = parse_type_with_element(p, NULL, &ret_name, &ret_sig, &ret_info);
        if (ret_type == TYPE_FUNCTION && ret_sig && !ret_info) {
            ret_info = calloc(1, sizeof(*ret_info));
            if (!ret_info) {
                fprintf(stderr, "I cannot allocate an effect result signature.\n");
                exit(EXIT_FAILURE);
            }
            ret_info->base_type = TYPE_FUNCTION;
            ret_info->fn_sig = ret_sig;
        }
        op_return_type_infos[op_count] = ret_info;
        op_return_types[op_count] = ret_type;
        op_return_type_names[op_count] = ret_name;

        op_count++;

        /* Optional comma between operations */
        if (match(p, TOKEN_COMMA)) {
            advance(p);
        }
    }

    if (!expect(p, TOKEN_RBRACE, "Expected '}' to close effect declaration")) {
        goto effect_error;
    }

    {
        ASTNode *node = create_node(AST_EFFECT_DECL, line, column);
        node->as.effect_decl.effect_name = effect_name;
        node->as.effect_decl.op_count = op_count;
        node->as.effect_decl.op_names = op_names;
        node->as.effect_decl.op_params = op_params;
        node->as.effect_decl.op_param_counts = op_param_counts;
        node->as.effect_decl.op_return_types = op_return_types;
        node->as.effect_decl.op_return_type_infos = op_return_type_infos;
        node->as.effect_decl.op_return_type_names = op_return_type_names;
        node->as.effect_decl.is_pub = is_pub;
        return node;
    }

effect_error:
    for (int i = 0; i < op_count; i++) {
        free(op_names[i]);
        free(op_params[i]);
        free(op_return_type_names[i]);
        free_type_info(op_return_type_infos[i]);
    }
    free(op_names);
    free(op_params);
    free(op_param_counts);
    free(op_return_types);
    free(op_return_type_infos);
    free(op_return_type_names);
    free(effect_name);
    return NULL;
}

/* Parse handle expression:
 *   handle { body_expr } with {
 *     print s -> { ... }
 *     read () -> { ... }
 *   }
 */
static ASTNode *parse_handle_expr(Stage1Parser *p) {
    int line = current_token(p)->line;
    int column = current_token(p)->column;

    if (!expect(p, TOKEN_HANDLE, "Expected 'handle'")) return NULL;

    /* I retain braced bodies as expression blocks, like handler arms. */
    ASTNode *body = NULL;
    bool brace_form = match(p, TOKEN_LBRACE);
    if (brace_form) {
        body = parse_block(p);
        if (!body) return NULL;
    } else {
        /* Bare expression form: handle (fn args) with { ... } */
        body = parse_expression(p);
        if (!body) {
            parser_error(p, current_token(p)->line, current_token(p)->column,
                "Error at line %d, column %d: Expected expression after 'handle'\n",
                current_token(p)->line, current_token(p)->column);
            return NULL;
        }
    }

    if (!expect(p, TOKEN_WITH, "Expected 'with' after handle body")) {
        free_ast(body);
        return NULL;
    }

    if (!expect(p, TOKEN_LBRACE, "Expected '{' after 'with'")) {
        free_ast(body);
        return NULL;
    }

    int capacity = 8;
    char **handler_op_names = malloc(sizeof(char*) * capacity);
    char ***handler_param_names = malloc(sizeof(char**) * capacity);
    int *handler_param_counts = malloc(sizeof(int) * capacity);
    ASTNode **handler_bodies = malloc(sizeof(ASTNode*) * capacity);
    int handler_count = 0;

    while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
        if (handler_count >= capacity) {
            capacity *= 2;
            handler_op_names = realloc(handler_op_names, sizeof(char*) * capacity);
            handler_param_names = realloc(handler_param_names, sizeof(char**) * capacity);
            handler_param_counts = realloc(handler_param_counts, sizeof(int) * capacity);
            handler_bodies = realloc(handler_bodies, sizeof(ASTNode*) * capacity);
        }

        /* op_name param1 param2 -> body */
        if (!match(p, TOKEN_IDENTIFIER)) {
            parser_error(p, current_token(p)->line, current_token(p)->column,
                "Error at line %d, column %d: Expected operation name in handler\n",
                current_token(p)->line, current_token(p)->column);
            goto handle_error;
        }
        handler_op_names[handler_count] = strdup(current_token(p)->value);
        advance(p);

        /* Parse parameter names until '->' */
        int pcap = 4;
        char **pnames = malloc(sizeof(char*) * pcap);
        int pcount = 0;

        while (!match(p, TOKEN_ARROW) && !match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
            if (pcount >= pcap) {
                pcap *= 2;
                pnames = realloc(pnames, sizeof(char*) * pcap);
            }
            /* Accept '()' as zero-param syntax */
            if (match(p, TOKEN_LPAREN)) {
                advance(p);
                if (match(p, TOKEN_RPAREN)) advance(p);
                continue;
            }
            if (match(p, TOKEN_IDENTIFIER)) {
                pnames[pcount++] = strdup(current_token(p)->value);
                advance(p);
            } else {
                /* Skip unexpected token */
                advance(p);
            }
        }
        handler_param_names[handler_count] = pnames;
        handler_param_counts[handler_count] = pcount;

        if (!expect(p, TOKEN_ARROW, "Expected '->' in handler")) {
            goto handle_error;
        }

        /* Parse handler body */
        ASTNode *hbody = NULL;
        if (match(p, TOKEN_LBRACE)) {
            hbody = parse_block(p);
        } else {
            hbody = parse_expression(p);
        }
        if (!hbody) {
            parser_error(p, current_token(p)->line, current_token(p)->column,
                "Error at line %d, column %d: Expected handler body\n",
                current_token(p)->line, current_token(p)->column);
            goto handle_error;
        }
        handler_bodies[handler_count] = hbody;
        handler_count++;
    }

    if (!expect(p, TOKEN_RBRACE, "Expected '}' to close handler")) {
        goto handle_error;
    }

    {
        ASTNode *node = create_node(AST_HANDLE_EXPR, line, column);
        node->as.handle_expr.body = body;
        node->as.handle_expr.effect_name = NULL;  /* filled by typechecker */
        node->as.handle_expr.handler_count = handler_count;
        node->as.handle_expr.handler_op_names = handler_op_names;
        node->as.handle_expr.handler_param_names = handler_param_names;
        node->as.handle_expr.handler_param_counts = handler_param_counts;
        node->as.handle_expr.handler_bodies = handler_bodies;
        return node;
    }

handle_error:
    free_ast(body);
    for (int i = 0; i < handler_count; i++) {
        free(handler_op_names[i]);
        for (int j = 0; j < handler_param_counts[i]; j++) free(handler_param_names[i][j]);
        free(handler_param_names[i]);
        free_ast(handler_bodies[i]);
    }
    free(handler_op_names);
    free(handler_param_names);
    free(handler_param_counts);
    free(handler_bodies);
    return NULL;
}

/* Parse union definition */
static ASTNode *parse_union_def(Stage1Parser *p) {
    int line = current_token(p)->line;
    int column = current_token(p)->column;
    
    if (!expect(p, TOKEN_UNION, "Expected 'union'")) {
        return NULL;
    }
    
    /* Get union name */
    if (!match(p, TOKEN_IDENTIFIER)) {
        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected union name\n",
                current_token(p)->line, current_token(p)->column);
        return NULL;
    }
    char *union_name = strdup(current_token(p)->value);
    advance(p);
    
    /* Parse optional generic parameters: <T, E> */
    char **generic_params = NULL;
    int generic_param_count = 0;
    
    if (match(p, TOKEN_LT)) {
        advance(p);  /* consume '<' */
        
        int capacity = 4;
        generic_params = malloc(sizeof(char*) * capacity);
        
        while (!match(p, TOKEN_GT) && !match(p, TOKEN_EOF)) {
            if (generic_param_count >= capacity) {
                capacity *= 2;
                generic_params = realloc(generic_params, sizeof(char*) * capacity);
            }
            
            if (!match(p, TOKEN_IDENTIFIER)) {
                parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected generic parameter name\n",
                        current_token(p)->line, current_token(p)->column);
                for (int i = 0; i < generic_param_count; i++) {
                    free(generic_params[i]);
                }
                free(generic_params);
                free(union_name);
                return NULL;
            }
            
            generic_params[generic_param_count] = strdup(current_token(p)->value);
            generic_param_count++;
            advance(p);
            
            /* Optional comma between parameters */
            if (match(p, TOKEN_COMMA)) {
                advance(p);
            }
        }
        
        if (!expect(p, TOKEN_GT, "Expected '>' after generic parameters")) {
            for (int i = 0; i < generic_param_count; i++) {
                free(generic_params[i]);
            }
            free(generic_params);
            free(union_name);
            return NULL;
        }
    }
    
    /* Expect opening brace */
    if (!expect(p, TOKEN_LBRACE, "Expected '{' after union name")) {
        for (int i = 0; i < generic_param_count; i++) {
            free(generic_params[i]);
        }
        free(generic_params);
        free(union_name);
        return NULL;
    }
    
    /* Parse variants */
    int capacity = 8;
    int count = 0;
    char **variant_names = malloc(sizeof(char*) * capacity);
    int *variant_field_counts = malloc(sizeof(int) * capacity);
    char ***variant_field_names = malloc(sizeof(char**) * capacity);
    Type **variant_field_types = malloc(sizeof(Type*) * capacity);
    char ***variant_field_type_names = malloc(sizeof(char**) * capacity);
    TypeInfo ***variant_field_type_info = malloc(sizeof(TypeInfo**) * capacity);
    
    while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
        if (count >= capacity) {
            capacity *= 2;
            variant_names = realloc(variant_names, sizeof(char*) * capacity);
            variant_field_counts = realloc(variant_field_counts, sizeof(int) * capacity);
            variant_field_names = realloc(variant_field_names, sizeof(char**) * capacity);
            variant_field_types = realloc(variant_field_types, sizeof(Type*) * capacity);
            variant_field_type_names = realloc(variant_field_type_names, sizeof(char**) * capacity);
            variant_field_type_info = realloc(variant_field_type_info, sizeof(TypeInfo**) * capacity);
        }
        
        /* Parse variant name */
        if (!match(p, TOKEN_IDENTIFIER)) {
            parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected variant name\n",
                    current_token(p)->line, current_token(p)->column);
            break;
        }
        variant_names[count] = strdup(current_token(p)->value);
        advance(p);
        
        /* Expect opening brace for variant fields */
        if (!expect(p, TOKEN_LBRACE, "Expected '{' after variant name")) {
            free(variant_names[count]);
            break;
        }
        
        /* Parse variant fields (like struct fields) */
        int field_capacity = 4;
        int field_count = 0;
        char **field_names = malloc(sizeof(char*) * field_capacity);
        Type *field_types = malloc(sizeof(Type) * field_capacity);
        char **field_type_names = malloc(sizeof(char*) * field_capacity);
        TypeInfo **field_type_info = malloc(sizeof(TypeInfo*) * field_capacity);
        
        while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
            if (field_count >= field_capacity) {
                field_capacity *= 2;
                field_names = realloc(field_names, sizeof(char*) * field_capacity);
                field_types = realloc(field_types, sizeof(Type) * field_capacity);
                field_type_names = realloc(field_type_names, sizeof(char*) * field_capacity);
                field_type_info = realloc(field_type_info, sizeof(TypeInfo*) * field_capacity);
            }
            
            /* Parse field name */
            if (!match(p, TOKEN_IDENTIFIER)) {
                parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected field name\n",
                        current_token(p)->line, current_token(p)->column);
                break;
            }
            field_names[field_count] = strdup(current_token(p)->value);
            advance(p);
            
            /* Expect colon */
            if (!expect(p, TOKEN_COLON, "Expected ':' after field name")) {
                free(field_names[field_count]);
                break;
            }
            
            /* Parse field type - capture type name for struct/union types */
            char *type_param_name = NULL;
            TypeInfo *info = NULL;
            FunctionSignature *signature = NULL;
            field_types[field_count] = parse_type_with_element(p, NULL, &type_param_name, &signature, &info);
            if (!info) {
                info = calloc(1, sizeof(*info));
                info->base_type = field_types[field_count];
                info->generic_name = type_param_name ? strdup(type_param_name) : NULL;
                info->fn_sig = signature;
            }
            field_type_info[field_count] = info;
            field_type_names[field_count] = type_param_name;  /* May be NULL for primitive types */
            
            if (field_types[field_count] == TYPE_UNKNOWN) {
                free(field_names[field_count]);
                if (field_type_names[field_count]) free(field_type_names[field_count]);
                free_payload_type_info(field_type_info[field_count]);
                break;
            }
            
            field_count++;
            
            /* Optional comma between fields */
            if (match(p, TOKEN_COMMA)) {
                advance(p);
            }
        }
        
        /* Close variant fields */
        if (!expect(p, TOKEN_RBRACE, "Expected '}' after variant fields")) {
            for (int i = 0; i < field_count; i++) {
                free(field_names[i]);
                if (field_type_names[i]) free(field_type_names[i]);
                free_payload_type_info(field_type_info[i]);
            }
            free(field_names);
            free(field_types);
            free(field_type_names);
            free(field_type_info);
            free(variant_names[count]);
            break;
        }
        
        variant_field_counts[count] = field_count;
        variant_field_names[count] = field_names;
        variant_field_types[count] = field_types;
        variant_field_type_names[count] = field_type_names;
        variant_field_type_info[count] = field_type_info;
        count++;
        
        /* Optional comma between variants */
        if (match(p, TOKEN_COMMA)) {
            advance(p);
        }
    }
    
    /* Close union definition */
    if (!expect(p, TOKEN_RBRACE, "Expected '}' after union variants")) {
        free(union_name);
        for (int i = 0; i < count; i++) {
            free(variant_names[i]);
            for (int j = 0; j < variant_field_counts[i]; j++) {
                free(variant_field_names[i][j]);
                free(variant_field_type_names[i][j]);
                free_payload_type_info(variant_field_type_info[i][j]);
            }
            free(variant_field_names[i]);
            free(variant_field_types[i]);
            free(variant_field_type_names[i]);
            free(variant_field_type_info[i]);
        }
        free(variant_names);
        free(variant_field_counts);
        free(variant_field_names);
        free(variant_field_types);
        free(variant_field_type_names);
        free(variant_field_type_info);
        for (int i = 0; i < generic_param_count; i++) {
            free(generic_params[i]);
        }
        free(generic_params);
        return NULL;
    }
    
    /* Create AST node */
    ASTNode *node = create_node(AST_UNION_DEF, line, column);
    node->as.union_def.name = union_name;
    node->as.union_def.variant_names = variant_names;
    node->as.union_def.variant_field_counts = variant_field_counts;
    node->as.union_def.variant_field_names = variant_field_names;
    node->as.union_def.variant_field_types = variant_field_types;
    node->as.union_def.variant_field_type_names = variant_field_type_names;
    node->as.union_def.variant_field_type_info = variant_field_type_info;
    node->as.union_def.variant_count = count;
    node->as.union_def.generic_params = generic_params;
    node->as.union_def.generic_param_count = generic_param_count;
    
    return node;
}

/* Parse match expression */
static ASTNode *parse_match_expr(Stage1Parser *p) {
    Token *tok = current_token(p);
    if (!tok) {
        parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) in parse_match_expr\n");
        return NULL;
    }
    int line = tok->line;
    int column = tok->column;
    
    if (!expect(p, TOKEN_MATCH, "Expected 'match'")) {
        return NULL;
    }
    
    /* Parse expression to match on */
    ASTNode *expr = parse_expression(p);
    if (!expr) {
        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected expression after 'match'\n",
                current_token(p)->line, current_token(p)->column);
        return NULL;
    }
    
    /* Expect opening brace */
    if (!expect(p, TOKEN_LBRACE, "Expected '{' after match expression")) {
        free_ast(expr);
        return NULL;
    }
    
    /* Parse match arms */
    int capacity = 4;
    int count = 0;
    char **pattern_variants = malloc(sizeof(char*) * capacity);
    char **pattern_bindings = malloc(sizeof(char*) * capacity);
    ASTNode **arm_bodies = malloc(sizeof(ASTNode*) * capacity);
    ASTNode **guard_exprs = malloc(sizeof(ASTNode*) * capacity);

    while (!match(p, TOKEN_RBRACE) && !match(p, TOKEN_EOF)) {
        if (count >= capacity) {
            capacity *= 2;
            pattern_variants = realloc(pattern_variants, sizeof(char*) * capacity);
            pattern_bindings = realloc(pattern_bindings, sizeof(char*) * capacity);
            arm_bodies = realloc(arm_bodies, sizeof(ASTNode*) * capacity);
            guard_exprs = realloc(guard_exprs, sizeof(ASTNode*) * capacity);
        }
        guard_exprs[count] = NULL;  /* Default: no guard */

        /* Parse pattern: VariantName(binding),  wildcard: _,  or integer literal: 42 */
        int is_int_arm = match(p, TOKEN_NUMBER);
        if (!is_int_arm && !match(p, TOKEN_IDENTIFIER)) {
            parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected variant name or integer in match pattern\n",
                    current_token(p)->line, current_token(p)->column);
            break;
        }

        if (is_int_arm) {
            /* Integer literal arm: 42 => { body } — no binding */
            char int_pattern[64];
            snprintf(int_pattern, sizeof(int_pattern), "INT:%s", current_token(p)->value);
            pattern_variants[count] = strdup(int_pattern);
            advance(p);
            pattern_bindings[count] = strdup("_");

            /* Optional guard: if <expr> */
            if (match(p, TOKEN_IF)) {
                advance(p);
                guard_exprs[count] = parse_expression(p);
                if (!guard_exprs[count]) {
                    free(pattern_variants[count]);
                    free(pattern_bindings[count]);
                    break;
                }
            }

            if (!expect(p, TOKEN_ARROW, "Expected '=>' after integer pattern in match")) {
                free(pattern_variants[count]);
                free(pattern_bindings[count]);
                if (guard_exprs[count]) free_ast(guard_exprs[count]);
                break;
            }
        } else {
            pattern_variants[count] = strdup(current_token(p)->value);
            advance(p);

        if (strcmp(pattern_variants[count], "_") == 0) {
            /* Wildcard arm: _ => { body }  — no binding parens */
            pattern_bindings[count] = strdup("_");

            /* Optional guard: if <expr> */
            if (match(p, TOKEN_IF)) {
                advance(p);
                guard_exprs[count] = parse_expression(p);
                if (!guard_exprs[count]) {
                    free(pattern_variants[count]);
                    free(pattern_bindings[count]);
                    break;
                }
            }

            /* Expect arrow */
            if (!expect(p, TOKEN_ARROW, "Expected '=>' after '_' in match")) {
                free(pattern_variants[count]);
                free(pattern_bindings[count]);
                if (guard_exprs[count]) free_ast(guard_exprs[count]);
                break;
            }
        } else if (match(p, TOKEN_BAR)) {
            /* Or-pattern: A | B | C => { body }  — no binding, encode as "OR:A:B:C" */
            char or_buf[512];
            snprintf(or_buf, sizeof(or_buf), "OR:%s", pattern_variants[count]);
            free(pattern_variants[count]);
            while (match(p, TOKEN_BAR)) {
                advance(p);  /* consume | */
                if (!match(p, TOKEN_IDENTIFIER)) {
                    parser_error(p, current_token(p)->line, current_token(p)->column,
                        "Error at line %d, column %d: Expected variant name after '|' in or-pattern\n",
                        current_token(p)->line, current_token(p)->column);
                    break;
                }
                size_t remaining = sizeof(or_buf) - strlen(or_buf) - 1;
                strncat(or_buf, ":", remaining);
                remaining = sizeof(or_buf) - strlen(or_buf) - 1;
                strncat(or_buf, current_token(p)->value, remaining);
                advance(p);
            }
            pattern_variants[count] = strdup(or_buf);
            pattern_bindings[count] = strdup("_");

            /* Optional guard: if <expr> */
            if (match(p, TOKEN_IF)) {
                advance(p);
                guard_exprs[count] = parse_expression(p);
                if (!guard_exprs[count]) {
                    free(pattern_variants[count]);
                    free(pattern_bindings[count]);
                    break;
                }
            }

            /* Expect arrow */
            if (!expect(p, TOKEN_ARROW, "Expected '=>' after or-pattern in match")) {
                free(pattern_variants[count]);
                free(pattern_bindings[count]);
                if (guard_exprs[count]) free_ast(guard_exprs[count]);
                break;
            }
        } else {
            /* Normal arm: VariantName(binding) => { body } */

            /* Expect opening paren for binding */
            if (!expect(p, TOKEN_LPAREN, "Expected '(' after variant name in match")) {
                free(pattern_variants[count]);
                break;
            }

            /* I retain () as an empty binding, distinct from (_) discard. */
            if (!match(p, TOKEN_IDENTIFIER) && !match(p, TOKEN_RPAREN)) {
                parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected binding variable in match pattern\n",
                        current_token(p)->line, current_token(p)->column);
                free(pattern_variants[count]);
                break;
            }
            pattern_bindings[count] = strdup(match(p, TOKEN_RPAREN) ? "" : current_token(p)->value);
            if (!pattern_bindings[count]) {
                parser_error(p, current_token(p)->line, current_token(p)->column,
                             "I cannot retain this match binding.\n");
                free(pattern_variants[count]);
                break;
            }
            if (!match(p, TOKEN_RPAREN)) advance(p);

            /* Expect closing paren */
            if (!expect(p, TOKEN_RPAREN, "Expected ')' after binding variable")) {
                free(pattern_variants[count]);
                free(pattern_bindings[count]);
                break;
            }

            /* Optional guard: if <expr> */
            if (match(p, TOKEN_IF)) {
                advance(p);
                guard_exprs[count] = parse_expression(p);
                if (!guard_exprs[count]) {
                    free(pattern_variants[count]);
                    free(pattern_bindings[count]);
                    break;
                }
            }

            /* Expect arrow */
            if (!expect(p, TOKEN_ARROW, "Expected '=>' after match pattern")) {
                free(pattern_variants[count]);
                free(pattern_bindings[count]);
                if (guard_exprs[count]) free_ast(guard_exprs[count]);
                break;
            }
        }
        } /* end else (not is_int_arm) */
        
        /* Parse arm body - should be an expression or block */
        if (match(p, TOKEN_LBRACE)) {
            arm_bodies[count] = parse_block(p);
        } else {
            arm_bodies[count] = parse_expression(p);
            /* I keep retained payload bindings inside this complete expression. */
            Token *arm_end = current_token(p);
            if (arm_bodies[count] && arm_end) {
                arm_bodies[count]->scope_end_line = arm_end->line;
                arm_bodies[count]->scope_end_column = arm_end->column;
            }
        }
        
        if (!arm_bodies[count]) {
            free(pattern_variants[count]);
            free(pattern_bindings[count]);
            break;
        }
        
        count++;
        
        /* Optional comma between arms */
        if (match(p, TOKEN_COMMA)) {
            advance(p);
        }
    }
    
    /* Close match expression */
    if (!expect(p, TOKEN_RBRACE, "Expected '}' after match arms")) {
        free_ast(expr);
        for (int i = 0; i < count; i++) {
            free(pattern_variants[i]);
            free(pattern_bindings[i]);
            free_ast(arm_bodies[i]);
            if (guard_exprs[i]) free_ast(guard_exprs[i]);
        }
        free(pattern_variants);
        free(pattern_bindings);
        free(arm_bodies);
        free(guard_exprs);
        return NULL;
    }
    
    /* Create match expression node */
    ASTNode *match_node = create_node(AST_MATCH, line, column);
    match_node->as.match_expr.expr = expr;
    match_node->as.match_expr.arm_count = count;
    match_node->as.match_expr.pattern_variants = pattern_variants;
    match_node->as.match_expr.pattern_bindings = pattern_bindings;
    match_node->as.match_expr.arm_bodies = arm_bodies;
    match_node->as.match_expr.guard_exprs = guard_exprs;
    match_node->as.match_expr.union_type_name = NULL;  /* Will be filled during typechecking */
    match_node->as.match_expr.checked_scrutinee_type = TYPE_UNKNOWN;
    match_node->as.match_expr.scrutinee_type_checked = false;
    match_node->as.match_expr.checked_coverage = 0;

    return match_node;
}

/* Helper to free precondition assert nodes on error */
static void free_precondition_asserts(ASTNode **nodes, int count) {
    if (!nodes) {
        return;
    }
    for (int i = 0; i < count; i++) {
        if (nodes[i]) {
            free_ast(nodes[i]);
        }
    }
    free(nodes);
}

/* Forward declaration for clone_ast_node */
static ASTNode *clone_ast_node(const ASTNode *node);

/* Helper to clone an AST node (deep copy) */
static ASTNode *clone_ast_node(const ASTNode *node) {
    if (!node) {
        return NULL;
    }

    ASTNode *cloned = calloc(1, sizeof(*cloned));
    if (!cloned) {
        return NULL;
    }

    cloned->type = node->type;
    cloned->line = node->line;
    cloned->column = node->column;
    cloned->contextual_func_name = node->contextual_func_name ? strdup(node->contextual_func_name) : NULL;
    switch (node->type) {
        case AST_SERVICE_DECL:
            cloned->as.service_decl = node->as.service_decl;
            cloned->as.service_decl.interface_id = strdup(node->as.service_decl.interface_id);
            cloned->as.service_decl.document_path = strdup(node->as.service_decl.document_path);
            if (!cloned->as.service_decl.interface_id || !cloned->as.service_decl.document_path) {
                free_ast(cloned);
                return NULL;
            }
            break;
        case AST_NUMBER:
            cloned->as.number = node->as.number;
            break;
        case AST_FLOAT:
            cloned->as.float_val = node->as.float_val;
            break;
        case AST_STRING:
            cloned->as.string_val = node->as.string_val ? strdup(node->as.string_val) : NULL;
            break;
        case AST_BOOL:
            cloned->as.bool_val = node->as.bool_val;
            break;
        case AST_IDENTIFIER:
            cloned->as.identifier = node->as.identifier ? strdup(node->as.identifier) : NULL;
            break;
        case AST_PREFIX_OP:
            cloned->as.prefix_op.op = node->as.prefix_op.op;
            cloned->as.prefix_op.arg_count = node->as.prefix_op.arg_count;
            cloned->as.prefix_op.args = malloc(sizeof(ASTNode*) * node->as.prefix_op.arg_count);
            for (int i = 0; i < node->as.prefix_op.arg_count; i++) {
                cloned->as.prefix_op.args[i] = clone_ast_node(node->as.prefix_op.args[i]);
            }
            break;
        case AST_CALL:
            if (node->as.call.name) {
                cloned->as.call.name = strdup(node->as.call.name);
            }
            cloned->as.call.func_expr = clone_ast_node(node->as.call.func_expr);
            cloned->as.call.checked_signature = copy_function_signature(node->as.call.checked_signature);
            cloned->as.call.borrow_mode = node->as.call.borrow_mode;
            cloned->as.call.arg_count = node->as.call.arg_count;
            cloned->as.call.args = malloc(sizeof(ASTNode*) * node->as.call.arg_count);
            for (int i = 0; i < node->as.call.arg_count; i++) {
                cloned->as.call.args[i] = clone_ast_node(node->as.call.args[i]);
            }
            break;
        case AST_ASSERT:
            cloned->as.assert.condition = clone_ast_node(node->as.assert.condition);
            break;
        /* Add more cases as needed */
        default:
            /* For unhandled types, just copy the node structure */
            /* This is a simplified implementation - full implementation would handle all types */
            break;
    }

    return cloned;
}

/* Helper to substitute an identifier in an AST (replaces old_name with new_name) */
static void substitute_identifier(ASTNode *node, const char *old_name, const char *new_name) {
    if (!node || !old_name || !new_name) {
        return;
    }

    switch (node->type) {
        case AST_IDENTIFIER:
            if (node->as.identifier && strcmp(node->as.identifier, old_name) == 0) {
                free(node->as.identifier);
                node->as.identifier = strdup(new_name);
            }
            break;
        case AST_PREFIX_OP:
            for (int i = 0; i < node->as.prefix_op.arg_count; i++) {
                substitute_identifier(node->as.prefix_op.args[i], old_name, new_name);
            }
            break;
        case AST_CALL:
            if (node->as.call.func_expr) {
                substitute_identifier(node->as.call.func_expr, old_name, new_name);
            }
            for (int i = 0; i < node->as.call.arg_count; i++) {
                substitute_identifier(node->as.call.args[i], old_name, new_name);
            }
            break;
        case AST_ASSERT:
            substitute_identifier(node->as.assert.condition, old_name, new_name);
            break;
        /* Add more cases as needed */
        default:
            break;
    }
}

/* Helper to recursively update line/column in an AST (for postcondition injection) */
static void update_ast_location(ASTNode *node, int line, int column) {
    if (!node) return;
    
    node->line = line;
    node->column = column;
    
    switch (node->type) {
        case AST_PREFIX_OP:
            for (int i = 0; i < node->as.prefix_op.arg_count; i++) {
                update_ast_location(node->as.prefix_op.args[i], line, column);
            }
            break;
        case AST_CALL:
            if (node->as.call.func_expr) {
                update_ast_location(node->as.call.func_expr, line, column);
            }
            for (int i = 0; i < node->as.call.arg_count; i++) {
                update_ast_location(node->as.call.args[i], line, column);
            }
            break;
        case AST_ASSERT:
            update_ast_location(node->as.assert.condition, line, column);
            break;
        case AST_IDENTIFIER:
        case AST_NUMBER:
        case AST_FLOAT:
        case AST_STRING:
        case AST_BOOL:
            /* Leaf nodes - just update the location (already done above) */
            break;
        default:
            /* For other node types, location is already updated */
            break;
    }
}

/* Helper to inject postconditions before a return statement */
static ASTNode *inject_postconditions_at_return(ASTNode *return_node, ASTNode **postconditions, int postcondition_count, Type return_type) {
    if (!return_node || return_node->type != AST_RETURN || postcondition_count == 0) {
        return return_node;
    }

    /* For void returns, no postcondition injection needed (can't reference result) */
    if (return_type == TYPE_VOID || !return_node->as.return_stmt.value) {
        return return_node;
    }

    /* Create a block to hold: let __result = expr; assert...; return __result */
    ASTNode *block = create_node(AST_BLOCK, return_node->line, return_node->column);
    block->as.block.count = postcondition_count + 2;  /* let + asserts + return */
    block->as.block.statements = malloc(sizeof(ASTNode*) * block->as.block.count);

    /* Create: let __result = <return_value> */
    ASTNode *let_node = create_node(AST_LET, return_node->line, return_node->column);
    let_node->as.let.name = strdup("__result");
    let_node->as.let.value = return_node->as.return_stmt.value;
    let_node->as.let.is_mut = false;
    let_node->as.let.var_type = return_type;
    let_node->as.let.type_name = NULL;
    let_node->as.let.element_type = TYPE_UNKNOWN;
    let_node->as.let.fn_sig = NULL;
    let_node->as.let.type_info = NULL;
    block->as.block.statements[0] = let_node;

    /* Clone, substitute, and update line numbers for postconditions */
    for (int i = 0; i < postcondition_count; i++) {
        ASTNode *postcond = clone_ast_node(postconditions[i]);
        substitute_identifier(postcond, "result", "__result");
        /* Update line/column to match return statement location, so typechecker 
         * visibility checks work correctly (__result is defined at return's line) */
        postcond->line = return_node->line;
        postcond->column = return_node->column;
        if (postcond->as.assert.condition) {
            /* Also update the condition's source location */
            update_ast_location(postcond->as.assert.condition, return_node->line, return_node->column);
        }
        block->as.block.statements[i + 1] = postcond;
    }

    /* Create: return __result */
    ASTNode *new_return = create_node(AST_RETURN, return_node->line, return_node->column);
    ASTNode *result_ref = create_node(AST_IDENTIFIER, return_node->line, return_node->column);
    result_ref->as.identifier = strdup("__result");
    new_return->as.return_stmt.value = result_ref;
    block->as.block.statements[postcondition_count + 1] = new_return;

    /* Free the original return node structure (but not its value, which we moved) */
    free(return_node);

    return block;
}

/* Returns true if an AST node type is a value-producing expression */
bool ast_is_value_expression(ASTNodeType type) {
    switch (type) {
        case AST_NUMBER:
        case AST_FLOAT:
        case AST_STRING:
        case AST_BOOL:
        case AST_IDENTIFIER:
        case AST_PREFIX_OP:
        case AST_CALL:
        case AST_MODULE_QUALIFIED_CALL:
        case AST_ARRAY_LITERAL:
        case AST_COND:
        case AST_STRUCT_LITERAL:
        case AST_FIELD_ACCESS:
        case AST_UNION_CONSTRUCT:
        case AST_MATCH:
        case AST_TUPLE_LITERAL:
        case AST_TUPLE_INDEX:
        case AST_QUALIFIED_NAME:
        case AST_TRY_OP:
        case AST_EFFECT_OP:
        case AST_HANDLE_EXPR:
        case AST_EFFECT_HANDLER:
        case AST_AWAIT:
            return true;
        default:
            return false;
    }
}

/* I recognize definite function exits, without assuming that loops terminate. */
bool ast_always_returns(const ASTNode *node) {
    if (!node) return false;
    if (node->type == AST_RETURN) return true;
    if (node->type == AST_IF)
        return ast_always_returns(node->as.if_stmt.then_branch) &&
               ast_always_returns(node->as.if_stmt.else_branch);
    if (node->type == AST_BLOCK) {
        for (int i = 0; i < node->as.block.count; i++)
            if (ast_always_returns(node->as.block.statements[i])) return true;
    }
    return false;
}

/* I enumerate value alternatives without evaluating conditions or changing scope. */
int ast_value_branch_count(const ASTNode *node) {
    if (!node) return 0;
    switch (node->type) {
        case AST_IF: return 2;
        case AST_COND: return node->as.cond_expr.clause_count + 1;
        case AST_MATCH: return node->as.match_expr.arm_count;
        case AST_BLOCK: return node->as.block.count ? 1 : 0;
        default: return 0;
    }
}

ASTNode *ast_value_branch(ASTNode *node, int index) {
    if (!node || index < 0 || index >= ast_value_branch_count(node)) return NULL;
    switch (node->type) {
        case AST_IF: return index ? node->as.if_stmt.else_branch : node->as.if_stmt.then_branch;
        case AST_COND:
            return index == node->as.cond_expr.clause_count ? node->as.cond_expr.else_value
                : node->as.cond_expr.values[index];
        case AST_MATCH: return node->as.match_expr.arm_bodies[index];
        case AST_BLOCK: return node->as.block.statements[node->as.block.count - 1];
        default: return NULL;
    }
}

/* I project only destination value leaves, never conditions, call arguments or
 * preceding statements. Concrete instance context does not mutate a template. */
const TypeInfo *ast_array_value_context(ASTNode *value, const TypeInfo *expected,
                                         ASTNode *target) {
    if (!value || !expected) return NULL;
    if (value == target) return expected;
    if (value->type == AST_ARRAY_LITERAL && expected->base_type == TYPE_ARRAY) {
        for (int i = 0; i < value->as.array_literal.element_count; ++i) {
            const TypeInfo *info = ast_array_value_context(value->as.array_literal.elements[i],
                                                       expected->element_type, target);
            if (info) return info;
        }
    }
    for (int i = 0; i < ast_value_branch_count(value); ++i) {
        const TypeInfo *info = ast_array_value_context(ast_value_branch(value, i), expected, target);
        if (info) return info;
    }
    return NULL;
}

/* Recursively inject implicit returns at tail positions of a block.
 * Called from parse_function when return_type is non-void.
 * Wraps bare expression statements at the end of function bodies (and
 * both branches of tail-position if/else) in an AST_RETURN node.
 */
static void inject_implicit_return(ASTNode *block) {
    if (!block || block->type != AST_BLOCK || block->as.block.count == 0) {
        return;
    }

    int last = block->as.block.count - 1;
    ASTNode *stmt = block->as.block.statements[last];
    if (!stmt) return;

    if (stmt->type != AST_MATCH && ast_is_value_expression(stmt->type)) {
        /* Wrap bare expression in return */
        ASTNode *ret = create_node(AST_RETURN, stmt->line, stmt->column);
        ret->as.return_stmt.value = stmt;
        block->as.block.statements[last] = ret;
    } else if (stmt->type == AST_IF) {
        /* Tail-position if/else: recurse into both branches */
        if (stmt->as.if_stmt.then_branch) {
            inject_implicit_return(stmt->as.if_stmt.then_branch);
        }
        if (stmt->as.if_stmt.else_branch) {
            inject_implicit_return(stmt->as.if_stmt.else_branch);
        }
    } else if (stmt->type == AST_BLOCK) {
        inject_implicit_return(stmt);
    }
    /* For other statement types (while, let, set, etc.) — no implicit return */
}

/* Helper to recursively transform return statements in a block */
static void transform_returns_in_block(ASTNode *block, ASTNode **postconditions, int postcondition_count, Type return_type) {
    if (!block || block->type != AST_BLOCK) {
        return;
    }

    for (int i = 0; i < block->as.block.count; i++) {
        ASTNode *stmt = block->as.block.statements[i];
        if (!stmt) {
            continue;
        }

        if (stmt->type == AST_RETURN) {
            /* Transform this return statement */
            block->as.block.statements[i] = inject_postconditions_at_return(stmt, postconditions, postcondition_count, return_type);
        } else if (stmt->type == AST_BLOCK) {
            /* Recursively transform nested blocks */
            transform_returns_in_block(stmt, postconditions, postcondition_count, return_type);
        } else if (stmt->type == AST_IF) {
            /* Transform returns in if branches */
            if (stmt->as.if_stmt.then_branch) {
                transform_returns_in_block(stmt->as.if_stmt.then_branch, postconditions, postcondition_count, return_type);
            }
            if (stmt->as.if_stmt.else_branch) {
                transform_returns_in_block(stmt->as.if_stmt.else_branch, postconditions, postcondition_count, return_type);
            }
        } else if (stmt->type == AST_WHILE) {
            /* Transform returns in while body */
            if (stmt->as.while_stmt.body) {
                transform_returns_in_block(stmt->as.while_stmt.body, postconditions, postcondition_count, return_type);
            }
        } else if (stmt->type == AST_FOR) {
            /* Transform returns in for body */
            if (stmt->as.for_stmt.body) {
                transform_returns_in_block(stmt->as.for_stmt.body, postconditions, postcondition_count, return_type);
            }
        }
        /* Add more statement types as needed */
    }
}

/* Parse function definition */
static ASTNode *parse_function(Stage1Parser *p, bool is_extern, bool is_pub) {
    Token *tok = current_token(p);
    if (!tok) {
        parser_error(p, 0, 0, "Error: Stage1Parser reached invalid state (NULL token) in parse_function\n");
        return NULL;
    }
    int line = tok->line;
    int column = tok->column;

    if (!expect(p, TOKEN_FN, "Expected 'fn'")) {
        return NULL;
    }

    if (!(match(p, TOKEN_IDENTIFIER) || match(p, TOKEN_SET))) {
        parser_error(p, line, column, "Error at line %d, column %d: Expected function name\n", line, column);
        return NULL;
    }
    char *name = strdup(current_token(p)->value);
    advance(p);

    if (!expect(p, TOKEN_LPAREN, "Expected '(' after function name")) {
        free(name);
        return NULL;
    }

    Parameter *params;
    int param_count;
    if (!parse_parameters(p, &params, &param_count)) {
        free(name);
        return NULL;
    }

    if (!expect(p, TOKEN_RPAREN, "Expected ')' after parameters")) {
        free(name);
        free_parser_parameters(params, param_count);
        return NULL;
    }

    if (!expect(p, TOKEN_ARROW, "Expected '->' after parameters")) {
        free(name);
        free_parser_parameters(params, param_count);
        return NULL;
    }

    /* Parse return type and capture struct/generic type name and TypeInfo if applicable */
    char *return_struct_name = NULL;
    FunctionSignature *return_fn_sig = NULL;
    TypeInfo *return_type_info = NULL;
    Type return_element_type = TYPE_UNKNOWN;
    Type return_type = parse_type_with_element(p, &return_element_type, &return_struct_name, &return_fn_sig, &return_type_info);
    
    /* For non-generic structs, we still need to capture the name */
    if (return_type == TYPE_STRUCT && !return_struct_name) {
        /* Go back one token to get the struct name */
        if (p->pos > 0 && p->pos <= p->count) {
            Token *prev_token = &p->tokens[p->pos - 1];
            if (prev_token && prev_token->token_type == TOKEN_IDENTIFIER) {
                return_struct_name = strdup(prev_token->value);
            }
        }
    }

    /* Parse optional ! EffectName effect annotations */
    char **effect_names = NULL;
    int effect_count = 0;
    int effect_capacity = 0;
    while (match(p, TOKEN_NOT)) {
        Token *bang = current_token(p);
        advance(p);  /* consume '!' */
        if (!match(p, TOKEN_IDENTIFIER)) {
            parser_error(p, bang->line, bang->column,
                         "Error at line %d, column %d: Expected effect name after '!'\n",
                         bang->line, bang->column);
            break;
        }
        if (effect_count >= effect_capacity) {
            effect_capacity = effect_capacity ? effect_capacity * 2 : 4;
            effect_names = realloc(effect_names, sizeof(char *) * (size_t)effect_capacity);
        }
        effect_names[effect_count++] = strdup(current_token(p)->value);
        advance(p);
    }

    ASTNode **preconditions = NULL;
    int precondition_count = 0;
    int precondition_capacity = 0;

    while (match(p, TOKEN_REQUIRES)) {
        Token *req_tok = current_token(p);
        advance(p);  /* consume 'requires' */

        ASTNode *condition = parse_expression(p);
        if (!condition) {
            free(name);
            free_parser_parameters(params, param_count);
            if (return_struct_name) free(return_struct_name);
            free_precondition_asserts(preconditions, precondition_count);
            return NULL;
        }

        ASTNode *assert_node = create_node(AST_ASSERT, req_tok->line, req_tok->column);
        assert_node->as.assert.condition = condition;

        if (precondition_count >= precondition_capacity) {
            precondition_capacity = precondition_capacity ? precondition_capacity * 2 : 4;
            preconditions = realloc(preconditions, sizeof(ASTNode*) * precondition_capacity);
        }
        preconditions[precondition_count++] = assert_node;
    }

    /* Parse optional 'ensures' clauses (postconditions) */
    ASTNode **postconditions = NULL;
    int postcondition_count = 0;
    int postcondition_capacity = 0;

    while (match(p, TOKEN_ENSURES)) {
        Token *ens_tok = current_token(p);
        advance(p);  /* consume 'ensures' */

        ASTNode *condition = parse_expression(p);
        if (!condition) {
            free(name);
            free_parser_parameters(params, param_count);
            if (return_struct_name) free(return_struct_name);
            free_precondition_asserts(preconditions, precondition_count);
            free_precondition_asserts(postconditions, postcondition_count);
            return NULL;
        }

        ASTNode *assert_node = create_node(AST_ASSERT, ens_tok->line, ens_tok->column);
        assert_node->as.assert.condition = condition;

        if (postcondition_count >= postcondition_capacity) {
            postcondition_capacity = postcondition_capacity ? postcondition_capacity * 2 : 4;
            postconditions = realloc(postconditions, sizeof(ASTNode*) * postcondition_capacity);
        }
        postconditions[postcondition_count++] = assert_node;
    }

    if (is_extern && (precondition_count > 0 || postcondition_count > 0)) {
        parser_error(p, line, column, "Error at line %d, column %d: Extern functions cannot have 'requires' or 'ensures' clauses\n",
                line, column);
        free(name);
        free_parser_parameters(params, param_count);
        if (return_struct_name) free(return_struct_name);
        free_precondition_asserts(preconditions, precondition_count);
        free_precondition_asserts(postconditions, postcondition_count);
        return NULL;
    }

    ASTNode *body = NULL;
    if (!is_extern) {
        /* Regular functions must have a body */
        body = parse_block(p);
        if (!body) {
            free(name);
            free_parser_parameters(params, param_count);
            if (return_struct_name) free(return_struct_name);
            free_precondition_asserts(preconditions, precondition_count);
            free_precondition_asserts(postconditions, postcondition_count);
            return NULL;
        }

        if (precondition_count > 0) {
            int original_count = body->as.block.count;
            ASTNode **new_statements = malloc(sizeof(ASTNode*) * (precondition_count + original_count));
            for (int i = 0; i < precondition_count; i++) {
                new_statements[i] = preconditions[i];
            }
            for (int i = 0; i < original_count; i++) {
                new_statements[precondition_count + i] = body->as.block.statements[i];
            }
            if (body->as.block.statements) {
                free(body->as.block.statements);
            }
            body->as.block.statements = new_statements;
            body->as.block.count = precondition_count + original_count;
        }

        /* Inject implicit return for the last expression in the body */
        if (return_type != TYPE_VOID) {
            inject_implicit_return(body);
        }

        /* Inject postconditions before return statements */
        if (postcondition_count > 0) {
            transform_returns_in_block(body, postconditions, postcondition_count, return_type);
        }
    }
    /* Extern functions have no body - declaration only */

    if (!is_extern && precondition_count > 0) {
        free(preconditions);
        preconditions = NULL;
    } else {
        free_precondition_asserts(preconditions, precondition_count);
        preconditions = NULL;
    }

    /* Free postconditions (they've been cloned into the AST) */
    free_precondition_asserts(postconditions, postcondition_count);
    postconditions = NULL;

    ASTNode *node = create_node(AST_FUNCTION, line, column);
    node->as.function.name = name;
    node->as.function.params = params;
    node->as.function.param_count = param_count;
    node->as.function.return_type = return_type;
    node->as.function.return_element_type = return_element_type;
    node->as.function.return_struct_type_name = return_struct_name;  /* May be NULL */
    node->as.function.return_fn_sig = return_fn_sig;  /* May be NULL */
    node->as.function.return_type_info = return_type_info;  /* May be NULL, for tuple returns */
    node->as.function.body = body;
    node->as.function.is_extern = is_extern;
    node->as.function.is_pub = is_pub;
    node->as.function.effect_names = effect_names;
    node->as.function.effect_count = effect_count;
    return node;
}

/* Parse module declaration: module my_module */
static ASTNode *parse_module_decl(Stage1Parser *p) {
    int line = current_token(p)->line;
    int column = current_token(p)->column;

    if (!expect(p, TOKEN_MODULE, "Expected 'module'")) {
        return NULL;
    }

    if (!match(p, TOKEN_IDENTIFIER)) {
        parser_error(p, line, column, "Error at line %d, column %d: Expected module name after 'module'\n", line, column);
        return NULL;
    }

    char *module_name = strdup(current_token(p)->value);
    advance(p);

    ASTNode *node = create_node(AST_MODULE_DECL, line, column);
    node->as.module_decl.name = module_name;
    node->as.module_decl.is_unsafe = false;
    return node;
}

/* Parse module import statement:
 *   - module "path.nano"
 *   - unsafe module "path.nano"
 *   - module "path.nano" as alias
 *   - unsafe module "path.nano" as alias
 *   - from "path.nano" import sym1, sym2  (legacy, will be deprecated)
 *   - from "path.nano" import *  (legacy, will be deprecated)
 *   - pub use "path.nano" as alias  (re-export, will be deprecated)
 */
static ASTNode *parse_import(Stage1Parser *p) {
    int line = current_token(p)->line;
    int column = current_token(p)->column;

    bool is_unsafe = false;
    bool is_from = false;

    /* Check for 'unsafe' prefix */
    if (match(p, TOKEN_UNSAFE)) {
        is_unsafe = true;
        advance(p);  /* consume 'unsafe' */
    }

    /* Check if this is 'use' (for pub use re-exports) */
    if (match(p, TOKEN_USE)) {
        advance(p);  /* consume 'use' (pub use for re-exports) */
    }
    /* Check if this is 'from' (selective import) */
    else if (match(p, TOKEN_FROM)) {
        is_from = true;
        advance(p);  /* consume 'from' */
    }
    /* Otherwise it must be 'module' (new syntax) or 'import' (legacy) */
    else if (!match(p, TOKEN_MODULE) && !match(p, TOKEN_IMPORT)) {
        parser_error(p, line, column, "Error at line %d, column %d: Expected 'module', 'import', 'from', or 'use'\n", line, column);
        return NULL;
    } else {
        advance(p);  /* consume 'module' or 'import' */
    }

    /* Parse module path: "module.nano" or module (identifier) */
    char *module_path = NULL;

    if (match(p, TOKEN_STRING)) {
        /* I decode path data once; expression strings remain raw in the AST. */
        const char *raw = current_token(p)->value;
        size_t length = strlen(raw);
        module_path = malloc(length + 1);
        if (!module_path) {
            parser_error(p, line, column, "I cannot allocate this module path.\n");
            return NULL;
        }
        size_t out = 0;
        for (size_t i = 0; i < length; i++) {
            char byte = raw[i];
            if (byte == '\\' && i + 1 < length) {
                byte = raw[++i];
                switch (byte) {
                    case 'n': byte = '\n'; break;
                    case 't': byte = '\t'; break;
                    case 'r': byte = '\r'; break;
                    case '0':
                        parser_error(p, line, column, "I cannot use a NUL byte in a module path.\n");
                        free(module_path);
                        return NULL;
                    case '\\': case '\'': case '"': break;
                    default: module_path[out++] = '\\'; break;
                }
            }
            module_path[out++] = byte;
        }
        module_path[out] = '\0';
        advance(p);
    } else if (match(p, TOKEN_IDENTIFIER)) {
        /* module foo (treat as "modules/foo/foo.nano") */
        const char *ident = current_token(p)->value;
        /* For bare identifiers, look in modules/ directory */
        char *path = malloc(strlen(ident) * 2 + 20);  /* "modules/X/X.nano\0" */
        snprintf(path, strlen(ident) * 2 + 20, "modules/%s/%s.nano", ident, ident);
        module_path = path;
        advance(p);
    } else {
        parser_error(p, line, column, "Error at line %d, column %d: Expected string or identifier after 'module'\n", line, column);
        return NULL;
    }

    char *module_alias = NULL;
    bool is_selective = false;
    bool is_wildcard = false;
    char **import_symbols = NULL;
    char **import_aliases = NULL;
    int import_symbol_count = 0;

    if (is_from) {
        /* from "module.nano" import sym1, sym2 or from "module.nano" import * */
        if (!expect(p, TOKEN_IMPORT, "Expected 'import' after module path in 'from' statement")) {
            free(module_path);
            return NULL;
        }

        if (match(p, TOKEN_STAR)) {
            /* Wildcard import: from "module.nano" import * */
            is_wildcard = true;
            is_selective = true;
            advance(p);
        } else {
            /* Selective import: from "module.nano" import sym1, sym2, sym3 */
            is_selective = true;
            int capacity = 8;
            import_symbols = malloc(sizeof(char*) * capacity);
            import_aliases = malloc(sizeof(char*) * capacity);
            
            while (true) {
                if (!(match(p, TOKEN_IDENTIFIER) || match(p, TOKEN_SET))) {
                    parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected symbol name after 'import'\n",
                            current_token(p)->line, current_token(p)->column);
                    free(module_path);
                    for (int i = 0; i < import_symbol_count; i++) {
                        free(import_symbols[i]);
                        if (import_aliases && import_aliases[i]) {
                            free(import_aliases[i]);
                        }
                    }
                    free(import_symbols);
                    free(import_aliases);
                    return NULL;
                }

                if (import_symbol_count >= capacity) {
                    capacity *= 2;
                    import_symbols = realloc(import_symbols, sizeof(char*) * capacity);
                    import_aliases = realloc(import_aliases, sizeof(char*) * capacity);
                }
                import_symbols[import_symbol_count] = strdup(current_token(p)->value);
                advance(p);

                /* Optional alias: from "module" import symbol as alias */
                if (match(p, TOKEN_AS)) {
                    advance(p);  /* consume "as" */
                    if (!match(p, TOKEN_IDENTIFIER)) {
                        parser_error(p, current_token(p)->line, current_token(p)->column, "Error at line %d, column %d: Expected alias name after 'as'\n",
                                current_token(p)->line, current_token(p)->column);
                        free(import_symbols[import_symbol_count]);
                        free(module_path);
                        for (int i = 0; i < import_symbol_count; i++) {
                            free(import_symbols[i]);
                            if (import_aliases && import_aliases[i]) {
                                free(import_aliases[i]);
                            }
                        }
                        free(import_symbols);
                        free(import_aliases);
                        return NULL;
                    }
                    import_aliases[import_symbol_count] = strdup(current_token(p)->value);
                    advance(p);
                } else {
                    import_aliases[import_symbol_count] = NULL;
                }
                import_symbol_count++;

                if (!match(p, TOKEN_COMMA)) {
                    break;
                }
                advance(p);  /* consume comma */
            }
        }
    } else {
        /* Regular import or pub use: Optional 'as alias' */
        if (match(p, TOKEN_AS)) {
            advance(p);  /* consume "as" keyword */
            if (!match(p, TOKEN_IDENTIFIER)) {
                parser_error(p, line, column, "Error at line %d, column %d: Expected module alias name after 'as'\n", line, column);
                free(module_path);
                return NULL;
            }
            module_alias = strdup(current_token(p)->value);
            advance(p);
        }
    }

    ASTNode *node = create_node(AST_IMPORT, line, column);
    node->as.import_stmt.module_path = module_path;
    node->as.import_stmt.module_alias = module_alias;
    node->as.import_stmt.is_unsafe = is_unsafe;  /* NEW: Track unsafe modules */
    node->as.import_stmt.is_selective = is_selective;
    node->as.import_stmt.is_wildcard = is_wildcard;
    node->as.import_stmt.is_pub_use = false;  /* Set by caller if 'pub use' */
    node->as.import_stmt.import_symbols = import_symbols;
    node->as.import_stmt.import_aliases = import_aliases;
    node->as.import_stmt.import_symbol_count = import_symbol_count;
    return node;
}

static ASTNode *parse_shadow(Stage1Parser *p) {
    int line = current_token(p)->line;
    int column = current_token(p)->column;

    if (!expect(p, TOKEN_SHADOW, "Expected 'shadow'")) {
        return NULL;
    }

    if (!match(p, TOKEN_IDENTIFIER)) {
        parser_error(p, line, column, "Error at line %d, column %d: Expected function name after 'shadow'\n", line, column);
        return NULL;
    }
    char *func_name = strdup(current_token(p)->value);
    advance(p);

    ASTNode *body = parse_block(p);
    if (!body) {
        free(func_name);
        return NULL;
    }

    ASTNode *node = create_node(AST_SHADOW, line, column);
    node->as.shadow.function_name = func_name;
    node->as.shadow.body = body;
    return node;
}

/* Parse top-level program */
/* I inspect valid parser roots: service declarations occur only at program
 * scope. Module declarations hold names, not child ASTs; imported programs are
 * separately checked by process_imports. I do not validate arbitrary forged ASTs. */
#define NL_DEFINE_AST_SERVICE_QUERY
#include "type_metadata_queries.inc"
#undef NL_DEFINE_AST_SERVICE_QUERY

static ASTNode *parse_service_declaration(Stage1Parser *p) {
    Token *start = current_token(p);
    Token *parts[5];
    for (int i = 0; i < 5; ++i) parts[i] = peek_token(p, i + 1);
    if (!parts[4] || !parts[0] || !parts[1] || !parts[2] || !parts[3] ||
        parts[0]->token_type != TOKEN_STRING ||
        parts[1]->token_type != TOKEN_IDENTIFIER || strcmp(parts[1]->value, "catalog") ||
        parts[2]->token_type != TOKEN_NUMBER || strcmp(parts[2]->value, "1") ||
        parts[3]->token_type != TOKEN_FROM || parts[4]->token_type != TOKEN_STRING) {
        parser_error(p, start->line, start->column, "I require service STRING catalog 1 from STRING.\n");
        return NULL;
    }
    Token *after = peek_token(p, 6);
    for (int i = 0; i < 5; ++i) {
        if (parts[i]->line != start->line) {
            parser_error(p, start->line, start->column, "I require one service declaration line.\n");
            return NULL;
        }
    }
    if (after && after->token_type != TOKEN_EOF && after->line == parts[4]->line) {
        parser_error(p, after->line, after->column, "I require the end of this service declaration line.\n");
        return NULL;
    }
    Token *texts[2] = { parts[0], parts[4] };
    char *decoded[2] = { NULL, NULL };
    for (int i = 0; i < 2; ++i) {
        if (texts[i]->value_bytes <= 0 || texts[i]->value_bytes > 1048576 ||
            nl_string_literal_value_bytes(texts[i]->value) != (size_t)texts[i]->value_bytes)
            goto invalid;
        decoded[i] = nl_decode_string_literal(texts[i]->value);
        if (!decoded[i]) goto invalid;
        if (strlen(decoded[i]) != (size_t)texts[i]->value_bytes ||
            !nl_utf8_validate(decoded[i], (size_t)texts[i]->value_bytes, NULL)) goto invalid;
    }
    if ((strcmp(decoded[0], "nsi:nanolang/filesystem") && strcmp(decoded[0], "nsi:nanolang/net") && strcmp(decoded[0], "nsi:nanolang/websocket")) ||
        decoded[1][0] == '/') goto invalid;
    ASTNode *node = calloc(1, sizeof(*node));
    if (!node) goto invalid;
    node->type = AST_SERVICE_DECL;
    node->line = start->line;
    node->column = start->column;
    node->as.service_decl.interface_id = decoded[0];
    node->as.service_decl.document_path = decoded[1];
    node->as.service_decl.interface_bytes = texts[0]->value_bytes;
    node->as.service_decl.path_bytes = texts[1]->value_bytes;
    node->as.service_decl.catalog_version = 1;
    node->as.service_decl.origin_index = -1;
    p->pos += 6;
    return node;
invalid:
    free(decoded[0]); free(decoded[1]);
    parser_error(p, start->line, start->column, "I cannot retain this complete counted service declaration.\n");
    return NULL;
}

ASTNode *parse_program(Token *tokens, int token_count) {
    if (!tokens || token_count <= 0) {
        fprintf(stderr, "Error: Invalid token array\n");
        s_parser_last_id = NL_DIAG_PARSE_TOKENS;
        return NULL;
    }
    
    Stage1Parser parser;
    parser.tokens = tokens;
    parser.count = token_count;
    parser.pos = 0;
    parser.recursion_depth = 0;
    parser.error_count = 0;
    parser.last_error_line = -1;
    parser.last_error_column = -1;
    parser.last_error_message = NULL;
    parser.lambda_functions = malloc(sizeof(ASTNode*) * 8);
    parser.lambda_count = 0;
    parser.lambda_capacity = 8;
    s_parser_last_id = NULL;

    int capacity = 16;
    int count = 0;
    ASTNode **items = malloc(sizeof(ASTNode*) * capacity);
    if (!items || !parser.lambda_functions) {
        free(items);
        free(parser.lambda_functions);
        return NULL;
    }

    int consecutive_failures = 0;
    int last_pos = -1;
    
    while (!match(&parser, TOKEN_EOF)) {
        /* Safety check: if current_token returns NULL, we've hit an error */
        Token *tok = current_token(&parser);
        if (!tok) {
            parser_error(&parser, 0, 0, "Error: Stage1Parser reached invalid state\n");
            break;
        }
        
        /* Check for infinite loop: if parser position hasn't advanced, we're stuck */
        if (parser.pos == last_pos) {
            consecutive_failures++;
            if (consecutive_failures > 10) {
                parser_error(&parser, tok->line, tok->column, "Error: Stage1Parser stuck in infinite loop at line %d, column %d. Aborting.\n",
                        tok->line, tok->column);
                break;
            }
        } else {
            consecutive_failures = 0;
            last_pos = parser.pos;
        }
        
        if (count >= capacity) {
            if (capacity > INT_MAX / 2 || (size_t)capacity > SIZE_MAX / (2 * sizeof(*items))) {
                parser_error(&parser, 0, 0, "I cannot grow this program declaration table.\n");
                break;
            }
            ASTNode **grown = realloc(items, sizeof(*items) * (size_t)capacity * 2);
            if (!grown) {
                parser_error(&parser, 0, 0, "I cannot allocate this program declaration table.\n");
                break;
            }
            capacity *= 2;
            items = grown;
        }

        ASTNode *parsed = NULL;
        /* Check for unsafe prefix before module */
        if (tok->token_type == TOKEN_IDENTIFIER && !strcmp(tok->value, "service")) {
            parsed = parse_service_declaration(&parser);
        } else if (match(&parser, TOKEN_UNSAFE)) {
            /* Could be 'unsafe module' import or 'unsafe module name { ... }' declaration */
            Token *next = peek_token(&parser, 1);
            if (next && next->token_type == TOKEN_MODULE) {
                /* It's either 'unsafe module "path"' or 'unsafe module name { ... }' */
                Token *after_module = peek_token(&parser, 2);
                if (after_module && after_module->token_type == TOKEN_STRING) {
                    /* unsafe module "path" - import */
                    parsed = parse_import(&parser);
                } else if (after_module && after_module->token_type == TOKEN_IDENTIFIER) {
                    /* I retain the declaration marker for module metadata. */
                    advance(&parser); /* consume unsafe */
                    parsed = parse_module_decl(&parser);
                    if (parsed) parsed->as.module_decl.is_unsafe = true;
                } else {
                    advance(&parser); /* consume unsafe */
                    parsed = parse_import(&parser);
                }
            } else {
                /* unsafe block - look for 'unsafe {' */
                Token *next_tok = peek_token(&parser, 1);
                if (next_tok && next_tok->token_type == TOKEN_LBRACE) {
                    /* It's an unsafe block - but we can't parse it here at top level */
                    /* This will be handled by the expression parser */
                    parser_error(&parser, 0, 0, "Error: unsafe block can only appear inside functions, not at top level\n");
                    advance(&parser); /* consume unsafe */
                    advance(&parser); /* consume { */
                    /* Skip to closing brace */
                    int depth = 1;
                    while (depth > 0 && !match(&parser, TOKEN_EOF)) {
                        if (match(&parser, TOKEN_LBRACE)) depth++;
                        if (match(&parser, TOKEN_RBRACE)) depth--;
                        advance(&parser);
                    }
                    parsed = NULL;
                } else {
                    /* Unknown unsafe construct */
                    parser_error(&parser, 0, 0, "Error: Expected 'module' or '{' after 'unsafe'\n");
                    advance(&parser);
                    parsed = NULL;
                }
            }
        } else if (match(&parser, TOKEN_MODULE)) {
            /* Could be 'module name' declaration or 'module "path"' import */
            Token *next = peek_token(&parser, 1);
            if (next && next->token_type == TOKEN_STRING) {
                /* module "path" - import */
                parsed = parse_import(&parser);
            } else {
                /* module name - declaration */
                parsed = parse_module_decl(&parser);
            }
        } else if (match(&parser, TOKEN_IMPORT) || match(&parser, TOKEN_FROM)) {
            /* Legacy import syntax - still supported for now */
            parsed = parse_import(&parser);
        } else if (match(&parser, TOKEN_PUB)) {
            /* pub keyword before function or type definition */
            advance(&parser);  /* consume 'pub' */
            bool is_pub = true;
            
            if (match(&parser, TOKEN_USE)) {
                /* pub use - re-export */
                parsed = parse_import(&parser);
                if (parsed && parsed->type == AST_IMPORT) {
                    parsed->as.import_stmt.is_pub_use = true;
                }
            } else if (match(&parser, TOKEN_EXTERN)) {
                /* pub extern declarations */
                advance(&parser);  /* Skip 'extern' token */
                if (match(&parser, TOKEN_STRUCT)) {
                    parsed = parse_struct_def(&parser);
                    if (parsed && parsed->type == AST_STRUCT_DEF) {
                        parsed->as.struct_def.is_pub = is_pub;
                        parsed->as.struct_def.is_extern = true;
                    }
                } else if (match(&parser, TOKEN_ENUM)) {
                    parsed = parse_enum_def(&parser);
                    if (parsed && parsed->type == AST_ENUM_DEF) {
                        parsed->as.enum_def.is_pub = is_pub;
                        parsed->as.enum_def.is_extern = true;
                    }
                } else if (match(&parser, TOKEN_UNION)) {
                    parsed = parse_union_def(&parser);
                    if (parsed && parsed->type == AST_UNION_DEF) {
                        parsed->as.union_def.is_pub = is_pub;
                        parsed->as.union_def.is_extern = true;
                    }
                } else {
                    /* Assume it's a pub extern fn declarations */
                    parsed = parse_function(&parser, true, true);  /* is_extern=true, is_pub=true */
                }
            } else if (match(&parser, TOKEN_LET)) {
                parsed = parse_statement(&parser);
                if (parsed && parsed->type == AST_LET && !parsed->as.let.is_destructure) {
                    parsed->as.let.is_pub = true;
                } else {
                    parser_error(&parser, 0, 0, "I require one named binding after pub let.\n");
                }
            } else if (match(&parser, TOKEN_FN)) {
                /* pub fn declarations */
                parsed = parse_function(&parser, false, true);  /* is_extern=false, is_pub=true */
            } else if (match(&parser, TOKEN_PURE)) {
                /* pub pure fn / pub pure extern fn */
                advance(&parser);  /* consume 'pure' */
                bool pub_pure_is_extern = false;
                if (match(&parser, TOKEN_EXTERN)) {
                    advance(&parser);  /* consume 'extern' */
                    pub_pure_is_extern = true;
                }
                parsed = parse_function(&parser, pub_pure_is_extern, true);
                if (parsed && parsed->type == AST_FUNCTION) {
                    parsed->as.function.is_pure = true;
                }
            } else if (match(&parser, TOKEN_RESOURCE)) {
                advance(&parser);
                if (!match(&parser, TOKEN_STRUCT)) {
                    Token *token = current_token(&parser);
                    if (token) parser_error(&parser, token->line, token->column,
                        "I require struct after pub resource.\n");
                    continue;
                }
                parsed = parse_struct_def(&parser);
                if (parsed && parsed->type == AST_STRUCT_DEF) {
                    parsed->as.struct_def.is_pub = true;
                    parsed->as.struct_def.is_resource = true;
                }
            } else if (match(&parser, TOKEN_STRUCT)) {
                parsed = parse_struct_def(&parser);
                if (parsed && parsed->type == AST_STRUCT_DEF) {
                    parsed->as.struct_def.is_pub = is_pub;
                }
            } else if (match(&parser, TOKEN_ENUM)) {
                parsed = parse_enum_def(&parser);
                if (parsed && parsed->type == AST_ENUM_DEF) {
                    parsed->as.enum_def.is_pub = is_pub;
                }
            } else if (match(&parser, TOKEN_UNION)) {
                parsed = parse_union_def(&parser);
                if (parsed && parsed->type == AST_UNION_DEF) {
                    parsed->as.union_def.is_pub = is_pub;
                }
            } else if (match(&parser, TOKEN_EFFECT)) {
                parsed = parse_effect_decl(&parser, true);
            } else if (match(&parser, TOKEN_OPAQUE)) {
                /* pub opaque type — same as opaque type, just public */
                parsed = parse_opaque_type(&parser);
            } else {
                Token *err_tok = current_token(&parser);
                if (err_tok) {
                    parser_error(&parser, err_tok->line, err_tok->column, "Error at line %d, column %d: 'pub' keyword must be followed by let, fn, pure, resource, struct, enum, union, use, opaque, or effect\n",
                            err_tok->line, err_tok->column);
                }
                continue;
            }
        } else if (match(&parser, TOKEN_RESOURCE)) {
            /* resource struct declarations */
            advance(&parser);  /* Skip 'resource' token */
            if (!match(&parser, TOKEN_STRUCT)) {
                Token *err_tok = current_token(&parser);
                if (err_tok) {
                    parser_error(&parser, err_tok->line, err_tok->column, "Error at line %d, column %d: 'resource' keyword must be followed by 'struct'\n",
                            err_tok->line, err_tok->column);
                }
                continue;
            }
            parsed = parse_struct_def(&parser);
            if (parsed && parsed->type == AST_STRUCT_DEF) {
                parsed->as.struct_def.is_resource = true;
            }
        } else if (match(&parser, TOKEN_STRUCT)) {
            parsed = parse_struct_def(&parser);
        } else if (match(&parser, TOKEN_ENUM)) {
            parsed = parse_enum_def(&parser);
        } else if (match(&parser, TOKEN_UNION)) {
            parsed = parse_union_def(&parser);
        } else if (match(&parser, TOKEN_EFFECT)) {
            parsed = parse_effect_decl(&parser, false);
        } else if (match(&parser, TOKEN_OPAQUE)) {
            parsed = parse_opaque_type(&parser);
        } else if (match(&parser, TOKEN_EXTERN)) {
            /* extern declarations (private by default) */
            advance(&parser);  /* Skip 'extern' token */
            if (match(&parser, TOKEN_STRUCT)) {
                parsed = parse_struct_def(&parser);
                if (parsed && parsed->type == AST_STRUCT_DEF) {
                    parsed->as.struct_def.is_extern = true;
                }
            } else if (match(&parser, TOKEN_ENUM)) {
                parsed = parse_enum_def(&parser);
                if (parsed && parsed->type == AST_ENUM_DEF) {
                    parsed->as.enum_def.is_extern = true;
                }
            } else if (match(&parser, TOKEN_UNION)) {
                parsed = parse_union_def(&parser);
                if (parsed && parsed->type == AST_UNION_DEF) {
                    parsed->as.union_def.is_extern = true;
                }
            } else {
                /* Assume it's an extern fn */
                parsed = parse_function(&parser, true, false);  /* is_extern=true, is_pub=false */
            }
        } else if (match(&parser, TOKEN_FN)) {
            /* Regular fn declarations (private by default) */
            parsed = parse_function(&parser, false, false);  /* is_extern=false, is_pub=false */
        } else if (match(&parser, TOKEN_GPU)) {
            /* gpu fn — GPU kernel: mark function as is_gpu */
            advance(&parser);  /* consume 'gpu' */
            parsed = parse_function(&parser, false, false);
            if (parsed && parsed->type == AST_FUNCTION) {
                parsed->as.function.is_gpu = true;
            }
        } else if (match(&parser, TOKEN_PURE)) {
            /* pure fn / pure extern fn */
            advance(&parser);  /* consume 'pure' */
            bool pure_is_extern = false;
            if (match(&parser, TOKEN_EXTERN)) {
                advance(&parser);  /* consume 'extern' */
                pure_is_extern = true;
            }
            parsed = parse_function(&parser, pure_is_extern, false);
            if (parsed && parsed->type == AST_FUNCTION) {
                parsed->as.function.is_pure = true;
            }
        } else if (match(&parser, TOKEN_ASYNC)) {
            /* async fn declarations */
            advance(&parser);  /* consume 'async' */
            if (!match(&parser, TOKEN_FN)) {
                Token *err_tok = current_token(&parser);
                if (err_tok)
                    parser_error(&parser, err_tok->line, err_tok->column,
                        "Error at line %d, column %d: 'async' must be followed by 'fn'\n",
                        err_tok->line, err_tok->column);
                continue;
            }
            ASTNode *fn_node = parse_function(&parser, false, false);
            if (fn_node) {
                ASTNode *async_node = malloc(sizeof(ASTNode));
                if (async_node) {
                    memset(async_node, 0, sizeof(ASTNode));
                    async_node->type = AST_ASYNC_FN;
                    async_node->as.async_fn.function = fn_node;
                    async_node->line = fn_node->line;
                    async_node->column = fn_node->column;
                    parsed = async_node;
                } else {
                    parsed = fn_node;  /* fallback: treat as regular fn */
                }
            }
        } else if (match(&parser, TOKEN_SHADOW)) {
            parsed = parse_shadow(&parser);
        } else if (match(&parser, TOKEN_LET)) {
            /* Top-level variable/constant declarations */
            advance(&parser);  /* Skip 'let' */

            /* Go back one token so parse_statement can handle it properly */
            parser.pos--;
            parsed = parse_statement(&parser);
        } else if (g_parse_repl_mode) {
            /* REPL mode: accept any statement or expression at top level */
            parsed = parse_statement(&parser);
            if (!parsed) {
                advance(&parser);
                continue;
            }
        } else {
            Token *err_tok = current_token(&parser);
            if (err_tok) {
                parser_error(&parser, err_tok->line, err_tok->column, "Error at line %d, column %d: Expected import, struct, enum, union, extern, function, constant or shadow-test definition\n",
                        err_tok->line, err_tok->column);
            } else {
                parser_error(&parser, 0, 0, "Error: Stage1Parser reached invalid state\n");
            }
            advance(&parser);  /* Skip invalid token to avoid infinite loop */
            continue;
        }
        
        if (parsed) {
            items[count++] = parsed;
        } else {
            /* Parsing failed - advance to avoid infinite loop */
            advance(&parser);
        }
    }

    if (parser.error_count > 0) {
        /* Parse errors occurred: free partial AST and signal failure */
        for (int i = 0; i < count; i++) {
            free_ast(items[i]);
        }
        free(items);
        for (int li = 0; li < parser.lambda_count; li++) {
            free_ast(parser.lambda_functions[li]);
        }
        free(parser.lambda_functions);
        return NULL;
    }

    /* Hoist lambda functions collected during expression parsing to program scope */
    for (int li = 0; li < parser.lambda_count; li++) {
        if (count >= capacity) {
            ASTNode **grown = NULL;
            if (capacity <= INT_MAX / 2 && (size_t)capacity <= SIZE_MAX / (2 * sizeof(*items)))
                grown = realloc(items, sizeof(*items) * (size_t)capacity * 2);
            if (!grown) {
                parser_error(&parser, 0, 0, "I cannot grow this hoisted declaration table.\n");
                /* Earlier lambda roots have moved to items; the remaining ones have not. */
                for (int i = 0; i < count; ++i) free_ast(items[i]);
                for (int i = li; i < parser.lambda_count; ++i) free_ast(parser.lambda_functions[i]);
                free(items);
                free(parser.lambda_functions);
                return NULL;
            }
            capacity *= 2;
            items = grown;
        }
        items[count++] = parser.lambda_functions[li];
    }
    free(parser.lambda_functions);

    ASTNode *program = calloc(1, sizeof(*program));
    if (!program) {
        for (int i = 0; i < count; ++i) free_ast(items[i]);
        free(items);
        return NULL;
    }
    program->type = AST_PROGRAM;
    program->line = program->column = 1;
    program->as.program.items = items;
    program->as.program.count = count;
    return program;
}

/* REPL variant of parse_program: also accepts statements and expressions at top level */
ASTNode *parse_repl_input(Token *tokens, int token_count) {
    g_parse_repl_mode = true;
    ASTNode *result = parse_program(tokens, token_count);
    g_parse_repl_mode = false;
    return result;
}

/* Free AST */
void free_ast(ASTNode *node) {
    if (!node) return;
    free(node->contextual_func_name);

    switch (node->type) {
        case AST_STRING:
            free(node->as.string_val);
            break;
        case AST_IDENTIFIER:
            free(node->as.identifier);
            break;
        case AST_PREFIX_OP:
            for (int i = 0; i < node->as.prefix_op.arg_count; i++) {
                free_ast(node->as.prefix_op.args[i]);
            }
            free(node->as.prefix_op.args);
            break;
        case AST_CALL:
            free(node->as.call.name);
            free_function_signature(node->as.call.checked_signature);
            if (node->as.call.return_struct_type_name) {
                free(node->as.call.return_struct_type_name);
            }
            if (node->as.call.func_expr) {
                free_ast(node->as.call.func_expr);
            }
            for (int i = 0; i < node->as.call.arg_count; i++) {
                free_ast(node->as.call.args[i]);
            }
            free(node->as.call.args);
            break;
        case AST_MODULE_QUALIFIED_CALL:
            free_function_signature(node->as.module_qualified_call.checked_signature);
            free(node->as.module_qualified_call.module_alias);
            free(node->as.module_qualified_call.function_name);
            if (node->as.module_qualified_call.return_struct_type_name) {
                free(node->as.module_qualified_call.return_struct_type_name);
            }
            for (int i = 0; i < node->as.module_qualified_call.arg_count; i++) {
                free_ast(node->as.module_qualified_call.args[i]);
            }
            free(node->as.module_qualified_call.args);
            break;
        case AST_ARRAY_LITERAL:
            for (int i = 0; i < node->as.array_literal.element_count; i++) {
                free_ast(node->as.array_literal.elements[i]);
            }
            free(node->as.array_literal.elements);
            break;
        case AST_LET:
            for (int i = 0; i < node->as.let.destructure_count; i++)
                free(node->as.let.destructure_names[i]);
            free(node->as.let.destructure_names);
            free(node->as.let.name);
            if (node->as.let.type_name) {
                free(node->as.let.type_name);
            }
            if (node->as.let.fn_sig &&
                (!node->as.let.type_info || node->as.let.type_info->fn_sig != node->as.let.fn_sig)) {
                free_function_signature(node->as.let.fn_sig);
            }
            if (node->as.let.type_info) {
                free_type_info(node->as.let.type_info);
            }
            free_ast(node->as.let.value);
            break;
        case AST_SET:
            free(node->as.set.name);
            free(node->as.set.field_name);
            free_ast(node->as.set.value);
            break;
        case AST_IF:
            free_ast(node->as.if_stmt.condition);
            free_ast(node->as.if_stmt.then_branch);
            free_ast(node->as.if_stmt.else_branch);
            break;
        case AST_COND:
            for (int i = 0; i < node->as.cond_expr.clause_count; i++) {
                free_ast(node->as.cond_expr.conditions[i]);
                free_ast(node->as.cond_expr.values[i]);
            }
            free(node->as.cond_expr.conditions);
            free(node->as.cond_expr.values);
            free_ast(node->as.cond_expr.else_value);
            break;
        case AST_WHILE:
            free_ast(node->as.while_stmt.condition);
            free_ast(node->as.while_stmt.body);
            break;
        case AST_FOR:
            free(node->as.for_stmt.var_name);
            free_ast(node->as.for_stmt.range_expr);
            free_ast(node->as.for_stmt.body);
            break;
        case AST_RETURN:
            free_ast(node->as.return_stmt.value);
            break;
        case AST_BLOCK:
            for (int i = 0; i < node->as.block.count; i++) {
                free_ast(node->as.block.statements[i]);
            }
            free(node->as.block.statements);
            break;
        /* I own the children beneath these syntax wrappers. */
        case AST_ASYNC_FN:
            free_ast(node->as.async_fn.function);
            break;
        case AST_AWAIT:
            free_ast(node->as.await_expr.expr);
            break;
        case AST_FUNCTION:
            free(node->as.function.name);
            free_parser_parameters(node->as.function.params, node->as.function.param_count);
            if (node->as.function.return_struct_type_name) {
                free(node->as.function.return_struct_type_name);
            }
            if (node->as.function.return_fn_sig) {
                free_function_signature(node->as.function.return_fn_sig);
            }
            if (node->as.function.return_type_info) {
                free_type_info(node->as.function.return_type_info);
            }
            if (node->as.function.body) {  /* Extern functions have no body */
                free_ast(node->as.function.body);
            }
            if (node->as.function.effect_names) {
                for (int i = 0; i < node->as.function.effect_count; i++)
                    free(node->as.function.effect_names[i]);
                free(node->as.function.effect_names);
            }
            break;
        case AST_SHADOW:
            free(node->as.shadow.function_name);
            free_ast(node->as.shadow.body);
            break;
        case AST_IMPORT:
            if (node->as.import_stmt.module_path) {
                free(node->as.import_stmt.module_path);
            }
            if (node->as.import_stmt.module_alias) {
                free(node->as.import_stmt.module_alias);
            }
            if (node->as.import_stmt.import_symbols) {
                for (int i = 0; i < node->as.import_stmt.import_symbol_count; i++) {
                    free(node->as.import_stmt.import_symbols[i]);
                    if (node->as.import_stmt.import_aliases && node->as.import_stmt.import_aliases[i]) {
                        free(node->as.import_stmt.import_aliases[i]);
                    }
                }
                free(node->as.import_stmt.import_symbols);
                free(node->as.import_stmt.import_aliases);
            }
            break;
        case AST_MODULE_DECL:
            free(node->as.module_decl.name);
            break;
        case AST_QUALIFIED_NAME:
            for (int i = 0; i < node->as.qualified_name.part_count; i++) {
                free(node->as.qualified_name.name_parts[i]);
            }
            free(node->as.qualified_name.name_parts);
            break;
        case AST_SERVICE_DECL:
            free(node->as.service_decl.interface_id);
            free(node->as.service_decl.document_path);
            break;
        case AST_OPAQUE_TYPE:
            free(node->as.opaque_type.name);
            break;
        case AST_TUPLE_LITERAL:
            for (int i = 0; i < node->as.tuple_literal.element_count; i++) {
                free_ast(node->as.tuple_literal.elements[i]);
            }
            free(node->as.tuple_literal.elements);
            free_payload_type_info(node->as.tuple_literal.type_info);
            if (node->as.tuple_literal.element_types) {
                free(node->as.tuple_literal.element_types);
            }
            break;
        case AST_TUPLE_INDEX:
            free_ast(node->as.tuple_index.tuple);
            break;
        case AST_TRY_OP:
            free_ast(node->as.try_op.operand);
            free(node->as.try_op.union_type_name);
            free(node->as.try_op.ok_field_name);
            break;
        case AST_EFFECT_DECL:
            free(node->as.effect_decl.effect_name);
            for (int i = 0; i < node->as.effect_decl.op_count; i++) {
                free(node->as.effect_decl.op_names[i]);
                for (int j = 0; j < node->as.effect_decl.op_param_counts[i]; j++) {
                    Parameter *param = &node->as.effect_decl.op_params[i][j];
                    free(param->name);
                    free(param->struct_type_name);
                    if (!param->type_info || param->type_info->fn_sig != param->fn_sig)
                        free_function_signature(param->fn_sig);
                    free_type_info(param->type_info);
                }
                free(node->as.effect_decl.op_params[i]);
                free(node->as.effect_decl.op_return_type_names[i]);
                if (node->as.effect_decl.op_return_type_infos) free_type_info(node->as.effect_decl.op_return_type_infos[i]);
            }
            free(node->as.effect_decl.op_names);
            free(node->as.effect_decl.op_params);
            free(node->as.effect_decl.op_param_counts);
            free(node->as.effect_decl.op_return_types);
            free(node->as.effect_decl.op_return_type_infos);
            free(node->as.effect_decl.op_return_type_names);
            break;
        case AST_HANDLE_EXPR:
            free_ast(node->as.handle_expr.body);
            free(node->as.handle_expr.effect_name);
            for (int i = 0; i < node->as.handle_expr.handler_count; i++) {
                free(node->as.handle_expr.handler_op_names[i]);
                for (int j = 0; j < node->as.handle_expr.handler_param_counts[i]; j++) {
                    free(node->as.handle_expr.handler_param_names[i][j]);
                }
                free(node->as.handle_expr.handler_param_names[i]);
                free_ast(node->as.handle_expr.handler_bodies[i]);
            }
            free(node->as.handle_expr.handler_op_names);
            free(node->as.handle_expr.handler_param_names);
            free(node->as.handle_expr.handler_param_counts);
            free(node->as.handle_expr.handler_bodies);
            break;
        case AST_UNSAFE_BLOCK:
            for (int i = 0; i < node->as.unsafe_block.count; i++) {
                free_ast(node->as.unsafe_block.statements[i]);
            }
            free(node->as.unsafe_block.statements);
            break;
        case AST_PAR_BLOCK:
            for (int i = 0; i < node->as.par_block.count; i++) {
                free_ast(node->as.par_block.bindings[i]);
            }
            free(node->as.par_block.bindings);
            break;
        case AST_PAR_LET:
            for (int i = 0; i < node->as.par_let.count; i++) {
                free(node->as.par_let.names[i]);
                free_ast(node->as.par_let.values[i]);
            }
            free(node->as.par_let.names);
            free(node->as.par_let.values);
            if (node->as.par_let.independent) free(node->as.par_let.independent);
            free_ast(node->as.par_let.body);
            break;
        case AST_PROGRAM:
            for (int i = 0; i < node->as.program.count; i++) {
                free_ast(node->as.program.items[i]);
            }
            free(node->as.program.items);
            break;
        case AST_PRINT:
            free_ast(node->as.print.expr);
            break;
        case AST_ASSERT:
            free_ast(node->as.assert.condition);
            break;
        case AST_STRUCT_DEF:
            free(node->as.struct_def.name);
            free(node->as.struct_def.original_name);
            for (int i = 0; i < node->as.struct_def.field_count; i++) {
                free(node->as.struct_def.field_names[i]);
                if (node->as.struct_def.field_type_info) free_payload_type_info(node->as.struct_def.field_type_info[i]);
                if (node->as.struct_def.field_type_names && node->as.struct_def.field_type_names[i]) {
                    free(node->as.struct_def.field_type_names[i]);
                }
            }
            free(node->as.struct_def.field_names);
            free(node->as.struct_def.field_types);
            free(node->as.struct_def.field_type_info);
            if (node->as.struct_def.field_type_names) {
                free(node->as.struct_def.field_type_names);
            }
            if (node->as.struct_def.field_element_types) {
                free(node->as.struct_def.field_element_types);
            }
            break;
        case AST_STRUCT_LITERAL:
            free(node->as.struct_literal.struct_name);
            for (int i = 0; i < node->as.struct_literal.field_count; i++) {
                free(node->as.struct_literal.field_names[i]);
                free_ast(node->as.struct_literal.field_values[i]);
            }
            free(node->as.struct_literal.field_names);
            free(node->as.struct_literal.field_values);
            free_ast(node->as.struct_literal.spread_source);
            break;
        case AST_FIELD_ACCESS:
            free_ast(node->as.field_access.object);
            free(node->as.field_access.field_name);
            free_payload_type_info(node->as.field_access.resolved_type_info);
            break;
        case AST_ENUM_DEF:
            free(node->as.enum_def.name);
            free(node->as.enum_def.original_name);
            for (int i = 0; i < node->as.enum_def.variant_count; i++) {
                free(node->as.enum_def.variant_names[i]);
            }
            free(node->as.enum_def.variant_names);
            free(node->as.enum_def.variant_values);
            break;
        case AST_UNION_DEF:
            free(node->as.union_def.name);
            free(node->as.union_def.original_name);
            for (int i = 0; i < node->as.union_def.variant_count; i++) {
                free(node->as.union_def.variant_names[i]);
                for (int j = 0; j < node->as.union_def.variant_field_counts[i]; j++) {
                    free(node->as.union_def.variant_field_names[i][j]);
                    if (node->as.union_def.variant_field_type_info && node->as.union_def.variant_field_type_info[i])
                        free_payload_type_info(node->as.union_def.variant_field_type_info[i][j]);
                    if (node->as.union_def.variant_field_type_names &&
                        node->as.union_def.variant_field_type_names[i] &&
                        node->as.union_def.variant_field_type_names[i][j]) {
                        free(node->as.union_def.variant_field_type_names[i][j]);
                    }
                }
                free(node->as.union_def.variant_field_names[i]);
                free(node->as.union_def.variant_field_types[i]);
                if (node->as.union_def.variant_field_type_info) free(node->as.union_def.variant_field_type_info[i]);
                if (node->as.union_def.variant_field_type_names) {
                    free(node->as.union_def.variant_field_type_names[i]);
                }
            }
            free(node->as.union_def.variant_names);
            free(node->as.union_def.variant_field_counts);
            free(node->as.union_def.variant_field_names);
            free(node->as.union_def.variant_field_types);
            free(node->as.union_def.variant_field_type_info);
            if (node->as.union_def.variant_field_type_names) {
                free(node->as.union_def.variant_field_type_names);
            }
            if (node->as.union_def.generic_params) {
                for (int i = 0; i < node->as.union_def.generic_param_count; i++) {
                    free(node->as.union_def.generic_params[i]);
                }
                free(node->as.union_def.generic_params);
            }
            break;
        case AST_UNION_CONSTRUCT:
            free(node->as.union_construct.union_name);
            free(node->as.union_construct.variant_name);
            for (int i = 0; i < node->as.union_construct.field_count; i++) {
                free(node->as.union_construct.field_names[i]);
                free_ast(node->as.union_construct.field_values[i]);
            }
            free(node->as.union_construct.field_names);
            free(node->as.union_construct.field_values);
            if (node->as.union_construct.type_info) {
                free_type_info(node->as.union_construct.type_info);
            }
            break;
        case AST_MATCH:
            free_ast(node->as.match_expr.expr);
            for (int i = 0; i < node->as.match_expr.arm_count; i++) {
                free(node->as.match_expr.pattern_variants[i]);
                free(node->as.match_expr.pattern_bindings[i]);
                free_ast(node->as.match_expr.arm_bodies[i]);
                if (node->as.match_expr.guard_exprs && node->as.match_expr.guard_exprs[i]) {
                    free_ast(node->as.match_expr.guard_exprs[i]);
                }
            }
            free(node->as.match_expr.pattern_variants);
            free(node->as.match_expr.pattern_bindings);
            free(node->as.match_expr.arm_bodies);
            if (node->as.match_expr.guard_exprs) {
                free(node->as.match_expr.guard_exprs);
            }
            if (node->as.match_expr.union_type_name) {
                free(node->as.match_expr.union_type_name);
            }
            break;
        case AST_EFFECT_OP:
            free(node->as.effect_op.effect_name);
            free(node->as.effect_op.op_name);
            for (int i = 0; i < node->as.effect_op.arg_count; i++)
                free_ast(node->as.effect_op.args[i]);
            free(node->as.effect_op.args);
            break;
        default:
            break;
    }

    free(node);
}

/* I retain source IDs while deriving the same serial order for every producer. */
bool passive_expression_reads_name(const ASTNode *node, const char *name) {
    if (!node || !name) return false;
    switch (node->type) {
    case AST_IDENTIFIER: return !strcmp(node->as.identifier, name);
    case AST_PREFIX_OP:
        for (int i = 0; i < node->as.prefix_op.arg_count; ++i)
            if (passive_expression_reads_name(node->as.prefix_op.args[i], name)) return true;
        return false;
    case AST_CALL:
        if (node->as.call.name && !strcmp(node->as.call.name, name)) return true;
        if (passive_expression_reads_name(node->as.call.func_expr, name)) return true;
        for (int i = 0; i < node->as.call.arg_count; ++i)
            if (passive_expression_reads_name(node->as.call.args[i], name)) return true;
        return false;
    case AST_MODULE_QUALIFIED_CALL:
        for (int i = 0; i < node->as.module_qualified_call.arg_count; ++i)
            if (passive_expression_reads_name(node->as.module_qualified_call.args[i], name)) return true;
        return false;
    default: return false; /* The separate scalar/effect classifier refuses other forms. */
    }
}

int *passive_binding_order(const ASTNode *block) {
    if (!block || block->type != AST_PAR_BLOCK || block->as.par_block.count <= 0) return NULL;
    size_t count = (size_t)block->as.par_block.count;
    if (count > SIZE_MAX / count || count > SIZE_MAX / sizeof(int)) return NULL;
    for (size_t i = 0; i < count; ++i) {
        ASTNode *binding = block->as.par_block.bindings[i];
        if (!binding || binding->type != AST_LET || binding->as.let.is_mut ||
            binding->as.let.is_destructure || !binding->as.let.name) return NULL;
        for (size_t j = 0; j < i; ++j)
            if (!strcmp(binding->as.let.name, block->as.par_block.bindings[j]->as.let.name)) return NULL;
    }
    int *order = malloc(count * sizeof(int));
    if (!order) return NULL;
    if (!block->as.par_block.is_flow) {
        /* Existing par checking proves independence; preserve its serial order. */
        for (size_t i = 0; i < count; ++i) order[i] = (int)i;
        return order;
    }
    bool *done = calloc(count, sizeof(bool));
    bool *edges = calloc(count * count, sizeof(bool));
    if (!order || !done || !edges) { free(order); free(done); free(edges); return NULL; }
    for (size_t i = 0; i < count; ++i)
        for (size_t j = 0; j < count; ++j)
            edges[i * count + j] = passive_expression_reads_name(
                block->as.par_block.bindings[i]->as.let.value,
                block->as.par_block.bindings[j]->as.let.name);
    for (size_t step = 0; step < count; ++step) {
        size_t next = count;
        for (size_t i = 0; i < count && next == count; ++i) {
            if (done[i]) continue;
            bool ready = true;
            for (size_t j = 0; j < count; ++j)
                if (edges[i * count + j] && !done[j]) ready = false;
            if (ready) next = i;
        }
        if (next == count) { free(order); order = NULL; break; }
        order[step] = (int)next;
        done[next] = true;
    }
    free(done); free(edges);
    return order;
}
