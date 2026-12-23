#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#endif
#include "nano_tools.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>
#include "shell_path.h"

#define MAX_OUTPUT 65536

#ifdef _WIN32
#define EVAL_EXE_SUFFIX ".exe"
#else
#define EVAL_EXE_SUFFIX ""
#endif

static const char *find_nanoc(char *path, size_t capacity) {
    const char *root = getenv("NANO_PROJECT_ROOT");
    if (root && *root) {
        int n = snprintf(path, capacity, "%s/bin/nanoc" EVAL_EXE_SUFFIX, root);
        if (n > 0 && (size_t)n < capacity && access(path, X_OK) == 0) return path;
    }

    const char *candidates[] = {
        "./bin/nanoc" EVAL_EXE_SUFFIX,
        "../bin/nanoc" EVAL_EXE_SUFFIX,
        "../../bin/nanoc" EVAL_EXE_SUFFIX,
    };
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        if (access(candidates[i], X_OK) == 0) return candidates[i];
    }
    return candidates[0];
}

typedef struct {
    char directory[1024];
    char source[1056];
    char binary[1056];
    char compile_log[1056];
    char run_log[1056];
} EvalFiles;

static void eval_files_clean(const EvalFiles *files) {
    unlink(files->source);
    unlink(files->binary);
    unlink(files->compile_log);
    unlink(files->run_log);
    rmdir(files->directory);
}

static bool eval_files_create(EvalFiles *files, const char *source) {
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = "/tmp";
    int n = snprintf(files->directory, sizeof(files->directory), "%s/nano_eval_XXXXXX", tmp);
    if (n <= 0 || (size_t)n >= sizeof(files->directory) || !mkdtemp(files->directory)) return false;

    snprintf(files->source, sizeof(files->source), "%s/source.nano", files->directory);
    snprintf(files->binary, sizeof(files->binary), "%s/program" EVAL_EXE_SUFFIX, files->directory);
    snprintf(files->compile_log, sizeof(files->compile_log), "%s/compile.log", files->directory);
    snprintf(files->run_log, sizeof(files->run_log), "%s/run.log", files->directory);
    FILE *stream = fopen(files->source, "w");
    if (stream) {
        bool written = fputs(source, stream) >= 0;
        if (fclose(stream) == 0 && written) return true;
    }
    eval_files_clean(files);
    return false;
}

static int eval_compile(const EvalFiles *files, bool capture) {
    char compiler[1024];
    char command[16384] = "";
    size_t capacity = sizeof(command) - sizeof(" 2>&1");
    if (capture) strcpy(command, "NANO_MODULE_PATH=modules");
    if (!module_append_path_flag(command, capacity, "", find_nanoc(compiler, sizeof(compiler))) ||
        !module_append_path_flag(command, capacity, "", files->source) ||
        !module_append_path_flag(command, capacity, "-o ", files->binary) ||
        (capture && !module_append_path_flag(command, capacity, ">", files->compile_log))) {
        return -1;
    }
    strcat(command, " 2>&1");
    return system(command);
}

static int eval_run(const EvalFiles *files, bool capture) {
    char command[16384] = "";
    size_t capacity = sizeof(command) - sizeof(" 2>&1");
    if (!module_append_path_flag(command, capacity, "", files->binary) ||
        (capture && !module_append_path_flag(command, capacity, ">", files->run_log))) {
        return -1;
    }
    if (capture) strcat(command, " 2>&1");
    return system(command);
}

static void read_eval_log(const char *path, char *output, size_t capacity) {
    FILE *stream = fopen(path, "r");
    if (!stream) return;
    size_t length = fread(output, 1, capacity - 1, stream);
    output[length] = '\0';
    fclose(stream);
}

/* Helper to escape JSON strings */
static char* json_escape_string(const char* input) {
    if (!input) return strdup("");
    
    size_t len = strlen(input);
    char* output = malloc(len * 2 + 1);  /* Worst case: every char escaped */
    if (!output) return strdup("");
    
    size_t j = 0;
    for (size_t i = 0; i < len; i++) {
        char c = input[i];
        switch (c) {
            case '"':  output[j++] = '\\'; output[j++] = '"'; break;
            case '\\': output[j++] = '\\'; output[j++] = '\\'; break;
            case '\n': output[j++] = '\\'; output[j++] = 'n'; break;
            case '\r': output[j++] = '\\'; output[j++] = 'r'; break;
            case '\t': output[j++] = '\\'; output[j++] = 't'; break;
            default:   output[j++] = c; break;
        }
    }
    output[j] = '\0';
    return output;
}

int64_t eval(const char *source) {
    EvalFiles files;
    if (!source || !eval_files_create(&files, source)) return 1;

    int status = -1;
    if (eval_compile(&files, false) == 0) status = eval_run(&files, false);
    eval_files_clean(&files);
    return status == 0 ? 0 : 1;
}

/* I return the compile and process outcomes as JSON. */
char *eval_with_output(const char *source) {
    char *result = malloc(MAX_OUTPUT);
    if (!result) return strdup("{\"success\":false,\"error\":\"Memory allocation failed\"}");
    if (!source || !*source) {
        snprintf(result, MAX_OUTPUT, "{\"success\":false,\"error\":\"No code provided\"}");
        return result;
    }

    EvalFiles files;
    if (!eval_files_create(&files, source)) {
        snprintf(result, MAX_OUTPUT, "{\"success\":false,\"error\":\"Failed to create temp file\"}");
        return result;
    }
    int compile_status = eval_compile(&files, true);
    char compile_output[MAX_OUTPUT / 2] = "";
    read_eval_log(files.compile_log, compile_output, sizeof(compile_output));
    char *escaped_compile = json_escape_string(compile_output);
    if (compile_status != 0) {
        eval_files_clean(&files);
        snprintf(result, MAX_OUTPUT,
                 "{\"success\":false,\"error\":\"Compilation failed\",\"output\":\"%s\"}",
                 escaped_compile);
        free(escaped_compile);
        return result;
    }

    int run_status = eval_run(&files, true);
    char run_output[MAX_OUTPUT / 2] = "";
    read_eval_log(files.run_log, run_output, sizeof(run_output));
    char *escaped_run = json_escape_string(run_output);
    eval_files_clean(&files);

    snprintf(result, MAX_OUTPUT,
             "{\"success\":%s,\"compile_output\":\"%s\",\"output\":\"%s\",\"exit_code\":%d}",
             run_status == 0 ? "true" : "false", escaped_compile, escaped_run,
             run_status >= 0 && WIFEXITED(run_status) ? WEXITSTATUS(run_status) : -1);
    free(escaped_compile);
    free(escaped_run);
    return result;
}

void eval_free_result(char *result) {
    if (result) free(result);
}
