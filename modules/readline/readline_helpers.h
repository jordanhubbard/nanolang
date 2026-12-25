/*
 * readline_helpers.h - GNU Readline FFI bindings for NanoLang
 * 
 * Provides line editing with history support for interactive programs.
 * On macOS, uses libedit which provides readline-compatible API.
 * On Linux, uses GNU readline.
 */

#ifndef READLINE_HELPERS_H
#define READLINE_HELPERS_H

#include <stdint.h>

/* I lend all three string results. Core text lasts until the next core read
 * or cleanup, raw text until the next raw read, history text until mutation.
 * My public NanoLang wrappers copy them before returning. Callers never free
 * these foreign pointers.
 *
 * Core readline function. Empty string may be a blank line or EOF;
 * call rl_hit_eof_wrapper() to tell them apart. */
const char* rl_readline_wrapper(const char* prompt);

/* 1 if the last rl_readline_wrapper / rl_raw_getline_wrapper hit EOF. */
int64_t rl_hit_eof_wrapper(void);

/* Line reader for PTY / embedded clients. Prints prompt, uses fgets,
 * does not take over termios. Empty string may be a blank line or EOF. */
const char* rl_raw_getline_wrapper(const char* prompt);

/* History management */
void rl_add_history_wrapper(const char* line);
void rl_clear_history_wrapper(void);
int64_t rl_history_length_wrapper(void);
const char* rl_history_get_wrapper(int64_t index);

/* Readline state */
int64_t rl_initialize_wrapper(void);
void rl_cleanup_wrapper(void);
int64_t rl_input_available_wrapper(void);

/* Prompt control */
void rl_set_prompt_wrapper(const char* prompt);

/* History file I/O */
int64_t rl_read_history_wrapper(const char* filename);
int64_t rl_write_history_wrapper(const char* filename);

void rl_stifle_history_wrapper(int64_t max_entries);
int64_t rl_append_history_wrapper(int64_t nelements, const char* filename);

#endif /* READLINE_HELPERS_H */
