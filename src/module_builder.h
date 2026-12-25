/**
 * @file module_builder.h
 * @brief Module build system for nanolang
 *
 * Provides automatic compilation of C modules, dependency tracking, and
 * platform-specific package management integration. Handles module.json
 * metadata parsing and incremental compilation.
 */

#ifndef MODULE_BUILDER_H
#define MODULE_BUILDER_H

#include <stdbool.h>
#include <stddef.h>
#include "nanolang.h"

// Module build metadata structure (from module.json)
typedef struct {
    char *function_name;
    char *adapter_symbol;
    bool worker_thread;
} ModuleCallbackAdapter;

typedef struct ModuleBuildMetadata {
    char *name;
    char *version;
    char *description;
    
    // C headers to include (e.g., ["SDL.h", "SDL_mixer.h"])
    char **headers;
    size_t headers_count;
    
    // Header priority (higher = included first, default = 0)
    int header_priority;
    
    // C sources to compile
    char **c_sources;
    size_t c_sources_count;
    
    // C compiler to use (e.g., "c++" for C++ sources)
    char *c_compiler;
    
    // System libraries to link (-l flags)
    char **system_libs;
    size_t system_libs_count;
    
    // pkg-config packages
    char **pkg_config;
    size_t pkg_config_count;
    
    // Include directories (-I flags)
    char **include_dirs;
    size_t include_dirs_count;
    
    // Custom compiler flags (all platforms)
    char **cflags;
    size_t cflags_count;

    // Platform-specific compiler flags
    char **cflags_macos;
    size_t cflags_macos_count;
    char **cflags_linux;
    size_t cflags_linux_count;
    char **cflags_freebsd;
    size_t cflags_freebsd_count;

    // Custom linker flags
    char **ldflags;
    size_t ldflags_count;
    char **ldflags_macos;
    size_t ldflags_macos_count;
    char **ldflags_linux;
    size_t ldflags_linux_count;
    char **ldflags_freebsd;
    size_t ldflags_freebsd_count;
    char **ldflags_windows;
    size_t ldflags_windows_count;
    
    // macOS frameworks (e.g., ["OpenGL", "Cocoa"])
    char **frameworks;
    size_t frameworks_count;
    
    // Module dependencies (other nanolang modules)
    char **dependencies;
    size_t dependencies_count;
    
    // System package dependencies (for auto-installation)
    // New unified format (logical names, looked up in packages.json)
    char **system_packages;    // Logical package names (e.g., "sdl2", "sqlite3")
    size_t system_packages_count;
    
    // Legacy platform-specific format (deprecated, but still supported)
    char **apt_packages;       // Debian/Ubuntu package names
    size_t apt_packages_count;
    char **dnf_packages;       // Fedora/RHEL package names
    size_t dnf_packages_count;
    char **brew_packages;      // macOS Homebrew package names
    size_t brew_packages_count;
    
    // Module directory path
    char *module_dir;

    // Install commands (from module.json "install" object)
    char *install_brew;    // brew package name (macOS)
    char *install_apt;     // apt package name (Linux)

    // FFI ownership metadata (optional)
    // Functions listed here return heap-allocated strings that the interpreter should free
    // after copying into a nanolang Value.
    char **owned_string_returns;
    size_t owned_string_returns_count;

    // C sources compiled with hidden visibility, linked only into the shared library.
    // Use for private dependencies (e.g. cJSON) that must be embedded in libfoo.so
    // without exporting symbols that would clash with other modules.
    char **shared_c_sources;
    size_t shared_c_sources_count;
    ModuleCallbackAdapter *callback_adapters;
    size_t callback_adapters_count;
} ModuleBuildMetadata;

// Build information for tracking
typedef struct {
    char *object_file;      // Path to compiled .o file
    char *module_dir;       // Physical directory identifying this foreign module
    char **link_flags;      // All flags needed for linking
    size_t link_flags_count;
    char **compile_flags;   // Compile flags (include paths, defines)
    size_t compile_flags_count;
    bool needs_rebuild;     // Whether C sources need recompilation
} ModuleBuildInfo;

// Module builder context
typedef struct ModuleBuilder ModuleBuilder;

// Create a new module builder
ModuleBuilder* module_builder_new(const char *module_path);

// Free module builder
void module_builder_free(ModuleBuilder *builder);

// Load module metadata from module.json
// Returns NULL if no module.json exists (pure nanolang module)
ModuleBuildMetadata* module_load_metadata(const char *module_dir);

// Free module metadata
void module_metadata_free(ModuleBuildMetadata *meta);

// Build a module (compile C sources if needed)
// Returns build info with object file path and link flags
ModuleBuildInfo* module_build(ModuleBuilder *builder, ModuleBuildMetadata *meta);

/* I retain one native dependency generation per builder lifetime. The returned
 * info owns its strings; shared-library-only builds keep module_build semantics. */
ModuleBuildInfo* module_build_native(ModuleBuilder *builder, ModuleBuildMetadata *meta);

// Free build info
void module_build_info_free(ModuleBuildInfo *info);

// Get all link flags for a set of modules
char** module_get_link_flags(ModuleBuildInfo **modules, size_t count, size_t *out_count);

// Get all compile flags for a set of modules
char** module_get_compile_flags(ModuleBuildInfo **modules, size_t count, size_t *out_count);

// Check if module needs rebuild
bool module_needs_rebuild(const char *module_dir, ModuleBuildMetadata *meta);

// Get module build directory path (honors NANO_BUILD_CACHE)
char* module_get_build_dir(const char *module_dir);

// Create build directory if it doesn't exist
bool module_ensure_build_dir(const char *module_dir);

// Verbose build output (controlled by NANO_VERBOSE_BUILD env var)
extern bool module_builder_verbose;

// I extract complete signed-int-range decimal, octal and hexadecimal literals,
// with C integer suffixes and trailing comments. I skip expressions and
// unsupported values; I do not evaluate conditional preprocessing directives.
// Returns array of ConstantDef, caller must free
// Note: ConstantDef is defined in nanolang.h
ConstantDef* parse_c_header_constants(const char *header_path, int *count_out);

/* I return an allocated readable path in my header search directories, or NULL. */
char *module_find_header(const char *header_name);

#endif // MODULE_BUILDER_H
