#ifndef NANO_SDL_WINDOWS_PACKAGE_EXPORTS_H
#define NANO_SDL_WINDOWS_PACKAGE_EXPORTS_H

#ifdef _WIN32
/* I forward direct FFI calls through the module's own PE export table.
 * My C wrappers and these exports use the same installed SDL images. */
#define NANO_PACKAGE_EXPORT_AS(dll, target, name) \
    __asm__(".section .drectve\n.ascii \" -export:" #name "=" #dll "." #target "\"\n.text");
#define NANO_PACKAGE_EXPORT(dll, name) NANO_PACKAGE_EXPORT_AS(dll, name, name)
#else
#include <stddef.h>
#endif

#endif
