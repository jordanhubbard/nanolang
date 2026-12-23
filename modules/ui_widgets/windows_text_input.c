#include "../sdl_helpers/sdl_helpers.h"

#ifdef _WIN32
#include <windows.h>

/* My native link uses the sdl_helpers object. In the widget DLL I use
 * the already loaded provider, which owns my single text-edit queue. */
static HMODULE retain_sdl_helpers(void) {
    HMODULE provider = NULL;
    GetModuleHandleExW(0, L"libsdl_helpers.dll", &provider);
    return provider;
}

static void call_text_input(const char *symbol) {
    HMODULE provider = retain_sdl_helpers();
    if (!provider) return;
    void (*change_input)(void) = (void (*)(void))GetProcAddress(provider, symbol);
    if (change_input) change_input();
    FreeLibrary(provider);
}

void nl_sdl_start_text_input(void) {
    call_text_input("nl_sdl_start_text_input");
}

void nl_sdl_stop_text_input(void) {
    call_text_input("nl_sdl_stop_text_input");
}

int nl_sdl_take_text_input_event(SDL_Event *out) {
    HMODULE provider = retain_sdl_helpers();
    if (!provider) return 0;
    int (*take_event)(SDL_Event *) = (int (*)(SDL_Event *))
        GetProcAddress(provider, "nl_sdl_take_text_input_event");
    int result = take_event ? take_event(out) : 0;
    FreeLibrary(provider);
    return result;
}
#endif
