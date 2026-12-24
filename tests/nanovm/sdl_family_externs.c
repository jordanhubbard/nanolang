#include "../../modules/sdl_mixer/sdl_mixer_operations.h"
#include "../../modules/sdl_ttf/sdl_ttf_helpers.h"

_Static_assert(_Generic(&Mix_GetNumChannels, int64_t (*)(void): 1, default: 0),
               "I return a NanoLang int for the allocated channel count");
_Static_assert(_Generic(&Mix_ClearError, void (*)(void): 1, default: 0),
               "I clear my mixer error without a return value");
_Static_assert(_Generic(&TTF_ClearError, void (*)(void): 1, default: 0),
               "I clear my TTF error without a return value");
