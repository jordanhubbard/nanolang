#include <stdint.h>
#include <string.h>
#include <windows.h>

__declspec(dllexport) int64_t fixture_length(const char *value) {
    return (int64_t)strlen(value);
}

__declspec(dllexport) const char *fixture_echo(const char *value) {
    return value;
}

__declspec(dllexport) int64_t fixture_stall(void) {
    Sleep(30000);
    return 0;
}
