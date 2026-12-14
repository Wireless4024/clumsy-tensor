/* Stand-in for the macOS <string.h>: the declarations zstd's C uses. */
#ifndef CLUMSY_STAND_IN_STRING_H
#define CLUMSY_STAND_IN_STRING_H
#include <stddef.h>
int memcmp(const void *, const void *, size_t);
void *memcpy(void *restrict, const void *restrict, size_t);
void *memmove(void *, const void *, size_t);
void *memset(void *, int, size_t);
#endif
