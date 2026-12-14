/* Stand-in for the macOS <stdlib.h>: the declarations zstd's C uses.
   `qsort_r` has the Darwin argument order, context before comparator. */
#ifndef CLUMSY_STAND_IN_STDLIB_H
#define CLUMSY_STAND_IN_STDLIB_H
#include <stddef.h>
void *malloc(size_t);
void *calloc(size_t, size_t);
void free(void *);
void qsort_r(void *, size_t, size_t, void *, int (*)(void *, const void *, const void *));
#endif
