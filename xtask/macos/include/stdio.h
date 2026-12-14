/* Stand-in for the macOS <stdio.h>. zstd's dictionary builder reports progress
   through these two; a cross-built binary prints none of it. */
#ifndef CLUMSY_STAND_IN_STDIO_H
#define CLUMSY_STAND_IN_STDIO_H
#include <stddef.h>
#define fprintf(stream, ...)
#define fflush(stream)
#endif
