/* Stand-in for the macOS <time.h>: the clock zstd's dictionary builder reads. */
#ifndef CLUMSY_STAND_IN_TIME_H
#define CLUMSY_STAND_IN_TIME_H
typedef unsigned long clock_t;
#define CLOCKS_PER_SEC ((clock_t)1000000)
clock_t clock(void);
#endif
