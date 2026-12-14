/* Stand-in for the macOS <assert.h>: assertions compile to nothing, as with NDEBUG. */
#ifndef CLUMSY_STAND_IN_ASSERT_H
#define CLUMSY_STAND_IN_ASSERT_H
#define assert(expression) ((void)0)
#endif
