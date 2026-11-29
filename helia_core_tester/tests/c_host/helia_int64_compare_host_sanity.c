/*
 * Host driver for signed-64 tolerant comparisons: each case compares one pair
 * and prints its failure count, so the pytest can check the boundaries under
 * UBSan (|a - b| of two int64 values can exceed INT64_MAX).
 */
#include <stdint.h>
#include <stdio.h>

#include "test_runtime/helia_test_runtime.h"

static int check(const char *name, int64_t actual, int64_t expected, long long tolerance)
{
    const int64_t a[1] = {actual};
    const int64_t e[1] = {expected};
    int failures = 0;
    HELIA_VALIDATE_TOLERANT_INTS(a, e, 1, tolerance, 4, failures);
    printf("CASE %s failures=%d\n", name, failures);
    return failures;
}

int main(void)
{
    check("min_vs_zero", INT64_MIN, 0, 1);
    check("zero_vs_min", 0, INT64_MIN, 1);
    check("min_vs_max", INT64_MIN, INT64_MAX, 1);
    check("max_vs_min", INT64_MAX, INT64_MIN, 1);
    check("max_within", INT64_MAX, INT64_MAX - 1, 1);
    check("min_within", INT64_MIN, INT64_MIN + 1, 1);
    check("max_past", INT64_MAX, INT64_MAX - 2, 1);
    check("equal_min", INT64_MIN, INT64_MIN, 0);
    check("negative_tolerance", 5, 5, -1);
    printf("HOST_SANITY_DONE\n");
    return 0;
}
