#include "test_runtime/helia_test_runtime.h"

#include <stdio.h>
#include <string.h>

#ifdef USING_FVP_CORSTONE_300
extern void uart_init(void);
#endif

void helia_test_platform_init(void)
{
#ifdef USING_FVP_CORSTONE_300
    uart_init();
#endif
    setvbuf(stdout, NULL, _IONBF, 0);
}

static void helia_test_signal_eot(void)
{
    // 0x04 (EOT) triggers FVP shutdown when:
    //   -C mps3_board.uart0.shutdown_on_eot=1
    putchar(4);
    fflush(stdout);
}

void helia_test_finish(int32_t failures)
{
    (void)failures;
    helia_test_signal_eot();
    while (1) { }
}

void HardFault_Handler(void)
{
    printf("HardFault\r\n");
    helia_test_signal_eot();
    while (1) { }
}

void helia_test_print_failure_count(int failures)
{
    printf("%d Failures\r\n", failures);
}

int helia_test_status_failure(const char *label, int status)
{
    printf("%s failed with status %d\r\n", label, status);
    helia_test_print_failure_count(1);
    return 1;
}

int helia_test_expected_status_failure(const char *label, int status, int expected_status)
{
    printf("%s failed with status %d (expected %d)\r\n", label, status, expected_status);
    helia_test_print_failure_count(1);
    return 1;
}

int helia_test_scalar_int_mismatch(const char *label, const char *subject, int expected, int actual)
{
    printf("%s %s mismatch: expected %d got %d\r\n", label, subject, expected, actual);
    helia_test_print_failure_count(1);
    return 1;
}

int helia_test_finish_validation(int failures)
{
    helia_test_print_failure_count(failures);
    return failures;
}

/*
 * Kept out of the header, and out of every harness translation unit with it:
 * this classifies a value that has already been widened to double, which is
 * exactly the shape issue #75 is about. It is safe only here, where `expected`
 * arrives as a function argument no fast-math-attributed instruction of this
 * TU produced. Harness code classifies through HELIA_FLOAT_CLASS_OF instead,
 * which decodes the element at its own storage width.
 */
static int helia_test_float_class(double value)
{
    return helia_test_float_class_binary64(&value);
}

double helia_test_float_tolerance(double expected, double atol, double rtol)
{
    // A tolerance derived from a non-finite expected value is itself Inf or
    // NaN, and `diff > tol` is false against either -- a budget that can never
    // be exceeded (issue #75). Callers classify non-finite elements before
    // reaching here; this keeps the function safe for any other caller.
    if (helia_test_float_class(expected) != HELIA_FLOAT_CLASS_FINITE) {
        return atol;
    }
    return (atol + (rtol * fabs(expected)));
}

/*
 * %.6g rather than %.6f: the finite half of a mixed pairing is often at the
 * extremes of the range (FLT_MAX against +Inf), where a fixed-point rendering
 * runs to 39 integer digits and truncates into a mangled number.
 */
static const char *helia_test_float_token(
    int value_class,
    double value,
    char *buffer,
    size_t buffer_size
)
{
    switch (value_class) {
        case HELIA_FLOAT_CLASS_NAN:
            return "nan";
        case HELIA_FLOAT_CLASS_POS_INF:
            return "+inf";
        case HELIA_FLOAT_CLASS_NEG_INF:
            return "-inf";
        default:
            break;
    }
    snprintf(buffer, buffer_size, "%.6g", value);
    return buffer;
}

/*
 * The caller passes the class it decoded from the element's storage rather
 * than letting this function re-derive it: reaching a double here costs a
 * widening conversion, which under -ffinite-math-only is licensed to produce
 * anything at all for a NaN or Inf operand. Only the finite half of a mixed
 * pairing is ever rendered from the value.
 */
void helia_test_nonfinite_mismatch(
    int index,
    int expected_class,
    double expected,
    int actual_class,
    double actual
)
{
    char expected_text[64];
    char actual_text[64];
    printf(
        "HELIA_NONFINITE_MISMATCH[%d]: exp=%s got=%s\r\n",
        index,
        helia_test_float_token(expected_class, expected, expected_text, sizeof(expected_text)),
        helia_test_float_token(actual_class, actual, actual_text, sizeof(actual_text))
    );
}

/*
 * Per-tensor count, so the reporting parser can distinguish a non-finite
 * mismatch from a tolerance overrun even when the per-element reports were
 * exhausted by earlier failures. The headroom sentinel cannot carry that
 * distinction: it also fires for a tensor with no finite element to measure.
 */
void helia_test_nonfinite_mismatch_summary(int count)
{
    if (count > 0) {
        printf("HELIA_NONFINITE_MISMATCHES n=%d\r\n", count);
    }
}

static uint32_t helia_test_bits_at(const void *base, int index, int width)
{
    if (width == 2) {
        uint16_t bits;
        memcpy(&bits, (const uint8_t *)base + (size_t)index * 2u, sizeof(bits));
        return bits;
    }
    uint32_t bits;
    memcpy(&bits, (const uint8_t *)base + (size_t)index * 4u, sizeof(bits));
    return bits;
}

/* Sign-magnitude order on raw bits: -0 maps below +0, larger magnitudes further out. */
static int64_t helia_test_bits_key(uint32_t bits, uint32_t sign_bit)
{
    const int64_t magnitude = (int64_t)(bits & (sign_bit - 1u));
    return (bits & sign_bit) ? -magnitude - 1 : magnitude;
}

int helia_test_float_interval(
    const void *actual,
    const void *lo,
    const void *hi,
    const uint8_t *zero_ok,
    int count,
    int width,
    int max_reports
)
{
    const uint32_t sign_bit = width == 2 ? 0x8000u : 0x80000000u;
    const uint32_t exp_mask = width == 2 ? 0x7C00u : 0x7F800000u;
    int failures = 0;
    for (int i = 0; i < count; ++i) {
        const uint32_t a = helia_test_bits_at(actual, i, width);
        const uint32_t l = helia_test_bits_at(lo, i, width);
        const uint32_t h = helia_test_bits_at(hi, i, width);
        const bool a_special = (a & exp_mask) == exp_mask;
        const bool a_nan = a_special && (a & ~(sign_bit | exp_mask)) != 0u;
        bool ok;
        if ((l & exp_mask) == exp_mask) {
            const bool l_nan = (l & ~(sign_bit | exp_mask)) != 0u;
            ok = l_nan ? a_nan : a == l;
        } else {
            const int64_t key = helia_test_bits_key(a, sign_bit);
            ok = !a_special && key >= helia_test_bits_key(l, sign_bit) && key <= helia_test_bits_key(h, sign_bit);
            if (!ok && zero_ok != NULL && zero_ok[i] != 0u) {
                ok = a == (zero_ok[i] == 2u ? sign_bit : 0u);
            }
        }
        if (!ok) {
            ++failures;
            if (failures <= max_reports) {
                printf("Mismatch[%d]: lo=0x%lx hi=0x%lx got=0x%lx\r\n", i, (unsigned long)l, (unsigned long)h,
                       (unsigned long)a);
            }
        }
    }
    printf("HELIA_FLOAT_INTERVAL failures=%d n=%d\r\n", failures, count);
    return failures;
}

void helia_guard_arm(uint8_t *head, uint8_t *tail, void *body, size_t body_bytes, bool poison_body)
{
    memset(head, HELIA_GUARD_CANARY_BYTE, HELIA_GUARD_BYTES);
    memset(tail, HELIA_GUARD_CANARY_BYTE, HELIA_GUARD_BYTES);
    if (poison_body && body != NULL && body_bytes != 0) {
        memset(body, HELIA_GUARD_POISON_BYTE, body_bytes);
    }
}

void helia_guard_check(const char *label, const uint8_t *head, const uint8_t *tail, int *failures)
{
    unsigned int i;
    int head_breach = 0;
    int tail_breach = 0;
    for (i = 0; i < HELIA_GUARD_BYTES; ++i) {
        if (head[i] != HELIA_GUARD_CANARY_BYTE) {
            head_breach = 1;
            break;
        }
    }
    for (i = 0; i < HELIA_GUARD_BYTES; ++i) {
        if (tail[i] != HELIA_GUARD_CANARY_BYTE) {
            tail_breach = 1;
            break;
        }
    }
    if (head_breach || tail_breach) {
        ++(*failures);
        /* A corrupted head canary is a write before the buffer (underrun); a
         * corrupted tail canary is a write past it (overrun). Report which
         * so the direction of the boundary defect isn't misidentified. */
        printf("GuardBreach[%s]: %s%s%s detected (canary corrupted)\r\n",
               label,
               head_breach ? "underrun" : "",
               (head_breach && tail_breach) ? " and " : "",
               tail_breach ? "overrun" : "");
    }
}

void helia_guard_check_untouched(const char *label, const void *body, size_t body_bytes, int *failures)
{
    const uint8_t *bytes = (const uint8_t *)body;
    size_t i;
    if (body == NULL) {
        return;
    }
    for (i = 0; i < body_bytes; ++i) {
        if (bytes[i] != HELIA_GUARD_POISON_BYTE) {
            ++(*failures);
            /* Reported as a guard breach: the kernel returned an error status
             * for this call, so any byte it wrote is an out-of-contract write
             * rather than a value mismatch. */
            printf("GuardBreach[%s]: body write detected at byte %u despite rejected call (poison overwritten)\r\n",
                   label, (unsigned int)i);
            return;
        }
    }
}

void helia_guard_repoison(void *first, void *body, size_t body_bytes)
{
    if (first == NULL || body == NULL || body_bytes == 0) {
        return;
    }
    memcpy(first, body, body_bytes);
    memset(body, HELIA_GUARD_SECOND_POISON_BYTE, body_bytes);
}

void helia_guard_check_same(const char *label, const void *first, const void *body, size_t body_bytes,
                            int *failures)
{
    const uint8_t *before = (const uint8_t *)first;
    const uint8_t *after = (const uint8_t *)body;
    size_t i;
    if (first == NULL || body == NULL) {
        ++(*failures);
        printf("GuardBreach[%s]: no buffer to compare between calls\r\n", label);
        return;
    }
    for (i = 0; i < body_bytes; ++i) {
        if (before[i] != after[i]) {
            ++(*failures);
            printf("GuardBreach[%s]: byte %u is 0x%02x after the first call and 0x%02x after the second "
                   "(unwritten, or not the same result)\r\n",
                   label, (unsigned int)i, (unsigned int)before[i], (unsigned int)after[i]);
            return;
        }
    }
}

static size_t helia_guard_slack_bytes(size_t body_bytes, size_t used_bytes)
{
    size_t slack;
    if (used_bytes >= body_bytes) {
        return 0;
    }
    slack = body_bytes - used_bytes;
    return slack < HELIA_GUARD_BYTES ? slack : HELIA_GUARD_BYTES;
}

void helia_guard_stamp_at(void *body, size_t body_bytes, size_t used_bytes)
{
    size_t slack = helia_guard_slack_bytes(body_bytes, used_bytes);
    if (body != NULL && slack != 0) {
        memset((uint8_t *)body + used_bytes, HELIA_GUARD_CANARY_BYTE, slack);
    }
}

void helia_guard_check_at(const char *label, const void *body, size_t body_bytes, size_t used_bytes, int *failures)
{
    size_t slack = helia_guard_slack_bytes(body_bytes, used_bytes);
    const uint8_t *slack_start = (const uint8_t *)body + used_bytes;
    size_t i;
    if (body == NULL) {
        return;
    }
    for (i = 0; i < slack; ++i) {
        if (slack_start[i] != HELIA_GUARD_CANARY_BYTE) {
            ++(*failures);
            printf("GuardBreach[%s]: overrun detected (canary corrupted)\r\n", label);
            return;
        }
    }
}

/*
 * Printed rather than returning a bare argument error, so the report can tell a
 * sizer answering outside its documented contract from a kernel rejecting its
 * arguments. The failure count is left to the caller's existing status path so
 * a case still emits exactly one failure summary line.
 */
void helia_test_sizer_invalid(const char *label, long long value)
{
    printf("HELIA_SIZER_INVALID[%s]: %lld\r\n", label, value);
}

void helia_test_sizer_over_capacity(const char *label, long long value, long long capacity)
{
    printf("HELIA_SIZER_OVER_CAPACITY[%s]: %lld > %lld\r\n", label, value, capacity);
}
