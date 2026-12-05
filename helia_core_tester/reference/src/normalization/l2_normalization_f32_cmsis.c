/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: Apache-2.0
 *
 * Named variant: ns-cmsis-nn's arm_nn_l2_normalization_f32 on one float target, bit for bit. Rows are the
 * input's last dim.
 *
 * A row of one element: |x| below 1e-6f gives x * 1e6f; below 2^64 gives +-1; above that, the ordered replay.
 * Wider rows take the squared norm from +0:
 *   target 0 (Helium): element j goes to lane j % 4 as a fused multiply-add (vfmaq; the predicated tail adds
 *     0 * 0), and arm_nn_vec_reduce_add_f32 adds the lanes left to right, ((l0 + l1) + l2) + l3;
 *   target 1 (scalar with an FPU): one running sum, each square fused into it (GCC -Ofast contracts
 *     sum += a * a);
 *   target 2 (soft float): one running sum of rounded squares.
 * A sum whose bits reach 0x7f000000 is replaced by the ordered replay: a running sum of rounded squares. If
 * that is not finite the row is written directly: NaN where the input is nonfinite or the sum is NaN, else the
 * input's signed zero. Otherwise each output is x * (1 / max(sqrtf(sum), 1e-6f)), every step rounded to float32.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "hct_ref_internal.h"

#define LANES 4
#define L2_EPSILON 1e-6f

static uint32_t f32_bits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

static float bits_f32(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static float squared_norm(const HctTensor *in, int64_t base, int64_t width, int32_t target)
{
    if (target == 0)
    {
        float lane[LANES] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int64_t j = 0; j < width; ++j)
        {
            const float v = hct_load_f32(in, base + j);
            lane[j % LANES] = fmaf(v, v, lane[j % LANES]);
        }
        return ((lane[0] + lane[1]) + lane[2]) + lane[3];
    }
    float sum = 0.0f;
    for (int64_t j = 0; j < width; ++j)
    {
        const float v = hct_load_f32(in, base + j);
        if (target == 1)
        {
            sum = fmaf(v, v, sum);
        }
        else
        {
            const float square = v * v;
            sum = sum + square;
        }
    }
    return sum;
}

/* normalize_large_row: 0 when it wrote the row itself, else the ordered sum. */
static float large_row(const HctTensor *in, HctTensor *out, int64_t base, int64_t width)
{
    float ordered = 0.0f;
    for (int64_t j = 0; j < width; ++j)
    {
        const float v = hct_load_f32(in, base + j);
        const float square = v * v;
        ordered = ordered + square;
    }
    const uint32_t bits = f32_bits(ordered);
    if (bits < 0x7f800000u)
    {
        return ordered;
    }
    for (int64_t j = 0; j < width; ++j)
    {
        const uint32_t value = f32_bits(hct_load_f32(in, base + j));
        const uint32_t result =
            bits > 0x7f800000u || (value & 0x7fffffffu) >= 0x7f800000u ? 0x7fc00000u : value & 0x80000000u;
        hct_store_f32(out, base + j, bits_f32(result));
    }
    return 0.0f;
}

static void normalize_single(const HctTensor *in, HctTensor *out, int64_t i)
{
    const float x = hct_load_f32(in, i);
    const uint32_t word = f32_bits(x);
    const uint32_t magnitude = word & 0x7fffffffu;
    if (magnitude < 0x358637bdu)
    {
        hct_store_f32(out, i, x * 1e6f);
        return;
    }
    if (magnitude < 0x5f800000u)
    {
        hct_store_f32(out, i, bits_f32((word & 0x80000000u) | 0x3f800000u));
        return;
    }
    const float sum = large_row(in, out, i, 1);
    if (sum != 0.0f)
    {
        hct_store_f32(out, i, x * (1.0f / sqrtf(sum)));
    }
}

int32_t hct_ref_l2_normalization_f32_cmsis(const HctCmsisTargetParams *params, const HctTensor *inputs,
                                           int32_t num_inputs, HctTensor *outputs, int32_t num_outputs)
{
    if (params == NULL)
    {
        return HCT_E_NULL;
    }
    if (params->target < 0 || params->target > 2)
    {
        return HCT_E_PARAM;
    }
    int64_t count = 0;
    HCT_TRY(hct_unary_setup(inputs, num_inputs, outputs, num_outputs, HCT_FLOAT32, HCT_FLOAT32, &count));
    const HctTensor *in = &inputs[0];
    if (in->rank < 1 || in->dims[in->rank - 1] < 1)
    {
        return HCT_E_SHAPE;
    }
    const int64_t width = in->dims[in->rank - 1];
    if (width == 1)
    {
        for (int64_t i = 0; i < count; ++i)
        {
            normalize_single(in, &outputs[0], i);
        }
        return HCT_OK;
    }
    for (int64_t base = 0; base < count; base += width)
    {
        float sum = squared_norm(in, base, width, params->target);
        if (f32_bits(sum) >= 0x7f000000u)
        {
            sum = large_row(in, &outputs[0], base, width);
            if (sum == 0.0f)
            {
                continue;
            }
        }
        const float norm = sqrtf(sum);
        const float scale = 1.0f / (norm < L2_EPSILON ? L2_EPSILON : norm);
        for (int64_t j = 0; j < width; ++j)
        {
            hct_store_f32(&outputs[0], base + j, hct_load_f32(in, base + j) * scale);
        }
    }
    return HCT_OK;
}
