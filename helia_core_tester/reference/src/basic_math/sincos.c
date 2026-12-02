/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: Apache-2.0
 *
 * SinCos: sine and cosine of each angle (radians), each the binary64 result rounded once to the
 * element type. sin keeps the sign of zero; a NaN or infinite angle gives NaN in both outputs.
 */
#include <math.h>

#include "hct_ref_internal.h"

static void store_once(HctTensor *t, int64_t i, double v)
{
    if (t->dtype == HCT_FLOAT16)
    {
        ((uint16_t *)t->data)[i] = hct_f64_to_f16(v);
    }
    else
    {
        ((float *)t->data)[i] = (float)v;
    }
}

static int32_t sincos_float(const HctNoParams *p, const HctTensor *inputs, int32_t num_inputs, HctTensor *outputs,
                            int32_t num_outputs, int32_t dtype)
{
    if (p == NULL)
    {
        return HCT_E_NULL;
    }
    HCT_TRY(hct_check_io(inputs, num_inputs, 1, outputs, num_outputs, 2));
    int64_t count = 0;
    int64_t sine_count = 0;
    int64_t cosine_count = 0;
    HCT_TRY(hct_check_tensor(&inputs[0], dtype, &count));
    HCT_TRY(hct_check_tensor(&outputs[0], dtype, &sine_count));
    HCT_TRY(hct_check_tensor(&outputs[1], dtype, &cosine_count));
    HCT_TRY(hct_check_same_shape(&inputs[0], &outputs[0]));
    HCT_TRY(hct_check_same_shape(&inputs[0], &outputs[1]));
    for (int64_t i = 0; i < count; ++i)
    {
        const double x = hct_load_f32(&inputs[0], i);
        store_once(&outputs[0], i, isfinite(x) ? sin(x) : NAN);
        store_once(&outputs[1], i, isfinite(x) ? cos(x) : NAN);
    }
    return HCT_OK;
}

int32_t hct_ref_sincos_f32(const HctNoParams *params, const HctTensor *inputs, int32_t num_inputs, HctTensor *outputs,
                           int32_t num_outputs)
{
    return sincos_float(params, inputs, num_inputs, outputs, num_outputs, HCT_FLOAT32);
}

int32_t hct_ref_sincos_f16(const HctNoParams *params, const HctTensor *inputs, int32_t num_inputs, HctTensor *outputs,
                           int32_t num_outputs)
{
    return sincos_float(params, inputs, num_inputs, outputs, num_outputs, HCT_FLOAT16);
}
