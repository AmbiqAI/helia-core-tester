/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: Apache-2.0
 *
 * Boolean masks: CAST from bool to int32 (0, 1) or float32 (+0.0f, 1.0f), and the count of true
 * elements as one int32.
 */
#include "hct_ref_internal.h"

static int32_t cast_bool(const HctNoParams *p, const HctTensor *inputs, int32_t num_inputs, HctTensor *outputs,
                         int32_t num_outputs, int32_t out_dtype)
{
    if (p == NULL)
    {
        return HCT_E_NULL;
    }
    int64_t count = 0;
    HCT_TRY(hct_unary_setup(inputs, num_inputs, outputs, num_outputs, HCT_BOOL, out_dtype, &count));
    for (int64_t i = 0; i < count; ++i)
    {
        const int32_t set = hct_load_i32(&inputs[0], i) != 0;
        if (out_dtype == HCT_FLOAT32)
        {
            hct_store_f32(&outputs[0], i, set ? 1.0f : 0.0f);
        }
        else
        {
            hct_store_i32(&outputs[0], i, set);
        }
    }
    return HCT_OK;
}

int32_t hct_ref_cast_bool_s32(const HctNoParams *params, const HctTensor *inputs, int32_t num_inputs,
                              HctTensor *outputs, int32_t num_outputs)
{
    return cast_bool(params, inputs, num_inputs, outputs, num_outputs, HCT_INT32);
}

int32_t hct_ref_cast_bool_f32(const HctNoParams *params, const HctTensor *inputs, int32_t num_inputs,
                              HctTensor *outputs, int32_t num_outputs)
{
    return cast_bool(params, inputs, num_inputs, outputs, num_outputs, HCT_FLOAT32);
}

int32_t hct_ref_count_true(const HctNoParams *params, const HctTensor *inputs, int32_t num_inputs, HctTensor *outputs,
                           int32_t num_outputs)
{
    if (params == NULL)
    {
        return HCT_E_NULL;
    }
    HCT_TRY(hct_check_io(inputs, num_inputs, 1, outputs, num_outputs, 1));
    int64_t count = 0;
    int64_t out_count = 0;
    HCT_TRY(hct_check_tensor(&inputs[0], HCT_BOOL, &count));
    HCT_TRY(hct_check_tensor(&outputs[0], HCT_INT32, &out_count));
    if (out_count != 1 || count > INT32_MAX)
    {
        return HCT_E_SHAPE;
    }
    int32_t total = 0;
    for (int64_t i = 0; i < count; ++i)
    {
        total += hct_load_i32(&inputs[0], i) != 0;
    }
    hct_store_i32(&outputs[0], 0, total);
    return HCT_OK;
}
