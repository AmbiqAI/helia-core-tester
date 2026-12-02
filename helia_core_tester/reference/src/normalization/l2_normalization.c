/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: Apache-2.0
 *
 * L2Normalization over the last dimension (ns-cmsis-nn arm_nn_l2_normalization_f32's definition):
 * x / max(sqrt(sum x^2), 1e-6f), each output the binary64 quotient rounded once to binary32. The
 * binary64 products are exact and the norm is not limited to the binary32 range, so a row whose
 * float32 sum of squares would overflow is normalized here rather than flushed to zero. A NaN
 * makes its row NaN; an infinite component gives NaN there and signed zeros elsewhere.
 */
#include <math.h>

#include "hct_ref_internal.h"

#define HCT_L2_NORM_EPSILON 1e-6f

int32_t hct_ref_l2_normalization_f32(const HctNoParams *params, const HctTensor *inputs, int32_t num_inputs,
                                     HctTensor *outputs, int32_t num_outputs)
{
    if (params == NULL)
    {
        return HCT_E_NULL;
    }
    int64_t count = 0;
    HCT_TRY(hct_unary_setup(inputs, num_inputs, outputs, num_outputs, HCT_FLOAT32, HCT_FLOAT32, &count));
    const HctTensor *in = &inputs[0];
    if (in->rank < 1 || in->dims[in->rank - 1] < 1)
    {
        return HCT_E_SHAPE;
    }
    const int64_t width = in->dims[in->rank - 1];
    for (int64_t row = 0; row < count / width; ++row)
    {
        const int64_t base = row * width;
        double sum = 0.0;
        for (int64_t j = 0; j < width; ++j)
        {
            const double x = hct_load_f32(in, base + j);
            sum += x * x;
        }
        const double norm = sqrt(sum);
        const double denom = isnan(norm) ? NAN : fmax(norm, (double)HCT_L2_NORM_EPSILON);
        for (int64_t j = 0; j < width; ++j)
        {
            hct_store_f32(&outputs[0], base + j, (float)(hct_load_f32(in, base + j) / denom));
        }
    }
    return HCT_OK;
}
