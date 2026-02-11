#ifndef PYT_MX_SHARED_EXP_CUH
#define PYT_MX_SHARED_EXP_CUH

#include "common.cuh"
#include "quantize.cuh"

//-----------------------------------------------------------------------
// Bound the shared_exp based on ebits
//-----------------------------------------------------------------------
__host__ __device__ __forceinline__
int clamp_shared_exp(
    int shared_exp,
    const int ebits
) {
    // Set overflowing shared exps to NaN and
    // bound underflowing shared exps to -emax
    // Note that (for 8 bits) the min scale is -127, not -126
    int emax = ebits != 0 ? (1 << (ebits-1)) - 1 : FLOAT32_EXP_MAX;
    int shared_ub = shared_exp - FLOAT32_EXP_BIAS;
    shared_exp = shared_ub > emax ? FLOAT32_EXP_MAX : shared_exp;
    shared_exp = shared_ub < -emax ? FLOAT32_EXP_BIAS-emax : shared_exp;
    return shared_exp;
}

//-----------------------------------------------------------------------
// Compute shared scale for MX
//-----------------------------------------------------------------------
__host__ __device__ __forceinline__
float mx_get_shared_scale(
    int shared_exp,
    const int scale_bits,
    const float elem_max_norm
) {
    // Offset shared exponent by elem_emax, preserve NaNs
    const int elem_emax = get_unbiased_exponent(elem_max_norm);
    shared_exp = (shared_exp != FLOAT32_EXP_MAX) ? \
                 shared_exp - elem_emax : shared_exp;

    // Clamp to scale_bits range
    shared_exp = clamp_shared_exp(shared_exp, scale_bits);

    // Scale mantissa is 1 on the MSB mantissa bit if
    // scale is subnormal or NaN, otherwise 0
    const int scale_mant = \
            (shared_exp == 0 || shared_exp == FLOAT32_EXP_MAX) ? \
            (FLOAT32_IMPLIED1 >> 1) : 0;

    // Construct scale
    return construct_float(0, shared_exp, scale_mant);
}

//-----------------------------------------------------------------------
// Compute shared scale for MX with mantissa-aware scale format (E5M3).
// Instead of a pure power-of-2 (E*M0), quantize the scale itself to
// the given floating-point format, preserving mantissa precision.
//-----------------------------------------------------------------------
__host__ __device__ __forceinline__
float mx_get_shared_scale_e5m3(
    float max_elem,
    const float elem_max_norm,
    const int scale_ebits,
    const int scale_mbits,
    const float scale_max_norm,
    const RoundingMode rounding_mode
) {
    // If block is all zeros, return scale=1 to avoid division by zero
    if (max_elem == 0.0f) return 1.0f;

    // Compute ideal scale: maps max element into elem format range
    float scale = max_elem / elem_max_norm;

    // Quantize the scale to E5M3 format
    scale = quantize_elemwise(
        scale, scale_mbits, scale_ebits, scale_max_norm,
        rounding_mode, true, true
    );

    // Guard: if scale quantized to zero (very small input),
    // return 1 to avoid division by zero (block will flush to zero)
    if (scale == 0.0f) return 1.0f;

    return scale;
}

#endif
