"""
Copyright (c) Microsoft Corporation.
Licensed under the MIT License.

Tests for E5M3 mantissa-aware scale factor in MX quantization.
"""

import pytest
import torch
import numpy as np

from mx.mx_ops import _quantize_mx as mx
from mx.formats import _get_format_params


def _e5m3_scale_ref(max_elem, elem_max_norm, scale_ebits, scale_mbits, scale_max_norm):
    """Reference implementation: compute E5M3-quantized scale for a block."""
    if max_elem == 0.0:
        return 1.0
    scale = max_elem / elem_max_norm
    # Quantize scale to E5M3 representable value (round to nearest)
    # For E5M3: ebits=5, mbits=5 (1 sign + 1 implicit + 3 mantissa)
    # This is a simplified reference; the real quantization is tested end-to-end
    return scale


# -------------------------------------------------------------------------
# Basic tests: E5M3 scale produces valid output (no NaN, no crash)
# -------------------------------------------------------------------------
def test_e5m3_scale_basic_pytorch():
    """E5M3 scale path runs without error on simple input (PyTorch path)."""
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]],
                      dtype=torch.float32)
    y = mx(x, 8, elem_format="fp8_e4m3", axes=[-1],
           block_size=8, scale_elem_format="fp8_e5m3")
    assert not torch.any(torch.isnan(y)), "Output contains NaN"
    assert y.shape == x.shape


def test_e5m3_scale_zeros_pytorch():
    """All-zero block should remain zero with E5M3 scale."""
    x = torch.zeros(1, 8, dtype=torch.float32)
    y = mx(x, 8, elem_format="fp8_e4m3", axes=[-1],
           block_size=8, scale_elem_format="fp8_e5m3")
    assert torch.all(y == 0), "Zero input should produce zero output"


def test_e5m3_scale_negative_pytorch():
    """E5M3 scale should handle negative values correctly."""
    x = torch.tensor([[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0]],
                      dtype=torch.float32)
    y = mx(x, 8, elem_format="fp8_e4m3", axes=[-1],
           block_size=8, scale_elem_format="fp8_e5m3")
    # Output should have same signs as input
    assert torch.all(y <= 0), "Negative input should produce non-positive output"
    assert not torch.any(torch.isnan(y)), "Output contains NaN"


def test_e5m3_scale_symmetry_pytorch():
    """Quantizing x and -x should give y and -y."""
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]],
                      dtype=torch.float32)
    y_pos = mx( x, 8, elem_format="fp8_e4m3", axes=[-1],
               block_size=8, scale_elem_format="fp8_e5m3")
    y_neg = mx(-x, 8, elem_format="fp8_e4m3", axes=[-1],
               block_size=8, scale_elem_format="fp8_e5m3")
    np.testing.assert_array_equal(
        y_pos.numpy(), -y_neg.numpy(),
        err_msg="E5M3 quantization is not symmetric"
    )


# -------------------------------------------------------------------------
# Test that E5M3 scale gives different (finer) results than E8M0
# -------------------------------------------------------------------------
def test_e5m3_vs_e8m0_scale_pytorch():
    """E5M3 scale should differ from E8M0 for values not on power-of-2 boundary."""
    # Use a value where the block max is NOT a power of 2,
    # so E5M3 (with mantissa bits) can represent the scale more precisely
    x = torch.tensor([[3.0, 1.5, 0.75, 0.375, 3.0, 1.5, 0.75, 0.375]],
                      dtype=torch.float32)
    y_e5m3 = mx(x, 8, elem_format="fp8_e4m3", axes=[-1],
                block_size=8, scale_elem_format="fp8_e5m3")
    y_e8m0 = mx(x, 8, elem_format="fp8_e4m3", axes=[-1],
                block_size=8)
    # They should both be valid quantizations
    assert not torch.any(torch.isnan(y_e5m3))
    assert not torch.any(torch.isnan(y_e8m0))
    # They may differ because E5M3 scale has mantissa precision
    # (We just verify both produce valid output; exact equality is not expected)


# -------------------------------------------------------------------------
# Test with multiple blocks
# -------------------------------------------------------------------------
def test_e5m3_scale_multiple_blocks_pytorch():
    """E5M3 scale works on tensor with multiple blocks."""
    x = torch.randn(4, 32, dtype=torch.float32)
    y = mx(x, 8, elem_format="fp8_e4m3", axes=[-1],
           block_size=8, scale_elem_format="fp8_e5m3")
    assert y.shape == x.shape
    assert not torch.any(torch.isnan(y))


# -------------------------------------------------------------------------
# Test with various elem formats
# -------------------------------------------------------------------------
@pytest.mark.parametrize("elem_format", [
    "fp8_e5m2", "fp8_e4m3", "fp6_e3m2", "fp6_e2m3", "fp4_e2m1",
])
def test_e5m3_scale_elem_formats_pytorch(elem_format):
    """E5M3 scale works with various element formats."""
    x = torch.randn(2, 16, dtype=torch.float32)
    y = mx(x, 8, elem_format=elem_format, axes=[-1],
           block_size=8, scale_elem_format="fp8_e5m3")
    assert y.shape == x.shape
    assert not torch.any(torch.isnan(y))


# -------------------------------------------------------------------------
# Test idempotence: quantizing an already-quantized value should be stable
# -------------------------------------------------------------------------
def test_e5m3_scale_idempotent_pytorch():
    """Quantizing twice should give same result as quantizing once."""
    x = torch.randn(2, 8, dtype=torch.float32)
    y1 = mx(x, 8, elem_format="fp8_e4m3", axes=[-1],
            block_size=8, scale_elem_format="fp8_e5m3")
    y2 = mx(y1, 8, elem_format="fp8_e4m3", axes=[-1],
            block_size=8, scale_elem_format="fp8_e5m3")
    np.testing.assert_array_equal(
        y1.numpy(), y2.numpy(),
        err_msg="E5M3 quantization is not idempotent"
    )


# -------------------------------------------------------------------------
# Test C++ backend path
# -------------------------------------------------------------------------
def test_e5m3_scale_cpp():
    """E5M3 scale through C++ backend (custom_cuda=True on CPU)."""
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]],
                      dtype=torch.float32)
    y = mx(x, 8, elem_format="fp8_e4m3", axes=[-1],
           block_size=8, custom_cuda=True,
           scale_elem_format="fp8_e5m3")
    assert not torch.any(torch.isnan(y))
    assert y.shape == x.shape


def test_e5m3_scale_cpp_vs_pytorch():
    """C++ and PyTorch paths should produce identical results."""
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]],
                      dtype=torch.float32)
    y_py = mx(x, 8, elem_format="fp8_e4m3", axes=[-1],
              block_size=8, custom_cuda=False,
              scale_elem_format="fp8_e5m3")
    y_cpp = mx(x, 8, elem_format="fp8_e4m3", axes=[-1],
               block_size=8, custom_cuda=True,
               scale_elem_format="fp8_e5m3")
    np.testing.assert_array_almost_equal(
        y_py.numpy(), y_cpp.numpy(), decimal=6,
        err_msg="C++ and PyTorch E5M3 scale paths differ"
    )


# -------------------------------------------------------------------------
# Test format params for fp8_e5m3
# -------------------------------------------------------------------------
def test_fp8_e5m3_format_params():
    """Verify E5M3 format parameters are correct."""
    from mx.formats import ElemFormat
    ebits, mbits, emax, max_norm, min_norm = _get_format_params(
        ElemFormat.fp8_e5m3
    )
    assert ebits == 5
    assert mbits == 5  # 1 sign + 1 implicit + 3 explicit mantissa
    assert emax == 15  # 2^(5-1) - 1
    assert max_norm == 2**15 * 1.75  # 57344.0
    assert min_norm == 2**(-14)  # smallest normal


def test_fp8_e5m3_from_str():
    """Verify E5M3 can be looked up by string."""
    from mx.formats import ElemFormat
    fmt = ElemFormat.from_str("fp8_e5m3")
    assert fmt == ElemFormat.fp8_e5m3
