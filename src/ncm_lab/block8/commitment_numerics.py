"""Explicit matched precision for frozen commitment diagnostics, never training."""

from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


POLICY_ID = 'fp32_math_sdpa_no_tf32_v1'


def contract():
    return dict(id=POLICY_ID, parameter_dtype='float32', attention_backend='math',
        float32_matmul_precision='highest', matmul_tf32=False,
        math_sdpa_reduced_precision=False, verify_source_before_cast=True,
        applies_to=['native8', 'native1', 'adapted_ar', 'original_ar'],
        parity_absolute_tolerance=.08, parity_relative_tolerance=.02)


def validate(value):
    if value != contract():
        raise ValueError('unregistered frozen diagnostic numerical policy')


def flags():
    return dict(tf32=torch.backends.cuda.matmul.allow_tf32,
        float32_precision=torch.get_float32_matmul_precision(),
        math_reduction=torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
        attention={k: getattr(torch.backends.cuda, k)() for k in
            ('flash_sdp_enabled', 'math_sdp_enabled', 'mem_efficient_sdp_enabled', 'cudnn_sdp_enabled')
            if hasattr(torch.backends.cuda, k)})


@contextmanager
def policy(value=None):
    """Apply one policy to every gate/rollout/oracle, restoring caller globals."""
    if value is None:
        yield
        return
    validate(value)
    original = flags()
    try:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(original['math_reduction'])
        torch.set_float32_matmul_precision(original['float32_precision'])
        torch.backends.cuda.matmul.allow_tf32 = original['tf32']
        if flags() != original:
            raise ValueError('diagnostic numerical backend flags were not restored')


def cast(model, value):
    """Cast only after source verification; retain parameter version counters."""
    validate(value)
    with torch.inference_mode(False):
        model.to(dtype=torch.float32)
    if (any(p.dtype != torch.float32 for p in model.parameters())
            or any(b.is_floating_point() and b.dtype != torch.float32 for b in model.buffers())):
        raise ValueError('all floating diagnostic parameters and buffers must be FP32')
