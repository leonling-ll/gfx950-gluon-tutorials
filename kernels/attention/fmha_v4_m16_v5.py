"""16x16 attention with an RMS probe, scalar seed, and zero-spill Normal recovery (v5, variant of v3).

Extends fmha_v4_m16_v3 by keeping fixed-pass guard-miss replay inline in
probe_and_normal (removing the temporary route-5 deferral state). This restores
the 439-instruction zero-vadd fixed hot loop (~+1.1% Normal throughput over
13eeb41) while maintaining 0 VGPR spills across all three dispatches (BHSD and
BSHD) and bitwise-identical outputs/LSE/flags to v3.
Use FA_MODULE=fmha_v4_m16_v5 with the v2 compiler and PV-tail scheduler settings.
"""

from fmha_v4_m16_split import (
    balanced_coordinates,
    fallback_inline_miss,
    launch_split,
    prepare_attention_sets,
    run_attention,
    run_fixed_inline_miss,
    split_attention_pass,
)
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def probe_and_normal(
    Q, K, V,
    SM_SCALE: gl.constexpr,
    L, Out, Flags,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_km, stride_kk,
    stride_vz, stride_vh, stride_vm, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_DMODEL: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
):
    gl.static_assert(HQ == 8 and HK == 8 and BLOCK_DMODEL == 128 and N_CTX == 8192)
    h, m, z = gl.program_id(0), gl.program_id(1), gl.program_id(2)
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [8, 1], [1, 0])
    rows = gl.arange(0, 32, layout=gl.SliceLayout(1, layout))
    cols = gl.arange(0, 32, layout=gl.SliceLayout(0, layout))
    # Sample 32 queries and eight K tiles, rotating the sampled features across workgroups.
    dims = cols + 32 * ((h + m) % 4)
    qi = m * BLOCK_M + (rows * 255 // 31)
    ki = ((rows // 4) * 127 // 7) * 64 + (rows % 4) * 21
    q = gl.load(
        Q + z * stride_qz + h * stride_qh + qi[:, None] * stride_qm + dims[None, :] * stride_qk
    ).to(gl.float32)
    k = gl.load(
        K + z * stride_kz + h * stride_kh + ki[:, None] * stride_km + dims[None, :] * stride_kk
    ).to(gl.float32)
    q2 = gl.sum(gl.sum(q * q, axis=1), axis=0) * (1.0 / 1024.0)
    k2 = gl.sum(gl.reshape(gl.sum(k * k, axis=1), (8, 4)), axis=1) * (1.0 / 128.0)
    variance = q2 * k2 * (1.44269504089**2)
    tiles = gl.arange(0, 8, layout=variance.type.layout)
    left = gl.sum(((tiles < 4) & (variance > 30.0)).to(gl.int32), axis=0)
    right = gl.sum(((tiles >= 4) & (variance > 30.0)).to(gl.int32), axis=0)
    # 0 runs the fixed pass (with inline miss replay), 1 splits the two halves, and 2 goes online.
    route = gl.where(gl.sum(variance, axis=0) <= 40.0, 0, 2)
    route = gl.where((right >= 3) & (left == 0), 1, route)
    gl.store(Flags + (z * HQ + h) * 32 + m, route)
    if route != 0:
        return
    run_fixed_inline_miss(
        Q, K, V, SM_SCALE, L, Out,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_km, stride_kk,
        stride_vz, stride_vh, stride_vm, stride_vk,
        stride_oz, stride_oh, stride_om, stride_ok,
        HQ, HK, N_CTX, IS_CAUSAL, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
    )


@gluon.jit
def stress_after_normal(
    Q, K, V,
    SM_SCALE: gl.constexpr,
    L, Out, Flags,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_km, stride_kk,
    stride_vz, stride_vh, stride_vm, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_DMODEL: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
):
    head, tile, batch, active = balanced_coordinates(HQ, N_CTX, BLOCK_M)
    if not active:
        return
    flag = Flags + (batch * HQ + head) * (N_CTX // BLOCK_M) + tile
    route = gl.load(flag)
    if route == 1:
        replay = split_attention_pass(
            Q, K, V,
            SM_SCALE,
            L, Out,
            stride_qz, stride_qh, stride_qm, stride_qk,
            stride_kz, stride_kh, stride_km, stride_kk,
            stride_vz, stride_vh, stride_vm, stride_vk,
            stride_oz, stride_oh, stride_om, stride_ok,
            HQ, HK, N_CTX, IS_CAUSAL,
            BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
            TILE_LOCAL=False,
            HIGH_IN_SECOND_HALF=True,
        )
        gl.store(flag, gl.where(replay, 3, 1))


def launch_into(q, k, v, o, lse, flags, metadata):
    """Launch the specialized forward into contiguous FP32 LSE and int32 workgroup flags."""
    return launch_split(
        q, k, v, o, lse, flags, metadata,
        probe_and_normal, stress_after_normal, fallback_fn=fallback_inline_miss,
    )


def run_gluon_attention(q, k, v, o, metadata, scale_on_q: bool = True):
    """Write non-causal attention into o, following the fmha_v4 calling convention."""
    return run_attention(q, k, v, o, metadata, scale_on_q, launch_into)


def prepare_attention(sets, scale_on_q):
    return prepare_attention_sets(
        sets, scale_on_q, probe_and_normal, stress_after_normal, fallback_fn=fallback_inline_miss,
    )
