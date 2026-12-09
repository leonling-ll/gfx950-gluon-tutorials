"""16x16 attention with tile-local softmax and batch-wise head rotation.

Sample real QK scores to locate a high-amplitude half. Use a separate maximum
for each query row in each high-amplitude K tile. Rotate logical heads between
physical XCD slots across batches to distribute heterogeneous head workloads.
Use FA_MODULE=fmha_v4_m16_v4 with the v2 compiler and PV-tail scheduler settings.
"""

from common import remap_xcd
from fmha_v4_m16_split import (
    balanced_coordinates,
    launch_split,
    prepare_attention_sets,
    run_attention,
    run_fixed_if_selected,
    split_attention_pass,
)
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import DotOperandLayout
from triton.experimental.gluon.language.amd import AMDMFMALayout
from triton.experimental.gluon.language.amd.cdna4 import mfma as mfma_cdna4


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
    # The probe grid has one slot per logical head and 32 query tiles per batch.
    head = gl.program_id(0)
    target = (head + gl.program_id(2)) % HQ
    delta = (target - head).to(gl.int64)
    Q += delta * stride_qh
    K += delta * stride_kh
    V += delta * stride_vh
    Out += delta * stride_oh
    L += delta * N_CTX
    Flags += delta * (N_CTX // BLOCK_M)
    # Probe valid query rows and keys across the sequence before streaming K/V.
    query_head = remap_xcd(gl.program_id(0), HQ)
    query_start = gl.program_id(1) * BLOCK_M
    valid_query_rows = gl.minimum(N_CTX - query_start, BLOCK_M)
    q_base = Q + gl.program_id(2) * stride_qz + query_head * stride_qh
    k_base = K + gl.program_id(2) * stride_kz + (query_head * HK // HQ) * stride_kh
    warp_count: gl.constexpr = gl.num_warps()
    log2_scale: gl.constexpr = SM_SCALE * 1.44269504089
    load_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [warp_count, 1], [1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, load_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, load_layout)
    head_dims = gl.arange(0, BLOCK_DMODEL, layout=col_layout)
    query_rows = query_start + gl.arange(0, 64, layout=row_layout) * (valid_query_rows - 1) // 63
    # Include both ends of the sequence and both ends of each selected K tile.
    sample = gl.arange(0, 32, layout=row_layout)
    sampled_tile = (sample // 4) * (N_CTX // BLOCK_N - 1) // 7
    in_tile = (sample % 4) * (BLOCK_N - 1) // 3
    key_rows = sampled_tile * BLOCK_N + in_tile
    q_sample = gl.load(q_base + query_rows[:, None] * stride_qm + head_dims[None, :] * stride_qk)
    k_sample = gl.load(k_base + key_rows[:, None] * stride_km + head_dims[None, :] * stride_kk)
    q_sample = (q_sample.to(gl.float32) * log2_scale).to(Q.dtype.element_ty)
    probe_layout: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[warp_count, 1]
    )
    q_operand = gl.convert_layout(q_sample, DotOperandLayout(0, probe_layout, k_width=8))
    k_operand = gl.convert_layout(
        gl.permute(k_sample, (1, 0)), DotOperandLayout(1, probe_layout, k_width=8)
    )
    scores = mfma_cdna4(
        q_operand,
        k_operand,
        gl.zeros([query_rows.shape[0], key_rows.shape[0]], gl.float32, layout=probe_layout),
    )
    reject = gl.max(gl.max((scores > 18.125).to(gl.int32), axis=1), axis=0) != 0
    if reject:
        hot = gl.max((scores > 18.125).to(gl.int32), axis=0)
        ix = gl.convert_layout(key_rows // BLOCK_N, hot.type.layout)
        first = gl.min(gl.where(hot != 0, ix, 128), axis=0)
        last = gl.max(gl.where(hot != 0, ix, -1), axis=0)
        # Split a high second half (1) or first half (4). Otherwise run online (2).
        route = gl.where(first >= 64, 1, gl.where(last < 64, 4, 2))
        by_tile = gl.max(gl.reshape(hot, (8, 4)), axis=1)
        spread = gl.sum((by_tile != 0).to(gl.int32), axis=0) >= 2
        route = gl.where(spread, route, 2)
    else:
        energy = gl.sum(gl.sum(scores * scores, axis=1), axis=0)
        route = gl.where(energy > 5.0 * scores.shape[0] * scores.shape[1], 2, 0)
    route = run_fixed_if_selected(
        route, Q, K, V, SM_SCALE, L, Out,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_km, stride_kk,
        stride_vz, stride_vh, stride_vm, stride_vk,
        stride_oz, stride_oh, stride_om, stride_ok,
        HQ, HK, N_CTX, IS_CAUSAL, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
    )
    gl.store(
        Flags + (gl.program_id(2) * HQ + remap_xcd(gl.program_id(0), HQ)) * 32 + gl.program_id(1),
        route,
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
    target = (head + batch + tile // 32) % HQ
    delta = (target - head).to(gl.int64)
    Q += delta * stride_qh
    K += delta * stride_kh
    V += delta * stride_vh
    Out += delta * stride_oh
    L += delta * N_CTX
    Flags += delta * (N_CTX // BLOCK_M)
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
            TILE_LOCAL=True,
            HIGH_IN_SECOND_HALF=True,
        )
        gl.store(flag, gl.where(replay, 3, 1))
    elif route == 4:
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
            TILE_LOCAL=True,
            HIGH_IN_SECOND_HALF=False,
        )
        gl.store(flag, gl.where(replay, 3, 4))


def launch_into(q, k, v, o, lse, flags, metadata):
    """Launch the specialized forward into contiguous FP32 LSE and int32 workgroup flags."""
    return launch_split(q, k, v, o, lse, flags, metadata, probe_and_normal, stress_after_normal)


def run_gluon_attention(q, k, v, o, metadata, scale_on_q: bool = True):
    """Write non-causal attention into o, following the fmha_v4 calling convention."""
    return run_attention(q, k, v, o, metadata, scale_on_q, launch_into)


def prepare_attention(sets, scale_on_q):
    return prepare_attention_sets(sets, scale_on_q, probe_and_normal, stress_after_normal)
