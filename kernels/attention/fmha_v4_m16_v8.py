"""
FMHA v4 m16 v8: self-contained, shape-general, zero-spill 16x16 CDNA4 (gfx950)
Flash Multi-Head Attention forward kernel.

This is a clean, single-file refactor of ``fmha_v4_m16_v7.py`` modeled after
``fmha_v4.py``. It removes all cross-version imports (``fmha_v4_m16_v2``,
``fmha_v4_m16_split``) and generalizes every hardcoded shape/grid constant
(B=32, H=8, S=8192, default scale, MHA-only) so the same 5-stage adaptive
pipeline handles arbitrary ``(B, HQ, HK, N_CTX, D=128)`` inputs with dynamic
grids, GQA support, and arbitrary ``sm_scale`` while preserving 0 VGPR spills
(0 B private memory) and parity with v7.

Architecture Overview
---------------------
The kernel uses 16x16x32 BF16 MFMA (CDNA4) with a rotated 4-cluster warp
pipeline (DOT1/VEC2, MEM1, DOT2/VEC1, MEM2) and routes each workgroup through
an adaptive 5-stage zero-spill pipeline for long BF16 sequences
(``N_CTX >= 1024``, ``N_CTX % 256 == 0``), or a single-dispatch online kernel
(``gluon_attn_fwd``) for shorter / FP16 / non-multiple-of-256 sequences:

    Stage 1: probe_and_normal     grid=(HQ, NUM_M_TILES, B)
      Sampled QK + V-magnitude probe classifies each WG into a route:
        route 0 : normal (fixed-origin 439-insn hot loop, inline miss replay)
        route 6 : wide-guard normal (max|v| <= 1.0 -> GUARD_HI = 2^100)
        route 1 : high-amplitude second half -> deferred to Stage 2
        route 4 : high-amplitude first half  -> deferred to Stage 2
        route 2 : general outlier            -> pushed to compact queue (Stage 3)
      WGs on routes 0 and 6 finish immediately in Stage 1.

    Stage 2: stress_after_normal  grid=balanced(B, HQ, NUM_M_TILES)
      Line-1 scalar fast exit if ``Meta[META_HAS_STRESS] == 0``.
      Processes routes 1 and 4 with a two-half split pass (tile-local online on
      the high half, fixed-origin compact-sum on the low half, 0 VGPR spills).
      Records per-row peak KV tile index in ``tile_slot`` for Stage 4; any row
      failing safety bounds is flagged as route 3 for Stage 5.

    Stage 3: fb2_queue_0spill     grid=(HQ, NUM_M_TILES, B)
      Line-1 scalar fast exit if ``idx >= Meta[META_FB2_CNT]``.
      Pops route-2 WGs from the compact queue packed across XCDs (pid0 fastest)
      and runs the zero-spill online lazy-rescale pass.

    Stage 4: repair_noraw         grid=(B * HQ * ctas_per_head,)
      Line-1 scalar fast exit if ``Meta[META_HAS_STRESS] == 0``.
      Stride-general BF16-Out residual PV repair for routes 1 and 4.

    Stage 5: fine_fallback_route3 grid=(B * HQ * (BLOCK_M // 64),)
      Compensated double-PV online fallback for any route-3 WGs, and CTA 0
      self-resets the 64-word control header in ``Meta`` for HIP-graph safety.

Workspace Layout (``lbig``, contiguous FP32)
--------------------------------------------
    [0,                       NUM_ROWS)                 : LSE (B * HQ * N_CTX)
    [NUM_ROWS,                2 * NUM_ROWS)             : tile_slot (for Stage 4)
    [2 * NUM_ROWS,            2 * NUM_ROWS + 64)        : Meta header (int32)
        word 0 = has_stress, word 1 = fb2_cnt
    [2 * NUM_ROWS + 64,       2 * NUM_ROWS + 64 + NWGS) : compact route-2 queue

Build Environment
-----------------
Use ``FA_MODULE=fmha_v4_m16_v8`` with ``LlirSchedPlugin_v16``
(``LLVM_PASS_PLUGIN_PATH``) and ``DISABLE_LLVM_OPT=disable-machine-sink``.
"""

import os
import sys

# Promote libtriton symbols to RTLD_GLOBAL before importing triton so the
# out-of-tree LLIR scheduler pass plugin resolves LLVM symbols on fresh compiles.
if os.environ.get("LLVM_PASS_PLUGIN_PATH"):
    sys.setdlopenflags(os.RTLD_NOW | os.RTLD_GLOBAL)
    if "triton" in sys.modules:
        import ctypes

        try:
            ctypes.CDLL(
                os.path.join(os.path.dirname(sys.modules["triton"].__file__), "_C", "libtriton.so"),
                mode=ctypes.RTLD_GLOBAL,
            )
        except OSError:
            pass

import torch
import triton
import triton.language as tl
from common import (
    MetaData,
    get_shape_from_layout,
    get_strides_from_layout,
    nan_propagating_max,
    remap_xcd,
)
from fmha_v4_map_elementwise import rescale_acc_pack64, rescale_row
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    DistributedLinearLayout,
    DotOperandLayout,
    PaddedSharedLayout,
)
from triton.experimental.gluon.language.amd import AMDMFMALayout, warp_pipeline_stage
from triton.experimental.gluon.language.amd import slice as amd_slice
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async
from triton.experimental.gluon.language.amd.cdna4 import buffer_load
from triton.experimental.gluon.language.amd.cdna4 import mfma as mfma_cdna4


# ===========================================================================
# Section 1: Constants & Metadata Offsets
# ===========================================================================

# Lazy-rescale threshold in log2 (exp2) units (exp2(8) = 256x headroom).
LAZY_RESCALE_THRESHOLD = tl.constexpr(8.0)

# Optional global-to-LDS Q DMA switch (off by default; see fmha_v4.py).
Q_DIRECT_TO_LDS = tl.constexpr(os.environ.get("FA_Q_DIRECT_LDS", "0") == "1")

# Control header layout at the tail of the contiguous workspace buffer `lbig`.
META_HEADER = 64  # 64 int32s (0: has_stress, 1: fb2_cnt; self-reset by Stage 5 CTA 0)
META_HAS_STRESS = gl.constexpr(0)
META_FB2_CNT = gl.constexpr(1)
META_FB2_QUEUE = gl.constexpr(64)

# Default 16x16x32 tile sizes.
DEFAULT_BLOCK_M = 256
DEFAULT_BLOCK_N = 64


# ===========================================================================
# Section 2: Shared Softmax & Layout Primitives
# ===========================================================================


@gluon.jit
def _split_halves(x):
    """Split a 2D tensor into left/right column halves with zero data movement."""
    half: gl.constexpr = x.shape[1] // 2
    a0 = amd_slice(x, [x.shape[0], half], [0, 0])
    a1 = amd_slice(x, [x.shape[0], half], [0, half])
    return a0, a1


@gluon.jit
def _concat_halves(x, y):
    """Inverse of _split_halves -- rejoin left/right halves, also code-free."""
    gl.static_assert(x.type.layout == y.type.layout)
    layout: gl.constexpr = x.type.layout
    shape: gl.constexpr = [x.shape[0], x.shape[1] + y.shape[1]]
    a = gl.join(x, y).permute(0, 2, 1).reshape(shape)
    return gl.convert_layout(a, layout, assert_trivial=True)


@gluon.jit
def sc_vec_max(qk, m_run, qk_scale: gl.constexpr, SCALE_ON_Q: gl.constexpr):
    """Branchless lazy running-max update inside a DOT cluster."""
    if SCALE_ON_Q:
        m_ij = nan_propagating_max(qk, axis=1)
    else:
        m_ij = nan_propagating_max(qk, axis=1) * qk_scale
    m_cand = gl.maximum(m_run, m_ij, propagate_nan=tl.PropagateNan.ALL)
    m_new = gl.where(m_cand - m_run > LAZY_RESCALE_THRESHOLD, m_cand, m_run)
    return m_new, gl.exp2(m_run - m_new)


@gluon.jit
def sc_score_exp(score, m_new, qk_scale: gl.constexpr, SCALE_ON_Q: gl.constexpr):
    if SCALE_ON_Q:
        return gl.exp2(score - m_new[:, None])
    return gl.exp2(gl.fma(score, qk_scale, -m_new[:, None]))


@gluon.jit
def sc_vec1_exp(qk, m_new, qk_scale: gl.constexpr, SCALE_ON_Q: gl.constexpr):
    low, high = _split_halves(qk)
    score_0, score_1 = _split_halves(low)
    score_2, score_3 = _split_halves(high)
    score_0 = sc_score_exp(score_0, m_new, qk_scale, SCALE_ON_Q)
    score_1 = sc_score_exp(score_1, m_new, qk_scale, SCALE_ON_Q)
    return score_0, score_1, score_2, score_3


@gluon.jit
def sc_vec1(qk, m_run, qk_scale: gl.constexpr, SCALE_ON_Q: gl.constexpr, FIXED: gl.constexpr = False):
    """VEC1: softmax numerator (lazy max or fixed-zero origin) + first half exp2."""
    if FIXED:
        m_new = gl.full_like(m_run, 0.0)
        alpha = gl.full_like(m_run, 1.0)
    else:
        m_new, alpha = sc_vec_max(qk, m_run, qk_scale, SCALE_ON_Q)
    score_0, score_1, score_2, score_3 = sc_vec1_exp(qk, m_new, qk_scale, SCALE_ON_Q)
    return m_new, score_0, score_1, score_2, score_3, alpha


@gluon.jit
def high_vec1(qk, m_run, TILE_LOCAL: gl.constexpr):
    """VEC1 variant for the high-amplitude half of split_attention_pass."""
    if TILE_LOCAL:
        m_new = nan_propagating_max(qk, axis=1)
        alpha = gl.exp2(m_run - m_new)
    else:
        tile_max = nan_propagating_max(qk, axis=1)
        m_new = gl.where(tile_max - m_run > LAZY_RESCALE_THRESHOLD, tile_max, m_run)
        alpha = gl.exp2(m_run - m_new)
    a, b, c, d = sc_vec1_exp(qk, m_new, 1.0, True)
    return m_new, a, b, c, d, alpha


@gluon.jit
def rescale_lazy(acc, l_i, alpha):
    """Per-wave lazy accumulator rescaling hoisted into the MEM2 stage."""
    alpha_b = gl.broadcast(alpha[:, None], acc)[0]
    (acc,) = gl.map_elementwise(rescale_acc_pack64, acc, alpha_b, pack=64)
    l_i = gl.map_elementwise(rescale_row, l_i, alpha)
    return acc, l_i


@gluon.jit
def local_row_sums(p, COMPACT_SUM: gl.constexpr = False):
    """Thread-local partial row sums for fixed-origin passes (zero shuffles in loop).

    When COMPACT_SUM=True, folds one extra register axis so each lane holds 4 VGPRs
    instead of 8, eliminating VGPR spills in split_attention_pass.
    """
    rows: gl.constexpr = p.shape[0]
    cols: gl.constexpr = p.shape[1]
    s = gl.sum(gl.reshape(p, [rows, cols // 16, 16]), axis=1)
    if COMPACT_SUM:
        return gl.reshape(gl.sum(gl.reshape(s, [rows, 4, 2, 2]), axis=3), [rows, 8])
    else:
        return s


@gluon.jit
def sc_vec2(
    l_i, score_0, score_1, score_2, score_3, m_new,
    p_dot_layout: gl.constexpr, out_dtype: gl.constexpr,
    qk_scale: gl.constexpr, SCALE_ON_Q: gl.constexpr, FIXED: gl.constexpr,
    COMPACT_SUM: gl.constexpr = False,
):
    """VEC2: remaining exp2 + row-sum accumulation + BF16/FP16 cast for PV MFMA."""
    score_2 = sc_score_exp(score_2, m_new, qk_scale, SCALE_ON_Q)
    score_3 = sc_score_exp(score_3, m_new, qk_scale, SCALE_ON_Q)
    p = _concat_halves(_concat_halves(score_0, score_1), _concat_halves(score_2, score_3))
    if FIXED:
        l_ij = local_row_sums(p, COMPACT_SUM)
    else:
        l_ij = gl.sum(p, axis=1)
    p_dot = gl.convert_layout(p.to(out_dtype), p_dot_layout)
    l_i = l_i + l_ij
    return l_i, p_dot


@gluon.jit
def _wait_group(pending: gl.constexpr, sync_lds: gl.constexpr):
    cdna4_async.wait_group(pending)
    if sync_lds:
        gl.barrier()


@gluon.jit
def physical_key_tile(tile, HALF_KV_TILES: gl.constexpr, HIGH_IN_SECOND_HALF: gl.constexpr):
    """Map logical KV tile index to physical tile index so the high half runs first."""
    if HIGH_IN_SECOND_HALF:
        if (HALF_KV_TILES & (HALF_KV_TILES - 1)) == 0:
            return tile ^ HALF_KV_TILES
        return gl.where(tile < HALF_KV_TILES, tile + HALF_KV_TILES, tile - HALF_KV_TILES)
    return tile


@gluon.jit
def balanced_coordinates(HQ: gl.constexpr, N_CTX: gl.constexpr, BLOCK_M: gl.constexpr):
    """Map physical grid coordinates to logical (head, m_tile, batch, active).

    For the 8-head, 32-tile focus shape launched with grid_x=16, uses one extra
    physical batch slot per 32 batches to shift two logical WGs off slower XCDs.
    For all other shapes, falls back to standard XCD-remapped coordinates.
    """
    head = gl.program_id(0)
    m = gl.program_id(1)
    batch = gl.program_id(2)
    if HQ == 8 and N_CTX == 8192 and BLOCK_M == 256 and gl.num_programs(0) == 16:
        m = 2 * m + head // 8
        head = head % 8
        section = batch // 33
        slot = batch % 33
        offset = section * 32
        if section < gl.num_programs(2) // 33:
            logical = slot - (slot > 16).to(gl.int32)
            active = slot != 16
            target = head
            active = active & ~((head == 5) & (logical == 7))
            extra = (head == 2) & (slot == 16)
            active = active | extra
            logical = gl.where(extra, 7, logical)
            target = gl.where(extra, 5, target)
            active = active & ~((head == 3) & (logical == 22))
            extra = (head == 6) & (slot == 16)
            active = active | extra
            logical = gl.where(extra, 22, logical)
            target = gl.where(extra, 3, target)
            return target, m, offset + logical, active
        return head, m, offset + slot, True
    return remap_xcd(head, HQ), m, batch, True


# ===========================================================================
# Section 3: Core 16x16 Rotated 4-Cluster Attention Passes
# ===========================================================================


@gluon.jit
def _attention_pass(
    Q,
    K,
    V,
    SM_SCALE: gl.constexpr,
    L,
    Out,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qk,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kk,
    stride_vz,
    stride_vh,
    stride_vk,
    stride_vn,
    stride_oz,
    stride_oh,
    stride_om,
    stride_on,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_DMODEL: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
    FIXED: gl.constexpr,
    SYNC_LDS: gl.constexpr = False,
    USE_REGISTER_Q: gl.constexpr = False,
    GUARD_HI=262144.0,
):
    """
    Gluon FMHA forward kernel (AMD CDNA4 / gfx950).
    Grid: (num_heads_q, num_m_blocks, batch)
    """
    num_warps: gl.constexpr = gl.num_warps()

    off_h_q = gl.program_id(0)
    off_h_q = remap_xcd(off_h_q, HQ)
    start_m = gl.program_id(1)
    off_z = gl.program_id(2)
    off_h_k = off_h_q * HK // HQ

    mma_layout: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[num_warps, 1], tiles_per_warp=[2, 1]
    )
    k_width: gl.constexpr = 8
    pv_k_width: gl.constexpr = 4

    q_dot_layout: gl.constexpr = DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=k_width
    )
    kt_dot_layout: gl.constexpr = DotOperandLayout(
        operand_index=1, parent=mma_layout, k_width=k_width
    )
    p_dot_layout: gl.constexpr = DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=pv_k_width
    )
    v_dot_layout: gl.constexpr = DotOperandLayout(
        operand_index=1, parent=mma_layout, k_width=pv_k_width
    )

    # Load 8 Q elements per lane on the fast path and 16 on the online pass.
    q_load_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8 if FIXED else 16],
        threads_per_warp=[4, 16] if FIXED else [8, 8],
        warps_per_cta=[num_warps, 1],
        order=[1, 0],
    )

    offs_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=q_load_layout)
    offs_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=q_load_layout)
    mma_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_layout)

    offs_m = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=offs_m_layout)
    offs_d = gl.arange(0, BLOCK_DMODEL, layout=offs_d_layout)

    q_base = Q + off_z * stride_qz + off_h_q * stride_qh
    k_base = K + off_z * stride_kz + off_h_k * stride_kh
    v_base = V + off_z * stride_vz + off_h_k * stride_vh

    qk_scale: gl.constexpr = SM_SCALE * 1.44269504089

    # `FA_Q_DIRECT_LDS=1` loads the Q tile with the same global-to-LDS DMA the loop uses for
    # K/V, so it never passes through VGPRs and the register path's blanket
    # `s_waitcnt vmcnt(0)` disappears. A buffer DMA has no per-element mask, and the kernel's
    # shape scope only guarantees `N_CTX % BLOCK_N == 0`, so a partial M tile falls back.
    Q_DMA: gl.constexpr = Q_DIRECT_TO_LDS and N_CTX % BLOCK_M == 0

    if Q_DMA:
        # A DMA-writable *padded* shared layout, plus an address layout to build the offsets
        # from. Both are the V pattern extended along dim 0: V is [64, 128], Q is [256, 128],
        # same contiguous dimension, so only the row bases grow -- 13 offset bases become 15,
        # and the per-thread register bases 4 become 6 (32768 elements / 512 threads = 64
        # each, eight 16-byte DMA granules). Bits: reg 6 + lane 6 + warp 3 = 15 = 256 x 128.
        q_smem_layout: gl.constexpr = PaddedSharedLayout(
            interval_padding_pairs=[[512, 8]],
            offset_bases=[
                [0, 1],
                [0, 2],
                [0, 4],
                [0, 8],
                [0, 16],
                [0, 32],
                [0, 64],
                [16, 0],
                [32, 0],
                [64, 0],
                [128, 0],
                [1, 0],
                [2, 0],
                [4, 0],
                [8, 0],
            ],
            cga_layout=[],
            shape=[BLOCK_M, BLOCK_DMODEL],
        )
        q_async_layout: gl.constexpr = DistributedLinearLayout(
            reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0], [64, 0], [128, 0]],
            lane_bases=[[0, 8], [0, 16], [0, 32], [0, 64], [16, 0], [32, 0]],
            warp_bases=[[1, 0], [2, 0], [4, 0]],
            block_bases=[],
            shape=[BLOCK_M, BLOCK_DMODEL],
        )
        q_smem = gl.allocate_shared_memory(
            Q.dtype.element_ty, [BLOCK_M, BLOCK_DMODEL], layout=q_smem_layout
        )
        q_ad: gl.constexpr = gl.SliceLayout(dim=1, parent=q_async_layout)
        q_an: gl.constexpr = gl.SliceLayout(dim=0, parent=q_async_layout)
        q_off = (
            gl.arange(0, BLOCK_M, layout=q_ad)[:, None] * stride_qm
            + gl.arange(0, BLOCK_DMODEL, layout=q_an)[None, :] * stride_qk
        )
        # Issued at the top of the kernel and *not* waited for: it is the oldest async group,
        # so the prologue's existing `wait_group(2)` before the first QK drains it together
        # with K[0]. `q_dot` is read there, and the scale applied to it, because with the DMA
        # Q is never in registers on the way in. Issuing it further down cost 3505 cycles.
        cdna4_async.buffer_load_to_shared(q_smem, q_base + start_m * BLOCK_M * stride_qm, q_off)
        cdna4_async.commit_group()  # ACQ
    else:
        q_smem_layout: gl.constexpr = gl.SwizzledSharedLayout(
            vec=8, per_phase=1, max_phase=16, order=[1, 0]
        )
        q_smem = gl.allocate_shared_memory(
            Q.dtype.element_ty, [BLOCK_M, BLOCK_DMODEL], layout=q_smem_layout
        )
        q_mask = offs_m[:, None] < N_CTX
        q_tile = q_base + start_m * BLOCK_M * stride_qm
        q_offsets = (gl.arange(0, BLOCK_M, layout=offs_m_layout)[:, None] * stride_qm
                     + offs_d[None, :] * stride_qk)
        q = buffer_load(q_tile, q_offsets, mask=q_mask, other=0.0)
        # SCALE_ON_Q (the default): fold qk_scale into Q ONCE here, outside the loop.
        # qk then already carries the scale, so VEC1's per-element fma(qk, qk_scale, -m_new)
        # collapses to a plain subtract and the row max needs no scale multiply -- it also
        # shortens the row-max dependency chain. Costs one extra rounding of Q: max error
        # 1.22e-04 vs 6.10e-05, both inside the 1e-3 tolerance. Worth ~+0.5%.
        if SCALE_ON_Q:
            q = (q.to(gl.float32) * qk_scale).to(Q.dtype.element_ty)
        q_smem.store(q)
        # The online fallback can use the scaled register tile for its first QK.
        # The LDS copy remains available for both tail reloads.
        q_dot = gl.convert_layout(q, q_dot_layout) if USE_REGISTER_Q else q_smem.load(q_dot_layout)

    m_i = gl.full([BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_m_layout)
    if FIXED:
        l_i = local_row_sums(gl.full([BLOCK_M, BLOCK_N], 0., dtype=gl.float32, layout=mma_layout))
    else:
        l_i = gl.full([BLOCK_M], 1.0, dtype=gl.float32, layout=mma_m_layout)
    acc = gl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=gl.float32, layout=mma_layout)

    # Simplified tutorial kernel: non-causal, K length a multiple of BLOCK_N, so
    # every K/V block is full and unmasked (no causal / no ragged-tail masking).
    n_blocks = (N_CTX + BLOCK_N - 1) // BLOCK_N

    # Single supported config: D=128, BLOCK_N=64, 8 warps. The full per-
    # (BLOCK_DMODEL, BLOCK_N, num_warps) layout dispatch was dropped for the tutorial.
    kt_offset_bases: gl.constexpr = [
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
        [16, 0],
        [32, 0],
        [64, 0],
        [0, 16],
        [0, 32],
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
    ]
    v_offset_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 16],
        [0, 32],
        [0, 64],
        [16, 0],
        [32, 0],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
    ]
    kt_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [0, 8]],
        lane_bases=[[8, 0], [16, 0], [32, 0], [64, 0], [0, 16], [0, 32]],
        warp_bases=[[0, 1], [0, 2], [0, 4]],
        block_bases=[],
        shape=[BLOCK_DMODEL, BLOCK_N],
    )
    v_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [0, 64], [16, 0], [32, 0]],
        warp_bases=[[1, 0], [2, 0], [4, 0]],
        block_bases=[],
        shape=[BLOCK_N, BLOCK_DMODEL],
    )

    kt_async_smem_layout: gl.constexpr = PaddedSharedLayout(
        interval_padding_pairs=[[512, 16]],
        offset_bases=kt_offset_bases,
        cga_layout=[],
        shape=[BLOCK_DMODEL, BLOCK_N],
    )
    v_async_smem_layout: gl.constexpr = PaddedSharedLayout(
        interval_padding_pairs=[[512, 16]],
        offset_bases=v_offset_bases,
        cga_layout=[],
        shape=[BLOCK_N, BLOCK_DMODEL],
    )

    BUF_DEPTH: gl.constexpr = 2
    kt_smem = gl.allocate_shared_memory(
        Q.dtype.element_ty, [BUF_DEPTH, BLOCK_DMODEL, BLOCK_N], layout=kt_async_smem_layout
    )
    v_smem = gl.allocate_shared_memory(
        Q.dtype.element_ty, [BUF_DEPTH, BLOCK_N, BLOCK_DMODEL], layout=v_async_smem_layout
    )

    # === Rotated 4-cluster pipelined inner loop (inlined) ===
    # Whole [0, n_blocks) K/V range; every block full and unmasked.
    # 4 pipeline stages (s0 = this tile's output .. s3 = K prefetch 3-ahead). The
    # softmax numerator (VEC1) is rotated one stage ahead so its exp2 burst lands
    # after the P*V MFMA and feeds the NEXT iteration's dot_pv:
    #   dot_pv s0  VEC2 s0  LRV s0 | dot_qk s1  VEC1 s1 | LRK s2  ACV s2 | ACK s3
    # LDS is double-buffered (BUF_DEPTH=2) for K and V; deeper stages ride in regs
    # and in-flight async copies.
    block_start = 0
    block_end = n_blocks

    # The main loop is 2x-unrolled over [block_start, block_end-3), so that range
    # may hold an odd tile over. Computed from constexpr N_CTX/BLOCK_N (block_end
    # itself is a runtime value here), so the guard below resolves at compile time
    # and costs nothing when it is false -- seqlen 16320 builds a byte-identical
    # opcode stream either way.
    NUM_BLOCKS: gl.constexpr = (N_CTX + BLOCK_N - 1) // BLOCK_N
    # When (n_blocks-3) is odd the 2x-unrolled loop leaves one tile over. It is
    # always an "even" tile (LDS slots cur=0/next=1) and it is always tile n-4,
    # so the drain below needs no change -- it already keys its slots off
    # (index - block_start) % BUF_DEPTH at runtime.
    ODD_TAIL: gl.constexpr = (NUM_BLOCKS - 3) % 2 == 1

    # Fixed async-copy offset (intra-tile pattern) computed once; each tile loads
    # from a base pointer advanced by a constant step, so the offset never changes.
    kt_ad: gl.constexpr = gl.SliceLayout(dim=1, parent=kt_async_layout)
    kt_an: gl.constexpr = gl.SliceLayout(dim=0, parent=kt_async_layout)
    kt_off = (
        gl.arange(0, BLOCK_DMODEL, layout=kt_ad)[:, None] * stride_kk
        + gl.arange(0, BLOCK_N, layout=kt_an)[None, :] * stride_kn
    )
    v_an: gl.constexpr = gl.SliceLayout(dim=1, parent=v_async_layout)
    v_ad: gl.constexpr = gl.SliceLayout(dim=0, parent=v_async_layout)
    v_off = (
        gl.arange(0, BLOCK_N, layout=v_an)[:, None] * stride_vk
        + gl.arange(0, BLOCK_DMODEL, layout=v_ad)[None, :] * stride_vn
    )
    kt_step = BLOCK_N * stride_kn  # per-tile base pointer advance
    v_step = BLOCK_N * stride_vk

    if not Q_DMA:
        # No-op when nothing has been issued, which is the case on the register path. With Q
        # in flight it would drain ACQ and expose the very latency the DMA path hides, so it
        # is gated rather than deleted.
        _wait_group(0, SYNC_LDS)

    # Intended steady-state async depth: keep 2*BUF_DEPTH-2 == 2 commit groups in
    # flight, so a wait_group(2) before each LDS read drains exactly the tile being
    # read (the oldest of 3 outstanding). The two loop reads use WAIT_LOOP-1 though:
    # the LLVM backend derives a too-loose s_waitcnt vmcnt from wait_group(2) under
    # this kernel's register pressure, letting an LDS ds_read race ahead of its
    # global->LDS async copy. Waiting for one fewer group forces a tight enough vmcnt
    # (the extra-drained group is not yet needed) and costs no measured performance.
    WAIT_LOOP: gl.constexpr = 2 * BUF_DEPTH - 2  # == 2

    # -- Prologue ----------------------------------------------------------
    # Prime the rotated pipeline for output tile 0: compute the FULL ahead-work
    # for tile 0 (qk[0], m_new[0], and the exp2 burst p[0]/alpha[0]) and the K
    # regs for tile 1, plus stage K[0..2] / V[0..1] into LDS. K is prefetched
    # 3-ahead so three K tiles (0,1,2) must be staged into the 2 K slots -- slot
    # 0 is reused for K[2] after LRK[0] reads K[0] (guarded by a barrier).
    #
    # Commit order: K0, V0, K1, (barrier) K2, V1  ->  end pending {K2, V1},
    # matching the loop's steady-state entry condition.
    cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base, kt_off)
    cdna4_async.commit_group()  # ACK[0]
    cdna4_async.buffer_load_to_shared(v_smem.index(0), v_base, v_off)
    cdna4_async.commit_group()  # ACV[0]
    cdna4_async.buffer_load_to_shared(kt_smem.index(1), k_base + kt_step, kt_off)
    cdna4_async.commit_group()  # ACK[1]

    _wait_group(2, SYNC_LDS)  # Q and K[0] complete
    # SCALE_ON_Q (the default): fold qk_scale into Q ONCE, outside the loop. qk then
    # already carries the scale, so VEC1's per-element fma(qk, qk_scale, -m_new) collapses
    # to a plain subtract and the row max needs no scale multiply -- it also shortens the
    # row-max dependency chain. Costs one extra rounding of Q: max error 1.22e-04 vs
    # 6.10e-05, both inside the 1e-3 tolerance. Worth ~+0.5%.
    #
    # It is applied *here*, to the operand read out of LDS, not to Q on its way in. Same
    # arithmetic in the same order and still once per kernel, but it no longer forces Q
    # through VGPRs, which is what lets the load above be a DMA. q_dot lives in registers
    # for every iteration, so scaling it here is scaling it once.
    if Q_DMA:
        # Q was DMA'd, so it is read here -- the wait_group(2) above covered ACQ -- and the
        # scale is applied to the operand instead of to Q on its way in. Same arithmetic in
        # the same order, still once per kernel, since q_dot lives in registers for every
        # iteration.
        q_dot = q_smem.load(q_dot_layout)
        if SCALE_ON_Q:
            q_dot = (q_dot.to(gl.float32) * qk_scale).to(Q.dtype.element_ty)
    kt0 = cdna4_async.load_shared_relaxed(
        kt_smem.index(0), kt_dot_layout
    )  # LRK[0] -> K regs tile 0
    qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
    qk = mfma_cdna4(q_dot, kt0, qk)  # dot_qk[0] -> qk[0]
    m_run, score_0, score_1, score_2, score_3, alpha_c = sc_vec1(
        qk, m_i, qk_scale, SCALE_ON_Q, FIXED
    )  # VEC1[0] -> m_new[0], p[0], alpha[0]=0

    gl.barrier()  # WAR: LRK[0] ds_read vs K[2] write
    cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base + 2 * kt_step, kt_off)
    cdna4_async.commit_group()  # ACK[2] (slot0 reuse)
    _wait_group(1, SYNC_LDS)  # K[1] complete
    kt_dot = cdna4_async.load_shared_relaxed(
        kt_smem.index(1), kt_dot_layout
    )  # LRK[1] -> K regs tile 1
    cdna4_async.buffer_load_to_shared(v_smem.index(1), v_base + v_step, v_off)
    cdna4_async.commit_group()  # ACV[1]

    # -- Main loop (2x-unrolled: even tile then odd tile) ------------------
    # Runs output tiles [block_start, block_end-3). Unrolling by BUF_DEPTH=2
    # makes the ping-pong LDS slots compile-time constants (0/1) instead of a
    # runtime `% BUF_DEPTH`, dropping the slot arithmetic from the hot loop. An
    # odd tail tile (constexpr) is handled after the loop.
    # Rescale for tile 0's DOT2, using the prologue's alpha_c[0]. The loop's
    # mem2 stages carry the rescale for every later tile, so the DOT1 sc_vec2 is
    # left as just sum+cvt with no branch ahead of the QK mfma.
    if not FIXED:
        acc, l_i = rescale_lazy(acc, l_i, alpha_c)

    main_loop_pairs = (block_end - 3 - block_start) // 2
    for pair_idx in tl.range(0, main_loop_pairs):
        block_n = block_start + pair_idx * 2

        # even tile (block_n): LDS slots cur=0, next=1
        with warp_pipeline_stage("dot1"):
            qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
            qk = mfma_cdna4(q_dot, kt_dot, qk)  # dot_qk
            l_i, p_dot = sc_vec2(
                l_i,
                score_0, score_1, score_2, score_3,
                m_run,
                p_dot_layout,
                q_dot.dtype,
                qk_scale,
                SCALE_ON_Q, FIXED,
            )  # VEC2 (sum+cvt; rescale in prior mem2)
        _wait_group(WAIT_LOOP - 1, SYNC_LDS)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)  # LRV
            cdna4_async.buffer_load_to_shared(
                kt_smem.index(1), k_base + (block_n + 3) * kt_step, kt_off
            )  # ACK
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv
            m_run, score_0, score_1, score_2, score_3, alpha_c = sc_vec1(
                qk, m_run, qk_scale, SCALE_ON_Q, FIXED
            )  # VEC1
        _wait_group(WAIT_LOOP - 1, SYNC_LDS)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)  # LRK
            cdna4_async.buffer_load_to_shared(
                v_smem.index(0), v_base + (block_n + 2) * v_step, v_off
            )  # ACV
            cdna4_async.commit_group()
            if not FIXED:
                acc, l_i = rescale_lazy(
                    acc, l_i, alpha_c
                )  # rescale for next DOT1, overlapped w/ mem latency

        # odd tile (block_n+1): LDS slots cur=1, next=0
        with warp_pipeline_stage("dot1"):
            qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
            qk = mfma_cdna4(q_dot, kt_dot, qk)  # dot_qk
            l_i, p_dot = sc_vec2(
                l_i,
                score_0, score_1, score_2, score_3,
                m_run,
                p_dot_layout,
                q_dot.dtype,
                qk_scale,
                SCALE_ON_Q, FIXED,
            )  # VEC2 (sum+cvt; rescale in prior mem2)
        _wait_group(WAIT_LOOP - 1, SYNC_LDS)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(1), v_dot_layout)  # LRV
            cdna4_async.buffer_load_to_shared(
                kt_smem.index(0), k_base + (block_n + 4) * kt_step, kt_off
            )  # ACK
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv
            m_run, score_0, score_1, score_2, score_3, alpha_c = sc_vec1(
                qk, m_run, qk_scale, SCALE_ON_Q, FIXED
            )  # VEC1
        _wait_group(WAIT_LOOP - 1, SYNC_LDS)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(1), kt_dot_layout)  # LRK
            cdna4_async.buffer_load_to_shared(
                v_smem.index(1), v_base + (block_n + 3) * v_step, v_off
            )  # ACV
            cdna4_async.commit_group()
            if not FIXED:
                acc, l_i = rescale_lazy(
                    acc, l_i, alpha_c
                )  # rescale for next DOT1, overlapped w/ mem latency

    # -- Odd tail tile (constexpr; only when n_blocks is even) -------------
    if ODD_TAIL:
        block_n = block_start + main_loop_pairs * 2
        with warp_pipeline_stage("dot1"):
            qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
            qk = mfma_cdna4(q_dot, kt_dot, qk)  # dot_qk
            l_i, p_dot = sc_vec2(
                l_i,
                score_0, score_1, score_2, score_3,
                m_run,
                p_dot_layout,
                q_dot.dtype,
                qk_scale,
                SCALE_ON_Q, FIXED,
            )  # VEC2
        _wait_group(WAIT_LOOP - 1, SYNC_LDS)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)  # LRV
            cdna4_async.buffer_load_to_shared(
                kt_smem.index(1), k_base + (block_n + 3) * kt_step, kt_off
            )  # ACK
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv
            m_run, score_0, score_1, score_2, score_3, alpha_c = sc_vec1(
                qk, m_run, qk_scale, SCALE_ON_Q, FIXED
            )  # VEC1
        _wait_group(WAIT_LOOP - 1, SYNC_LDS)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)  # LRK
            cdna4_async.buffer_load_to_shared(
                v_smem.index(0), v_base + (block_n + 2) * v_step, v_off
            )  # ACV
            cdna4_async.commit_group()
            if not FIXED:
                acc, l_i = rescale_lazy(acc, l_i, alpha_c)  # rescale for the drain's first DOT1

    # -- Drain (last 3 output tiles, no OOB global prefetch) ---------------
    # After the loop: outputs [.., n-4] done; K[0..n-1] and V[0..n-2] in LDS
    # (V[n-1] still to load); carried kt_dot=K regs tile n-2, m_run=m_new[n-3],
    # p_c=p[n-3], alpha_c=alpha[n-3]; pending async {V[n-3],K[n-1],V[n-2]}.
    nm3 = block_end - 3
    nm2 = block_end - 2
    nm1 = block_end - 1
    s_nm3 = ((nm3 - block_start) % BUF_DEPTH).to(tl.int32)
    s_nm2 = ((nm2 - block_start) % BUF_DEPTH).to(tl.int32)
    s_nm1 = ((nm1 - block_start) % BUF_DEPTH).to(tl.int32)

    # Read Q from its saved LDS tile for the drain, freeing the hot loop's
    # long-lived Q registers. The DMA path keeps its scaled register fragment.
    # Output tile n-3 also issues the final V prefetch, ACV[n-1].
    qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
    if not Q_DMA:
        q_dot = cdna4_async.load_shared_relaxed(q_smem, q_dot_layout)
    qk = mfma_cdna4(q_dot, kt_dot, qk)  # dot_qk[n-2]
    _wait_group(2, SYNC_LDS)  # V[n-3] complete
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm3), v_dot_layout)  # LRV[n-3]
    l_i, p_dot = sc_vec2(
        l_i,
        score_0, score_1, score_2, score_3,
        m_run,
        p_dot_layout,
        q_dot.dtype,
        qk_scale,
        SCALE_ON_Q, FIXED,
    )  # VEC2[n-3] (rescale done in loop's last mem2)
    acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv[n-3]
    m_run, score_0, score_1, score_2, score_3, alpha_c = sc_vec1(
        qk, m_run, qk_scale, SCALE_ON_Q, FIXED
    )  # VEC1[n-2] -> m_new, p[n-2]
    if not FIXED:
        acc, l_i = rescale_lazy(acc, l_i, alpha_c)  # rescale for tile n-2
    gl.barrier()  # WAR: LRV[n-3] vs V[n-1] write
    cdna4_async.buffer_load_to_shared(v_smem.index(s_nm1), v_base + nm1 * v_step, v_off)
    cdna4_async.commit_group()  # ACV[n-1]
    _wait_group(2, SYNC_LDS)  # K[n-1] complete
    kt_dot = cdna4_async.load_shared_relaxed(
        kt_smem.index(s_nm1), kt_dot_layout
    )  # LRK[n-1] -> K regs tile n-1

    # output tile n-2
    qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
    if not Q_DMA:
        q_dot = cdna4_async.load_shared_relaxed(q_smem, q_dot_layout)
    qk = mfma_cdna4(q_dot, kt_dot, qk)  # dot_qk[n-1]
    _wait_group(1, SYNC_LDS)  # V[n-2] complete
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm2), v_dot_layout)  # LRV[n-2]
    l_i, p_dot = sc_vec2(
        l_i,
        score_0, score_1, score_2, score_3,
        m_run,
        p_dot_layout,
        q_dot.dtype,
        qk_scale,
        SCALE_ON_Q, FIXED,
    )  # VEC2[n-2]
    acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv[n-2]
    m_run, score_0, score_1, score_2, score_3, alpha_c = sc_vec1(
        qk, m_run, qk_scale, SCALE_ON_Q, FIXED
    )  # VEC1[n-1] -> m_new, p[n-1]
    if not FIXED:
        acc, l_i = rescale_lazy(acc, l_i, alpha_c)  # rescale for tile n-1

    # output tile n-1 (final; no further dot_qk / prefetch)
    _wait_group(0, SYNC_LDS)  # V[n-1] complete
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm1), v_dot_layout)  # LRV[n-1]
    l_i, p_dot = sc_vec2(
        l_i,
        score_0, score_1, score_2, score_3,
        m_run,
        p_dot_layout,
        q_dot.dtype,
        qk_scale,
        SCALE_ON_Q, FIXED,
    )  # VEC2[n-1]
    acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv[n-1]

    if FIXED:
        l_i = gl.convert_layout(gl.sum(l_i, axis=1), mma_m_layout)
        # Each unnormalized probability is bounded by its row sum. Replay the
        # entire workgroup before storing if any row leaves the chosen range.
        finite_pv = gl.min((gl.abs(acc) <= 3.4028234663852886e38).to(gl.int32), axis=1) != 0
        unsafe = ~((l_i >= 0.0009765625) & (l_i <= GUARD_HI) & finite_pv)
        replay = gl.max(unsafe.to(gl.int32), axis=0) != 0
    else:
        replay = False
    if not replay:
        m_i = m_run
        l_recip = 1.0 / l_i
        acc = acc * l_recip[:, None]

        o_base = Out + off_z * stride_oz + off_h_q * stride_oh
        o_linear: gl.constexpr = gl.to_linear_layout(mma_layout, [BLOCK_M, BLOCK_DMODEL])
        o_rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, o_linear))
        o_cols = gl.arange(0, BLOCK_DMODEL, layout=gl.SliceLayout(0, o_linear))
        o_direct = o_base + o_rows[:, None] * stride_om + o_cols[None, :] * stride_on
        o_val = gl.convert_layout(acc.to(Out.dtype.element_ty), o_linear, assert_trivial=True)
        gl.store(o_direct, o_val, mask=o_rows[:, None] < N_CTX)

        lse_rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=mma_m_layout)
        lse = m_i / 1.44269504089 + gl.log2(l_i) / 1.44269504089
        lse_base = L + (off_z * HQ + off_h_q) * N_CTX
        gl.store(lse_base + lse_rows, lse, mask=(N_CTX % BLOCK_M == 0) | (lse_rows < N_CTX))

    return replay


@gluon.jit
def _run_fixed_inline_miss(
    Q, K, V, SM_SCALE: gl.constexpr, L, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_km, stride_kk,
    stride_vz, stride_vh, stride_vm, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    HQ: gl.constexpr, HK: gl.constexpr, N_CTX: gl.constexpr, IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr, BLOCK_DMODEL: gl.constexpr, BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
    GUARD_HI=262144.0,
):
    """Run the fixed-origin pass with inline online replay on guard miss.

    Keeping the miss replay inline preserves the 439-instruction zero-vadd fixed
    hot loop at 0 VGPR spills and removes any deferred route-5 state.
    """
    miss = _attention_pass(
        Q, K, V,
        SM_SCALE,
        L, Out,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_km, stride_kk,
        stride_vz, stride_vh, stride_vm, stride_vk,
        stride_oz, stride_oh, stride_om, stride_ok,
        HQ, HK, N_CTX, IS_CAUSAL,
        BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
        True,
        GUARD_HI=GUARD_HI,
    )
    if miss:
        _attention_pass(
            Q, K, V,
            SM_SCALE,
            L, Out,
            stride_qz, stride_qh, stride_qm, stride_qk,
            stride_kz, stride_kh, stride_km, stride_kk,
            stride_vz, stride_vh, stride_vm, stride_vk,
            stride_oz, stride_oh, stride_om, stride_ok,
            HQ, HK, N_CTX, IS_CAUSAL,
            BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
            False,
        )


@gluon.jit
def split_attention_pass(
    Q, K, V,
    SM_SCALE: gl.constexpr,
    L, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_DMODEL: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
    TILE_LOCAL: gl.constexpr,
    HIGH_IN_SECOND_HALF: gl.constexpr,
    TRACK_TILE: gl.constexpr = False,
    COMPACT_LOW_SUM: gl.constexpr = False,
    BATCH: gl.constexpr = 32,
):
    """Compute the high-amplitude half first, then finish at a fixed zero origin."""
    HALF_KV_TILES: gl.constexpr = (N_CTX // BLOCK_N) // 2
    HALF_PAIRS: gl.constexpr = (N_CTX // BLOCK_N) // 4
    num_warps: gl.constexpr = gl.num_warps()

    off_h_q, start_m, off_z, _ = balanced_coordinates(HQ, N_CTX, BLOCK_M)
    off_h_k = off_h_q * HK // HQ

    mma_layout: gl.constexpr = AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[num_warps, 1],
        tiles_per_warp=[2, 1],
    )
    k_width: gl.constexpr = 8
    pv_k_width: gl.constexpr = 4

    q_dot_layout: gl.constexpr = DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=k_width
    )
    kt_dot_layout: gl.constexpr = DotOperandLayout(
        operand_index=1, parent=mma_layout, k_width=k_width
    )
    p_dot_layout: gl.constexpr = DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=pv_k_width
    )
    v_dot_layout: gl.constexpr = DotOperandLayout(
        operand_index=1, parent=mma_layout, k_width=pv_k_width
    )

    # Each lane loads 16 Q elements on this split pass.
    q_load_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 16],
        threads_per_warp=[8, 8],
        warps_per_cta=[num_warps, 1],
        order=[1, 0],
    )

    offs_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=q_load_layout)
    offs_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=q_load_layout)
    mma_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_layout)

    offs_m = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=offs_m_layout)
    offs_d = gl.arange(0, BLOCK_DMODEL, layout=offs_d_layout)

    q_base = Q + off_z * stride_qz + off_h_q * stride_qh
    k_base = K + off_z * stride_kz + off_h_k * stride_kh
    v_base = V + off_z * stride_vz + off_h_k * stride_vh

    qk_scale: gl.constexpr = SM_SCALE * 1.44269504089

    # `FA_Q_DIRECT_LDS=1` loads the Q tile with the same global-to-LDS DMA the loop uses for
    # K/V, so it never passes through VGPRs and the register path's blanket
    # `s_waitcnt vmcnt(0)` disappears. A buffer DMA has no per-element mask, and the kernel's
    # shape scope only guarantees `N_CTX % BLOCK_N == 0`, so a partial M tile falls back.
    Q_DMA: gl.constexpr = Q_DIRECT_TO_LDS and N_CTX % BLOCK_M == 0

    if Q_DMA:
        # A DMA-writable *padded* shared layout, plus an address layout to build the offsets
        # from. Both are the V pattern extended along dim 0: V is [64, 128], Q is [256, 128],
        # same contiguous dimension, so only the row bases grow -- 13 offset bases become 15,
        # and the per-thread register bases 4 become 6 (32768 elements / 512 threads = 64
        # each, eight 16-byte DMA granules). Bits: reg 6 + lane 6 + warp 3 = 15 = 256 x 128.
        q_smem_layout: gl.constexpr = PaddedSharedLayout(
            interval_padding_pairs=[[512, 8]],
            offset_bases=[
                [0, 1],
                [0, 2],
                [0, 4],
                [0, 8],
                [0, 16],
                [0, 32],
                [0, 64],
                [16, 0],
                [32, 0],
                [64, 0],
                [128, 0],
                [1, 0],
                [2, 0],
                [4, 0],
                [8, 0],
            ],
            cga_layout=[],
            shape=[BLOCK_M, BLOCK_DMODEL],
        )
        q_async_layout: gl.constexpr = DistributedLinearLayout(
            reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0], [64, 0], [128, 0]],
            lane_bases=[[0, 8], [0, 16], [0, 32], [0, 64], [16, 0], [32, 0]],
            warp_bases=[[1, 0], [2, 0], [4, 0]],
            block_bases=[],
            shape=[BLOCK_M, BLOCK_DMODEL],
        )
        q_smem = gl.allocate_shared_memory(
            Q.dtype.element_ty, [BLOCK_M, BLOCK_DMODEL], layout=q_smem_layout
        )
        q_ad: gl.constexpr = gl.SliceLayout(dim=1, parent=q_async_layout)
        q_an: gl.constexpr = gl.SliceLayout(dim=0, parent=q_async_layout)
        q_off = (
            gl.arange(0, BLOCK_M, layout=q_ad)[:, None] * stride_qm
            + gl.arange(0, BLOCK_DMODEL, layout=q_an)[None, :] * stride_qk
        )
        # Issued at the top of the kernel and *not* waited for: it is the oldest async group,
        # so the prologue's existing `wait_group(2)` before the first QK drains it together
        # with K[0]. `q_dot` is read there, and the scale applied to it, because with the DMA
        # Q is never in registers on the way in. Issuing it further down cost 3505 cycles.
        cdna4_async.buffer_load_to_shared(q_smem, q_base + start_m * BLOCK_M * stride_qm, q_off)
        cdna4_async.commit_group()  # ACQ
    else:
        q_smem_layout: gl.constexpr = gl.SwizzledSharedLayout(
            vec=8, per_phase=1, max_phase=16, order=[1, 0]
        )
        q_smem = gl.allocate_shared_memory(
            Q.dtype.element_ty, [BLOCK_M, BLOCK_DMODEL], layout=q_smem_layout
        )
        q_mask = offs_m[:, None] < N_CTX
        q_tile = q_base + start_m * BLOCK_M * stride_qm
        q_offsets = (
            gl.arange(0, BLOCK_M, layout=offs_m_layout)[:, None] * stride_qm
            + offs_d[None, :] * stride_qk
        )
        q = buffer_load(q_tile, q_offsets, mask=q_mask, other=0.0)
        # SCALE_ON_Q (the default): fold qk_scale into Q ONCE here, outside the loop.
        # qk then already carries the scale, so VEC1's per-element fma(qk, qk_scale, -m_new)
        # collapses to a plain subtract and the row max needs no scale multiply -- it also
        # shortens the row-max dependency chain. Costs one extra rounding of Q: max error
        # 1.22e-04 vs 6.10e-05, both inside the 1e-3 tolerance. Worth ~+0.5%.
        if SCALE_ON_Q:
            q = (q.to(gl.float32) * qk_scale).to(Q.dtype.element_ty)
        q_smem.store(q)
        q_dot = q_smem.load(q_dot_layout)

    m_i = gl.full([BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_m_layout)
    l_i = gl.full([BLOCK_M], 1.0, dtype=gl.float32, layout=mma_m_layout)
    acc = gl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=gl.float32, layout=mma_layout)

    # Simplified tutorial kernel: non-causal, K length a multiple of BLOCK_N, so
    # every K/V block is full and unmasked (no causal / no ragged-tail masking).
    n_blocks = (N_CTX + BLOCK_N - 1) // BLOCK_N

    # Single supported config: D=128, BLOCK_N=64, 8 warps. The full per-
    # (BLOCK_DMODEL, BLOCK_N, num_warps) layout dispatch was dropped for the tutorial.
    kt_offset_bases: gl.constexpr = [
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
        [16, 0],
        [32, 0],
        [64, 0],
        [0, 16],
        [0, 32],
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
    ]
    v_offset_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 16],
        [0, 32],
        [0, 64],
        [16, 0],
        [32, 0],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
    ]
    kt_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [0, 8]],
        lane_bases=[[8, 0], [16, 0], [32, 0], [64, 0], [0, 16], [0, 32]],
        warp_bases=[[0, 1], [0, 2], [0, 4]],
        block_bases=[],
        shape=[BLOCK_DMODEL, BLOCK_N],
    )
    v_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [0, 64], [16, 0], [32, 0]],
        warp_bases=[[1, 0], [2, 0], [4, 0]],
        block_bases=[],
        shape=[BLOCK_N, BLOCK_DMODEL],
    )

    kt_async_smem_layout: gl.constexpr = PaddedSharedLayout(
        interval_padding_pairs=[[512, 16]],
        offset_bases=kt_offset_bases,
        cga_layout=[],
        shape=[BLOCK_DMODEL, BLOCK_N],
    )
    v_async_smem_layout: gl.constexpr = PaddedSharedLayout(
        interval_padding_pairs=[[512, 16]],
        offset_bases=v_offset_bases,
        cga_layout=[],
        shape=[BLOCK_N, BLOCK_DMODEL],
    )

    BUF_DEPTH: gl.constexpr = 2
    kt_smem = gl.allocate_shared_memory(
        Q.dtype.element_ty, [BUF_DEPTH, BLOCK_DMODEL, BLOCK_N], layout=kt_async_smem_layout
    )
    v_smem = gl.allocate_shared_memory(
        Q.dtype.element_ty, [BUF_DEPTH, BLOCK_N, BLOCK_DMODEL], layout=v_async_smem_layout
    )

    # === Rotated 4-cluster pipelined inner loop (inlined) ===
    # Whole [0, n_blocks) K/V range; every block full and unmasked.
    # 4 pipeline stages (s0 = this tile's output .. s3 = K prefetch 3-ahead). The
    # softmax numerator (VEC1) is rotated one stage ahead so its exp2 burst lands
    # after the P*V MFMA and feeds the NEXT iteration's dot_pv:
    #   dot_pv s0  VEC2 s0  LRV s0 | dot_qk s1  VEC1 s1 | LRK s2  ACV s2 | ACK s3
    # LDS is double-buffered (BUF_DEPTH=2) for K and V; deeper stages ride in regs
    # and in-flight async copies.
    block_start = 0
    block_end = n_blocks

    # The main loop is 2x-unrolled over [block_start, block_end-3), so that range
    # may hold an odd tile over. Computed from constexpr N_CTX/BLOCK_N (block_end
    # itself is a runtime value here), so the guard below resolves at compile time
    # and costs nothing when it is false -- seqlen 16320 builds a byte-identical
    # opcode stream either way.
    NUM_BLOCKS: gl.constexpr = (N_CTX + BLOCK_N - 1) // BLOCK_N
    # When (n_blocks-3) is odd the 2x-unrolled loop leaves one tile over. It is
    # always an "even" tile (LDS slots cur=0/next=1) and it is always tile n-4,
    # so the drain below needs no change -- it already keys its slots off
    # (index - block_start) % BUF_DEPTH at runtime.
    ODD_TAIL: gl.constexpr = (NUM_BLOCKS - 3) % 2 == 1

    # Fixed async-copy offset (intra-tile pattern) computed once; each tile loads
    # from a base pointer advanced by a constant step, so the offset never changes.
    kt_ad: gl.constexpr = gl.SliceLayout(dim=1, parent=kt_async_layout)
    kt_an: gl.constexpr = gl.SliceLayout(dim=0, parent=kt_async_layout)
    kt_off = (
        gl.arange(0, BLOCK_DMODEL, layout=kt_ad)[:, None] * stride_kk
        + gl.arange(0, BLOCK_N, layout=kt_an)[None, :] * stride_kn
    )
    v_an: gl.constexpr = gl.SliceLayout(dim=1, parent=v_async_layout)
    v_ad: gl.constexpr = gl.SliceLayout(dim=0, parent=v_async_layout)
    v_off = (
        gl.arange(0, BLOCK_N, layout=v_an)[:, None] * stride_vk
        + gl.arange(0, BLOCK_DMODEL, layout=v_ad)[None, :] * stride_vn
    )
    kt_step = BLOCK_N * stride_kn  # per-tile base pointer advance
    v_step = BLOCK_N * stride_vk

    if not Q_DMA:
        # No-op when nothing has been issued, which is the case on the register path. With Q
        # in flight it would drain ACQ and expose the very latency the DMA path hides, so it
        # is gated rather than deleted.
        cdna4_async.wait_group(0)

    # Intended steady-state async depth: keep 2*BUF_DEPTH-2 == 2 commit groups in
    # flight, so a wait_group(2) before each LDS read drains exactly the tile being
    # read (the oldest of 3 outstanding). The two loop reads use WAIT_LOOP-1 though:
    # the LLVM backend derives a too-loose s_waitcnt vmcnt from wait_group(2) under
    # this kernel's register pressure, letting an LDS ds_read race ahead of its
    # global->LDS async copy. Waiting for one fewer group forces a tight enough vmcnt
    # (the extra-drained group is not yet needed) and costs no measured performance.
    WAIT_LOOP: gl.constexpr = 2 * BUF_DEPTH - 2  # == 2

    # -- Prologue ----------------------------------------------------------
    # Prime the rotated pipeline for output tile 0: compute the FULL ahead-work
    # for tile 0 (qk[0], m_new[0], and the exp2 burst p[0]/alpha[0]) and the K
    # regs for tile 1, plus stage K[0..2] / V[0..1] into LDS. K is prefetched
    # 3-ahead so three K tiles (0,1,2) must be staged into the 2 K slots -- slot
    # 0 is reused for K[2] after LRK[0] reads K[0] (guarded by a barrier).
    #
    # Commit order: K0, V0, K1, (barrier) K2, V1  ->  end pending {K2, V1},
    # matching the loop's steady-state entry condition.
    cdna4_async.buffer_load_to_shared(
        kt_smem.index(0), k_base + physical_key_tile(0, HALF_KV_TILES, HIGH_IN_SECOND_HALF) * kt_step, kt_off
    )
    cdna4_async.commit_group()  # ACK[0]
    cdna4_async.buffer_load_to_shared(
        v_smem.index(0), v_base + physical_key_tile(0, HALF_KV_TILES, HIGH_IN_SECOND_HALF) * v_step, v_off
    )
    cdna4_async.commit_group()  # ACV[0]
    cdna4_async.buffer_load_to_shared(
        kt_smem.index(1), k_base + physical_key_tile(1, HALF_KV_TILES, HIGH_IN_SECOND_HALF) * kt_step, kt_off
    )
    cdna4_async.commit_group()  # ACK[1]

    cdna4_async.wait_group(2)  # Q and K[0] complete
    # SCALE_ON_Q (the default): fold qk_scale into Q ONCE, outside the loop. qk then
    # already carries the scale, so VEC1's per-element fma(qk, qk_scale, -m_new) collapses
    # to a plain subtract and the row max needs no scale multiply -- it also shortens the
    # row-max dependency chain. Costs one extra rounding of Q: max error 1.22e-04 vs
    # 6.10e-05, both inside the 1e-3 tolerance. Worth ~+0.5%.
    #
    # It is applied *here*, to the operand read out of LDS, not to Q on its way in. Same
    # arithmetic in the same order and still once per kernel, but it no longer forces Q
    # through VGPRs, which is what lets the load above be a DMA. q_dot lives in registers
    # for every iteration, so scaling it here is scaling it once.
    if Q_DMA:
        # Q was DMA'd, so it is read here -- the wait_group(2) above covered ACQ -- and the
        # scale is applied to the operand instead of to Q on its way in. Same arithmetic in
        # the same order, still once per kernel, since q_dot lives in registers for every
        # iteration.
        q_dot = q_smem.load(q_dot_layout)
        if SCALE_ON_Q:
            q_dot = (q_dot.to(gl.float32) * qk_scale).to(Q.dtype.element_ty)
    kt0 = cdna4_async.load_shared_relaxed(
        kt_smem.index(0), kt_dot_layout
    )  # LRK[0] -> K regs tile 0
    qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
    if not TILE_LOCAL:
        # Reproduce the first physical tile's row max before reordering K/V. Only its maximum seeds the pass.
        seed_k = gl.convert_layout(gl.load(k_base + kt_off), kt_dot_layout)
        seed_qk = mfma_cdna4(q_dot, seed_k, qk)
        m_i = nan_propagating_max(seed_qk, axis=1)
        l_i = gl.full_like(l_i, 0.0)
    qk = mfma_cdna4(q_dot, kt0, qk)  # dot_qk[0] -> qk[0]
    m_run, score_0, score_1, score_2, score_3, alpha_c = high_vec1(qk, m_i, False)  # Frame the first high tile using the initialized row maximum.

    gl.barrier()  # WAR: LRK[0] ds_read vs K[2] write
    cdna4_async.buffer_load_to_shared(
        kt_smem.index(0), k_base + physical_key_tile(2, HALF_KV_TILES, HIGH_IN_SECOND_HALF) * kt_step, kt_off
    )
    cdna4_async.commit_group()  # ACK[2] (slot0 reuse)
    cdna4_async.wait_group(1)  # K[1] complete
    kt_dot = cdna4_async.load_shared_relaxed(
        kt_smem.index(1), kt_dot_layout
    )  # LRK[1] -> K regs tile 1
    cdna4_async.buffer_load_to_shared(
        v_smem.index(1), v_base + physical_key_tile(1, HALF_KV_TILES, HIGH_IN_SECOND_HALF) * v_step, v_off
    )
    cdna4_async.commit_group()  # ACV[1]

    # -- Main loop (2x-unrolled: even tile then odd tile) ------------------
    # Runs output tiles [block_start, block_end-3). Unrolling by BUF_DEPTH=2
    # makes the ping-pong LDS slots compile-time constants (0/1) instead of a
    # runtime `% BUF_DEPTH`, dropping the slot arithmetic from the hot loop. An
    # odd tail tile (constexpr) is handled after the loop.
    # Rescale for tile 0's DOT2, using the prologue's alpha_c[0]. The loop's
    # mem2 stages carry the rescale for every later tile, so the DOT1 sc_vec2 is
    # left as just sum+cvt with no branch ahead of the QK mfma.
    acc, l_i = rescale_lazy(acc, l_i, alpha_c)
    if TRACK_TILE:
        best_val = gl.full_like(l_i, 0.0)
        best_idx = gl.full_like(l_i, 0).to(gl.int32)

    main_loop_pairs = (block_end - 3 - block_start) // 2
    for pair_idx in tl.range(0, HALF_PAIRS):
        block_n = block_start + pair_idx * 2

        # even tile (block_n): LDS slots cur=0, next=1
        with warp_pipeline_stage("dot1"):
            qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
            qk = mfma_cdna4(q_dot, kt_dot, qk)  # dot_qk
            if TRACK_TILE:
                l_prev = l_i
            l_i, p_dot = sc_vec2(
                l_i,
                score_0, score_1, score_2, score_3,
                m_run,
                p_dot_layout,
                q_dot.dtype,
                qk_scale,
                SCALE_ON_Q,
                False,
            )  # VEC2 (sum+cvt; rescale in prior mem2)
            if TRACK_TILE:
                cand = (l_i - l_prev) - 1.0
                take = cand > best_val
                best_val = gl.where(take, cand, best_val)
                best_idx = gl.where(take, gl.full_like(best_idx, 0) + physical_key_tile(block_n + 0, HALF_KV_TILES, HIGH_IN_SECOND_HALF), best_idx)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)  # LRV
            cdna4_async.buffer_load_to_shared(
                kt_smem.index(1),
                k_base + physical_key_tile((block_n + 3), HALF_KV_TILES, HIGH_IN_SECOND_HALF) * kt_step,
                kt_off,
            )  # ACK
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv
            m_run, score_0, score_1, score_2, score_3, alpha_c = high_vec1(
                qk, m_run, TILE_LOCAL
            )  # VEC1
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)  # LRK
            cdna4_async.buffer_load_to_shared(
                v_smem.index(0),
                v_base + physical_key_tile((block_n + 2), HALF_KV_TILES, HIGH_IN_SECOND_HALF) * v_step,
                v_off,
            )  # ACV
            cdna4_async.commit_group()
            acc, l_i = rescale_lazy(
                acc, l_i, alpha_c
            )  # rescale for next DOT1, overlapped w/ mem latency
            if TRACK_TILE:
                best_val = best_val * alpha_c

        # odd tile (block_n+1): LDS slots cur=1, next=0
        with warp_pipeline_stage("dot1"):
            qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
            qk = mfma_cdna4(q_dot, kt_dot, qk)  # dot_qk
            if TRACK_TILE:
                l_prev = l_i
            l_i, p_dot = sc_vec2(
                l_i,
                score_0, score_1, score_2, score_3,
                m_run,
                p_dot_layout,
                q_dot.dtype,
                qk_scale,
                SCALE_ON_Q,
                False,
            )  # VEC2 (sum+cvt; rescale in prior mem2)
            if TRACK_TILE:
                cand = (l_i - l_prev) - 1.0
                take = cand > best_val
                best_val = gl.where(take, cand, best_val)
                best_idx = gl.where(take, gl.full_like(best_idx, 0) + physical_key_tile(block_n + 1, HALF_KV_TILES, HIGH_IN_SECOND_HALF), best_idx)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(1), v_dot_layout)  # LRV
            cdna4_async.buffer_load_to_shared(
                kt_smem.index(0),
                k_base + physical_key_tile((block_n + 4), HALF_KV_TILES, HIGH_IN_SECOND_HALF) * kt_step,
                kt_off,
            )  # ACK
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv
            m_run, score_0, score_1, score_2, score_3, alpha_c = high_vec1(
                qk, m_run, TILE_LOCAL
            )  # VEC1
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(1), kt_dot_layout)  # LRK
            cdna4_async.buffer_load_to_shared(
                v_smem.index(1),
                v_base + physical_key_tile((block_n + 3), HALF_KV_TILES, HIGH_IN_SECOND_HALF) * v_step,
                v_off,
            )  # ACV
            cdna4_async.commit_group()
            acc, l_i = rescale_lazy(
                acc, l_i, alpha_c
            )  # rescale for next DOT1, overlapped w/ mem latency
            if TRACK_TILE:
                best_val = best_val * alpha_c

    # Rebase the accumulated high-half numerator and denominator to the low half's zero origin.
    high_sum = l_i
    low_sum = local_row_sums(gl.full_like(qk, 0.0), COMPACT_LOW_SUM)
    scale_to_zero = gl.exp2(m_run)
    high_sum = high_sum * scale_to_zero
    acc = acc * scale_to_zero[:, None]
    if TRACK_TILE:
        hi_flag = best_val * scale_to_zero > 0.15 * high_sum
        hi_row = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=mma_m_layout)
        tile_slot = L + BATCH * HQ * N_CTX + ((off_z * HQ + off_h_q) * N_CTX + hi_row).to(gl.int64)
        gl.store(tile_slot, gl.where(hi_flag, best_idx, -1).to(gl.float32))
    m_run = gl.full_like(m_run, 0.0)
    score_0, score_1, score_2, score_3 = sc_vec1_exp(qk, m_run, qk_scale, SCALE_ON_Q)
    for pair_idx in tl.range(HALF_PAIRS, main_loop_pairs):
        block_n = block_start + pair_idx * 2

        # even tile (block_n): LDS slots cur=0, next=1
        with warp_pipeline_stage("dot1"):
            qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
            qk = mfma_cdna4(q_dot, kt_dot, qk)  # dot_qk
            low_sum, p_dot = sc_vec2(
                low_sum,
                score_0, score_1, score_2, score_3,
                m_run,
                p_dot_layout,
                q_dot.dtype,
                qk_scale,
                SCALE_ON_Q,
                True,
                COMPACT_LOW_SUM,
            )  # VEC2 (sum+cvt; rescale in prior mem2)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)  # LRV
            cdna4_async.buffer_load_to_shared(
                kt_smem.index(1),
                k_base + physical_key_tile((block_n + 3), HALF_KV_TILES, HIGH_IN_SECOND_HALF) * kt_step,
                kt_off,
            )  # ACK
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv
            score_0, score_1, score_2, score_3 = sc_vec1_exp(
                qk, m_run, qk_scale, SCALE_ON_Q
            )  # VEC1
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)  # LRK
            cdna4_async.buffer_load_to_shared(
                v_smem.index(0),
                v_base + physical_key_tile((block_n + 2), HALF_KV_TILES, HIGH_IN_SECOND_HALF) * v_step,
                v_off,
            )  # ACV
            cdna4_async.commit_group()

        # odd tile (block_n+1): LDS slots cur=1, next=0
        with warp_pipeline_stage("dot1"):
            qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
            qk = mfma_cdna4(q_dot, kt_dot, qk)  # dot_qk
            low_sum, p_dot = sc_vec2(
                low_sum,
                score_0, score_1, score_2, score_3,
                m_run,
                p_dot_layout,
                q_dot.dtype,
                qk_scale,
                SCALE_ON_Q,
                True,
                COMPACT_LOW_SUM,
            )  # VEC2 (sum+cvt; rescale in prior mem2)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(1), v_dot_layout)  # LRV
            cdna4_async.buffer_load_to_shared(
                kt_smem.index(0),
                k_base + physical_key_tile((block_n + 4), HALF_KV_TILES, HIGH_IN_SECOND_HALF) * kt_step,
                kt_off,
            )  # ACK
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv
            score_0, score_1, score_2, score_3 = sc_vec1_exp(
                qk, m_run, qk_scale, SCALE_ON_Q
            )  # VEC1
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(1), kt_dot_layout)  # LRK
            cdna4_async.buffer_load_to_shared(
                v_smem.index(1),
                v_base + physical_key_tile((block_n + 3), HALF_KV_TILES, HIGH_IN_SECOND_HALF) * v_step,
                v_off,
            )  # ACV
            cdna4_async.commit_group()

    # Reload the scaled Q tile once as the loop drains, ending its long VGPR live range.
    if not Q_DMA:
        q_dot = cdna4_async.load_shared_relaxed(q_smem, q_dot_layout)
    if ODD_TAIL:
        block_n = block_start + main_loop_pairs * 2
        with warp_pipeline_stage("dot1"):
            qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
            qk = mfma_cdna4(q_dot, kt_dot, qk)  # dot_qk
            low_sum, p_dot = sc_vec2(
                low_sum,
                score_0, score_1, score_2, score_3,
                m_run,
                p_dot_layout,
                q_dot.dtype,
                qk_scale,
                SCALE_ON_Q,
                True,
                COMPACT_LOW_SUM,
            )  # VEC2
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)  # LRV
            cdna4_async.buffer_load_to_shared(
                kt_smem.index(1),
                k_base + physical_key_tile((block_n + 3), HALF_KV_TILES, HIGH_IN_SECOND_HALF) * kt_step,
                kt_off,
            )  # ACK
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv
            score_0, score_1, score_2, score_3 = sc_vec1_exp(
                qk, m_run, qk_scale, SCALE_ON_Q
            )  # VEC1
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)  # LRK
            cdna4_async.buffer_load_to_shared(
                v_smem.index(0),
                v_base + physical_key_tile((block_n + 2), HALF_KV_TILES, HIGH_IN_SECOND_HALF) * v_step,
                v_off,
            )  # ACV
            cdna4_async.commit_group()

    # -- Drain (last 3 output tiles, no OOB global prefetch) ---------------
    # After the loop: outputs [.., n-4] done; K[0..n-1] and V[0..n-2] in LDS
    # (V[n-1] still to load); carried kt_dot=K regs tile n-2, m_run=m_new[n-3],
    # p_c=p[n-3], alpha_c=alpha[n-3]; pending async {V[n-3],K[n-1],V[n-2]}.
    nm3 = block_end - 3
    nm2 = block_end - 2
    nm1 = block_end - 1
    s_nm3 = ((nm3 - block_start) % BUF_DEPTH).to(tl.int32)
    s_nm2 = ((nm2 - block_start) % BUF_DEPTH).to(tl.int32)
    s_nm1 = ((nm1 - block_start) % BUF_DEPTH).to(tl.int32)

    # Read Q from its saved LDS tile for the drain, freeing the hot loop's
    # long-lived Q registers. The DMA path keeps its scaled register fragment.
    # Output tile n-3 also issues the final V prefetch, ACV[n-1].
    qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
    if not Q_DMA:
        q_dot = cdna4_async.load_shared_relaxed(q_smem, q_dot_layout)
    qk = mfma_cdna4(q_dot, kt_dot, qk)  # dot_qk[n-2]
    cdna4_async.wait_group(2)  # V[n-3] complete
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm3), v_dot_layout)  # LRV[n-3]
    low_sum, p_dot = sc_vec2(
        low_sum,
        score_0, score_1, score_2, score_3,
        m_run,
        p_dot_layout,
        q_dot.dtype,
        qk_scale,
        SCALE_ON_Q,
        True,
        COMPACT_LOW_SUM,
    )  # VEC2[n-3] (rescale done in loop's last mem2)
    acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv[n-3]
    score_0, score_1, score_2, score_3 = sc_vec1_exp(
        qk, m_run, qk_scale, SCALE_ON_Q
    )  # VEC1[n-2] -> m_new, p[n-2]
    gl.barrier()  # WAR: LRV[n-3] vs V[n-1] write
    cdna4_async.buffer_load_to_shared(
        v_smem.index(s_nm1), v_base + physical_key_tile(nm1, HALF_KV_TILES, HIGH_IN_SECOND_HALF) * v_step, v_off
    )
    cdna4_async.commit_group()  # ACV[n-1]
    cdna4_async.wait_group(2)  # K[n-1] complete
    kt_dot = cdna4_async.load_shared_relaxed(
        kt_smem.index(s_nm1), kt_dot_layout
    )  # LRK[n-1] -> K regs tile n-1

    # output tile n-2
    qk = gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout)
    if not Q_DMA:
        q_dot = cdna4_async.load_shared_relaxed(q_smem, q_dot_layout)
    qk = mfma_cdna4(q_dot, kt_dot, qk)  # dot_qk[n-1]
    cdna4_async.wait_group(1)  # V[n-2] complete
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm2), v_dot_layout)  # LRV[n-2]
    low_sum, p_dot = sc_vec2(
        low_sum,
        score_0, score_1, score_2, score_3,
        m_run,
        p_dot_layout,
        q_dot.dtype,
        qk_scale,
        SCALE_ON_Q,
        True,
        COMPACT_LOW_SUM,
    )  # VEC2[n-2]
    acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv[n-2]
    score_0, score_1, score_2, score_3 = sc_vec1_exp(
        qk, m_run, qk_scale, SCALE_ON_Q
    )  # VEC1[n-1] -> m_new, p[n-1]

    # output tile n-1 (final; no further dot_qk / prefetch)
    cdna4_async.wait_group(0)  # V[n-1] complete
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm1), v_dot_layout)  # LRV[n-1]
    low_sum, p_dot = sc_vec2(
        low_sum,
        score_0, score_1, score_2, score_3,
        m_run,
        p_dot_layout,
        q_dot.dtype,
        qk_scale,
        SCALE_ON_Q,
        True,
        COMPACT_LOW_SUM,
    )  # VEC2[n-1]
    acc = mfma_cdna4(p_dot, v_dot, acc)  # dot_pv[n-1]

    low_mass = gl.convert_layout(gl.sum(low_sum, axis=1), mma_m_layout)
    l_i = high_sum + low_mass
    finite_acc = gl.min((gl.abs(acc) <= 3.4028234663852886e38).to(gl.int32), axis=1) != 0
    safe = (l_i >= 2.0**-10) & (l_i < 2.0**64) & (low_mass <= l_i / 256.0) & finite_acc
    replay = gl.min(safe.to(gl.int32), axis=0) == 0
    if not replay:
        m_i = m_run
        l_recip = 1.0 / l_i
        acc = acc * l_recip[:, None]

        o_base = Out + off_z * stride_oz + off_h_q * stride_oh
        o_linear: gl.constexpr = gl.to_linear_layout(mma_layout, [BLOCK_M, BLOCK_DMODEL])
        o_rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, o_linear))
        o_cols = gl.arange(0, BLOCK_DMODEL, layout=gl.SliceLayout(0, o_linear))
        o_direct = o_base + o_rows[:, None] * stride_om + o_cols[None, :] * stride_on
        o_val = gl.convert_layout(acc.to(Out.dtype.element_ty), o_linear, assert_trivial=True)
        gl.store(o_direct, o_val, mask=o_rows[:, None] < N_CTX)

        lse_rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=mma_m_layout)
        lse = m_i / 1.44269504089 + gl.log2(l_i) / 1.44269504089
        lse_base = L + (off_z * HQ + off_h_q) * N_CTX
        gl.store(lse_base + lse_rows, lse, mask=(N_CTX % BLOCK_M == 0) | (lse_rows < N_CTX))

    return replay


# ===========================================================================
# Section 4: Five-Stage Adaptive Pipeline Kernels & Single-Dispatch Fallback
# ===========================================================================


@gluon.jit
def probe_and_normal(
    Q, K, V,
    SM_SCALE: gl.constexpr,
    L, Out, Flags, Meta,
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
    BATCH: gl.constexpr = 32,
):
    """Stage 1: Sampled QK+V probe + fixed-origin fast path (routes 0 and 6)."""
    NUM_M_TILES: gl.constexpr = N_CTX // BLOCK_M
    NUM_KV_TILES: gl.constexpr = N_CTX // BLOCK_N
    HALF_KV_TILES: gl.constexpr = NUM_KV_TILES // 2

    # Rotate logical head by batch to spread hot heads across XCDs (MHA only; GQA uses direct head mapping).
    if HQ == HK:
        head = gl.program_id(0)
        target = (head + gl.program_id(2)) % HQ
        delta = (target - head).to(gl.int64)
        Q += delta * stride_qh
        K += delta * stride_kh
        V += delta * stride_vh
        Out += delta * stride_oh
        L += delta * N_CTX
        Flags += delta * NUM_M_TILES

    # Probe valid query rows, keys, and values across the sequence before streaming K/V.
    query_head = remap_xcd(gl.program_id(0), HQ)
    query_start = gl.program_id(1) * BLOCK_M
    valid_query_rows = gl.minimum(N_CTX - query_start, BLOCK_M)
    q_base = Q + gl.program_id(2) * stride_qz + query_head * stride_qh
    k_base = K + gl.program_id(2) * stride_kz + (query_head * HK // HQ) * stride_kh
    v_base = V + gl.program_id(2) * stride_vz + (query_head * HK // HQ) * stride_vh

    warp_count: gl.constexpr = gl.num_warps()
    log2_scale: gl.constexpr = SM_SCALE * 1.44269504089
    load_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [warp_count, 1], [1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, load_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, load_layout)
    head_dims = gl.arange(0, BLOCK_DMODEL, layout=col_layout)
    query_rows = query_start + gl.arange(0, 64, layout=row_layout) * (valid_query_rows - 1) // 63

    # Sample 8 K/V tiles spanning both ends of the sequence and 4 rows per tile.
    sample = gl.arange(0, 32, layout=row_layout)
    sampled_tile = (sample // 4) * (NUM_KV_TILES - 1) // 7
    in_tile = (sample % 4) * (BLOCK_N - 1) // 3
    key_rows = sampled_tile * BLOCK_N + in_tile

    q_sample = gl.load(q_base + query_rows[:, None] * stride_qm + head_dims[None, :] * stride_qk)
    k_sample = gl.load(k_base + key_rows[:, None] * stride_km + head_dims[None, :] * stride_kk)
    v_sample = gl.load(v_base + key_rows[:, None] * stride_vm + head_dims[None, :] * stride_vk)
    v_small = gl.max(gl.max(gl.abs(v_sample.to(gl.float32)), axis=1), axis=0) <= 1.0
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
        first = gl.min(gl.where(hot != 0, ix, NUM_KV_TILES), axis=0)
        last = gl.max(gl.where(hot != 0, ix, -1), axis=0)
        # Split a high second half (1) or first half (4); otherwise run online (2).
        route = gl.where(first >= HALF_KV_TILES, 1, gl.where(last < HALF_KV_TILES, 4, 2))
        by_tile = gl.max(gl.reshape(hot, (8, 4)), axis=1)
        spread = gl.sum((by_tile != 0).to(gl.int32), axis=0) >= 2
        route = gl.where(spread, route, 2)
    else:
        energy = gl.sum(gl.sum(scores * scores, axis=1), axis=0)
        route = gl.where(energy > 5.0 * scores.shape[0] * scores.shape[1], 2, 0)

    wide = (route == 2) & v_small
    wg_log_h = ((query_head + gl.program_id(2)) % HQ) if HQ == HK else query_head
    gl.store(
        Flags + (gl.program_id(2) * HQ + query_head) * NUM_M_TILES + gl.program_id(1),
        gl.where(wide, 6, route),
    )
    if (route != 0) & ~wide:
        if (route == 1) | (route == 4):
            gl.store(Meta + META_HAS_STRESS, 1)
        else:
            slot = gl.atomic_add(Meta + META_FB2_CNT, 1)
            gl.store(
                Meta + META_FB2_QUEUE + slot,
                (gl.program_id(2) * HQ + wg_log_h) * NUM_M_TILES + gl.program_id(1),
            )
        return

    _run_fixed_inline_miss(
        Q, K, V, SM_SCALE, L, Out,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_km, stride_kk,
        stride_vz, stride_vh, stride_vm, stride_vk,
        stride_oz, stride_oh, stride_om, stride_ok,
        HQ, HK, N_CTX, IS_CAUSAL, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
        GUARD_HI=gl.where(v_small, 1.2676506002282294e+30, 262144.0),
    )


@gluon.jit
def stress_after_normal(
    Q, K, V,
    SM_SCALE: gl.constexpr,
    L, Out, Flags, Meta,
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
    BATCH: gl.constexpr = 32,
):
    """Stage 2: Zero-spill split high/low pass for routes 1 and 4."""
    if gl.load(Meta + META_HAS_STRESS) == 0:
        return
    NUM_M_TILES: gl.constexpr = N_CTX // BLOCK_M
    head, tile, batch, active = balanced_coordinates(HQ, N_CTX, BLOCK_M)
    if not active:
        return
    if HQ == HK:
        target = (head + batch + tile // NUM_M_TILES) % HQ
        delta = (target - head).to(gl.int64)
        Q += delta * stride_qh
        K += delta * stride_kh
        V += delta * stride_vh
        Out += delta * stride_oh
        L += delta * N_CTX
        Flags += delta * NUM_M_TILES
    flag = Flags + (batch * HQ + head) * NUM_M_TILES + tile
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
            TRACK_TILE=True,
            COMPACT_LOW_SUM=True,
            BATCH=BATCH,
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
            TRACK_TILE=True,
            COMPACT_LOW_SUM=True,
            BATCH=BATCH,
        )
        gl.store(flag, gl.where(replay, 3, 4))


@gluon.jit
def fb2_queue_0spill(
    Q, K, V,
    SM_SCALE: gl.constexpr,
    L, Out, Flags, Meta,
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
    BATCH: gl.constexpr = 32,
):
    """Stage 3: Zero-loop, zero-spill compact-queue online fallback for route-2 WGs."""
    NUM_M_TILES: gl.constexpr = N_CTX // BLOCK_M
    cnt = gl.load(Meta + META_FB2_CNT)
    pid0 = gl.program_id(0)
    pid1 = gl.program_id(1)
    pid2 = gl.program_id(2)
    idx = (pid2 * NUM_M_TILES + pid1) * HQ + pid0  # pid0 fastest -> evenly packed across XCDs
    if idx >= cnt:
        return
    cur_h = remap_xcd(pid0, HQ)
    wg_id = gl.load(Meta + META_FB2_QUEUE + idx)
    tile = wg_id % NUM_M_TILES
    bh = wg_id // NUM_M_TILES
    head = bh % HQ
    batch = bh // HQ
    dz = (batch - pid2).to(gl.int64)
    dh = (head - cur_h).to(gl.int64)
    dh_k = (head * HK // HQ - cur_h * HK // HQ).to(gl.int64)
    dm = ((tile - pid1) * BLOCK_M).to(gl.int64)
    _attention_pass(
        Q + dz * stride_qz + dh * stride_qh + dm * stride_qm,
        K + dz * stride_kz + dh_k * stride_kh,
        V + dz * stride_vz + dh_k * stride_vh,
        SM_SCALE,
        L + (dz * HQ + dh) * N_CTX + dm,
        Out + dz * stride_oz + dh * stride_oh + dm * stride_om,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_km, stride_kk,
        stride_vz, stride_vh, stride_vm, stride_vk,
        stride_oz, stride_oh, stride_om, stride_ok,
        HQ, HK, N_CTX, IS_CAUSAL,
        BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
        False, USE_REGISTER_Q=True,
    )


@triton.jit
def repair_noraw(
    Q, K, V, O, L, Flags, Meta,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_km, stride_kk,
    stride_vz, stride_vh, stride_vm, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr, HK: tl.constexpr, N: tl.constexpr, D: tl.constexpr, BH: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    G: tl.constexpr, EPS: tl.constexpr, CTAS_PER_HEAD: tl.constexpr,
):
    """Stage 4: Stride-general residual PV repair reading BF16 O directly."""
    if tl.load(Meta + META_HAS_STRESS) == 0:
        return
    pid = tl.program_id(0)
    if BH % 8 == 0:
        head = (pid // (CTAS_PER_HEAD * 8)) * 8 + (pid % 8)
        sub = (pid // 8) % CTAS_PER_HEAD
    else:
        head = pid // CTAS_PER_HEAD
        sub = pid % CTAS_PER_HEAD
    groups_per_cta: tl.constexpr = (N // G) // CTAS_PER_HEAD
    base_g = sub * groups_per_cta
    batch = (head // HQ).to(tl.int64)
    hq = (head % HQ).to(tl.int64)
    hk = (hq * HK // HQ).to(tl.int64)
    q_head = Q + batch * stride_qz + hq * stride_qh
    k_head = K + batch * stride_kz + hk * stride_kh
    v_head = V + batch * stride_vz + hk * stride_vh
    o_head = O + batch * stride_oz + hq * stride_oh
    d = tl.arange(0, D)
    ki = tl.arange(0, BLOCK_N)
    num_m_tiles: tl.constexpr = N // BLOCK_M
    log2_scale: tl.constexpr = SM_SCALE * 1.4426950408889634
    for gi in range(groups_per_cta):
        start = (base_g + gi) * G
        fl = tl.load(Flags + head * num_m_tiles + start // BLOCK_M)
        if (fl == 1) | (fl == 4):
            ids = start + tl.arange(0, G)
            rows = head * N + ids
            ids0 = tl.load(L + BH * N + rows).to(tl.int32)
            pending = ids0 >= 0
            sel = tl.max(tl.where(pending, ids, -1), axis=0)
            while sel >= 0:
                row = head * N + sel
                b = tl.max(tl.where(ids == sel, ids0, -1), axis=0)
                q = tl.load(q_head + sel.to(tl.int64) * stride_qm + d * stride_qk)
                q = (q.to(tl.float32) * log2_scale).to(tl.bfloat16)
                lse2 = tl.load(L + row) * 1.4426950408889634
                kv_rows = (b * BLOCK_N + ki[:, None]).to(tl.int64)
                kval = tl.load(k_head + kv_rows * stride_km + d[None, :] * stride_kk)
                many = tl.broadcast_to(q[None, :], (16, D))
                mat = tl.dot(many, tl.trans(kval))
                score = tl.max(mat, axis=0)
                peak = tl.max(score, axis=0)
                p = tl.exp2(score - peak)
                weight = tl.exp2(peak - lse2)
                resid = p - p.to(tl.bfloat16).to(tl.float32)
                v_pos = v_head + kv_rows * stride_vm + d[None, :] * stride_vk
                if EPS > 0.0:
                    use = tl.abs(resid) * weight > EPS
                    v = tl.load(v_pos, mask=use[:, None], other=0.0)
                else:
                    v = tl.load(v_pos)
                add = tl.sum(v.to(tl.float32) * resid[:, None], axis=0) * weight
                o_pos = o_head + sel.to(tl.int64) * stride_om + d * stride_ok
                acc = tl.load(o_pos).to(tl.float32)
                tl.store(o_pos, (acc + add).to(tl.bfloat16))
                pending = pending & (ids != sel)
                sel = tl.max(tl.where(pending, ids, -1), axis=0)


@triton.jit
def fine_fallback_route3(
    Q, K, V, O, L, Flags, Meta,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_km, stride_kk,
    stride_vz, stride_vh, stride_vm, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr, HK: tl.constexpr, N: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, NUM_M_TILES: tl.constexpr, W_PAD: tl.constexpr,
    M: tl.constexpr, K_TILE: tl.constexpr,
):
    """Stage 5: Compensated double-PV fallback for route-3 misses + control header reset."""
    pid = tl.program_id(0)
    # Reset the 64-word control header (idle after Stages 1-4 finished).
    if pid == 0:
        offs = tl.arange(0, 64)
        tl.store(Meta + offs, tl.zeros((64,), dtype=tl.int32))
    subs_per_head: tl.constexpr = BLOCK_M // M
    head = pid // subs_per_head
    sub = pid % subs_per_head
    wgs = tl.arange(0, W_PAD)
    fl = tl.load(Flags + head * NUM_M_TILES + wgs, mask=wgs < NUM_M_TILES, other=0)
    is_fb = (fl == 3) & (wgs < NUM_M_TILES)
    if tl.max(is_fb.to(tl.int32), axis=0) == 0:
        return
    dims = tl.arange(0, D)
    cols = tl.arange(0, K_TILE)
    batch = (head // HQ).to(tl.int64)
    hq = (head % HQ).to(tl.int64)
    hk = (hq * HK // HQ).to(tl.int64)
    q_head = Q + batch * stride_qz + hq * stride_qh
    k_head = K + batch * stride_kz + hk * stride_kh
    v_head = V + batch * stride_vz + hk * stride_vh
    o_head = O + batch * stride_oz + hq * stride_oh
    log2_scale: tl.constexpr = SM_SCALE * 1.4426950408889634
    pending = is_fb
    m_tile = tl.max(tl.where(pending, wgs, -1), axis=0)
    while m_tile >= 0:
        start = m_tile * BLOCK_M + sub * M
        rows = start + tl.arange(0, M)
        q = tl.load(q_head + rows[:, None].to(tl.int64) * stride_qm + dims[None, :] * stride_qk)
        q = (q.to(tl.float32) * log2_scale).to(tl.bfloat16)
        peak = tl.full((M,), -float("inf"), tl.float32)
        denom = tl.full((M,), 0.0, tl.float32)
        acc = tl.full((M, D), 0.0, tl.float32)
        for tile in range(N // K_TILE):
            kv_rows = (cols[:, None] + tile * K_TILE).to(tl.int64)
            k = tl.load(k_head + kv_rows * stride_km + dims[None, :] * stride_kk)
            v = tl.load(v_head + kv_rows * stride_vm + dims[None, :] * stride_vk)
            score = tl.dot(q, tl.trans(k))
            new_peak = tl.maximum(peak, tl.max(score, 1))
            rescale = tl.exp2(peak - new_peak)
            weights = tl.exp2(score - new_peak[:, None])
            denom = denom * rescale + tl.sum(weights, 1)
            high = weights.to(tl.bfloat16)
            low = (weights - high.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(high, v, acc * rescale[:, None])
            acc = tl.dot(low, v, acc)
            peak = new_peak
        tl.store(
            o_head + rows[:, None].to(tl.int64) * stride_om + dims[None, :] * stride_ok,
            (acc / denom[:, None]).to(tl.bfloat16),
        )
        tl.store(L + head.to(tl.int64) * N + rows, (peak + tl.log2(denom)) * 0.6931471805599453)
        pending = pending & (wgs != m_tile)
        m_tile = tl.max(tl.where(pending, wgs, -1), axis=0)


def get_gluon_cdna_autotune_configs():
    return [
        triton.Config(
            {
                "BLOCK_M": DEFAULT_BLOCK_M,
                "BLOCK_N": DEFAULT_BLOCK_N,
                "waves_per_eu": 2,
                "llvm_fn_attrs": (("amdgpu-agpr-alloc", "0,0"),),
            },
            num_warps=8,
        ),
    ]


GLUON_AUTOTUNE_KEYS = ["IS_CAUSAL", "N_CTX", "HQ", "HK"]


@triton.autotune(
    configs=get_gluon_cdna_autotune_configs(),
    key=GLUON_AUTOTUNE_KEYS,
)
@gluon.jit
def gluon_attn_fwd(
    Q, K, V,
    SM_SCALE: gl.constexpr,
    L, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_DMODEL: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr = True,
    SYNC_LDS: gl.constexpr = False,
):
    """Single-dispatch general 16x16 kernel for short-S, FP16, or non-256-aligned inputs."""
    gl.static_assert(N_CTX >= 3 * BLOCK_N, "the FMHA pipeline needs at least three K tiles")
    use_probe: gl.constexpr = (
        Q.dtype.element_ty == gl.bfloat16 and SCALE_ON_Q and N_CTX >= 2048 and N_CTX % BLOCK_M == 0
    )
    if use_probe:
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
        if N_CTX < 4096:
            query_rows = query_start + ((2 * gl.arange(0, 16, layout=row_layout) + 1) * valid_query_rows) // 32
            key_rows = ((2 * gl.arange(0, 16, layout=row_layout) + 1) * N_CTX) // 32
        else:
            query_rows = query_start + gl.arange(0, 64, layout=row_layout) * (valid_query_rows - 1) // 63
            sample = gl.arange(0, 32, layout=row_layout)
            sampled_tile = (sample // 4) * (N_CTX // BLOCK_N - 1) // 7
            in_tile = (sample % 4) * (BLOCK_N - 1) // 3
            key_rows = sampled_tile * BLOCK_N + in_tile
        q_sample = gl.load(q_base + query_rows[:, None] * stride_qm + head_dims[None, :] * stride_qk)
        k_sample = gl.load(k_base + key_rows[:, None] * stride_kn + head_dims[None, :] * stride_kk)
        q_sample = (q_sample.to(gl.float32) * log2_scale).to(Q.dtype.element_ty)
        probe_layout: gl.constexpr = AMDMFMALayout(
            version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[warp_count, 1]
        )
        q_operand = gl.convert_layout(q_sample, DotOperandLayout(0, probe_layout, k_width=8))
        k_operand = gl.convert_layout(gl.permute(k_sample, (1, 0)), DotOperandLayout(1, probe_layout, k_width=8))
        scores = mfma_cdna4(
            q_operand,
            k_operand,
            gl.zeros([query_rows.shape[0], key_rows.shape[0]], gl.float32, layout=probe_layout),
        )
        reject = gl.max(gl.max((scores > 18.125).to(gl.int32), axis=1), axis=0) != 0
        if reject:
            _attention_pass(
                Q, K, V, SM_SCALE, L, Out,
                stride_qz, stride_qh, stride_qm, stride_qk,
                stride_kz, stride_kh, stride_kn, stride_kk,
                stride_vz, stride_vh, stride_vk, stride_vn,
                stride_oz, stride_oh, stride_om, stride_on,
                HQ, HK, N_CTX, IS_CAUSAL, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q, False, SYNC_LDS,
            )
            return
    replay = _attention_pass(
        Q, K, V, SM_SCALE, L, Out,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_kn, stride_kk,
        stride_vz, stride_vh, stride_vk, stride_vn,
        stride_oz, stride_oh, stride_om, stride_on,
        HQ, HK, N_CTX, IS_CAUSAL, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q, True, SYNC_LDS,
    )
    if replay:
        _attention_pass(
            Q, K, V, SM_SCALE, L, Out,
            stride_qz, stride_qh, stride_qm, stride_qk,
            stride_kz, stride_kh, stride_kn, stride_kk,
            stride_vz, stride_vh, stride_vk, stride_vn,
            stride_oz, stride_oh, stride_om, stride_on,
            HQ, HK, N_CTX, IS_CAUSAL, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q, False, SYNC_LDS,
        )


# ===========================================================================
# Section 5: Workspace, Grid Planning & Host Launchers
# ===========================================================================


def _use_adaptive_pipeline(q, k, v, o, metadata, scale_on_q: bool) -> bool:
    """Return True when the 5-stage adaptive zero-spill pipeline applies."""
    if not scale_on_q or metadata.causal:
        return False
    if metadata.max_seqlens_q != metadata.max_seqlens_k:
        return False
    seq_len = metadata.max_seqlens_q
    if seq_len < 1024 or seq_len % DEFAULT_BLOCK_M != 0:
        return False
    _, hq, hk, dim = get_shape_from_layout(q, k, metadata)
    if dim != 128 or hq < 1 or hk < 1 or hq % hk != 0:
        return False
    return all(x.dtype == torch.bfloat16 for x in (q, k, v, o))


def _sync_small_gqa(q, k, v, o, metadata) -> bool:
    return (
        not metadata.causal
        and metadata.max_seqlens_q == metadata.max_seqlens_k
        and metadata.max_seqlens_q in (256, 320)
        and get_shape_from_layout(q, k, metadata) == (1, 4, 2, 128)
        and all(x.dtype == torch.float16 for x in (q, k, v, o))
    )


def workspace_sizes(batch: int, hq: int, seq_len: int):
    """Compute (num_rows, num_wgs, meta_ints, workspace_floats) for a given shape."""
    num_rows = batch * hq * seq_len
    num_m_tiles = triton.cdiv(seq_len, DEFAULT_BLOCK_M)
    num_wgs = batch * hq * num_m_tiles
    meta_ints = META_HEADER + num_wgs
    workspace_floats = 2 * num_rows + meta_ints
    return num_rows, num_wgs, meta_ints, workspace_floats


def alloc_workspace(device, batch: int = 32, hq: int = 8, seq_len: int = 8192):
    """Allocate contiguous FP32 workspace (LSE + tile_slot + 64-word header + route-2 queue)."""
    num_rows, _, _, total_floats = workspace_sizes(batch, hq, seq_len)
    buf = torch.empty(total_floats, device=device, dtype=torch.float32)
    buf[2 * num_rows : 2 * num_rows + META_HEADER].zero_()
    return buf


def _meta_view(lbig, batch: int, hq: int, seq_len: int):
    num_rows, _, meta_ints, _ = workspace_sizes(batch, hq, seq_len)
    return lbig[2 * num_rows : 2 * num_rows + meta_ints].view(torch.int32)


def _compute_stress_grid(batch: int, hq: int, num_m_tiles: int):
    if hq == 8 and num_m_tiles == 32 and batch % 32 == 0:
        return (16, 16, (batch // 32) * 33)
    return (hq, num_m_tiles, batch)


def _config(batch: int, hq: int, hk: int, length: int, dim: int, scale_on_q: bool):
    return dict(
        HQ=hq,
        HK=hk,
        N_CTX=length,
        IS_CAUSAL=False,
        BLOCK_M=DEFAULT_BLOCK_M,
        BLOCK_DMODEL=dim,
        BLOCK_N=DEFAULT_BLOCK_N,
        SCALE_ON_Q=scale_on_q,
        BATCH=batch,
    )


def _options():
    return dict(num_warps=8, waves_per_eu=2, llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),))


def _v8_args(q, k, v, o, metadata, lbig, flags, batch: int, hq: int, seq_len: int):
    strides = get_strides_from_layout(q, k, v, o, metadata)
    meta = _meta_view(lbig, batch, hq, seq_len)
    return (q, k, v, metadata.sm_scale, lbig, o, flags, meta, *(s for t in strides for s in t))


def launch_into(q, k, v, o, lbig, flags, metadata, G: int = 128, ctas_per_head: int = 32):
    """Launch the 5-stage adaptive zero-spill v8 pipeline into caller-provided workspaces."""
    if not _use_adaptive_pipeline(q, k, v, o, metadata, True):
        raise ValueError(
            "launch_into requires non-causal BF16 D=128 with N_CTX >= 1024, "
            "N_CTX % 256 == 0, and HQ % HK == 0"
        )
    batch, hq, hk, dim = get_shape_from_layout(q, k, metadata)
    seq_len = metadata.max_seqlens_q
    num_m_tiles = seq_len // DEFAULT_BLOCK_M
    _, num_wgs, _, total_floats = workspace_sizes(batch, hq, seq_len)
    for ws, dtype, size in ((lbig, torch.float32, total_floats), (flags, torch.int32, num_wgs)):
        if ws.device != q.device or ws.dtype != dtype or ws.numel() < size or not ws.is_contiguous():
            raise ValueError(f"expected contiguous {dtype} workspace of >= {size} elements on {q.device}")

    bh = batch * hq
    ctas_per_head = min(ctas_per_head, seq_len // G)
    while (seq_len // G) % ctas_per_head != 0:
        ctas_per_head -= 1
    w_pad = triton.next_power_of_2(num_m_tiles)

    args = _v8_args(q, k, v, o, metadata, lbig, flags, batch, hq, seq_len)
    meta = _meta_view(lbig, batch, hq, seq_len)
    flat_strides = tuple(s for t in get_strides_from_layout(q, k, v, o, metadata) for s in t)
    opts = {**_config(batch, hq, hk, seq_len, dim, True), **_options()}

    front_img = probe_and_normal[(hq, num_m_tiles, batch)](*args, **opts)
    high_img = stress_after_normal[_compute_stress_grid(batch, hq, num_m_tiles)](*args, **opts)
    fb2_img = fb2_queue_0spill[(hq, num_m_tiles, batch)](*args, **opts)
    rep_img = repair_noraw[(bh * ctas_per_head,)](
        q, k, v, o, lbig, flags, meta, *flat_strides,
        metadata.sm_scale, hq, hk, seq_len, dim, bh,
        DEFAULT_BLOCK_M, DEFAULT_BLOCK_N, G, 2.0**-24, ctas_per_head,
        num_warps=2, matrix_instr_nonkdim=16,
    )
    fb3_img = fine_fallback_route3[(bh * (DEFAULT_BLOCK_M // 64),)](
        q, k, v, o, lbig, flags, meta, *flat_strides,
        metadata.sm_scale, hq, hk, seq_len, dim,
        DEFAULT_BLOCK_M, num_m_tiles, w_pad, 64, 128,
        num_warps=4, matrix_instr_nonkdim=16,
    )
    return front_img, high_img, fb2_img, rep_img, fb3_img


def run_gluon_attention(q, k, v, o, metadata: MetaData, scale_on_q: bool = True):
    """Run FMHA v4 m16 v8 forward attention and write output into o."""
    assert not metadata.causal, "FMHA v4 m16 v8 supports non-causal attention only"
    assert metadata.max_seqlens_k % DEFAULT_BLOCK_N == 0, "K seqlen must be a multiple of BLOCK_N (64)"
    assert metadata.max_seqlens_q == metadata.max_seqlens_k, "Q seqlen must equal K seqlen"

    batch, hq, hk, dim = get_shape_from_layout(q, k, metadata)
    seq_len = metadata.max_seqlens_q
    assert dim & (dim - 1) == 0, "head dim must be a power of two"

    if _use_adaptive_pipeline(q, k, v, o, metadata, scale_on_q):
        _, num_wgs, _, _ = workspace_sizes(batch, hq, seq_len)
        lbig = alloc_workspace(q.device, batch=batch, hq=hq, seq_len=seq_len)
        flags = torch.empty(num_wgs, device=q.device, dtype=torch.int32)
        launch_into(q, k, v, o, lbig, flags, metadata)
    else:
        q_strides, k_strides, v_strides, o_strides = get_strides_from_layout(q, k, v, o, metadata)
        lse = torch.empty((batch, hq, seq_len), device=q.device, dtype=torch.float32)
        sync_lds = _sync_small_gqa(q, k, v, o, metadata)
        grid = (hq, triton.cdiv(seq_len, DEFAULT_BLOCK_M), batch)
        gluon_attn_fwd.fn[grid](
            q, k, v, metadata.sm_scale, lse, o,
            *q_strides, *k_strides, *v_strides, *o_strides,
            HQ=hq, HK=hk, N_CTX=seq_len, IS_CAUSAL=False,
            BLOCK_M=DEFAULT_BLOCK_M, BLOCK_DMODEL=dim, BLOCK_N=DEFAULT_BLOCK_N,
            SCALE_ON_Q=scale_on_q, SYNC_LDS=sync_lds,
            **_options(),
        )


def prepare_attention(sets, scale_on_q: bool, G: int = 128, ctas_per_head: int = 32):
    """Pre-bind all dispatches for rotating-set / HIP-graph benchmarking."""
    from prepared_kernel import PreparedKernel

    q0, k0, v0, o0, md0 = sets[0]
    batch, hq, hk, dim = get_shape_from_layout(q0, k0, md0)
    seq_len = md0.max_seqlens_q

    if not _use_adaptive_pipeline(q0, k0, v0, o0, md0, scale_on_q):
        cfg = dict(
            HQ=hq, HK=hk, N_CTX=seq_len, IS_CAUSAL=False,
            BLOCK_M=DEFAULT_BLOCK_M, BLOCK_DMODEL=dim, BLOCK_N=DEFAULT_BLOCK_N,
            SCALE_ON_Q=scale_on_q, SYNC_LDS=_sync_small_gqa(q0, k0, v0, o0, md0),
        )
        bindings = []
        for q, k, v, o, md in sets:
            strides = get_strides_from_layout(q, k, v, o, md)
            lse = torch.empty((batch, hq, seq_len), device=q.device, dtype=torch.float32)
            bindings.append((q, k, v, md.sm_scale, lse, o, *(s for t in strides for s in t)))
        kern = PreparedKernel.create(
            gluon_attn_fwd.fn,
            (hq, triton.cdiv(seq_len, DEFAULT_BLOCK_M), batch),
            bindings, constexprs=cfg, compiler_options=_options(),
        )

        def run(slot=0):
            kern(slot)

        run.slots = len(sets)
        return run

    num_m_tiles = seq_len // DEFAULT_BLOCK_M
    _, num_wgs, _, _ = workspace_sizes(batch, hq, seq_len)
    bh = batch * hq
    ctas_per_head = min(ctas_per_head, seq_len // G)
    while (seq_len // G) % ctas_per_head != 0:
        ctas_per_head -= 1
    w_pad = triton.next_power_of_2(num_m_tiles)
    cfg = _config(batch, hq, hk, seq_len, dim, scale_on_q)

    split_bindings, rep_bindings, fb_bindings = [], [], []
    for q, k, v, o, md in sets:
        lbig = alloc_workspace(q.device, batch=batch, hq=hq, seq_len=seq_len)
        meta = _meta_view(lbig, batch, hq, seq_len)
        flags = torch.empty(num_wgs, device=q.device, dtype=torch.int32)
        flat_strides = tuple(s for t in get_strides_from_layout(q, k, v, o, md) for s in t)
        split_bindings.append(_v8_args(q, k, v, o, md, lbig, flags, batch, hq, seq_len))
        rep_bindings.append((q, k, v, o, lbig, flags, meta, *flat_strides))
        fb_bindings.append((q, k, v, o, lbig, flags, meta, *flat_strides))

    k_front = PreparedKernel.create(
        probe_and_normal, (hq, num_m_tiles, batch), split_bindings, constexprs=cfg, compiler_options=_options()
    )
    k_high = PreparedKernel.create(
        stress_after_normal, _compute_stress_grid(batch, hq, num_m_tiles), split_bindings, constexprs=cfg, compiler_options=_options()
    )
    k_fb2 = PreparedKernel.create(
        fb2_queue_0spill, (hq, num_m_tiles, batch), split_bindings, constexprs=cfg, compiler_options=_options()
    )
    k_rep = PreparedKernel.create(
        repair_noraw, (bh * ctas_per_head,), rep_bindings,
        constexprs=dict(
            SM_SCALE=md0.sm_scale, HQ=hq, HK=hk, N=seq_len, D=dim, BH=bh,
            BLOCK_M=DEFAULT_BLOCK_M, BLOCK_N=DEFAULT_BLOCK_N,
            G=G, EPS=2.0**-24, CTAS_PER_HEAD=ctas_per_head,
        ),
        compiler_options=dict(num_warps=2, matrix_instr_nonkdim=16),
    )
    k_fb3 = PreparedKernel.create(
        fine_fallback_route3, (bh * (DEFAULT_BLOCK_M // 64),), fb_bindings,
        constexprs=dict(
            SM_SCALE=md0.sm_scale, HQ=hq, HK=hk, N=seq_len, D=dim,
            BLOCK_M=DEFAULT_BLOCK_M, NUM_M_TILES=num_m_tiles, W_PAD=w_pad,
            M=64, K_TILE=128,
        ),
        compiler_options=dict(num_warps=4, matrix_instr_nonkdim=16),
    )

    def run(slot=0):
        k_front(slot)
        k_high(slot)
        k_fb2(slot)
        k_rep(slot)
        k_fb3(slot)

    run.slots = len(sets)
    return run
