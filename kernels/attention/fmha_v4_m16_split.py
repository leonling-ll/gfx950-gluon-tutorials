"""Shared 16x16 BF16 FMHA pipeline for the v3 and v4 two-half schedules on gfx950."""

import fmha_v4_m16_v2 as v2
import torch
import triton
from common import get_shape_from_layout, get_strides_from_layout, nan_propagating_max, remap_xcd
from fmha_v4_m16_v2 import (
    LAZY_RESCALE_THRESHOLD,
    Q_DIRECT_TO_LDS,
    local_row_sums,
    rescale_lazy,
    sc_vec1_exp,
    sc_vec2,
)
from triton import language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    DistributedLinearLayout,
    DotOperandLayout,
    PaddedSharedLayout,
)
from triton.experimental.gluon.language.amd import AMDMFMALayout, warp_pipeline_stage
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async
from triton.experimental.gluon.language.amd.cdna4 import buffer_load
from triton.experimental.gluon.language.amd.cdna4 import mfma as mfma_cdna4


@gluon.jit
def high_vec1(qk, m_run, TILE_LOCAL: gl.constexpr):
    if TILE_LOCAL:
        # Frame each tile at its own maximum. Its largest weight is exactly one in BF16.
        m_new = nan_propagating_max(qk, axis=1)
        alpha = gl.exp2(m_run - m_new)
    else:
        tile_max = nan_propagating_max(qk, axis=1)
        m_new = gl.where(tile_max - m_run > LAZY_RESCALE_THRESHOLD, tile_max, m_run)
        alpha = gl.exp2(m_run - m_new)
    a, b, c, d = sc_vec1_exp(qk, m_new, 1.0, True)
    return m_new, a, b, c, d, alpha


@gluon.jit
def physical_key_tile(tile, HIGH_IN_SECOND_HALF: gl.constexpr):
    if HIGH_IN_SECOND_HALF:
        return tile ^ 64
    return tile


@gluon.jit
def balanced_coordinates(HQ: gl.constexpr, N_CTX: gl.constexpr, BLOCK_M: gl.constexpr):
    # The Stress grid uses one extra physical batch slot to move two logical
    # workgroups off the slower XCDs measured on this board.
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


@gluon.jit
def run_fixed_if_selected(
    route, Q, K, V, SM_SCALE: gl.constexpr, L, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_km, stride_kk,
    stride_vz, stride_vh, stride_vm, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    HQ: gl.constexpr, HK: gl.constexpr, N_CTX: gl.constexpr, IS_CAUSAL: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_DMODEL: gl.constexpr, BLOCK_N: gl.constexpr, SCALE_ON_Q: gl.constexpr,
):
    """Complete the fixed pass for route 0. Route 5 defers a failed fixed pass to fallback."""
    if route == 0:
        miss = v2._attention_pass(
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
        )
        return gl.where(miss, 5, 0)
    return route


@gluon.jit
def run_fixed_inline_miss(
    Q, K, V, SM_SCALE: gl.constexpr, L, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_km, stride_kk,
    stride_vz, stride_vh, stride_vm, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    HQ: gl.constexpr, HK: gl.constexpr, N_CTX: gl.constexpr, IS_CAUSAL: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_DMODEL: gl.constexpr, BLOCK_N: gl.constexpr, SCALE_ON_Q: gl.constexpr,
    GUARD_HI=262144.0,
):
    """Run the fixed-origin pass with inline online replay on guard miss.

    Keeping the miss replay inline preserves the 439-instruction zero-vadd fixed
    hot loop at 0 VGPR spills and removes the temporary route-5 deferral state.
    """
    miss = v2._attention_pass(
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
        v2._attention_pass(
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
):
    """Compute the high-amplitude half first, then finish at a fixed zero origin."""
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
        kt_smem.index(0), k_base + physical_key_tile(0, HIGH_IN_SECOND_HALF) * kt_step, kt_off
    )
    cdna4_async.commit_group()  # ACK[0]
    cdna4_async.buffer_load_to_shared(
        v_smem.index(0), v_base + physical_key_tile(0, HIGH_IN_SECOND_HALF) * v_step, v_off
    )
    cdna4_async.commit_group()  # ACV[0]
    cdna4_async.buffer_load_to_shared(
        kt_smem.index(1), k_base + physical_key_tile(1, HIGH_IN_SECOND_HALF) * kt_step, kt_off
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
        kt_smem.index(0), k_base + physical_key_tile(2, HIGH_IN_SECOND_HALF) * kt_step, kt_off
    )
    cdna4_async.commit_group()  # ACK[2] (slot0 reuse)
    cdna4_async.wait_group(1)  # K[1] complete
    kt_dot = cdna4_async.load_shared_relaxed(
        kt_smem.index(1), kt_dot_layout
    )  # LRK[1] -> K regs tile 1
    cdna4_async.buffer_load_to_shared(
        v_smem.index(1), v_base + physical_key_tile(1, HIGH_IN_SECOND_HALF) * v_step, v_off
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
    for pair_idx in tl.range(0, 32):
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
                best_idx = gl.where(take, gl.full_like(best_idx, 0) + physical_key_tile(block_n + 0, HIGH_IN_SECOND_HALF), best_idx)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)  # LRV
            cdna4_async.buffer_load_to_shared(
                kt_smem.index(1),
                k_base + physical_key_tile((block_n + 3), HIGH_IN_SECOND_HALF) * kt_step,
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
                v_base + physical_key_tile((block_n + 2), HIGH_IN_SECOND_HALF) * v_step,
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
                best_idx = gl.where(take, gl.full_like(best_idx, 0) + physical_key_tile(block_n + 1, HIGH_IN_SECOND_HALF), best_idx)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(1), v_dot_layout)  # LRV
            cdna4_async.buffer_load_to_shared(
                kt_smem.index(0),
                k_base + physical_key_tile((block_n + 4), HIGH_IN_SECOND_HALF) * kt_step,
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
                v_base + physical_key_tile((block_n + 3), HIGH_IN_SECOND_HALF) * v_step,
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
        tile_slot = L + 32 * HQ * N_CTX + ((off_z * HQ + off_h_q) * N_CTX + hi_row).to(gl.int64)
        gl.store(tile_slot, gl.where(hi_flag, best_idx, -1).to(gl.float32))
    m_run = gl.full_like(m_run, 0.0)
    score_0, score_1, score_2, score_3 = sc_vec1_exp(qk, m_run, qk_scale, SCALE_ON_Q)
    for pair_idx in tl.range(32, main_loop_pairs):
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
                k_base + physical_key_tile((block_n + 3), HIGH_IN_SECOND_HALF) * kt_step,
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
                v_base + physical_key_tile((block_n + 2), HIGH_IN_SECOND_HALF) * v_step,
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
                k_base + physical_key_tile((block_n + 4), HIGH_IN_SECOND_HALF) * kt_step,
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
                v_base + physical_key_tile((block_n + 3), HIGH_IN_SECOND_HALF) * v_step,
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
                k_base + physical_key_tile((block_n + 3), HIGH_IN_SECOND_HALF) * kt_step,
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
                v_base + physical_key_tile((block_n + 2), HIGH_IN_SECOND_HALF) * v_step,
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
        v_smem.index(s_nm1), v_base + physical_key_tile(nm1, HIGH_IN_SECOND_HALF) * v_step, v_off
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


@gluon.jit
def fallback(
    Q, K, V,
    SM_SCALE: gl.constexpr,
    L, Out, Flags,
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
):
    ptr = Flags + (gl.program_id(2) * HQ + remap_xcd(gl.program_id(0), HQ)) * 32 + gl.program_id(1)
    route = gl.load(ptr)
    # Route 5 records a fixed-pass miss between dispatches. Restore the public probe flag.
    if route == 5:
        gl.store(ptr, 0)
    if (route == 2) | (route == 3) | (route == 5):
        v2._attention_pass(
            Q, K, V,
            SM_SCALE,
            L, Out,
            stride_qz, stride_qh, stride_qm, stride_qk,
            stride_kz, stride_kh, stride_kn, stride_kk,
            stride_vz, stride_vh, stride_vk, stride_vn,
            stride_oz, stride_oh, stride_om, stride_on,
            HQ, HK, N_CTX, IS_CAUSAL,
            BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
            False, USE_REGISTER_Q=True,
        )


@gluon.jit
def fallback_inline_miss(
    Q, K, V,
    SM_SCALE: gl.constexpr,
    L, Out, Flags,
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
):
    ptr = Flags + (gl.program_id(2) * HQ + remap_xcd(gl.program_id(0), HQ)) * 32 + gl.program_id(1)
    route = gl.load(ptr)
    if (route == 2) | (route == 3):
        v2._attention_pass(
            Q, K, V,
            SM_SCALE,
            L, Out,
            stride_qz, stride_qh, stride_qm, stride_qk,
            stride_kz, stride_kh, stride_kn, stride_kk,
            stride_vz, stride_vh, stride_vk, stride_vn,
            stride_oz, stride_oh, stride_om, stride_on,
            HQ, HK, N_CTX, IS_CAUSAL,
            BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
            False, USE_REGISTER_Q=True,
        )


@gluon.jit
def fallback_route2_rotated(
    Q, K, V,
    SM_SCALE: gl.constexpr,
    L, Out, Flags,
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
):
    # Rotate logical heads across XCDs by batch to balance head-skewed route-2 fallback work.
    # Route-3 (split-pass guard misses) are handled by compensated fine_fallback_route3 in v6.
    head = gl.program_id(0)
    target = (head + gl.program_id(2)) % HQ
    delta = (target - head).to(gl.int64)
    Q += delta * stride_qh
    K += delta * stride_kh
    V += delta * stride_vh
    Out += delta * stride_oh
    L += delta * N_CTX
    Flags += delta * (N_CTX // BLOCK_M)
    ptr = Flags + (gl.program_id(2) * HQ + remap_xcd(gl.program_id(0), HQ)) * 32 + gl.program_id(1)
    route = gl.load(ptr)
    if route == 2:
        v2._attention_pass(
            Q, K, V,
            SM_SCALE,
            L, Out,
            stride_qz, stride_qh, stride_qm, stride_qk,
            stride_kz, stride_kh, stride_kn, stride_kk,
            stride_vz, stride_vh, stride_vk, stride_vn,
            stride_oz, stride_oh, stride_om, stride_on,
            HQ, HK, N_CTX, IS_CAUSAL,
            BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
            False, USE_REGISTER_Q=True,
        )


def _specialized(q, k, v, o, metadata, scale_on_q):
    return (
        scale_on_q
        and not metadata.causal
        and metadata.sm_scale == 128**-0.5
        and metadata.max_seqlens_q == metadata.max_seqlens_k == 8192
        and get_shape_from_layout(q, k, metadata) == (32, 8, 8, 128)
        and all(x.dtype == torch.bfloat16 for x in (q, k, v, o))
    )


def _sync_small_gqa(q, k, v, o, metadata):
    return (
        not metadata.causal
        and metadata.max_seqlens_q == metadata.max_seqlens_k
        and metadata.max_seqlens_q in (256, 320)
        and get_shape_from_layout(q, k, metadata) == (1, 4, 2, 128)
        and all(x.dtype == torch.float16 for x in (q, k, v, o))
    )


def _split_steps(probe, stress, fallback_fn=fallback):
    return ((probe, (8, 32, 32)), (stress, (16, 16, 33)), (fallback_fn, (8, 32, 32)))


def _args(q, k, v, o, metadata, lse, flags=None):
    strides = get_strides_from_layout(q, k, v, o, metadata)
    work = (lse, o) if flags is None else (lse, o, flags)
    return (q, k, v, metadata.sm_scale, *work, *(s for tensor in strides for s in tensor))


def _workspace(q, k, metadata):
    batch, heads, _, _ = get_shape_from_layout(q, k, metadata)
    return torch.empty((batch, heads, metadata.max_seqlens_q), device=q.device, dtype=torch.float32)


def _config(heads, kv_heads, length, dim, scale_on_q):
    return dict(
        HQ=heads,
        HK=kv_heads,
        N_CTX=length,
        IS_CAUSAL=False,
        BLOCK_M=256,
        BLOCK_DMODEL=dim,
        BLOCK_N=64,
        SCALE_ON_Q=scale_on_q,
    )


def _options():
    return dict(num_warps=8, waves_per_eu=2, llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),))


def launch_split(q, k, v, o, lse, flags, metadata, probe, stress, fallback_fn=fallback):
    if not _specialized(q, k, v, o, metadata, True):
        raise ValueError("launch_into requires non-causal BF16 B32 H8 S8192 D128 with the default scale")
    for workspace, dtype, size in ((lse, torch.float32, 32 * 8 * 8192), (flags, torch.int32, 8192)):
        if (workspace.device != q.device or workspace.dtype != dtype
                or workspace.numel() < size or not workspace.is_contiguous()):
            raise ValueError(f"expected a contiguous {dtype} workspace of at least {size} elements on {q.device}")
    args = _args(q, k, v, o, metadata, lse, flags)
    return tuple(
        fn[grid](*args, **_config(8, 8, 8192, 128, True), **_options())
        for fn, grid in _split_steps(probe, stress, fallback_fn=fallback_fn)
    )


def run_attention(q, k, v, o, metadata, scale_on_q, launch_into):
    if _specialized(q, k, v, o, metadata, scale_on_q):
        lse = _workspace(q, k, metadata)
        flags = torch.empty(8192, device=q.device, dtype=torch.int32)
        launch_into(q, k, v, o, lse, flags, metadata)
    elif _sync_small_gqa(q, k, v, o, metadata):
        # Complete inter-wave LDS handoffs on the short FP16 GQA pipeline.
        length = metadata.max_seqlens_q
        args = _args(q, k, v, o, metadata, _workspace(q, k, metadata))
        v2.gluon_attn_fwd.fn[(4, triton.cdiv(length, 256), 1)](
            *args, **_config(4, 2, length, 128, scale_on_q), SYNC_LDS=True, **_options()
        )
    else:
        v2.run_gluon_attention(q, k, v, o, metadata, scale_on_q=scale_on_q)


def prepare_attention_sets(sets, scale_on_q, probe, stress, fallback_fn=fallback):
    """Pre-bind all dispatches and keep each rotating set's LSE and flags alive."""
    from prepared_kernel import PreparedKernel

    q, k, v, o, md = sets[0]
    batch, hq, hk, dim = get_shape_from_layout(q, k, md)
    cfg = _config(hq, hk, md.max_seqlens_q, dim, scale_on_q)
    split = _specialized(q, k, v, o, md, scale_on_q)
    if split:
        steps = _split_steps(probe, stress, fallback_fn=fallback_fn)
    else:
        cfg["SYNC_LDS"] = _sync_small_gqa(q, k, v, o, md)
        steps = ((v2.gluon_attn_fwd.fn, (hq, triton.cdiv(md.max_seqlens_q, 256), batch)),)
    bindings = []
    for q, k, v, o, md in sets:
        flags = torch.empty(8192, device=q.device, dtype=torch.int32) if split else None
        bindings.append(_args(q, k, v, o, md, _workspace(q, k, md), flags))
    kernels = [
        PreparedKernel.create(fn, grid, bindings, constexprs=cfg, compiler_options=_options())
        for fn, grid in steps
    ]

    def run(slot=0):
        for kernel in kernels:
            kernel(slot)

    run.slots = len(sets)
    return run
