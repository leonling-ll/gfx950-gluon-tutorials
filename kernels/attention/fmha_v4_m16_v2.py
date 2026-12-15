"""gfx950 FMHA v2 for issue #2275, with a sampled QK check before the v1 fast pass.

The workgroup computes a small tile of actual QK scores in log2 units.
A sampled score above 18.125 is sufficient to exceed the fixed-origin
denominator limit of 2**18. Such a group can start online softmax immediately.
With BF16, pre-scaled Q and complete query blocks, probe 16 queries by 16 keys
at 2048 <= S < 4096 and 64 queries by 32 keys at S >= 4096.
Otherwise the v1 fixed pass and its final denominator and finite-PV checks
run as usual. Both routes use the input dtype and 16x16 MFMA.

Use FA_MODULE=fmha_v4_m16_v2 with the fmha_v4 launcher, the v1 PV-tail
scheduler, and DISABLE_LLVM_OPT=disable-machine-sink.
"""

import os
import sys

# The out-of-tree LLIR scheduler ships as an LLVM pass plugin. Loaded via
# LLVM_PASS_PLUGIN_PATH, it resolves LLVM symbols (e.g. llvm::CallbackVH::anchor)
# from libtriton at dlopen time, which requires libtriton in the *global* symbol
# scope. CPython loads C-extensions RTLD_LOCAL by default, so the plugin dies with
# a bogus "undefined symbol" even though libtriton defines it -- and only on a
# *fresh* compile, so a warm ~/.triton/cache hides the breakage. Opt into
# RTLD_GLOBAL before the first `import triton`. ``bench.py`` does the same; doing
# it here too covers harnesses that import this module directly.
if os.environ.get("LLVM_PASS_PLUGIN_PATH"):
    sys.setdlopenflags(os.RTLD_NOW | os.RTLD_GLOBAL)
    if "triton" in sys.modules:
        # Too late for the flag above: libtriton is already loaded RTLD_LOCAL.
        # dlopen-ing a loaded object with RTLD_GLOBAL promotes its symbols into
        # the global scope, which is all the plugin needs.
        import ctypes

        try:
            ctypes.CDLL(
                os.path.join(os.path.dirname(sys.modules["triton"].__file__), "_C", "libtriton.so"),
                mode=ctypes.RTLD_GLOBAL,
            )
        except OSError:
            pass  # best effort; bench.py sets the flag early enough on its own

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
from triton.experimental.gluon.language.amd.cdna4 import buffer_load
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async
from triton.experimental.gluon.language.amd.cdna4 import mfma as mfma_cdna4

# ---------------------------------------------------------------------------
# The eight per-tile operations of the rotated 4-cluster loop.
#
# These are the names README.md uses; each of the four warp_pipeline clusters below
# holds two of them:
#
#   dot_qk (DOT1) -- Q * K^T MFMA -> qk scores
#   dot_pv (DOT2) -- P * V   MFMA -> acc
#   VEC1   -- first half of score exp2; also updates the max on the online pass
#   VEC2   -- remaining score exp2, denominator update and PV operand cast
#   LRK    -- local-read  K  (LDS -> regs)
#   LRV    -- local-read  V  (LDS -> regs)
#   ACK    -- async-copy  K  (global -> LDS)
#   ACV    -- async-copy  V  (global -> LDS)
#
# ---------------------------------------------------------------------------

# Lazy-rescale threshold, in log2 (exp2) units. Skip the accumulator correction
# while a row's tile-max stays within this margin of its running max; exp2(8)=256
# of headroom is trivially safe for the fp32 accumulator. (Matches FlyDSL's 8.0.)
LAZY_RESCALE_THRESHOLD = tl.constexpr(8.0)


# The default path loads Q into registers before staging it in LDS.
Q_DIRECT_TO_LDS = tl.constexpr(os.environ.get("FA_Q_DIRECT_LDS", "0") == "1")


@gluon.jit
def sc_vec_max(qk, m_run, qk_scale: gl.constexpr, SCALE_ON_Q: gl.constexpr):
    if SCALE_ON_Q:
        m_ij = nan_propagating_max(qk, axis=1)
    else:
        m_ij = nan_propagating_max(qk, axis=1) * qk_scale
    m_cand = gl.maximum(m_run, m_ij, propagate_nan=tl.PropagateNan.ALL)
    # Per-row lazy gate: advance the max only where the jump exceeds the threshold;
    # otherwise keep the (stale) running max so the rescale is skipped. Deliberately
    # branchless -- gl.where keeps control flow uniform here, inside a dot cluster,
    # where a branch would be scheduled ahead of the first MFMA and stall the matrix
    # core. The branch that actually elides the acc multiply lives in rescale_lazy(),
    # in a mem cluster, where its cost lands against memory latency instead.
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
    if FIXED:
        m_new = gl.full_like(m_run, 0.)
        alpha = gl.full_like(m_run, 1.)
    else:
        m_new, alpha = sc_vec_max(qk, m_run, qk_scale, SCALE_ON_Q)
    score_0, score_1, score_2, score_3 = sc_vec1_exp(qk, m_new, qk_scale, SCALE_ON_Q)
    return m_new, score_0, score_1, score_2, score_3, alpha


@gluon.jit
def _split_halves(x):
    """Split a 2D tensor into its left/right column halves, FREE of any code.

    reshape/permute/split are pure layout re-interpretations; each half keeps the
    SAME distributed (MFMA) layout as ``x``, so the split is a plain partition of
    each lane's registers -- no data movement, no v_mov, no extra instruction.
    ``assert_trivial=True`` makes the compiler *prove* that at build time (it fails
    the compile if the conversion would need real work). Same idea as
    split_subtile() in the upstream mxfp_fa_gfx1250 Gluon example.
    """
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
def rescale_lazy(acc, l_i, alpha):
    """The deferred per-row correction, hoisted into the PRIOR mem stage.

    acc *= alpha and l_i *= alpha, skipped per wave when no row advanced, run in
    the mem2 stage -- paired with the LRK/ACV loads -- instead of sitting ahead of
    the DOT1 QK mfma. alpha was produced by VEC1 in THIS tile's DOT2; applying the
    correction here (before the NEXT tile's DOT2 accumulates) keeps acc in the
    advanced frame while overlapping the branch/control with LDS/global latency.

    PER-WAVE LAZY SKIP: ``gl.map_elementwise`` hands each thread's elements to a
    scalar function (``pack`` = elements per thread), whose ``if alpha != 1``
    becomes one branch per thread. The backend lowers it to ``s_and_saveexec`` +
    ``s_cbranch_execz``, so each wavefront independently skips the rescale when
    none of ITS rows advanced -- no cross-warp reduction. Rows that did not
    advance carry alpha == 1, so the multiply is exact wherever it does run.
    With BLOCK_M=256, BLOCK_DMODEL=128 and 8 warps a thread holds 64 accumulator
    elements (all in one row) and one row of l_i; see fmha_v4_map_elementwise.py.
    """
    alpha_b = gl.broadcast(alpha[:, None], acc)[0]
    (acc,) = gl.map_elementwise(rescale_acc_pack64, acc, alpha_b, pack=64)
    l_i = gl.map_elementwise(rescale_row, l_i, alpha)
    return acc, l_i


@gluon.jit
def local_row_sums(p, COMPACT_SUM: gl.constexpr = False):
    # Sum four columns per partial and defer the remaining 16-way sum to the epilogue.
    # When COMPACT_SUM is True, fold one more thread-local register axis (axis 3 of
    # [rows, 4, 2, 2]) so each lane holds 4 VGPRs instead of 8 with zero cross-lane shuffles.
    rows: gl.constexpr = p.shape[0]
    cols: gl.constexpr = p.shape[1]
    s = gl.sum(gl.reshape(p, [rows, cols // 16, 16]), axis=1)
    if COMPACT_SUM:
        return gl.reshape(gl.sum(gl.reshape(s, [rows, 4, 2, 2]), axis=3), [rows, 8])
    else:
        return s


@gluon.jit
def sc_vec2(l_i, score_0, score_1, score_2, score_3, m_new,
            p_dot_layout: gl.constexpr, out_dtype: gl.constexpr,
            qk_scale: gl.constexpr, SCALE_ON_Q: gl.constexpr, FIXED: gl.constexpr,
            COMPACT_SUM: gl.constexpr = False):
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


# ---------------------------------------------------------------------------
# Autotune configs
# ---------------------------------------------------------------------------


def get_gluon_cdna_autotune_configs():
    # Simplified tutorial baseline: the single most performant config for the
    # focus shape (D=128, non-causal). Full autotune space is in git history.
    #
    # llvm_fn_attrs amdgpu-agpr-alloc="0,0" forces 0 AGPRs, so the accumulators live in
    # VGPRs. Left to itself the backend parks them in AGPRs and moves them in and out with
    # v_accvgpr; in the 2x-unrolled loop those moves land on the critical path and cost
    # several percent of throughput. The tuple form is required -- as a string, "0,0" is
    # split on its comma.
    return [
        triton.Config(
            {
                "BLOCK_M": 256,
                "BLOCK_N": 64,
                "waves_per_eu": 2,
                "llvm_fn_attrs": (("amdgpu-agpr-alloc", "0,0"),),
            },
            num_warps=8,
        ),
    ]


GLUON_AUTOTUNE_KEYS = ["IS_CAUSAL", "N_CTX", "HQ", "HK"]


# ---------------------------------------------------------------------------
# Main Gluon kernel
# ---------------------------------------------------------------------------


@gluon.jit
def _wait_group(pending: gl.constexpr, sync_lds: gl.constexpr):
    cdna4_async.wait_group(pending)
    if sync_lds:
        gl.barrier()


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


@triton.autotune(
    configs=get_gluon_cdna_autotune_configs(),
    key=GLUON_AUTOTUNE_KEYS,
)
@gluon.jit
def gluon_attn_fwd(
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
    SCALE_ON_Q: gl.constexpr = True,
    SYNC_LDS: gl.constexpr = False,
):
    # The prologue reads three K tiles before entering the unrolled loop.
    gl.static_assert(N_CTX >= 3 * BLOCK_N, "the FMHA pipeline needs at least three K tiles")
    use_probe: gl.constexpr = (
        Q.dtype.element_ty == gl.bfloat16 and SCALE_ON_Q and N_CTX >= 2048 and N_CTX % BLOCK_M == 0
    )
    if use_probe:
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
        if N_CTX < 4096:
            # At shorter lengths the probe is a larger fraction of the dispatch.
            query_rows = query_start + ((2 * gl.arange(0, 16, layout=row_layout) + 1) * valid_query_rows) // 32
            key_rows = ((2 * gl.arange(0, 16, layout=row_layout) + 1) * N_CTX) // 32
        else:
            query_rows = query_start + gl.arange(0, 64, layout=row_layout) * (valid_query_rows - 1) // 63
            # Include both ends of the sequence and both ends of each selected K tile.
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
        scores = mfma_cdna4(q_operand, k_operand, gl.zeros([query_rows.shape[0], key_rows.shape[0]], gl.float32, layout=probe_layout))
        reject = gl.max(gl.max((scores > 18.125).to(gl.int32), axis=1), axis=0) != 0
        # A separate early return keeps the fixed pass and its original replay edge intact.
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


# ---------------------------------------------------------------------------
# Metadata / input helpers (adapted from flash_attention.py)
# ---------------------------------------------------------------------------


def run_gluon_attention(q, k, v, o, metadata: MetaData, scale_on_q: bool = True):
    """Run gluon_attn_fwd on the given inputs and write output into o.

    Simplified tutorial kernel: non-causal self-attention (Q and K share one N_CTX),
    The pipeline needs at least three complete K/V tiles (N_CTX >= 192, multiple
    of 64). The LDS layouts are tuned for head dimension 128.
    """
    assert not metadata.causal, "simplified FMHA v4 tutorial kernel supports non-causal only"
    assert metadata.max_seqlens_k % 64 == 0, "K seqlen must be a multiple of BLOCK_N (64)"
    assert (
        metadata.max_seqlens_q == metadata.max_seqlens_k
    ), "combined N_CTX requires Q seqlen == K seqlen"
    batch, nheads_q, nheads_k, head_size = get_shape_from_layout(q, k, metadata)
    assert head_size & (head_size - 1) == 0, "head dim must be a power of two"
    q_strides, k_strides, v_strides, o_strides = get_strides_from_layout(q, k, v, o, metadata)

    M = torch.empty((batch, nheads_q, metadata.max_seqlens_q), device=q.device, dtype=torch.float32)

    def grid(META):
        return (nheads_q, triton.cdiv(metadata.max_seqlens_q, META["BLOCK_M"]), batch)

    gluon_attn_fwd[grid](
        q,
        k,
        v,
        metadata.sm_scale,
        M,
        o,
        *q_strides,
        *k_strides,
        *v_strides,
        *o_strides,
        HQ=nheads_q,
        HK=nheads_k,
        N_CTX=metadata.max_seqlens_q,
        IS_CAUSAL=False,
        BLOCK_DMODEL=head_size,
        # Where qk_scale is applied: on Q before the loop (the default) or per
        # element inside VEC1.
        SCALE_ON_Q=scale_on_q,
    )
