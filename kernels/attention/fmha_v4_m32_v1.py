"""Unified zero-spill 32x32 MFMA Flash Attention forward kernel (v1).

Ports all applicable optimizations from the 16x16 v1->v7 investigation onto
32x32x16 BF16 MFMA (gfx950 / CDNA4), while keeping fmha_v4.py untouched:

1. Fixed-origin fast path with 1-VGPR zero-shuffle deferred row sum:
   In AMDMFMALayout(4, [32, 32, 16], transposed=True), reshaping [BLOCK_M, 64]
   to [BLOCK_M, 8, 2, 4] and summing pure-register axes (axis=1 then axis=2)
   keeps 1 VGPR/lane with 0 v_permlane32_swap, 0 v_pk_add_f32, 0 v_mov_b32,
   0 v_maximum3_f32, and 0 VGPR spills (+5.4% over base32 on S8192 Normal).
2. Preserves 32x32-optimal LDS padding (K pad 8, V pad 32) and mem-stage head
   pacing (2x s_nop 7 via LlirSchedPlugin_v16's MaxWindowCycles > 8 gate):
   ablation proved K pad 16 (-3.1%) and s_nop=0 (-0.3%) hurt 32x32, unlike 16x16.
3. Sampled QK + V-magnitude gating (max|v| <= 1.0 -> wide fixed GUARD_HI = 2^100)
   using pure 32x32x16 MFMA (256x32 probe), keeping Normal, Qwen1.5-1.8B L0, and
   ~76% of Qwen L1 on the fast fixed-origin path with 0 bad rows.
4. Zero-spill split high/low Stress pass (32x32 tile-local online on high half,
   32x32 fixed-origin 1-VGPR deferred sum on low half) + 8 MiB stride-general
   BF16-Out residual PV repair (repair_noraw) + compensated double-PV route-3
   fallback (fine_fallback_route3): eliminates all 20,978 Stress-42 working-Q
   bad rows of base32 while running faster than base32.
5. Zero-spill loop-free 32.25 KiB compact-queue route-2 fallback
   (fb2_queue_0spill) packing skewed outlier-head WGs evenly across all 8 XCDs,
   plus Line-1 scalar fast exit on d1/d2/d3 and single-dispatch short-S path
   for S2048/S4096.

Use FA_MODULE=fmha_v4_m32_v1 with LlirSchedPlugin_v16 and disable-machine-sink.
"""

import os
import sys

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
from triton.experimental.gluon.language.amd.cdna4 import mfma as mfma_cdna4

LAZY_RESCALE_THRESHOLD = tl.constexpr(8.0)

NUM_ROWS = 32 * 8 * 8192  # 2,097,152
META_HEADER = 64  # control header int32s (0: has_stress, 1: fb2_cnt; self-reset by fb3 CTA 0)
META_INTS = META_HEADER + 8192  # 64-word header + 8,192-slot compact route-2 WG queue (32.25 KiB)
WORKSPACE_FLOATS = 2 * NUM_ROWS + META_INTS  # 16.03 MiB total (8 MiB LSE + 8 MiB tile_slot + 32.25 KiB meta)

META_HAS_STRESS = gl.constexpr(0)
META_FB2_CNT = gl.constexpr(1)
META_FB2_QUEUE = gl.constexpr(64)


# ---------------------------------------------------------------------------
# Zero-cost register slicing, 1-VGPR deferred row sum, and 32x32 VEC helpers
# ---------------------------------------------------------------------------


@gluon.jit
def _split_halves(x):
    half: gl.constexpr = x.shape[1] // 2
    return amd_slice(x, [x.shape[0], half], [0, 0]), amd_slice(x, [x.shape[0], half], [0, half])


@gluon.jit
def _concat_halves(x, y):
    gl.static_assert(x.type.layout == y.type.layout)
    layout: gl.constexpr = x.type.layout
    shape: gl.constexpr = [x.shape[0], x.shape[1] + y.shape[1]]
    a = gl.join(x, y).permute(0, 2, 1).reshape(shape)
    return gl.convert_layout(a, layout, assert_trivial=True)


@gluon.jit
def m32_local_row_sum(p):
    """1-VGPR zero-shuffle thread-local row sum for 32x32x16 transposed MFMA.

    In AMDMFMALayout(4, [32, 32, 16], transposed=True, warps_per_cta=[8, 1]):
      cols bits [5,4,3] -> axis 1 (size 8, pure register)
      col  bit  [2]     -> axis 2 (size 2, lane-half bit tid>=32)
      cols bits [1,0]   -> axis 3 (size 4, pure register)
    Summing axis=1 first, then axis=2 leaves [BLOCK_M, 2] = 1 VGPR/lane with
    0 v_permlane32_swap, 0 v_pk_add_f32, and 0 v_mov_b32 inside the hot loop.
    """
    rows: gl.constexpr = p.shape[0]
    s1 = gl.sum(gl.reshape(p, [rows, 8, 2, 4]), axis=1)
    return gl.sum(s1, axis=2)


@gluon.jit
def rescale_lazy(acc, l_i, alpha):
    alpha_b = gl.broadcast(alpha[:, None], acc)[0]
    (acc,) = gl.map_elementwise(rescale_acc_pack64, acc, alpha_b, pack=64)
    l_i = gl.map_elementwise(rescale_row, l_i, alpha)
    return acc, l_i


@gluon.jit
def sc_vec1_online(qk, m_run, qk_scale: gl.constexpr, SCALE_ON_Q: gl.constexpr, TILE_LOCAL: gl.constexpr = False):
    """5:3 balanced VEC1 for 32x32 online softmax (lazy threshold=8.0 or tile-local)."""
    if TILE_LOCAL:
        if SCALE_ON_Q:
            m_new = nan_propagating_max(qk, axis=1)
        else:
            m_new = nan_propagating_max(qk, axis=1) * qk_scale
    else:
        if SCALE_ON_Q:
            m_ij = nan_propagating_max(qk, axis=1)
        else:
            m_ij = nan_propagating_max(qk, axis=1) * qk_scale
        m_cand = gl.maximum(m_run, m_ij, propagate_nan=tl.PropagateNan.ALL)
        m_new = gl.where(m_cand - m_run > LAZY_RESCALE_THRESHOLD, m_cand, m_run)
    qk_lo, qk_hi = _split_halves(qk)
    qk_a, qk_b = _split_halves(qk_lo)
    qk_c, qk_d = _split_halves(qk_hi)
    qk_0, qk_1 = _split_halves(qk_a)
    qk_2, qk_3 = _split_halves(qk_b)
    qk_4, qk_5 = _split_halves(qk_c)
    qk_6, qk_7 = _split_halves(qk_d)
    if SCALE_ON_Q:
        p_0 = gl.exp2(qk_0 - m_new[:, None])
        p_1 = gl.exp2(qk_1 - m_new[:, None])
        p_2 = gl.exp2(qk_2 - m_new[:, None])
        p_3 = gl.exp2(qk_3 - m_new[:, None])
        p_4 = gl.exp2(qk_4 - m_new[:, None])
    else:
        p_0 = gl.exp2(gl.fma(qk_0, qk_scale, -m_new[:, None]))
        p_1 = gl.exp2(gl.fma(qk_1, qk_scale, -m_new[:, None]))
        p_2 = gl.exp2(gl.fma(qk_2, qk_scale, -m_new[:, None]))
        p_3 = gl.exp2(gl.fma(qk_3, qk_scale, -m_new[:, None]))
        p_4 = gl.exp2(gl.fma(qk_4, qk_scale, -m_new[:, None]))
    p_0123 = _concat_halves(_concat_halves(p_0, p_1), _concat_halves(p_2, p_3))
    alpha = gl.exp2(m_run - m_new)
    return m_new, p_0123, p_4, qk_5, qk_6, qk_7, alpha


@gluon.jit
def sc_vec2_online(l_i, p_0123, p_4, qk_5, qk_6, qk_7, m_new,
                   p_dot_layout: gl.constexpr, out_dtype: gl.constexpr,
                   qk_scale: gl.constexpr, SCALE_ON_Q: gl.constexpr):
    """5:3 balanced VEC2 for 32x32 online softmax."""
    if SCALE_ON_Q:
        p_5 = gl.exp2(qk_5 - m_new[:, None])
        p_6 = gl.exp2(qk_6 - m_new[:, None])
        p_7 = gl.exp2(qk_7 - m_new[:, None])
    else:
        p_5 = gl.exp2(gl.fma(qk_5, qk_scale, -m_new[:, None]))
        p_6 = gl.exp2(gl.fma(qk_6, qk_scale, -m_new[:, None]))
        p_7 = gl.exp2(gl.fma(qk_7, qk_scale, -m_new[:, None]))
    p_4567 = _concat_halves(_concat_halves(p_4, p_5), _concat_halves(p_6, p_7))
    p = _concat_halves(p_0123, p_4567)
    l_ij = gl.sum(p, axis=1)
    p_dot = gl.convert_layout(p.to(out_dtype), p_dot_layout)
    l_i = l_i + l_ij
    return l_i, p_dot


@gluon.jit
def physical_key_tile(tile, HIGH_IN_SECOND_HALF: gl.constexpr):
    if HIGH_IN_SECOND_HALF:
        return tile ^ 64
    return tile


@gluon.jit
def balanced_coordinates(HQ: gl.constexpr, N_CTX: gl.constexpr, BLOCK_M: gl.constexpr):
    """Identical 8-XCD balanced Stress coordinate mapping as v7."""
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


# ---------------------------------------------------------------------------
# Core 32x32 Fixed-Origin & Online Attention Passes (0 VGPR spills)
# ---------------------------------------------------------------------------


@gluon.jit
def _m32_fixed_pass(
    q_dot, K, V, SM_SCALE: gl.constexpr, L, Out,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    HQ: gl.constexpr, HK: gl.constexpr, N_CTX: gl.constexpr,
    BLOCK_M: gl.constexpr, BLOCK_DMODEL: gl.constexpr, BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
    GUARD_HI=262144.0,
):
    """32x32 fixed-origin fast pass (m=0, 1-VGPR zero-shuffle deferred sum, reuses preloaded q_dot).
    Returns True if any row violates denominator/finiteness guard (triggers online replay).
    """
    num_warps: gl.constexpr = gl.num_warps()
    off_h_q = remap_xcd(gl.program_id(0), HQ)
    start_m = gl.program_id(1)
    off_z = gl.program_id(2)
    off_h_k = off_h_q * HK // HQ

    mma_layout: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[num_warps, 1]
    )
    kt_dot_layout: gl.constexpr = DotOperandLayout(operand_index=1, parent=mma_layout, k_width=8)
    p_dot_layout: gl.constexpr = DotOperandLayout(operand_index=0, parent=mma_layout, k_width=4)
    v_dot_layout: gl.constexpr = DotOperandLayout(operand_index=1, parent=mma_layout, k_width=4)

    blocked_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8], threads_per_warp=[4, 16], warps_per_cta=[num_warps, 1], order=[1, 0]
    )
    lse_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8], threads_per_warp=[16, 4], warps_per_cta=[num_warps, 1], order=[1, 0]
    )
    offs_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=blocked_layout)
    offs_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=blocked_layout)
    offs_m_lse_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=lse_layout)
    mma_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_layout)

    k_base = K + off_z * stride_kz + off_h_k * stride_kh
    v_base = V + off_z * stride_vz + off_h_k * stride_vh
    qk_scale: gl.constexpr = SM_SCALE * 1.44269504089

    acc = gl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=gl.float32, layout=mma_layout)
    n_blocks = (N_CTX + BLOCK_N - 1) // BLOCK_N

    kt_offset_bases: gl.constexpr = [
        [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0],
        [0, 16], [0, 32], [0, 1], [0, 2], [0, 4], [0, 8],
    ]
    v_offset_bases: gl.constexpr = [
        [0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64],
        [16, 0], [32, 0], [1, 0], [2, 0], [4, 0], [8, 0],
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
        interval_padding_pairs=[[512, 8]], offset_bases=kt_offset_bases, cga_layout=[], shape=[BLOCK_DMODEL, BLOCK_N]
    )
    v_async_smem_layout: gl.constexpr = PaddedSharedLayout(
        interval_padding_pairs=[[512, 32]], offset_bases=v_offset_bases, cga_layout=[], shape=[BLOCK_N, BLOCK_DMODEL]
    )

    BUF_DEPTH: gl.constexpr = 2
    kt_smem = gl.allocate_shared_memory(q_dot.dtype, [BUF_DEPTH, BLOCK_DMODEL, BLOCK_N], layout=kt_async_smem_layout)
    v_smem = gl.allocate_shared_memory(q_dot.dtype, [BUF_DEPTH, BLOCK_N, BLOCK_DMODEL], layout=v_async_smem_layout)

    NUM_BLOCKS: gl.constexpr = (N_CTX + BLOCK_N - 1) // BLOCK_N
    ODD_TAIL: gl.constexpr = (NUM_BLOCKS - 3) % 2 == 1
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
    kt_step = BLOCK_N * stride_kn
    v_step = BLOCK_N * stride_vk
    cdna4_async.wait_group(0)
    WAIT_LOOP: gl.constexpr = 2

    cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base, kt_off)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(v_smem.index(0), v_base, v_off)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(kt_smem.index(1), k_base + kt_step, kt_off)
    cdna4_async.commit_group()
    cdna4_async.wait_group(2)

    kt0 = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)
    qk = mfma_cdna4(q_dot, kt0, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
    p_carry = gl.exp2(qk) if SCALE_ON_Q else gl.exp2(qk * qk_scale)
    l_part = gl.zeros_like(m32_local_row_sum(p_carry))

    gl.barrier()
    cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base + 2 * kt_step, kt_off)
    cdna4_async.commit_group()
    cdna4_async.wait_group(1)
    kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(1), kt_dot_layout)
    cdna4_async.buffer_load_to_shared(v_smem.index(1), v_base + v_step, v_off)
    cdna4_async.commit_group()

    main_loop_pairs = (n_blocks - 3) // 2
    for pair_idx in tl.range(0, main_loop_pairs):
        block_n = pair_idx * 2
        with warp_pipeline_stage("dot1"):
            qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
            l_part = l_part + m32_local_row_sum(p_carry)
            p_dot = gl.convert_layout(p_carry.to(q_dot.dtype), p_dot_layout)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)
            cdna4_async.buffer_load_to_shared(kt_smem.index(1), k_base + (block_n + 3) * kt_step, kt_off)
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)
            p_carry = gl.exp2(qk) if SCALE_ON_Q else gl.exp2(qk * qk_scale)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)
            cdna4_async.buffer_load_to_shared(v_smem.index(0), v_base + (block_n + 2) * v_step, v_off)
            cdna4_async.commit_group()

        with warp_pipeline_stage("dot1"):
            qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
            l_part = l_part + m32_local_row_sum(p_carry)
            p_dot = gl.convert_layout(p_carry.to(q_dot.dtype), p_dot_layout)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(1), v_dot_layout)
            cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base + (block_n + 4) * kt_step, kt_off)
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)
            p_carry = gl.exp2(qk) if SCALE_ON_Q else gl.exp2(qk * qk_scale)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(1), kt_dot_layout)
            cdna4_async.buffer_load_to_shared(v_smem.index(1), v_base + (block_n + 3) * v_step, v_off)
            cdna4_async.commit_group()

    if ODD_TAIL:
        block_n = main_loop_pairs * 2
        with warp_pipeline_stage("dot1"):
            qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
            l_part = l_part + m32_local_row_sum(p_carry)
            p_dot = gl.convert_layout(p_carry.to(q_dot.dtype), p_dot_layout)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)
            cdna4_async.buffer_load_to_shared(kt_smem.index(1), k_base + (block_n + 3) * kt_step, kt_off)
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)
            p_carry = gl.exp2(qk) if SCALE_ON_Q else gl.exp2(qk * qk_scale)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)
            cdna4_async.buffer_load_to_shared(v_smem.index(0), v_base + (block_n + 2) * v_step, v_off)
            cdna4_async.commit_group()

    nm3 = n_blocks - 3
    nm2 = n_blocks - 2
    nm1 = n_blocks - 1
    s_nm3 = (nm3 % BUF_DEPTH).to(tl.int32)
    s_nm2 = (nm2 % BUF_DEPTH).to(tl.int32)
    s_nm1 = (nm1 % BUF_DEPTH).to(tl.int32)

    qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
    cdna4_async.wait_group(2)
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm3), v_dot_layout)
    l_part = l_part + m32_local_row_sum(p_carry)
    p_dot = gl.convert_layout(p_carry.to(q_dot.dtype), p_dot_layout)
    acc = mfma_cdna4(p_dot, v_dot, acc)
    p_carry = gl.exp2(qk) if SCALE_ON_Q else gl.exp2(qk * qk_scale)
    gl.barrier()
    cdna4_async.buffer_load_to_shared(v_smem.index(s_nm1), v_base + nm1 * v_step, v_off)
    cdna4_async.commit_group()
    cdna4_async.wait_group(2)
    kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(s_nm1), kt_dot_layout)

    qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
    cdna4_async.wait_group(1)
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm2), v_dot_layout)
    l_part = l_part + m32_local_row_sum(p_carry)
    p_dot = gl.convert_layout(p_carry.to(q_dot.dtype), p_dot_layout)
    acc = mfma_cdna4(p_dot, v_dot, acc)
    p_carry = gl.exp2(qk) if SCALE_ON_Q else gl.exp2(qk * qk_scale)

    cdna4_async.wait_group(0)
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm1), v_dot_layout)
    l_part = l_part + m32_local_row_sum(p_carry)
    p_dot = gl.convert_layout(p_carry.to(q_dot.dtype), p_dot_layout)
    acc = mfma_cdna4(p_dot, v_dot, acc)

    l_i = gl.convert_layout(gl.sum(l_part, axis=1), mma_m_layout)
    finite_acc = gl.min((gl.abs(acc) <= 3.4028234663852886e38).to(gl.int32), axis=1) != 0
    safe = (l_i >= 2.0**-10) & (l_i < GUARD_HI) & finite_acc
    miss = gl.min(safe.to(gl.int32), axis=0) == 0
    if not miss:
        acc = acc * (1.0 / l_i)[:, None]
        o_base = Out + off_z * stride_oz + off_h_q * stride_oh
        o_linear: gl.constexpr = gl.to_linear_layout(mma_layout, [BLOCK_M, BLOCK_DMODEL])
        o_rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, o_linear))
        o_cols = gl.arange(0, BLOCK_DMODEL, layout=gl.SliceLayout(0, o_linear))
        o_direct = o_base + o_rows[:, None] * stride_om + o_cols[None, :] * stride_on
        o_val = gl.convert_layout(acc.to(Out.dtype.element_ty), o_linear, assert_trivial=True)
        gl.store(o_direct, o_val, mask=o_rows[:, None] < N_CTX)
        lse_rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=mma_m_layout)
        lse = gl.log2(l_i) / 1.44269504089
        lse_base = L + (off_z * HQ + off_h_q) * N_CTX
        gl.store(lse_base + lse_rows, lse, mask=(N_CTX % BLOCK_M == 0) | (lse_rows < N_CTX))
    return miss


@gluon.jit
def _m32_online_pass(
    Q, K, V, SM_SCALE: gl.constexpr, L, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    HQ: gl.constexpr, HK: gl.constexpr, N_CTX: gl.constexpr,
    BLOCK_M: gl.constexpr, BLOCK_DMODEL: gl.constexpr, BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
):
    """Zero-spill 32x32 5:3-balanced lazy online softmax pass (same core as fmha_v4)."""
    num_warps: gl.constexpr = gl.num_warps()
    off_h_q = remap_xcd(gl.program_id(0), HQ)
    start_m = gl.program_id(1)
    off_z = gl.program_id(2)
    off_h_k = off_h_q * HK // HQ

    mma_layout: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[num_warps, 1]
    )
    q_dot_layout: gl.constexpr = DotOperandLayout(operand_index=0, parent=mma_layout, k_width=8)
    kt_dot_layout: gl.constexpr = DotOperandLayout(operand_index=1, parent=mma_layout, k_width=8)
    p_dot_layout: gl.constexpr = DotOperandLayout(operand_index=0, parent=mma_layout, k_width=4)
    v_dot_layout: gl.constexpr = DotOperandLayout(operand_index=1, parent=mma_layout, k_width=4)

    blocked_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8], threads_per_warp=[4, 16], warps_per_cta=[num_warps, 1], order=[1, 0]
    )
    lse_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8], threads_per_warp=[16, 4], warps_per_cta=[num_warps, 1], order=[1, 0]
    )
    offs_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=blocked_layout)
    offs_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=blocked_layout)
    offs_m_lse_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=lse_layout)
    mma_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_layout)

    offs_m = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=offs_m_layout)
    offs_d = gl.arange(0, BLOCK_DMODEL, layout=offs_d_layout)
    offs_m_lse = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=offs_m_lse_layout)

    q_base = Q + off_z * stride_qz + off_h_q * stride_qh
    k_base = K + off_z * stride_kz + off_h_k * stride_kh
    v_base = V + off_z * stride_vz + off_h_k * stride_vh
    qk_scale: gl.constexpr = SM_SCALE * 1.44269504089

    q_smem_layout: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=16, order=[1, 0])
    q_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_M, BLOCK_DMODEL], layout=q_smem_layout)
    q = gl.load(
        q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )
    if SCALE_ON_Q:
        q = (q.to(gl.float32) * qk_scale).to(Q.dtype.element_ty)
    q_smem.store(q)
    q_dot = q_smem.load(q_dot_layout)

    m_i = gl.full([BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_m_layout)
    l_i = gl.full([BLOCK_M], 1.0, dtype=gl.float32, layout=mma_m_layout)
    acc = gl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=gl.float32, layout=mma_layout)
    n_blocks = (N_CTX + BLOCK_N - 1) // BLOCK_N

    kt_offset_bases: gl.constexpr = [
        [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0],
        [0, 16], [0, 32], [0, 1], [0, 2], [0, 4], [0, 8],
    ]
    v_offset_bases: gl.constexpr = [
        [0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64],
        [16, 0], [32, 0], [1, 0], [2, 0], [4, 0], [8, 0],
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
        interval_padding_pairs=[[512, 8]], offset_bases=kt_offset_bases, cga_layout=[], shape=[BLOCK_DMODEL, BLOCK_N]
    )
    v_async_smem_layout: gl.constexpr = PaddedSharedLayout(
        interval_padding_pairs=[[512, 32]], offset_bases=v_offset_bases, cga_layout=[], shape=[BLOCK_N, BLOCK_DMODEL]
    )

    BUF_DEPTH: gl.constexpr = 2
    kt_smem = gl.allocate_shared_memory(q_dot.dtype, [BUF_DEPTH, BLOCK_DMODEL, BLOCK_N], layout=kt_async_smem_layout)
    v_smem = gl.allocate_shared_memory(q_dot.dtype, [BUF_DEPTH, BLOCK_N, BLOCK_DMODEL], layout=v_async_smem_layout)

    NUM_BLOCKS: gl.constexpr = (N_CTX + BLOCK_N - 1) // BLOCK_N
    ODD_TAIL: gl.constexpr = (NUM_BLOCKS - 3) % 2 == 1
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
    kt_step = BLOCK_N * stride_kn
    v_step = BLOCK_N * stride_vk
    cdna4_async.wait_group(0)
    WAIT_LOOP: gl.constexpr = 2

    cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base, kt_off)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(v_smem.index(0), v_base, v_off)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(kt_smem.index(1), k_base + kt_step, kt_off)
    cdna4_async.commit_group()
    cdna4_async.wait_group(2)

    kt0 = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)
    qk = mfma_cdna4(q_dot, kt0, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
    m_run, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, alpha_c = sc_vec1_online(qk, m_i, qk_scale, SCALE_ON_Q)

    gl.barrier()
    cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base + 2 * kt_step, kt_off)
    cdna4_async.commit_group()
    cdna4_async.wait_group(1)
    kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(1), kt_dot_layout)
    cdna4_async.buffer_load_to_shared(v_smem.index(1), v_base + v_step, v_off)
    cdna4_async.commit_group()

    acc, l_i = rescale_lazy(acc, l_i, alpha_c)
    main_loop_pairs = (n_blocks - 3) // 2
    for pair_idx in tl.range(0, main_loop_pairs):
        block_n = pair_idx * 2
        with warp_pipeline_stage("dot1"):
            qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
            l_i, p_dot = sc_vec2_online(l_i, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, m_run, p_dot_layout, q_dot.dtype, qk_scale, SCALE_ON_Q)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)
            cdna4_async.buffer_load_to_shared(kt_smem.index(1), k_base + (block_n + 3) * kt_step, kt_off)
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)
            m_run, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, alpha_c = sc_vec1_online(qk, m_run, qk_scale, SCALE_ON_Q)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)
            cdna4_async.buffer_load_to_shared(v_smem.index(0), v_base + (block_n + 2) * v_step, v_off)
            cdna4_async.commit_group()
            acc, l_i = rescale_lazy(acc, l_i, alpha_c)

        with warp_pipeline_stage("dot1"):
            qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
            l_i, p_dot = sc_vec2_online(l_i, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, m_run, p_dot_layout, q_dot.dtype, qk_scale, SCALE_ON_Q)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(1), v_dot_layout)
            cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base + (block_n + 4) * kt_step, kt_off)
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)
            m_run, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, alpha_c = sc_vec1_online(qk, m_run, qk_scale, SCALE_ON_Q)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(1), kt_dot_layout)
            cdna4_async.buffer_load_to_shared(v_smem.index(1), v_base + (block_n + 3) * v_step, v_off)
            cdna4_async.commit_group()
            acc, l_i = rescale_lazy(acc, l_i, alpha_c)

    if ODD_TAIL:
        block_n = main_loop_pairs * 2
        with warp_pipeline_stage("dot1"):
            qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
            l_i, p_dot = sc_vec2_online(l_i, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, m_run, p_dot_layout, q_dot.dtype, qk_scale, SCALE_ON_Q)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)
            cdna4_async.buffer_load_to_shared(kt_smem.index(1), k_base + (block_n + 3) * kt_step, kt_off)
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)
            m_run, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, alpha_c = sc_vec1_online(qk, m_run, qk_scale, SCALE_ON_Q)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)
            cdna4_async.buffer_load_to_shared(v_smem.index(0), v_base + (block_n + 2) * v_step, v_off)
            cdna4_async.commit_group()
            acc, l_i = rescale_lazy(acc, l_i, alpha_c)

    nm3 = n_blocks - 3
    nm2 = n_blocks - 2
    nm1 = n_blocks - 1
    s_nm3 = (nm3 % BUF_DEPTH).to(tl.int32)
    s_nm2 = (nm2 % BUF_DEPTH).to(tl.int32)
    s_nm1 = (nm1 % BUF_DEPTH).to(tl.int32)

    qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
    cdna4_async.wait_group(2)
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm3), v_dot_layout)
    l_i, p_dot = sc_vec2_online(l_i, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, m_run, p_dot_layout, q_dot.dtype, qk_scale, SCALE_ON_Q)
    acc = mfma_cdna4(p_dot, v_dot, acc)
    m_run, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, alpha_c = sc_vec1_online(qk, m_run, qk_scale, SCALE_ON_Q)
    acc, l_i = rescale_lazy(acc, l_i, alpha_c)
    gl.barrier()
    cdna4_async.buffer_load_to_shared(v_smem.index(s_nm1), v_base + nm1 * v_step, v_off)
    cdna4_async.commit_group()
    cdna4_async.wait_group(2)
    kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(s_nm1), kt_dot_layout)

    qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
    cdna4_async.wait_group(1)
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm2), v_dot_layout)
    l_i, p_dot = sc_vec2_online(l_i, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, m_run, p_dot_layout, q_dot.dtype, qk_scale, SCALE_ON_Q)
    acc = mfma_cdna4(p_dot, v_dot, acc)
    m_run, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, alpha_c = sc_vec1_online(qk, m_run, qk_scale, SCALE_ON_Q)
    acc, l_i = rescale_lazy(acc, l_i, alpha_c)

    cdna4_async.wait_group(0)
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm1), v_dot_layout)
    l_i, p_dot = sc_vec2_online(l_i, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, m_run, p_dot_layout, q_dot.dtype, qk_scale, SCALE_ON_Q)
    acc = mfma_cdna4(p_dot, v_dot, acc)

    acc = acc * (1.0 / l_i)[:, None]
    o_base = Out + off_z * stride_oz + off_h_q * stride_oh
    o_linear: gl.constexpr = gl.to_linear_layout(mma_layout, [BLOCK_M, BLOCK_DMODEL])
    o_rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, o_linear))
    o_cols = gl.arange(0, BLOCK_DMODEL, layout=gl.SliceLayout(0, o_linear))
    o_direct = o_base + o_rows[:, None] * stride_om + o_cols[None, :] * stride_on
    o_val = gl.convert_layout(acc.to(Out.dtype.element_ty), o_linear, assert_trivial=True)
    gl.store(o_direct, o_val, mask=o_rows[:, None] < N_CTX)
    lse_rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=mma_m_layout)
    lse = m_run / 1.44269504089 + gl.log2(l_i) / 1.44269504089
    lse_base = L + (off_z * HQ + off_h_q) * N_CTX
    gl.store(lse_base + lse_rows, lse, mask=(N_CTX % BLOCK_M == 0) | (lse_rows < N_CTX))


@gluon.jit
def _m32_split_attention_pass(
    Q, K, V, SM_SCALE: gl.constexpr, L, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    HQ: gl.constexpr, HK: gl.constexpr, N_CTX: gl.constexpr,
    BLOCK_M: gl.constexpr, BLOCK_DMODEL: gl.constexpr, BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr, HIGH_IN_SECOND_HALF: gl.constexpr,
):
    """Zero-spill 32x32 split high/low pass:
    - High half (tiles 0..63 logical): 32x32 tile-local online softmax + peak-tile tracking.
    - Low half (tiles 64..127 logical): 32x32 fixed-origin fast pass (1-VGPR zero-shuffle sum).
    Returns True if any row fails guard (escalates WG to route-3 compensated fallback).
    """
    num_warps: gl.constexpr = gl.num_warps()
    off_h_q, start_m, off_z, _ = balanced_coordinates(HQ, N_CTX, BLOCK_M)
    off_h_k = off_h_q * HK // HQ

    mma_layout: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[num_warps, 1]
    )
    q_dot_layout: gl.constexpr = DotOperandLayout(operand_index=0, parent=mma_layout, k_width=8)
    kt_dot_layout: gl.constexpr = DotOperandLayout(operand_index=1, parent=mma_layout, k_width=8)
    p_dot_layout: gl.constexpr = DotOperandLayout(operand_index=0, parent=mma_layout, k_width=4)
    v_dot_layout: gl.constexpr = DotOperandLayout(operand_index=1, parent=mma_layout, k_width=4)

    blocked_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8], threads_per_warp=[4, 16], warps_per_cta=[num_warps, 1], order=[1, 0]
    )
    lse_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8], threads_per_warp=[16, 4], warps_per_cta=[num_warps, 1], order=[1, 0]
    )
    offs_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=blocked_layout)
    offs_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=blocked_layout)
    offs_m_lse_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=lse_layout)
    mma_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_layout)

    offs_m = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=offs_m_layout)
    offs_d = gl.arange(0, BLOCK_DMODEL, layout=offs_d_layout)
    offs_m_lse = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=offs_m_lse_layout)

    q_base = Q + off_z * stride_qz + off_h_q * stride_qh
    k_base = K + off_z * stride_kz + off_h_k * stride_kh
    v_base = V + off_z * stride_vz + off_h_k * stride_vh
    qk_scale: gl.constexpr = SM_SCALE * 1.44269504089

    q_smem_layout: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=16, order=[1, 0])
    q_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_M, BLOCK_DMODEL], layout=q_smem_layout)
    q = gl.load(
        q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )
    if SCALE_ON_Q:
        q = (q.to(gl.float32) * qk_scale).to(Q.dtype.element_ty)
    q_smem.store(q)
    q_dot = q_smem.load(q_dot_layout)

    m_i = gl.full([BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_m_layout)
    l_i = gl.full([BLOCK_M], 1.0, dtype=gl.float32, layout=mma_m_layout)
    acc = gl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=gl.float32, layout=mma_layout)
    n_blocks = (N_CTX + BLOCK_N - 1) // BLOCK_N

    kt_offset_bases: gl.constexpr = [
        [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0],
        [0, 16], [0, 32], [0, 1], [0, 2], [0, 4], [0, 8],
    ]
    v_offset_bases: gl.constexpr = [
        [0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64],
        [16, 0], [32, 0], [1, 0], [2, 0], [4, 0], [8, 0],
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
        interval_padding_pairs=[[512, 8]], offset_bases=kt_offset_bases, cga_layout=[], shape=[BLOCK_DMODEL, BLOCK_N]
    )
    v_async_smem_layout: gl.constexpr = PaddedSharedLayout(
        interval_padding_pairs=[[512, 32]], offset_bases=v_offset_bases, cga_layout=[], shape=[BLOCK_N, BLOCK_DMODEL]
    )

    BUF_DEPTH: gl.constexpr = 2
    kt_smem = gl.allocate_shared_memory(q_dot.dtype, [BUF_DEPTH, BLOCK_DMODEL, BLOCK_N], layout=kt_async_smem_layout)
    v_smem = gl.allocate_shared_memory(q_dot.dtype, [BUF_DEPTH, BLOCK_N, BLOCK_DMODEL], layout=v_async_smem_layout)

    NUM_BLOCKS: gl.constexpr = (N_CTX + BLOCK_N - 1) // BLOCK_N
    ODD_TAIL: gl.constexpr = (NUM_BLOCKS - 3) % 2 == 1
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
    kt_step = BLOCK_N * stride_kn
    v_step = BLOCK_N * stride_vk
    cdna4_async.wait_group(0)
    WAIT_LOOP: gl.constexpr = 2

    cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base + physical_key_tile(0, HIGH_IN_SECOND_HALF) * kt_step, kt_off)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(v_smem.index(0), v_base + physical_key_tile(0, HIGH_IN_SECOND_HALF) * v_step, v_off)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(kt_smem.index(1), k_base + physical_key_tile(1, HIGH_IN_SECOND_HALF) * kt_step, kt_off)
    cdna4_async.commit_group()
    cdna4_async.wait_group(2)

    kt0 = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)
    qk = mfma_cdna4(q_dot, kt0, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
    m_run, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, alpha_c = sc_vec1_online(qk, m_i, qk_scale, SCALE_ON_Q, False)

    gl.barrier()
    cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base + physical_key_tile(2, HIGH_IN_SECOND_HALF) * kt_step, kt_off)
    cdna4_async.commit_group()
    cdna4_async.wait_group(1)
    kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(1), kt_dot_layout)
    cdna4_async.buffer_load_to_shared(v_smem.index(1), v_base + physical_key_tile(1, HIGH_IN_SECOND_HALF) * v_step, v_off)
    cdna4_async.commit_group()

    acc, l_i = rescale_lazy(acc, l_i, alpha_c)
    best_val = gl.full_like(l_i, 0.0)
    best_idx = gl.full_like(l_i, 0).to(gl.int32)

    # High-amplitude half: 32 pairs = 64 tiles (tile-local framing + peak-tile tracking)
    for pair_idx in tl.range(0, 32):
        block_n = pair_idx * 2
        with warp_pipeline_stage("dot1"):
            qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
            l_prev = l_i
            l_i, p_dot = sc_vec2_online(l_i, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, m_run, p_dot_layout, q_dot.dtype, qk_scale, SCALE_ON_Q)
            cand = (l_i - l_prev) - 1.0
            take = cand > best_val
            best_val = gl.where(take, cand, best_val)
            best_idx = gl.where(take, gl.full_like(best_idx, 0) + physical_key_tile(block_n, HIGH_IN_SECOND_HALF), best_idx)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)
            cdna4_async.buffer_load_to_shared(kt_smem.index(1), k_base + physical_key_tile(block_n + 3, HIGH_IN_SECOND_HALF) * kt_step, kt_off)
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)
            m_run, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, alpha_c = sc_vec1_online(qk, m_run, qk_scale, SCALE_ON_Q, True)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)
            cdna4_async.buffer_load_to_shared(v_smem.index(0), v_base + physical_key_tile(block_n + 2, HIGH_IN_SECOND_HALF) * v_step, v_off)
            cdna4_async.commit_group()
            acc, l_i = rescale_lazy(acc, l_i, alpha_c)
            best_val = best_val * alpha_c

        with warp_pipeline_stage("dot1"):
            qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
            l_prev = l_i
            l_i, p_dot = sc_vec2_online(l_i, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, m_run, p_dot_layout, q_dot.dtype, qk_scale, SCALE_ON_Q)
            cand = (l_i - l_prev) - 1.0
            take = cand > best_val
            best_val = gl.where(take, cand, best_val)
            best_idx = gl.where(take, gl.full_like(best_idx, 0) + physical_key_tile(block_n + 1, HIGH_IN_SECOND_HALF), best_idx)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(1), v_dot_layout)
            cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base + physical_key_tile(block_n + 4, HIGH_IN_SECOND_HALF) * kt_step, kt_off)
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)
            m_run, p_c_0123, p_c_4, qk_c_5, qk_c_6, qk_c_7, alpha_c = sc_vec1_online(qk, m_run, qk_scale, SCALE_ON_Q, True)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(1), kt_dot_layout)
            cdna4_async.buffer_load_to_shared(v_smem.index(1), v_base + physical_key_tile(block_n + 3, HIGH_IN_SECOND_HALF) * v_step, v_off)
            cdna4_async.commit_group()
            acc, l_i = rescale_lazy(acc, l_i, alpha_c)
            best_val = best_val * alpha_c

    # Rebase high-half accumulator & denominator to zero origin for the fast low half.
    high_sum = l_i
    scale_to_zero = gl.exp2(m_run)
    high_sum = high_sum * scale_to_zero
    acc = acc * scale_to_zero[:, None]
    hi_flag = best_val * scale_to_zero > 0.15 * high_sum
    hi_row = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=mma_m_layout)
    tile_slot = L + 32 * HQ * N_CTX + ((off_z * HQ + off_h_q) * N_CTX + hi_row).to(gl.int64)
    gl.store(tile_slot, gl.where(hi_flag, best_idx, -1).to(gl.float32))

    # Transition from high-half qk to fixed-origin low half (0-shuffle 1-VGPR low_sum).
    p_carry = gl.exp2(qk) if SCALE_ON_Q else gl.exp2(qk * qk_scale)
    low_sum = gl.zeros_like(m32_local_row_sum(p_carry))

    main_loop_pairs = (n_blocks - 3) // 2
    for pair_idx in tl.range(32, main_loop_pairs):
        block_n = pair_idx * 2
        with warp_pipeline_stage("dot1"):
            qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
            low_sum = low_sum + m32_local_row_sum(p_carry)
            p_dot = gl.convert_layout(p_carry.to(q_dot.dtype), p_dot_layout)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)
            cdna4_async.buffer_load_to_shared(kt_smem.index(1), k_base + physical_key_tile(block_n + 3, HIGH_IN_SECOND_HALF) * kt_step, kt_off)
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)
            p_carry = gl.exp2(qk) if SCALE_ON_Q else gl.exp2(qk * qk_scale)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)
            cdna4_async.buffer_load_to_shared(v_smem.index(0), v_base + physical_key_tile(block_n + 2, HIGH_IN_SECOND_HALF) * v_step, v_off)
            cdna4_async.commit_group()

        with warp_pipeline_stage("dot1"):
            qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
            low_sum = low_sum + m32_local_row_sum(p_carry)
            p_dot = gl.convert_layout(p_carry.to(q_dot.dtype), p_dot_layout)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(1), v_dot_layout)
            cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base + physical_key_tile(block_n + 4, HIGH_IN_SECOND_HALF) * kt_step, kt_off)
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)
            p_carry = gl.exp2(qk) if SCALE_ON_Q else gl.exp2(qk * qk_scale)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(1), kt_dot_layout)
            cdna4_async.buffer_load_to_shared(v_smem.index(1), v_base + physical_key_tile(block_n + 3, HIGH_IN_SECOND_HALF) * v_step, v_off)
            cdna4_async.commit_group()

    if ODD_TAIL:
        block_n = main_loop_pairs * 2
        with warp_pipeline_stage("dot1"):
            qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
            low_sum = low_sum + m32_local_row_sum(p_carry)
            p_dot = gl.convert_layout(p_carry.to(q_dot.dtype), p_dot_layout)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem1"):
            v_dot = cdna4_async.load_shared_relaxed(v_smem.index(0), v_dot_layout)
            cdna4_async.buffer_load_to_shared(kt_smem.index(1), k_base + physical_key_tile(block_n + 3, HIGH_IN_SECOND_HALF) * kt_step, kt_off)
            cdna4_async.commit_group()
        with warp_pipeline_stage("dot2"):
            acc = mfma_cdna4(p_dot, v_dot, acc)
            p_carry = gl.exp2(qk) if SCALE_ON_Q else gl.exp2(qk * qk_scale)
        cdna4_async.wait_group(WAIT_LOOP - 1)
        with warp_pipeline_stage("mem2"):
            kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)
            cdna4_async.buffer_load_to_shared(v_smem.index(0), v_base + physical_key_tile(block_n + 2, HIGH_IN_SECOND_HALF) * v_step, v_off)
            cdna4_async.commit_group()

    nm3 = n_blocks - 3
    nm2 = n_blocks - 2
    nm1 = n_blocks - 1
    s_nm3 = (nm3 % BUF_DEPTH).to(tl.int32)
    s_nm2 = (nm2 % BUF_DEPTH).to(tl.int32)
    s_nm1 = (nm1 % BUF_DEPTH).to(tl.int32)

    qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
    cdna4_async.wait_group(2)
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm3), v_dot_layout)
    low_sum = low_sum + m32_local_row_sum(p_carry)
    p_dot = gl.convert_layout(p_carry.to(q_dot.dtype), p_dot_layout)
    acc = mfma_cdna4(p_dot, v_dot, acc)
    p_carry = gl.exp2(qk) if SCALE_ON_Q else gl.exp2(qk * qk_scale)
    gl.barrier()
    cdna4_async.buffer_load_to_shared(v_smem.index(s_nm1), v_base + physical_key_tile(nm1, HIGH_IN_SECOND_HALF) * v_step, v_off)
    cdna4_async.commit_group()
    cdna4_async.wait_group(2)
    kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(s_nm1), kt_dot_layout)

    qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], dtype=gl.float32, layout=mma_layout))
    cdna4_async.wait_group(1)
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm2), v_dot_layout)
    low_sum = low_sum + m32_local_row_sum(p_carry)
    p_dot = gl.convert_layout(p_carry.to(q_dot.dtype), p_dot_layout)
    acc = mfma_cdna4(p_dot, v_dot, acc)
    p_carry = gl.exp2(qk) if SCALE_ON_Q else gl.exp2(qk * qk_scale)

    cdna4_async.wait_group(0)
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(s_nm1), v_dot_layout)
    low_sum = low_sum + m32_local_row_sum(p_carry)
    p_dot = gl.convert_layout(p_carry.to(q_dot.dtype), p_dot_layout)
    acc = mfma_cdna4(p_dot, v_dot, acc)

    low_mass = gl.convert_layout(gl.sum(low_sum, axis=1), mma_m_layout)
    l_i = high_sum + low_mass
    finite_acc = gl.min((gl.abs(acc) <= 3.4028234663852886e38).to(gl.int32), axis=1) != 0
    safe = (l_i >= 2.0**-10) & (l_i < 2.0**64) & (low_mass <= l_i / 256.0) & finite_acc
    replay = gl.min(safe.to(gl.int32), axis=0) == 0
    if not replay:
        acc = acc * (1.0 / l_i)[:, None]
        o_base = Out + off_z * stride_oz + off_h_q * stride_oh
        o_linear: gl.constexpr = gl.to_linear_layout(mma_layout, [BLOCK_M, BLOCK_DMODEL])
        o_rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, o_linear))
        o_cols = gl.arange(0, BLOCK_DMODEL, layout=gl.SliceLayout(0, o_linear))
        o_direct = o_base + o_rows[:, None] * stride_om + o_cols[None, :] * stride_on
        o_val = gl.convert_layout(acc.to(Out.dtype.element_ty), o_linear, assert_trivial=True)
        gl.store(o_direct, o_val, mask=o_rows[:, None] < N_CTX)
        lse_rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=mma_m_layout)
        lse = gl.log2(l_i) / 1.44269504089
        lse_base = L + (off_z * HQ + off_h_q) * N_CTX
        gl.store(lse_base + lse_rows, lse, mask=(N_CTX % BLOCK_M == 0) | (lse_rows < N_CTX))
    return replay


# ---------------------------------------------------------------------------
# Unified S8192 5-Dispatch Entrypoints + Short-S Single-Dispatch Entrypoint
# ---------------------------------------------------------------------------


@gluon.jit
def probe_and_normal(
    Q, K, V, SM_SCALE: gl.constexpr, L, Out, Flags, Meta,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_km, stride_kk,
    stride_vz, stride_vh, stride_vm, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    HQ: gl.constexpr, HK: gl.constexpr, N_CTX: gl.constexpr, IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr, BLOCK_DMODEL: gl.constexpr, BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
):
    """d0: Pure 32x32 MFMA probe (256x32 QK + V-gate) + fixed-origin fast pass + inline miss."""
    head = gl.program_id(0)
    target = (head + gl.program_id(2)) % HQ
    delta = (target - head).to(gl.int64)
    Q += delta * stride_qh
    K += delta * stride_kh
    V += delta * stride_vh
    Out += delta * stride_oh
    L += delta * N_CTX
    Flags += delta * (N_CTX // BLOCK_M)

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
    # Load and scale Q ONCE into q_dot (shared by 32x32 probe and _m32_fixed_pass!).
    q_smem_layout: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=16, order=[1, 0])
    q_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_M, BLOCK_DMODEL], layout=q_smem_layout)
    q_rows_full = query_start + gl.arange(0, BLOCK_M, layout=row_layout)
    q_tile = gl.load(
        q_base + q_rows_full[:, None] * stride_qm + head_dims[None, :] * stride_qk,
        mask=q_rows_full[:, None] < N_CTX,
        other=0.0,
    )
    q_tile = (q_tile.to(gl.float32) * log2_scale).to(Q.dtype.element_ty)
    q_smem.store(q_tile)
    probe_layout: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[warp_count, 1]
    )
    q_dot_layout: gl.constexpr = DotOperandLayout(operand_index=0, parent=probe_layout, k_width=8)
    q_dot = q_smem.load(q_dot_layout)

    sample = gl.arange(0, 32, layout=row_layout)
    sampled_tile = (sample // 4) * (N_CTX // BLOCK_N - 1) // 7
    in_tile = (sample % 4) * (BLOCK_N - 1) // 3
    key_rows = sampled_tile * BLOCK_N + in_tile

    k_sample = gl.load(k_base + key_rows[:, None] * stride_km + head_dims[None, :] * stride_kk)
    v_sample = gl.load(v_base + key_rows[:, None] * stride_vm + head_dims[None, :] * stride_vk)
    v_small = gl.max(gl.max(gl.abs(v_sample.to(gl.float32)), axis=1), axis=0) <= 1.0

    k_operand = gl.convert_layout(gl.permute(k_sample, (1, 0)), DotOperandLayout(1, probe_layout, k_width=8))
    scores_all = mfma_cdna4(
        q_dot, k_operand,
        gl.zeros([BLOCK_M, 32], gl.float32, layout=probe_layout),
    )
    scores = scores_all

    reject = gl.max(gl.max((scores > 18.125).to(gl.int32), axis=1), axis=0) != 0
    if reject:
        hot = gl.max((scores > 18.125).to(gl.int32), axis=0)
        ix = gl.convert_layout(key_rows // BLOCK_N, hot.type.layout)
        first = gl.min(gl.where(hot != 0, ix, 128), axis=0)
        last = gl.max(gl.where(hot != 0, ix, -1), axis=0)
        route = gl.where(first >= 64, 1, gl.where(last < 64, 4, 2))
        by_tile = gl.max(gl.reshape(hot, (8, 4)), axis=1)
        spread = gl.sum((by_tile != 0).to(gl.int32), axis=0) >= 2
        route = gl.where(spread, route, 2)
    else:
        energy = gl.sum(gl.sum(scores * scores, axis=1), axis=0)
        route = gl.where(energy > 5.0 * BLOCK_M * 32, 2, 0)

    wide = (route != 0) & v_small
    wg_log_h = (query_head + gl.program_id(2)) % HQ
    gl.store(
        Flags + (gl.program_id(2) * HQ + query_head) * 32 + gl.program_id(1),
        gl.where(wide, 6, route),
    )
    if (route != 0) & ~wide:
        if (route == 1) | (route == 4):
            gl.store(Meta + META_HAS_STRESS, 1)
        else:
            slot = gl.atomic_add(Meta + META_FB2_CNT, 1)
            gl.store(
                Meta + META_FB2_QUEUE + slot,
                (gl.program_id(2) * HQ + wg_log_h) * 32 + gl.program_id(1),
            )
        return

    miss = _m32_fixed_pass(
        q_dot, K, V, SM_SCALE, L, Out,
        stride_kz, stride_kh, stride_km, stride_kk,
        stride_vz, stride_vh, stride_vm, stride_vk,
        stride_oz, stride_oh, stride_om, stride_ok,
        HQ, HK, N_CTX, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
        GUARD_HI=gl.where(v_small, 1.2676506002282294e+30, 262144.0),
    )
    if miss:
        slot = gl.atomic_add(Meta + META_FB2_CNT, 1)
        gl.store(
            Meta + META_FB2_QUEUE + slot,
            (gl.program_id(2) * HQ + wg_log_h) * 32 + gl.program_id(1),
        )


@gluon.jit
def stress_after_normal(
    Q, K, V, SM_SCALE: gl.constexpr, L, Out, Flags, Meta,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_km, stride_kk,
    stride_vz, stride_vh, stride_vm, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    HQ: gl.constexpr, HK: gl.constexpr, N_CTX: gl.constexpr, IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr, BLOCK_DMODEL: gl.constexpr, BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
):
    """d1: Line-1 scalar fast exit + zero-spill 32x32 split high/low Stress pass."""
    if gl.load(Meta + META_HAS_STRESS) == 0:
        return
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
        replay = _m32_split_attention_pass(
            Q, K, V, SM_SCALE, L, Out,
            stride_qz, stride_qh, stride_qm, stride_qk,
            stride_kz, stride_kh, stride_km, stride_kk,
            stride_vz, stride_vh, stride_vm, stride_vk,
            stride_oz, stride_oh, stride_om, stride_ok,
            HQ, HK, N_CTX, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
            HIGH_IN_SECOND_HALF=True,
        )
        gl.store(flag, gl.where(replay, 3, 1))
    elif route == 4:
        replay = _m32_split_attention_pass(
            Q, K, V, SM_SCALE, L, Out,
            stride_qz, stride_qh, stride_qm, stride_qk,
            stride_kz, stride_kh, stride_km, stride_kk,
            stride_vz, stride_vh, stride_vm, stride_vk,
            stride_oz, stride_oh, stride_om, stride_ok,
            HQ, HK, N_CTX, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
            HIGH_IN_SECOND_HALF=False,
        )
        gl.store(flag, gl.where(replay, 3, 4))


@gluon.jit
def fb2_queue_0spill(
    Q, K, V, SM_SCALE: gl.constexpr, L, Out, Flags, Meta,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_km, stride_kk,
    stride_vz, stride_vh, stride_vm, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    HQ: gl.constexpr, HK: gl.constexpr, N_CTX: gl.constexpr, IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr, BLOCK_DMODEL: gl.constexpr, BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
):
    """d2: Zero-loop, zero-spill compact-queue 32x32 online fallback for route-2 WGs."""
    cnt = gl.load(Meta + META_FB2_CNT)
    if cnt == 0:
        return
    pid0 = gl.program_id(0)
    pid1 = gl.program_id(1)
    pid2 = gl.program_id(2)
    idx = (pid2 * 32 + pid1) * 8 + pid0
    if idx >= cnt:
        return
    cur_h = remap_xcd(pid0, HQ)
    wg_id = gl.load(Meta + META_FB2_QUEUE + idx)
    tile = wg_id % 32
    bh = wg_id // 32
    head = bh % HQ
    batch = bh // HQ
    dz = (batch - pid2).to(gl.int64)
    dh = (head - cur_h).to(gl.int64)
    dm = ((tile - pid1) * BLOCK_M).to(gl.int64)
    _m32_online_pass(
        Q + dz * stride_qz + dh * stride_qh + dm * stride_qm,
        K + dz * stride_kz + dh * stride_kh,
        V + dz * stride_vz + dh * stride_vh,
        SM_SCALE,
        L + (dz * HQ + dh) * N_CTX + dm,
        Out + dz * stride_oz + dh * stride_oh + dm * stride_om,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_km, stride_kk,
        stride_vz, stride_vh, stride_vm, stride_vk,
        stride_oz, stride_oh, stride_om, stride_ok,
        HQ, HK, N_CTX, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
    )


@triton.jit
def repair_noraw(
    Q, K, V, O, L, Flags, Meta,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_km, stride_kk,
    stride_vz, stride_vh, stride_vm, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    HQ: tl.constexpr, N: tl.constexpr, D: tl.constexpr, BH: tl.constexpr,
    G: tl.constexpr, EPS: tl.constexpr, CTAS_PER_HEAD: tl.constexpr,
):
    """d3: Stride-general BF16-Out residual PV repair using 32x32 MFMA."""
    if tl.load(Meta + META_HAS_STRESS) == 0:
        return
    pid = tl.program_id(0)
    head = (pid // (CTAS_PER_HEAD * 8)) * 8 + (pid % 8)
    sub = (pid // 8) % CTAS_PER_HEAD
    groups_per_cta: tl.constexpr = (N // G) // CTAS_PER_HEAD
    base_g = sub * groups_per_cta
    batch = (head // HQ).to(tl.int64)
    hq = (head % HQ).to(tl.int64)
    q_head = Q + batch * stride_qz + hq * stride_qh
    k_head = K + batch * stride_kz + hq * stride_kh
    v_head = V + batch * stride_vz + hq * stride_vh
    o_head = O + batch * stride_oz + hq * stride_oh
    d = tl.arange(0, D)
    ki = tl.arange(0, 64)
    for gi in range(groups_per_cta):
        start = (base_g + gi) * G
        fl = tl.load(Flags + head * (N // 256) + start // 256)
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
                q = (q.to(tl.float32) * (1.4426950408889634 / 11.313708498984761)).to(tl.bfloat16)
                lse2 = tl.load(L + row) * 1.4426950408889634
                kv_rows = (b * 64 + ki[:, None]).to(tl.int64)
                kval = tl.load(k_head + kv_rows * stride_km + d[None, :] * stride_kk)
                many = tl.broadcast_to(q[None, :], (32, D))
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
    HQ: tl.constexpr, N: tl.constexpr, D: tl.constexpr,
    M: tl.constexpr, K_TILE: tl.constexpr,
):
    """d4: 1024-CTA compensated double-PV 32x32 fallback for route-3 + header self-reset."""
    pid = tl.program_id(0)
    if pid == 0:
        offs = tl.arange(0, 64)
        tl.store(Meta + offs, tl.zeros((64,), dtype=tl.int32))
    head = pid // 4
    sub = pid % 4
    wgs = tl.arange(0, 32)
    fl = tl.load(Flags + head * 32 + wgs)
    is_fb = fl == 3
    if tl.max(is_fb.to(tl.int32), axis=0) == 0:
        return
    dims = tl.arange(0, D)
    cols = tl.arange(0, K_TILE)
    batch = (head // HQ).to(tl.int64)
    hq = (head % HQ).to(tl.int64)
    q_head = Q + batch * stride_qz + hq * stride_qh
    k_head = K + batch * stride_kz + hq * stride_kh
    v_head = V + batch * stride_vz + hq * stride_vh
    o_head = O + batch * stride_oz + hq * stride_oh
    pending = is_fb
    m_tile = tl.max(tl.where(pending, wgs, -1), axis=0)
    while m_tile >= 0:
        start = m_tile * 256 + sub * M
        rows = start + tl.arange(0, M)
        q = tl.load(q_head + rows[:, None].to(tl.int64) * stride_qm + dims[None, :] * stride_qk)
        q = (q.to(tl.float32) * (1.4426950408889634 / 11.313708498984761)).to(tl.bfloat16)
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


@gluon.jit
def m32_short_front(
    Q, K, V, SM_SCALE: gl.constexpr, L, Out, Meta,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    HQ: gl.constexpr, HK: gl.constexpr, N_CTX: gl.constexpr, IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr, BLOCK_DMODEL: gl.constexpr, BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr = True,
):
    """Zero-spill short-S (S2048/S4096) front pass: 32x32 probe + fixed-origin fast pass.
    Any rejected or guard-missed WG is appended to Meta[64..] for m32_short_fb (0 spills).
    """
    pid0 = gl.program_id(0)
    pid1 = gl.program_id(1)
    pid2 = gl.program_id(2)
    off_h_q = remap_xcd(pid0, HQ)
    off_h_k = off_h_q * HK // HQ
    q_base = Q + pid2 * stride_qz + off_h_q * stride_qh
    k_base = K + pid2 * stride_kz + off_h_k * stride_kh
    v_base = V + pid2 * stride_vz + off_h_k * stride_vh
    warp_count: gl.constexpr = gl.num_warps()
    log2_scale: gl.constexpr = SM_SCALE * 1.44269504089
    load_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [warp_count, 1], [1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, load_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, load_layout)
    head_dims = gl.arange(0, BLOCK_DMODEL, layout=col_layout)
    q_smem_layout: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=16, order=[1, 0])
    q_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_M, BLOCK_DMODEL], layout=q_smem_layout)
    query_rows = pid1 * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_layout)
    q_tile = gl.load(
        q_base + query_rows[:, None] * stride_qm + head_dims[None, :] * stride_qk,
        mask=query_rows[:, None] < N_CTX,
        other=0.0,
    )
    q_tile = (q_tile.to(gl.float32) * log2_scale).to(Q.dtype.element_ty)
    q_smem.store(q_tile)
    probe_layout: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[warp_count, 1]
    )
    q_dot = q_smem.load(DotOperandLayout(operand_index=0, parent=probe_layout, k_width=8))
    sample = gl.arange(0, 32, layout=row_layout)
    key_rows = sample * (N_CTX - 1) // 31
    k_sample = gl.load(k_base + key_rows[:, None] * stride_kn + head_dims[None, :] * stride_kk)
    v_sample = gl.load(v_base + key_rows[:, None] * stride_vk + head_dims[None, :] * stride_vn)
    v_small = gl.max(gl.max(gl.abs(v_sample.to(gl.float32)), axis=1), axis=0) <= 1.0
    scores = mfma_cdna4(
        q_dot,
        gl.convert_layout(gl.permute(k_sample, (1, 0)), DotOperandLayout(1, probe_layout, k_width=8)),
        gl.zeros([BLOCK_M, 32], gl.float32, layout=probe_layout),
    )
    reject = gl.max(gl.max((scores > 18.125).to(gl.int32), axis=1), axis=0) != 0
    num_m: gl.constexpr = N_CTX // BLOCK_M
    wg_id = (pid2 * HQ + off_h_q) * num_m + pid1
    if reject:
        slot = gl.atomic_add(Meta + META_FB2_CNT, 1)
        gl.store(Meta + META_FB2_QUEUE + slot, wg_id)
        return
    miss = _m32_fixed_pass(
        q_dot, K, V, SM_SCALE, L, Out,
        stride_kz, stride_kh, stride_kn, stride_kk,
        stride_vz, stride_vh, stride_vk, stride_vn,
        stride_oz, stride_oh, stride_om, stride_on,
        HQ, HK, N_CTX, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
        GUARD_HI=gl.where(v_small, 1.2676506002282294e+30, 262144.0),
    )
    if miss:
        slot = gl.atomic_add(Meta + META_FB2_CNT, 1)
        gl.store(Meta + META_FB2_QUEUE + slot, wg_id)


@gluon.jit
def m32_short_fb(
    Q, K, V, SM_SCALE: gl.constexpr, L, Out, Meta,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    HQ: gl.constexpr, HK: gl.constexpr, N_CTX: gl.constexpr, IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr, BLOCK_DMODEL: gl.constexpr, BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr = True,
):
    """Zero-spill compact-queue 32x32 online fallback for short-S + Line-1 fast exit."""
    cnt = gl.load(Meta + META_FB2_CNT)
    if cnt == 0:
        return
    pid0 = gl.program_id(0)
    pid1 = gl.program_id(1)
    pid2 = gl.program_id(2)
    num_m: gl.constexpr = N_CTX // BLOCK_M
    idx = (pid2 * num_m + pid1) * HQ + pid0
    if idx >= cnt:
        return
    cur_h = remap_xcd(pid0, HQ)
    wg_id = gl.load(Meta + META_FB2_QUEUE + idx)
    tile = wg_id % num_m
    bh = wg_id // num_m
    head = bh % HQ
    batch = bh // HQ
    dz = (batch - pid2).to(gl.int64)
    dh = (head - cur_h).to(gl.int64)
    dm = ((tile - pid1) * BLOCK_M).to(gl.int64)
    _m32_online_pass(
        Q + dz * stride_qz + dh * stride_qh + dm * stride_qm,
        K + dz * stride_kz + dh * stride_kh,
        V + dz * stride_vz + dh * stride_vh,
        SM_SCALE,
        L + (dz * HQ + dh) * N_CTX + dm,
        Out + dz * stride_oz + dh * stride_oh + dm * stride_om,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_kn, stride_kk,
        stride_vz, stride_vh, stride_vk, stride_vn,
        stride_oz, stride_oh, stride_om, stride_on,
        HQ, HK, N_CTX, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
    )


@triton.jit
def _reset_meta_hdr(Meta):
    offs = tl.arange(0, 64)
    tl.store(Meta + offs, tl.zeros((64,), dtype=tl.int32))


@gluon.jit
def m32_online_standalone(
    Q, K, V, SM_SCALE: gl.constexpr, L, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    HQ: gl.constexpr, HK: gl.constexpr, N_CTX: gl.constexpr, IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr, BLOCK_DMODEL: gl.constexpr, BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr = True,
):
    """Zero-spill 32x32 online fallback for ultra-short or non-BF16 shapes."""
    _m32_online_pass(
        Q, K, V, SM_SCALE, L, Out,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_kn, stride_kk,
        stride_vz, stride_vh, stride_vk, stride_vn,
        stride_oz, stride_oh, stride_om, stride_on,
        HQ, HK, N_CTX, BLOCK_M, BLOCK_DMODEL, BLOCK_N, SCALE_ON_Q,
    )


# ---------------------------------------------------------------------------
# Host launchers & PreparedKernel integration (API-compatible with v7)
# ---------------------------------------------------------------------------


def _specialized(q, k, v, o, metadata, scale_on_q):
    return (
        scale_on_q
        and not metadata.causal
        and metadata.sm_scale == 128**-0.5
        and metadata.max_seqlens_q == metadata.max_seqlens_k == 8192
        and get_shape_from_layout(q, k, metadata) == (32, 8, 8, 128)
        and all(x.dtype == torch.bfloat16 for x in (q, k, v, o))
    )


def _config(heads, kv_heads, length, dim, scale_on_q):
    return dict(
        HQ=heads, HK=kv_heads, N_CTX=length, IS_CAUSAL=False,
        BLOCK_M=256, BLOCK_DMODEL=dim, BLOCK_N=64, SCALE_ON_Q=scale_on_q,
    )


def _options():
    return dict(num_warps=8, waves_per_eu=2, llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),))


def alloc_workspace(device):
    """Allocate contiguous 16.03 MiB L backing (8 MiB LSE + 8 MiB tile_slot + 32.25 KiB meta)."""
    buf = torch.empty(WORKSPACE_FLOATS, device=device, dtype=torch.float32)
    buf[2 * NUM_ROWS : 2 * NUM_ROWS + META_HEADER].zero_()
    return buf


def alloc_short_workspace(batch, nheads_q, seq, device):
    """Allocate LSE + compact-queue meta buffer for short-S (S2048/S4096) HIP-graph-safe runs."""
    num_wgs = batch * nheads_q * triton.cdiv(seq, 256)
    l_buf = torch.empty((batch, nheads_q, seq), device=device, dtype=torch.float32)
    meta = torch.zeros(META_HEADER + num_wgs, device=device, dtype=torch.int32)
    return l_buf, meta


def _meta_view(lbig):
    return lbig[2 * NUM_ROWS : 2 * NUM_ROWS + META_INTS].view(torch.int32)


def _v1_args(q, k, v, o, metadata, lbig, flags):
    strides = get_strides_from_layout(q, k, v, o, metadata)
    meta = _meta_view(lbig)
    return (q, k, v, metadata.sm_scale, lbig, o, flags, meta, *(s for tensor in strides for s in tensor))


def launch_into(q, k, v, o, lbig, flags, metadata, G: int = 128, ctas_per_head: int = 32):
    """Launch unified zero-spill 32x32 v1 forward (S8192) into caller-provided workspace."""
    if not _specialized(q, k, v, o, metadata, True):
        raise ValueError("launch_into requires non-causal BF16 B32 H8 S8192 D128 with the default scale")
    for workspace, dtype, size in ((lbig, torch.float32, WORKSPACE_FLOATS), (flags, torch.int32, 8192)):
        if (workspace.device != q.device or workspace.dtype != dtype
                or workspace.numel() < size or not workspace.is_contiguous()):
            raise ValueError(f"expected a contiguous {dtype} workspace of at least {size} elements on {q.device}")
    args = _v1_args(q, k, v, o, metadata, lbig, flags)
    meta = _meta_view(lbig)
    flat_strides = tuple(s for tensor in get_strides_from_layout(q, k, v, o, metadata) for s in tensor)
    opts = {**_config(8, 8, 8192, 128, True), **_options()}
    front_img = probe_and_normal[(8, 32, 32)](*args, **opts)
    high_img = stress_after_normal[(16, 16, 33)](*args, **opts)
    fb2_img = fb2_queue_0spill[(8, 32, 32)](*args, **opts)
    rep_img = repair_noraw[(256 * ctas_per_head,)](
        q, k, v, o, lbig, flags, meta, *flat_strides,
        8, 8192, 128, 256, G, 2.0**-24, ctas_per_head,
        num_warps=2, matrix_instr_nonkdim=32,
    )
    fb3_img = fine_fallback_route3[(1024,)](
        q, k, v, o, lbig, flags, meta, *flat_strides,
        8, 8192, 128, 64, 128,
        num_warps=4, matrix_instr_nonkdim=32,
    )
    return front_img, high_img, fb2_img, rep_img, fb3_img


def launch_short_into(q, k, v, o, l_buf, meta, metadata, scale_on_q: bool = True):
    """Launch zero-spill 2-dispatch short-S (S2048/S4096) 32x32 v1 forward into caller workspace."""
    batch, nheads_q, nheads_k, head_size = get_shape_from_layout(q, k, metadata)
    seq = metadata.max_seqlens_q
    flat_strides = tuple(s for tensor in get_strides_from_layout(q, k, v, o, metadata) for s in tensor)
    grid = (nheads_q, triton.cdiv(seq, 256), batch)
    opts = {**_config(nheads_q, nheads_k, seq, head_size, scale_on_q), **_options()}
    d0 = m32_short_front[grid](q, k, v, metadata.sm_scale, l_buf, o, meta, *flat_strides, **opts)
    d1 = m32_short_fb[grid](q, k, v, metadata.sm_scale, l_buf, o, meta, *flat_strides, **opts)
    _reset_meta_hdr[(1,)](meta)
    return d0, d1


def run_gluon_attention(q, k, v, o, metadata: MetaData, scale_on_q: bool = True):
    """Write non-causal attention into o, following the fmha_v4 calling convention."""
    assert not metadata.causal, "FMHA 32x32 v1 supports non-causal only"
    assert metadata.max_seqlens_k % 64 == 0, "K seqlen must be a multiple of BLOCK_N (64)"
    assert metadata.max_seqlens_q == metadata.max_seqlens_k, "combined N_CTX requires Q seqlen == K seqlen"
    if _specialized(q, k, v, o, metadata, scale_on_q):
        lbig = alloc_workspace(q.device)
        flags = torch.empty(8192, device=q.device, dtype=torch.int32)
        launch_into(q, k, v, o, lbig, flags, metadata)
        return
    batch, nheads_q, nheads_k, head_size = get_shape_from_layout(q, k, metadata)
    seq = metadata.max_seqlens_q
    # On 32x32, fixed-origin + 2-dispatch probe pays off for S >= 4096 (+2.7% on S4096),
    # while S <= 2048 favors single-dispatch zero-spill online (avoids probe/dispatch overhead).
    if scale_on_q and seq >= 4096 and seq % 256 == 0 and q.dtype == torch.bfloat16:
        l_buf, meta = alloc_short_workspace(batch, nheads_q, seq, q.device)
        return launch_short_into(q, k, v, o, l_buf, meta, metadata, scale_on_q=scale_on_q)
    strides = get_strides_from_layout(q, k, v, o, metadata)
    flat_strides = tuple(s for tensor in strides for s in tensor)
    M = torch.empty((batch, nheads_q, seq), device=q.device, dtype=torch.float32)
    return m32_online_standalone[(nheads_q, triton.cdiv(seq, 256), batch)](
        q, k, v, metadata.sm_scale, M, o, *flat_strides,
        **_config(nheads_q, nheads_k, seq, head_size, scale_on_q),
        **_options(),
    )
