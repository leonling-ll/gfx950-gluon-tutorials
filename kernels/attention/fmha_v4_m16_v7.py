"""Unified zero-spill compact-queue 16x16 attention (v7, zero-spill evolution of v6).

Combines five complementary improvements in a single entry with 0 VGPR spills
(0 B private memory) across all five dispatches:
1. Inline guard-miss replay in probe_and_normal (439-insn zero-vadd fixed hot
   loop at 0 VGPR spills).
2. Sampled V-magnitude gating (max|v| <= 1.0 enables wide fixed GUARD_HI = 2^100,
   flagging gated route-2 workgroups as route 6) to keep trained model inputs
   such as Qwen1.5-1.8B layers 0/1 on the fast fixed path with 0 bad rows.
3. Zero-spill split stress pass (COMPACT_LOW_SUM=True folds 4 thread-local
   partial sums into 4 VGPRs/lane, reducing stress_after_normal from 16 VGPR
   spills / 24 B private to 0 spills / 0 B) with line-1 scalar fast exit when
   no route-1/4 workgroups exist.
4. Zero-spill compact-queue route-2 online fallback (fb2_queue_0spill):
   probe_and_normal appends non-wide route-2 workgroups into a 32 KiB compact
   queue packed at the end of L; fb2_queue_0spill packs those workgroups densely
   across all 8 XCDs x 32 CUs at 0 spills (+5.6% on head-skewed Qwen layer 1)
   while exiting in one scalar compare when empty.
5. Fast stride-general residual PV repair (repair_noraw, G=128, num_warps=2,
   8,192 CTAs, line-1 fast exit) + 1,024-CTA compensated double-PV route-3
   fallback (fine_fallback_route3) that also self-resets the 64-word control
   header for HIP-graph safety.

Use FA_MODULE=fmha_v4_m16_v7 with the v2 compiler and LlirSchedPlugin_v16.
"""

import fmha_v4_m16_v2 as v2
import torch
import triton
import triton.language as tl
from common import get_shape_from_layout, get_strides_from_layout, remap_xcd
from fmha_v4_m16_split import (
    _args,
    _config,
    _options,
    _specialized,
    _sync_small_gqa,
    _workspace,
    balanced_coordinates,
    run_fixed_inline_miss,
    split_attention_pass,
)
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import DotOperandLayout
from triton.experimental.gluon.language.amd import AMDMFMALayout
from triton.experimental.gluon.language.amd.cdna4 import mfma as mfma_cdna4

NUM_ROWS = 32 * 8 * 8192  # 2,097,152
META_HEADER = 64  # control header int32s (0: has_stress, 1: fb2_cnt; self-reset by fb3 CTA 0)
META_INTS = META_HEADER + 8192  # 64-word header + 8,192-slot compact route-2 WG queue (32.25 KiB)
WORKSPACE_FLOATS = 2 * NUM_ROWS + META_INTS  # 16.03 MiB total (8 MiB LSE + 8 MiB tile_slot + 32.25 KiB meta)

META_HAS_STRESS = gl.constexpr(0)
META_FB2_CNT = gl.constexpr(1)
META_FB2_QUEUE = gl.constexpr(64)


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
    # Include both ends of the sequence and both ends of each selected K/V tile.
    sample = gl.arange(0, 32, layout=row_layout)
    sampled_tile = (sample // 4) * (N_CTX // BLOCK_N - 1) // 7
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
    wide = (route == 2) & v_small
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
    run_fixed_inline_miss(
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
):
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
):
    """Zero-loop, zero-spill compact-queue online fallback for route-2 workgroups."""
    cnt = gl.load(Meta + META_FB2_CNT)
    pid0 = gl.program_id(0)
    pid1 = gl.program_id(1)
    pid2 = gl.program_id(2)
    idx = (pid2 * 32 + pid1) * 8 + pid0  # pid0 fastest -> evenly packed across all 8 XCDs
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
    v2._attention_pass(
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
    HQ: tl.constexpr, N: tl.constexpr, D: tl.constexpr, BH: tl.constexpr,
    G: tl.constexpr, EPS: tl.constexpr, CTAS_PER_HEAD: tl.constexpr,
):
    """Residual PV repair reading BF16 O directly (only 8.00 MiB tile_slot workspace)."""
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
    HQ: tl.constexpr, N: tl.constexpr, D: tl.constexpr,
    M: tl.constexpr, K_TILE: tl.constexpr,
):
    """1024-CTA compensated double-PV fallback for route-3 misses + header reset."""
    pid = tl.program_id(0)
    # Reset the 64-word control header (idle after front/stress/fb2/repair finished).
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


def alloc_workspace(device):
    """Allocate contiguous 16.03 MiB L backing (8 MiB LSE + 8 MiB tile_slot + 32.25 KiB meta)."""
    buf = torch.empty(WORKSPACE_FLOATS, device=device, dtype=torch.float32)
    buf[2 * NUM_ROWS : 2 * NUM_ROWS + META_HEADER].zero_()
    return buf


def _meta_view(lbig):
    return lbig[2 * NUM_ROWS : 2 * NUM_ROWS + META_INTS].view(torch.int32)


def _v7_args(q, k, v, o, metadata, lbig, flags):
    strides = get_strides_from_layout(q, k, v, o, metadata)
    meta = _meta_view(lbig)
    return (q, k, v, metadata.sm_scale, lbig, o, flags, meta, *(s for tensor in strides for s in tensor))


def launch_into(q, k, v, o, lbig, flags, metadata, G: int = 128, ctas_per_head: int = 32):
    """Launch unified zero-spill compact-queue v7 forward + 8 MiB residual PV repair + compact-queue fallback.

    lbig must be contiguous FP32 with at least WORKSPACE_FLOATS elements (allocated via
    alloc_workspace); LSE is stored in lbig[:32*8*8192]. flags is 8,192 contiguous int32s.
    """
    if not _specialized(q, k, v, o, metadata, True):
        raise ValueError("launch_into requires non-causal BF16 B32 H8 S8192 D128 with the default scale")
    for workspace, dtype, size in ((lbig, torch.float32, WORKSPACE_FLOATS), (flags, torch.int32, 8192)):
        if (workspace.device != q.device or workspace.dtype != dtype
                or workspace.numel() < size or not workspace.is_contiguous()):
            raise ValueError(f"expected a contiguous {dtype} workspace of at least {size} elements on {q.device}")
    args = _v7_args(q, k, v, o, metadata, lbig, flags)
    meta = _meta_view(lbig)
    flat_strides = tuple(s for tensor in get_strides_from_layout(q, k, v, o, metadata) for s in tensor)
    opts = {**_config(8, 8, 8192, 128, True), **_options()}
    front_img = probe_and_normal[(8, 32, 32)](*args, **opts)
    high_img = stress_after_normal[(16, 16, 33)](*args, **opts)
    fb2_img = fb2_queue_0spill[(8, 32, 32)](*args, **opts)
    rep_img = repair_noraw[(256 * ctas_per_head,)](
        q, k, v, o, lbig, flags, meta, *flat_strides,
        8, 8192, 128, 256, G, 2.0**-24, ctas_per_head,
        num_warps=2, matrix_instr_nonkdim=16,
    )
    fb3_img = fine_fallback_route3[(1024,)](
        q, k, v, o, lbig, flags, meta, *flat_strides,
        8, 8192, 128, 64, 128,
        num_warps=4, matrix_instr_nonkdim=16,
    )
    return front_img, high_img, fb2_img, rep_img, fb3_img


def run_gluon_attention(q, k, v, o, metadata, scale_on_q: bool = True):
    """Write non-causal attention into o, following the fmha_v4 calling convention."""
    if _specialized(q, k, v, o, metadata, scale_on_q):
        lbig = alloc_workspace(q.device)
        flags = torch.empty(8192, device=q.device, dtype=torch.int32)
        launch_into(q, k, v, o, lbig, flags, metadata)
    elif _sync_small_gqa(q, k, v, o, metadata):
        length = metadata.max_seqlens_q
        args = _args(q, k, v, o, metadata, _workspace(q, k, metadata))
        v2.gluon_attn_fwd.fn[(4, triton.cdiv(length, 256), 1)](
            *args, **_config(4, 2, length, 128, scale_on_q), SYNC_LDS=True, **_options()
        )
    else:
        v2.run_gluon_attention(q, k, v, o, metadata, scale_on_q=scale_on_q)


def prepare_attention(sets, scale_on_q, G: int = 128, ctas_per_head: int = 32):
    """Pre-bind all 5 dispatches and keep each rotating set's 16.03 MiB L backing and flags alive."""
    from prepared_kernel import PreparedKernel

    q, k, v, o, md = sets[0]
    batch, hq, hk, dim = get_shape_from_layout(q, k, md)
    cfg = _config(hq, hk, md.max_seqlens_q, dim, scale_on_q)
    if not _specialized(q, k, v, o, md, scale_on_q):
        cfg["SYNC_LDS"] = _sync_small_gqa(q, k, v, o, md)
        bindings = [_args(q, k, v, o, md, _workspace(q, k, md)) for q, k, v, o, md in sets]
        kern = PreparedKernel.create(
            v2.gluon_attn_fwd.fn, (hq, triton.cdiv(md.max_seqlens_q, 256), batch),
            bindings, constexprs=cfg, compiler_options=_options(),
        )
        def run(slot=0):
            kern(slot)
        run.slots = len(sets)
        return run

    split_bindings, rep_bindings, fb_bindings = [], [], []
    for q, k, v, o, md in sets:
        lbig = alloc_workspace(q.device)
        meta = _meta_view(lbig)
        flags = torch.empty(8192, device=q.device, dtype=torch.int32)
        flat_strides = tuple(s for tensor in get_strides_from_layout(q, k, v, o, md) for s in tensor)
        split_bindings.append(_v7_args(q, k, v, o, md, lbig, flags))
        rep_bindings.append((q, k, v, o, lbig, flags, meta, *flat_strides))
        fb_bindings.append((q, k, v, o, lbig, flags, meta, *flat_strides))

    k_front = PreparedKernel.create(probe_and_normal, (8, 32, 32), split_bindings, constexprs=cfg, compiler_options=_options())
    k_high = PreparedKernel.create(stress_after_normal, (16, 16, 33), split_bindings, constexprs=cfg, compiler_options=_options())
    k_fb2 = PreparedKernel.create(fb2_queue_0spill, (8, 32, 32), split_bindings, constexprs=cfg, compiler_options=_options())
    k_rep = PreparedKernel.create(
        repair_noraw, (256 * ctas_per_head,), rep_bindings,
        constexprs=dict(HQ=8, N=8192, D=128, BH=256, G=G, EPS=2.0**-24, CTAS_PER_HEAD=ctas_per_head),
        compiler_options=dict(num_warps=2, matrix_instr_nonkdim=16),
    )
    k_fb3 = PreparedKernel.create(
        fine_fallback_route3, (1024,), fb_bindings,
        constexprs=dict(HQ=8, N=8192, D=128, M=64, K_TILE=128),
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
