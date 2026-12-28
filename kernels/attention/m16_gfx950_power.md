# 16×16 FMHA on gfx950 under a power cap

This note explains why a 16×16×32 MFMA flash-attention forward can beat the 32×32×16 kernel
`fmha_v4.py` (called **M32** below) on a power-capped MI350X / MI355X. It also documents the final
16×16 kernel, [`fmha_v4_m16_v10.py`](fmha_v4_m16_v10.py).

It is distilled from the AMD-Triton #2275 investigation (Nov–Dec 2026). The earlier 16×16 kernels
(`fmha_v4m16`, `m16_v1` … `m16_v9`, `m16_split`) are no longer in the tree; see
[§10](#10-history-of-the-16x16-kernels) for the commits that hold them.

**Contents**
1. [Summary](#1-summary)
2. [Power model and derivations](#2-power-model-and-derivations)
3. [The m16_v10 kernel](#3-the-m16_v10-kernel)
4. [Why m16_v10 wins](#4-why-m16_v10-wins)
5. [Measured performance](#5-measured-performance)
6. [Control experiment: the same design on 32×32 (m32_v3)](#6-control-experiment-the-same-design-on-32x32-m32_v3)
7. [Platform notes: what actually limits the clock](#7-platform-notes-what-actually-limits-the-clock)
8. [Pricing instructions, traffic and spills under the cap](#8-pricing-instructions-traffic-and-spills-under-the-cap)
9. [Selection rules and open questions](#9-selection-rules-and-open-questions)
10. [History of the 16×16 kernels](#10-history-of-the-16x16-kernels)

Hardware used throughout:

| Name | GPU | Cap | Fmax |
|---|---|---|---|
| bg-1w300 | MI355 OAM running MI350X firmware, 1 card | 1,000 W board | 2,200 MHz |
| gbt350 | MI350X, 8 cards (GPU 3 = BDF 0000:76:00.0 is the reference card) | 1,000 W board | 2,200 MHz |
| MI355X | m01-29, GPU 1 (BDF 0000:15:00.0) | 1,400 W board | 2,400 MHz |

All shapes are non-causal BF16 forward, D = 128, H = 8 unless noted, BLOCK_M = 256, BLOCK_N = 64. *Normal* data is
N(0,1). *Stress* adds large score spikes in the second half of the sequence. *Qwen* are recorded
Q/K/V of Qwen1.5-1.8B layers 0 and 1.

---

## 1. Summary

- **What makes 16×16 win.** A 16×16×32 MFMA switches less charge per cycle than a 32×32×16 MFMA (lower
  `C_eff`). When the GPU sits on its power or current limit, lower `C_eff` buys a higher clock:
  about +17% on the slowest XCD at 1,000 W. 16×16 wins whenever this clock ratio exceeds its cycle
  ratio over 32×32.
- **What makes 16×16 lose.** Each 16×16 MFMA leaves room for only 2 VALU instructions (6 for 32×32),
  and a score row spans 4 lanes instead of 2. A copied 32×32 online softmax (row max, rescale) no
  longer fits under the MFMAs, so cycles grow by about 26% and eat the whole clock gain.
- **What m16_v10 does about it.** For bf16 it runs the K/V loop with a fixed zero softmax origin
  (`p = exp2(s)`, no row max) and computes the row sum on the MFMA (`l = P × ones`). Only `exp2` and the
  bf16 cast remain, and they fit under the MFMAs. One check at the end of the pass proves that no
  row overflowed or underflowed. Any failing workgroup reruns in-kernel with the online softmax.
  The kernel is one dispatch, needs no workspace, and is 466 lines.
- **Result.** On full grids (≥ 512 workgroups) m16_v10 beats M32 by:
  - 8%–15% on gbt350 (1,000 W);
  - 9.5%–17% on bg-1w300 (1,000 W);
  - 11%–19% on MI355X (1,400 W).

  This holds for Normal, Stress and Qwen inputs alike. At 64 workgroups every kernel runs at Fmax,
  and M32 wins by 2%–8%.
- **Control.** The same design on 32×32 (`fmha_v4_m32_v3.py`) needs the same cycles as m16_v10, but
  runs about 9.5% slower in clock. The lead is the clock, and the v10 design is a 16×16 design.

---

## 2. Power model and derivations

### 2.1 Switched charge, `C_eff`, and α

Dynamic power of the compute dies (XCDs):

```
P_XCD = C_eff · V(f)² · f                                   (2.1)
```

`C_eff` is the effective switched capacitance, i.e. the charge switched per clock cycle by MFMA arrays, VALU,
register files and LDS. It is estimated from the four GFX rails (AGT) as

```
C_eff [nF] = 1000 · P_XCD [W] / ( f_mean [MHz] · mean(V²) )
```

It includes leakage and all kernel activity. On a DVFS curve the voltage rises with the clock. Write
the local slope of the V-f curve on log axes as **β**, and the resulting power exponent as **α**:

```
V ∝ f^β              β = d ln V / d ln f
P ∝ C_eff · f^α      α = 1 + 2β                             (2.2)
```

| Fit (power-capped band) | α (95% CI) | β = (α−1)/2 |
|---|---|---|
| bg-1w300, 36 synchronized 4-rail samples, 1,108–1,549 MHz | 1.43 (1.40–1.45) | 0.215 |
| gbt350, one α shared by all 8 cards (p = 0.96) | 1.59 (1.50–1.71) | 0.295 |

Measured `C_eff` (1,000 W, S8192): 32×32 M32 910–926 nF, 16×16 kernels 696–722 nF. The ratio
`C_eff,16 / C_eff,32 ≈ 0.78` (0.782 on bg-1w300, 0.793 on MI355X for m16_v7) carries over between cards.

### 2.2 Clock at the limit: power-bound, current-bound, Fmax

The GFX rail current is `I = P/V = C_eff · V · f ∝ C_eff · f^(1+β)`. Power carries `V²` and current
only `V`, so the two limits give different exponents:

```
Power-bound   (P = P_cap):  f ∝ C_eff^( −1/(1+2β) ) = C_eff^( −1/α )
Current-bound (I = I_TDC):  f ∝ C_eff^( −1/(1+β) )  = C_eff^( −2/(α+1) )
Fmax-bound:                 f = Fmax        (no C_eff dependence)
```

| Clock limiter | k in `f ∝ C_eff^(−k)` | α = 1.43 | α = 1.59 | f₁₆/f₃₂ at C_eff ratio 0.78, α = 1.43 |
|---|---|---|---|---|
| Power (MI350X at 1,000 W) | 1/(1+2β) = 1/α | 0.70 | 0.63 | 1.19 |
| Current / TDC (limiting case for MI355X at 1,400 W) | 1/(1+β) = 2/(α+1) | 0.82 | 0.77 | 1.23 |
| Voltage flat (β → 0) | 1 | 1 | 1 | 1.28 |
| Fmax (small grids) | 0 | 0 | 0 | 1.00 |

- **Lower `C_eff` always means a higher clock while a limit is active.** k > 0 for both limits. The
  advantage vanishes only at Fmax.
- **A current limit rewards low `C_eff` more than a power limit.** For any β > 0,
  `1/(1+β) > 1/(1+2β)`, because raising the clock also raises V, which costs V² in power but only V
  in current.
- **Cross-platform rule.** `N₁₆/N₃₂` (cycles) is a property of the code, the same gfx950 ISA on both
  cards, and the `C_eff` ratio carries over between cards. If MI350X is power-bound and MI355X is
  current-bound, the MI355X clock gain is at least the MI350X one whenever `β₃₅₅ ≤ 2·β₃₅₀`
  (≈ 0.43–0.59). Then a low-`C_eff` kernel that wins on MI350X also wins on MI355X, as long as
  neither runs at Fmax.
  - The data agree: every full-grid case (8 per table) picks the same winner on both cards.
  - m16_v10's margin over M32 is larger on MI355X in all 8 cases.
  - The real MI355X limiter is mixed, though ([§7](#7-platform-notes-what-actually-limits-the-clock)),
    so the exponent lies between the power row and the current row.

### 2.3 Throughput law and the 16×16 vs. 32×32 selection theorem

Throughput is work over time, and time is cycles over clock:

```
TFLOPS ∝ f / C_tot                                          (2.3)
TF₁₆ / TF₃₂ = (f₁₆ / f₃₂) / (C_tot,16 / C_tot,32)           (2.4)
```

**16×16 wins iff its clock ratio exceeds its cycle ratio.** Define three dimensionless ratios of 16×16 against
32×32 on the same workload:

- `ρ_C = C_tot,16 / C_tot,32`: end-to-end cycle ratio, including the loop, prologue/drain, extra
  dispatches and XCD tail skew.
- `ρ_Q = Q_tot,16 / Q_tot,32 = (C_eff,16 / C_eff,32) · ρ_C`: total switched charge per workgroup.
- `U = P_XCD,16 / P_XCD,32`: share of the board power that reaches the XCDs.

Substituting `f ∝ (P_XCD / C_eff)^(1/α)` into (2.4):

```
TF₁₆ / TF₃₂ = (U · C_eff,32 / C_eff,16)^(1/α) · ρ_C^(−1)
            = (U · ρ_Q)^(1/α) · ρ_C^(1/α − 1)               (2.5)

16×16 wins  ⇔  ρ_C < min( Fmax / f₃₂ , (U · C_eff,32 / C_eff,16)^(1/α) )      (2.6)
```

- **At the cap** (U ≈ 1, `C_eff` ratio 1.26–1.35, α = 1.43): 16×16 may spend at most
  **ρ_C★ ≈ 1.19–1.26**, i.e. 19%–26% more cycles than 32×32. A copied 32×32 online softmax gives
  ρ_C ≈ 1.29–1.35, so it always loses. m16_v10 runs at ρ_C ≈ 1.05.
- **At Fmax** (small grids, short sequences): `Fmax/f₃₂ → 1`, so 16×16 needs ρ_C < 1. With a third
  less VALU room per MFMA this is out of reach, and 32×32 wins.

![16x16 vs 32x32 decision diagram with measured milestones](images/m16_power/conclusion_boundary.svg)

*Figure 1. Measured 16×16 kernels on bg-1w300 (1,000 W) against the boundary of (2.6). Green: 16×16 wins under the cap (ρ_C < ρ_C★ ≈ 1.19–1.26). Earlier 16×16 kernels (v2, v7, the November online rebuild) are kept as reference points; see §10.*

### 2.4 Charge versus cycles: the leverage of `Q_tot`

Write `C_eff = Q_tot / C_WG`, where `Q_tot` is the total switched charge of one workgroup and `C_WG` its cycles. At a
fixed `P_XCD`:

```
P_XCD ∝ (Q_tot / C_WG) · f^α                                (2.7)
f     ∝ (P_XCD · C_WG / Q_tot)^(1/α)
TFLOPS ∝ f / C_WG ∝ (P_XCD / Q_tot)^(1/α) · C_WG^(1/α − 1)  (2.8)
```

Take the log differential (α = 1.43, so 1/α ≈ 0.70):

```
ΔTF/TF ≈ +0.70·ΔP_XCD/P_XCD − 0.70·ΔQ_tot/Q_tot − 0.30·ΔC_WG/C_WG          (2.9)

net win ⇔ ΔQ_tot/Q_tot − ΔP_XCD/P_XCD < (α − 1) · |ΔC_WG/C_WG|             (2.10)

leverage of charge over cycles = (1/α) / (1 − 1/α) = 1 / (α − 1)             (2.11)
```

- **The leverage is 2.3× on bg-1w300 (α = 1.43) and 1.7× on gbt350 (α = 1.59).** A 1% cycle cut can
  pay for at most 0.43% (0.59%) more charge or lost XCD power.
- **Pure cycle compression always wins.** If the same work is packed into fewer cycles, the
  clock drops by only `1/α ≈ 0.70` of the cycle cut, and the rest is net throughput. This holds
  even though "MFMA efficiency" rises and the clock falls.
- **What goes wrong in practice is a cycle cut that adds charge.** An example from the 16×16 work:
  - Splitting packed `v_pk_add_f32` into scalars gave a shorter loop: 4,734 vs. 4,777 cycles per 2 tiles.
  - The split broke 13 MFMA C/D chains, added 16 VALU per 2 tiles and caused 12 spills.
  - The result was −0.74% TFLOPS.

![Voltage vs clock, m16_v10 vs M32, break-even lines and leverage](images/m16_power/coexec_voltage_alpha.png)

*Figure 2. Measured on bg-1w300 and gbt350 at 1,000 W. (1) Rail voltage against clock over the capped band; the slopes give α = 1.43 and 1.59 (§2.1). (2) S8192 TFLOPS of M32 and m16_v10 on both machines. (3) Break-even line of (2.10): above it a cycle cut does not pay for the added charge; v6_sym_b1 is the example above, v6_nop0 (two `s_nop 7` removed) a pure cycle cut. (4) Leverage 1/(α−1) against α.*

**Monotonic rule.** At fixed XCD power, maximizing TFLOPS ⇔ minimizing

```
J = Q_tot · C_WG^(α−1)        (log form: L = ln Q_tot + (α−1) · ln C_WG)
```

Two moves always win: (1) cut `Q_tot` anywhere, including hidden VALU, spills and redundant LDS/HBM
traffic; (2) compress `C_WG` by reordering without adding instructions. A trade-off passes iff
`Δ ln Q_tot + (α−1) · Δ ln C_WG < 0`. `Q_tot` includes the charge of idle but clocked cycles (clock
tree, idle SIMDs). It is 9%–26% of `Q_tot` with random data, so a pure cycle cut also cuts `Q_tot`
a little.

### 2.5 Price of one instruction in idle cycles (τ)

To turn (2.10) into a per-instruction rule, start from two measured facts:

- (a) `T ∝ f / C`, with C the critical-path cycles per iteration.
- (b) Under PPT the clock depends only on the charge per cycle: `f = F(ρ)`, `ρ = Q̂ / C`, and locally
  `F ∝ ρ^(−1/α)`. Across all probe types and mixes, 121 points fall on one curve: 2.4% rms on
  bg-1w300 and 2.2%–3.0% on the 8 gbt350 cards.

![Clock against activity density on bg-1w300](images/m16_power/be_collapse.png)

*Figure 3. bg-1w300: clock of the slowest XCD against charge per cycle ρ = Q̂/C. Blue: `v_fma` count × `s_nop` grid; orange: the other probe types; dashed: fit with α = 1.43. All probe types fall on one curve, which is fact (b).*

Charge bookkeeping per wave and iteration, normalized so that 4 MFMAs = 1:

```
Q̂ = 1 + Σ r_i · n_i + r_c · C
```

Here `r_i` is the charge of one type-i instruction, and `r_c` the charge of one idle but clocked cycle. To first order:

```
Δ ln T = Δ ln f − Δ ln C = −(1/α)(ΔQ̂/Q̂ − ΔC/C) − ΔC/C,    ΔQ̂ = Σ r_i Δn_i + r_c ΔC
       = −w_C · ( ΔC + Σ Δn_i · τ_i )

w_C = r_c / (α·Q̂) + (1 − 1/α) / C          (cost of one exposed idle cycle, > 0)
τ_i = r_i / ( r_c + (α − 1) · Q̂ / C )       (2.12)
```

So a schedule change is profitable iff

```
ΔC_crit + Σ_i Δn_i · τ_i < 0                                 (2.13)
```

`ΔC_crit` must be measured on the **slowest** wave. For large changes, use the integrated form
`T'/T = (Q̂'/Q̂)^(−1/α) · (C'/C)^(1/α − 1)`.

Measured τ, in exposed idle cycles per instruction (wave64, 256 CUs, random data, 1,000 W):

| Instruction | Charge `r_i` / one MFMA | τ bg-1w300 (α = 1.43) | τ gbt350, median of 8 (α = 1.59) |
|---|---|---|---|
| `ds_read_b128` | 16% | 6.4 | 5.2 |
| `v_fma_f32` | 7% | 2.8 | 2.3 |
| `v_exp_f32` | 7% | 2.7 | 1.9 |
| `v_pk_fma_f32` | 6% | 2.4 | 1.9 |
| `v_cvt_pk_bf16_f32` | 6% | 2.3 | 1.8 |
| `v_mov_b32` | 3% | 1.4 | 1.0 |
| `s_mul_i32` (SALU) | ≈ 0 | ≈ 0 | ≈ 0 |
| `v_mfma_f32_32x32x16_bf16` | 100% | 40 | 31 |

![tau per instruction type on every card](images/m16_power/be_tau_cards.png)

*Figure 4. τ per instruction type on every card. Filled: model fit; open: model-free (`v_fma` only). Right: τ of one MFMA, charge only; the dashed line marks its 32 issue cycles, which a removed critical-path MFMA saves on top.*

There is a model-free check. On bg-1w300, place each hidden-`v_fma` point on the pure-idle-cycle
curve at equal TFLOPS. This gives 3.9 cycles per `v_fma` (2.7–4.1 on gbt350), about 0.9 above the fit.
One hidden `v_fma` per MFMA adds no cycles yet costs −3.8% TFLOPS, as much as 15 exposed idle cycles
per iteration.

![Hidden VALU placed on the idle-cycle curve at equal TFLOPS](images/m16_power/be_iso.png)

*Figure 5. bg-1w300. Each arrow is the number of exposed idle cycles that costs the same TFLOPS as the hidden VALUs: the model-free τ.*

**τ also holds at the current limit.** Same kernels, run on MI355X at 1,400 W with VDD3 at 300 A
(current limit) and on bg-1w300 at 1,000 W (power limit). The τ values are model-free: each one is
matched to the idle-cycle curve at equal TFLOPS. The two limits were measured on different cards.

| 1 per MFMA, 256 CUs | Added cycles | TFLOPS, power limit | TFLOPS, current limit | τ power | τ current |
|---|---|---|---|---|---|
| `v_fma_f32` | 0% | −3.8% | −4.0% | 3.7 | 2.7 |
| `v_cvt_pk_bf16_f32` | 0% | −3.3% | −3.3% | 3.1 | 2.2 |
| `v_mov_b32` | 0% | −2.0% | −2.1% | 1.9 | 1.4 |
| `v_exp_f32` | +9.4% | −7.3% | −7.7% | 4.3 | 2.3 |

Three `v_fma` per MFMA cost −12.3% (power limit) and −12.1% (current limit). τ is lower at the current limit
because an idle cycle costs more there. With 64 busy CUs (Fmax), 2 `v_fma` per MFMA cost 3.2% on both
cards, exactly the added cycles.

**Held-out test of rule (2.13).** On the 9-card sweeps the rule was fitted on part of the points
and then asked which of two held-out schedules is faster:

| Measured TFLOPS gap between the two schedules | Pairs | Rule (2.13) right | Cycles only right |
|---|---|---|---|
| 1%–3% | 945 | 77% | 47% |
| 3%–10% | 2,212 | 97% | 68% |
| 10%–30% | 1,532 | 99.9% | 92% |

Counting cycles alone picks the wrong schedule in a third of the 3%–10% cases.

**Regime.** Below the cap every τ is 0:

| Active CUs (bg-1w300) | 32 | 64 | 128 | 192 | 256 |
|---|---|---|---|---|---|
| Clock, no probes | 2,184 | 2,174 | 1,972 | 1,559 | 1,296 MHz |
| 8 hidden `v_fma`/iter (+3% cycles): TFLOPS change | −3.1% | −2.9% | −7.9% | −7.9% | −8.7% |
| Expected from cycles alone | −3.0% | −2.9% | −3.3% | −3.1% | −3.0% |

![Cost of hidden VALU against active CUs](images/m16_power/be_regime.png)

*Figure 6. bg-1w300. Solid: measured; dashed: what the added cycles alone predict; shaded: PowerCap active. Below the cap hidden work costs only its cycles.*

**Low-toggle data hides the cap.** With identical operands the same pure-MFMA loop runs at 2,030 MHz /
2,116 TF on bg-1w300. With random operands it runs at 1,296 MHz / 1,354 TF. Microbenchmarks must use
random data.

### 2.6 When does a kernel reach the cap? `N*`

At Fmax, board power is linear in the number of busy CUs: `P = P₀ + p · N_busy`. The clock starts to fall at

```
N* = (P_limit − P₀) / p                                      (2.14)
```

`p` and `P₀` come from two small grids (32 and 64 WGs). These FMHA kernels put one workgroup on each CU, so
`WGs = B · H · ⌈S/256⌉` and `N_busy = WGs / ⌈WGs/256⌉` on average.

| S2048 | P₀ (W) | p (W/CU) | N* |
|---|---|---|---|
| MI350X · M32 | 331 | 5.88 | 114 |
| MI350X · m32_v3 | 332 | 5.16 | 129 |
| MI350X · m16_v10 | 333 | 4.29 | 156 |
| MI355X · M32 | 315 | 8.34 | 114 |
| MI355X · m32_v3 | 311 | 7.47 | 128 |
| MI355X · m16_v10 | 321 | 6.05 | 156 |

`P_limit` is 1,000 W on MI350X. On MI355X it is ≈ 1,265 W, roughly the board power at which VDD3
reaches 300 A, which is a working value, not a constant. m16_v10 needs 27% less power per CU than
M32, so it reaches the limit about 40 CUs later. Below `N*`, count cycles only.

![Board power and mean XCD clock against busy CUs on MI350X and MI355X](images/m16_power/onset_power_vs_cu.svg)

*Figure 7. Board power and mean XCD clock against busy CUs, S2048, MI350X (gbt350 GPU 3, 1,000 W) and MI355X (m01-29 GPU 1, 1,400 W). Power is a straight line until the limit; the clock falls after `N*`.*

**Break-even fill.** Let `r = N₁₆/N₃₂` (cycles) and k the exponent from §2.2. While 16×16 is still at
Fmax and M32 is capped, the clock ratio is `(N_busy / N*)^k`, so 16×16 starts to win at
`N_busy = N* · r^(1/k)`. With both capped, 16×16 wins if `C_eff,16 / C_eff,32 < r^(−1/k)`.

| Derived, N* = 114 | Power, α = 1.59 | Power, α = 1.43 | Current, β = 0.295 |
|---|---|---|---|
| Break-even busy CUs at r = 1.04 / 1.08 | 120 / 129 | 120 / 127 | 119 / 126 |
| Largest `C_eff,16/C_eff,32` that wins on a full GPU, r = 1.04 (measured 0.78) | 0.95 | 0.95 | 0.96 |
| Longest 2-tile 16×16 loop that still wins (m16_v10: 4,840 cycles) | 5,460 | 5,560 | 5,660 |

Measured: S2048 at 128 WGs is a tie on MI355X (−0.1%), as derived. On MI350X the crossover is near
150 busy CUs, because m16_v10 is already below Fmax at 128.

### 2.7 Three channels of a register spill

Spills add cycles, add charge inside the XCDs, and send bytes off the XCDs. With the socket pinned
at the cap, watts taken by the fabric (AID) and HBM are watts the XCDs lose. Per wave-iteration,
`T ∝ f/C`, `P_XCD ∝ (Q_X/C) · f^α`, and the XCD charge is
`Q_X = Q₀ · [(1 − s) + s·c + q]`. Here `c = C/C₀`, `s` is the idle-cycle share of the charge, and
`q` is the extra charge of the spill instructions. Taking logs gives an exact split:

```
Δ ln T = L + S + R + O
L = −ln c − (1/α) · ln((1 − s)/c + s)            latency (the clock partly refunds idle cycles)
S = (1/α) · ln(1 − ΔP_AID+HBM / P_XCD)           uncore steal
R = −(1/α) · ln(1 + q / ((1 − s) + s·c))         XCD charge of the spill code
O = (1/α) · Δ ln P_XCD − S                       other budget (socket below the cap, VR losses)
```

With no fitted parameter (α = 1.43, s = 0.218 from a pure-nop series, q from uncapped 64-CU runs)
the model predicts 23 capped points with 2.9% rms in ln TFLOPS. The steal law
`Δ ln f = (1/α) · Δ ln P_XCD` has a measured slope of 0.67 (model 0.70). The results are in [§8](#8-pricing-instructions-traffic-and-spills-under-the-cap).

---

## 3. The m16_v10 kernel

`fmha_v4_m16_v10.py`, 466 lines, one dispatch, no workspace. It keeps the M32 (`fmha_v4.py`) pipeline
and takes the 16×16 layout and the zero-origin pass with end check and in-kernel rerun from the
earlier 16×16 kernels (v1 already had all three). Two things are new:

- the safe range of the check is widened to the bf16 range (`2⁻⁶⁰ … FLT_MAX` instead of `2⁻¹⁰ … 2¹⁸`),
  so no probe is needed and every bf16 workgroup can take the zero-origin pass;
- the row sum is computed on the MFMA.

### 3.1 Where each part comes from

| Part | Design | Comes from |
|---|---|---|
| Work split | 256 Q rows per workgroup, 64 K/V rows per tile, 8 waves, 2 waves per SIMD, no AGPRs | fmha_v4 |
| Loop | 4 stages (dot1, mem1, dot2, mem2); one wave runs MFMAs while the other on the SIMD loads | fmha_v4 |
| Data movement | K 3 tiles ahead, V 2 tiles ahead, two LDS buffers each, global → LDS without registers, unrolled ×2 | fmha_v4 (LDS padding 16, from the 16×16 kernels) |
| Drain | last 3 tiles without prefetch; V read only after the QK MFMA; Q re-read from LDS | fmha_v4 + 16×16 kernels |
| One dispatch | earlier 16×16 kernels needed up to 5 dispatches and a 16 MiB workspace | restored from fmha_v4 |
| Online softmax | lazy origin, moves only if a tile beats it by > 8 (log2), O/l rescale in mem2 | fmha_v4, kept for reruns and fp16 |
| MFMA shape | 16×16×32, one lane holds 2 rows × 16 columns | 16×16 kernels |
| exp2 split over both dot stages | 2 : 2 quarters | 16×16 kernels (fmha_v4 splits 5 : 3) |
| Zero-origin pass, end check, in-kernel rerun | v1 had all three, with the range `2⁻¹⁰ … 2¹⁸`; v2–v8 added a probe that chose the path before the loop | 16×16 v1 |
| **Check range `2⁻⁶⁰ … FLT_MAX`** (bf16 range), so no probe is needed | every bf16 workgroup takes the zero-origin pass | **new** |
| **Row sum on the MFMA** | `l = P · ones`, 4 extra MFMAs per tile, no VALU adds | **new** |
| Prologue barrier | fixes a K-slot race at N = 256/320/384 | **new** |

![One K/V tile in fmha_v4 and in m16_v10, stage by stage](images/m16_power/v10_tile_stages.svg)

*Figure 8. One K/V tile in fmha_v4 (M32) and in m16_v10, stage by stage, colored by where each step comes from.*

### 3.2 Work split and layouts

- **Grid** `(HQ, cdiv(N, 256), B)`. Each CTA owns 256 Q rows of one head and walks all `N/64` K/V
  tiles. `remap_xcd` spreads the heads of a batch over the 8 XCDs.
- **8 waves**, 32 rows each (`warps_per_cta=[8,1]`). Waves s and s+4 share SIMD s and run one
  stage apart (ping-pong).
- **Config**: `BLOCK_M=256, BLOCK_N=64, D=128, waves_per_eu=2, amdgpu-agpr-alloc=0`.
- **MMA layout**:

  ```python
  AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True,
                warps_per_cta=[8, 1], tiles_per_warp=[2, 1])
  ```
- **Per-lane ownership**:
  - S/P [256×64]: 2 rows × 16 columns per lane. A row is spread over 4 lanes, so an online row
    max needs 2 permlane swaps per row; M32 needs 1.
  - acc [256×128] fp32: 64 VGPRs.
  - Q dot (`k_width=8`): 32 VGPRs, resident.
  - Kᵀ dot (`k_width=8`): 64 VGPRs.
  - P (`k_width=4`): 16 VGPRs.
  - V (`k_width=4`): 64 VGPRs.
- **No-op slicing.** `amd_slice` / `_concat_halves` cut the S tile into four 16-column quarters and
  glue them back with no instructions, so the exp2 work can be split across both dot stages.

| LDS buffer | Size | Use |
|---|---|---|
| `q_smem` | 64 KB | prescaled Q (`q · scale · log2e`, bf16); re-read by the drain and the rerun pass |
| `kt_smem[2]` | 2 × 16 KB | Kᵀ [128×64] |
| `v_smem[2]` | 2 × 16 KB | V [64×128] |

K and V move global → LDS with `buffer_load_to_shared` (async copy). `commit_group` / `wait_group(n)`
track each wave's own copies, and the `s_barrier` inserted by membar gives cross-wave visibility.

### 3.3 The 4-stage pipeline (`_tile`)

```
tile t (SLOT = t % 2):
 dot1: S[t+1] = Q·K[t+1]^T        (32 MFMA)      | VEC2(t): exp2 of the remaining quarters, P[t] -> bf16
 -- wait_group(1) --
 mem1: V[t] LDS -> regs                           | K[t+3] global -> kt_smem[1-SLOT]
 dot2: O += P[t]·V[t]             (32 MFMA)
       l += P[t]·ones             (4 MFMA, RSM)   | VEC1(t+1): origin + exp2 of the first EXPQ quarters
 -- wait_group(1) --
 mem2: K[t+2] LDS -> regs                         | V[t+2] global -> v_smem[SLOT]; lazy O/l rescale (online only)
```

- **Prefetch.** Two copy groups are always in flight, so `wait_group(1)` waits for exactly the tile
  about to be used.
- **Ping-pong.** Stages are separated by `s_barrier`. There are 8 barriers per 2 tiles and no CTA-wide reduction in the
  loop. The loop is unrolled ×2 so LDS slots are constexpr. When `n−3` is odd, one extra SLOT-0 `_tile`
  handles the leftover tile.
- **The binding constraint is VALU issue.** A dot stage has 512 MFMA cycles, but between 16×16
  MFMAs only about 256 cycles of VALU slots (8 of every 16); a 32×32 stage has 384. The exp2 work is
  therefore split between VEC1 (dot2) and VEC2 (dot1).

### 3.4 Softmax modes

| Mode | Per tile | EXPQ | Used for |
|---|---|---|---|
| Fast pass, zero origin | `p = exp2(s)`: no max, no subtract, no rescale; 32 `v_exp` + 16 `cvt_pk_bf16` | 2 | bf16 (default) |
| Online pass, lazy origin | tile row max, move origin only if > 8 (log2) above; `alpha = exp2(m_old − m_new)`; O/l rescale in mem2, skipped per wave when no row moved | 0 | fp16; rerun |

- **Why zero origin is legal.** `O = Σ p·v / Σ p` does not depend on the origin, which only prevents
  overflow. bf16 has the 8-bit exponent of fp32, so with scores inside roughly ±127 (log2 units) a
  plain `exp2` is safe.
- **RSM (row sum on the MFMA).** `l = mfma(P, ones[64×16], l)` produces a [256×16] fp32 accumulator
  with 16 equal columns (8 VGPRs per lane). It costs 4 MFMAs (64 cycles) per tile and removes the VALU
  row sum and the cross-lane reduction. Numerator and denominator use the same bf16-rounded P.
- **EXPQ** is the number of exp2 quarters done in dot2. In the online pass dot2 already carries the
  max chain, so all exp2 moves to dot1, which is about 2% faster than fmha_v4's split.

### 3.5 Speculation, check and rerun

```
acc, l, m = _kv_pass(ONLINE=False)                          # zero-origin pass (bf16)
row_ok = 2^-60 <= l <= FLT_MAX  and  max|acc| <= FLT_MAX     # NaN fails every compare
if sum(!row_ok) > 0:                                        # one CTA-wide reduction per kernel
    acc, l, m = _kv_pass(ONLINE=True)                       # the whole CTA reruns
```

- **Why the check is sufficient.**
  - `l` is the sum of all p, so a finite `l` means no p overflowed.
  - `l ≥ 2⁻⁶⁰` means the largest p is ≥ 2⁻⁷³, a normal number. Anything flushed to zero is below 2⁻⁵³ of it.
  - A finite `acc` rules out overflow from huge V.

  So a passing row is as accurate as the online result.
- **CTA-uniform.** The 8 waves share the LDS pipeline and barriers, so all of them rerun or none does.
- **Cost.**
  - Normal inputs pay only the final check: 327,940 vs. 327,650 wave cycles.
  - Inputs with |score| beyond ~60–127 (log2) or NaN/Inf make that CTA ~2.1× slower but correct.
    NaN propagates as in SDPA.
  - fp16 (5-bit exponent) never speculates.
- **None of the tested inputs reruns.** The largest scores seen are 9.9 (Normal), 24.9 (Qwen L1),
  59.5 (Stress) and 74.5 (Qwen L0).
- **Fixed issue in the online pass (fp16, and bf16 with `speculate=False` or a rerun).** The pinned
  LLVM emits `v_pk_add_f32 … op_sel:[0,1]` for `s − m`. That encoding is invalid on gfx950
  (llvm-project #233970 fixes it) and can drop the subtraction for 16 lanes.
  - **Before the fix:** built with the upstream `libLlirSched.so`, 157 of 240 online launches had a few
    wrong rows (S4096 H64, each launch right after a large matmul). Built with `libLlirSched_v16.so`
    or with no plugin, no wrong row was seen, but the invalid instructions were in the binary.
  - **Fix:** the kernel now computes `x = m − s` and `exp2(−x)`. `m` is then the first operand, where
    `op_sel` is allowed, and the negation is part of `v_exp_f32`. A subtract keeps its operand order. An add
    does not: `(−m) + s` still gave 25 invalid instructions instead of 44.
  - **After the fix:** none of these instructions is left, 0 of 360 online launches had a wrong row (with both
    `.so` files), and the instruction count and the speed stay the same. Only fp16 with `scale_on_q=False` is
    1.8% slower: it needs a subtract and a multiply instead of one fma.
  - The zero-origin pass never had them, so the bf16 results in this document are not affected.
    m32_v3 and `fmha_v4.py` have none either. `fmha_v4_m16.py` (branch `leon/fmha_m16`, the cleaned-up m16_v10)
    has the same fix.
  - §5.6 compares the errors with and without the fix.

### 3.6 Prologue, drain, epilogue

- **Prologue.**
  1. Load K0, V0 and K1 to LDS, then compute S[0].
  2. Load K2 to LDS, and K1 to registers while V1 goes to LDS.
  3. Place a `gl.barrier()`.

  Without that barrier, when the loop is fully unrolled (N = 256/320/384), the compiler sinks the
  K[1] `ds_read` into the first dot1 stage. By then the other wave group has already written K[3]
  into the same slot, so waves 4–7 produce wrong results nondeterministically.
- **Drain** (`_drain_tile` ×2 + a final PV). Q is re-read from LDS. V is read only after the QK
  MFMA, so the 64 + 64 K and V registers are never live together. This ordering took the fast path
  from 69 spills to 0.
- **Epilogue.**
  - `l_row = max(l, axis=1)`: the RSM columns are equal, so no cross-lane sum is needed.
  - `O = acc / l_row` is stored straight from the MFMA layout.
  - `LSE = (m + log2 l) · ln 2`, with m = 0 on the fast path.

### 3.7 Registers (per lane, limit 256)

| acc | Kᵀ dot | Q dot | S quarters / V dot | P bf16 | l (RSM) | misc. |
|---|---|---|---|---|---|---|
| 64 | 64 | 32 | 32 / 64 | 16 | 8 | ~20 |

The fast path compiled alone uses 238 VGPRs with 0 spills. The two-pass kernel reports 256 VGPRs. Its
12 spill slots are all in the rerun pass's drain, which normal inputs never execute.

### 3.8 Code map

| Function | Content |
|---|---|
| `_exp2`, `_origin`, `_vec1`, `_vec2`, `_rescale` | softmax pieces shared by both modes (`ONLINE` constexpr) |
| `_tile` | one pipelined tile |
| `_drain_tile` | unpipelined tile for the drain |
| `_kv_pass` | prologue, loop, drain; instantiated twice |
| `gluon_attn_fwd` | layouts, Q load, speculation and check, epilogue |
| `run_gluon_attention(q, k, v, o, metadata, scale_on_q=True, speculate=True)` | host entry, same signature as `fmha_v4` plus `speculate` (`False` forces the online pass) |

Limits: non-causal, D = 128, `N_CTX % 64 == 0`, `N_CTX ≥ 192`, `max_seqlens_q == max_seqlens_k`, at most 2³¹
elements per tensor (int32 offsets, §7.2).

---

## 4. Why m16_v10 wins

### 4.1 Shape and softmax pay off only together

bg-1w300, 1,000 W, B32 H8 S8192, 6 rounds in one run. "Forced online" is the same v10 code with `speculate=False`.

| TFLOPS, Normal / Stress | Row max in every tile | Zero origin, no row max | Gain from zero origin |
|---|---|---|---|
| 32×32 | M32: 940 / 903 | m32_v3: 950 / 925 | +1.1% / +2.5% |
| 16×16 | v10 forced online: 954 / 921 | m16_v10: 1,079 / 1,055 | +13.1% / +14.6% |
| Gain from 16×16 | +1.5% / +2.0% | +13.6% / +14.0% | **+14.8% / +16.9%** (both) |

Main-loop instruction mix (per wave, per 2 tiles, from the compiled code):

| Main loop | MFMA | VALU that always run | VALU per MFMA / room | `v_pk_*` + lane swaps | Cycles / clock vs. M32 (Normal) |
|---|---|---|---|---|---|
| M32 | 64 | 282 | 4.4 / 6 | 4 + 4, fit | – |
| m32_v3 | 64 | 159 | 2.5 / 6 | 10 + 2, fit | +6.9% / +8.1% |
| v10 forced online | 136 | 208 | 1.5 / 2 | 40 + 8, none hide | +25.5% / +27.4% |
| m16_v10 | 136 | 96 | 0.7 / 2 | 0 + 0 | +5.2% / +20.7% |

"Room" is the number of plain VALU instructions that fit under one MFMA; one exp2 takes the room of two.

- **16×16 gives clock.** At the cap the slowest XCD runs ~21% faster than with M32.
- **16×16 takes VALU room.** An online row max no longer fits, and cycles grow ~26%.
- **The v10 softmax keeps only exp2 and the bf16 cast.** They fit, so cycles stay within ~5% of M32.
- **The lead grows on Stress.** Spikes move the row max, so M32 runs its rescale code and needs 5%
  more cycles than on Normal. The v10 loop does not depend on the data.

### 4.2 Why v10 beats the probe-based 16×16 kernels (v7 / v8)

v7 and v8 sampled 64 × 32 scores per workgroup and left their fast path when one was above 18.1 (log2),
because their fast pass accepted row sums only up to 2¹⁸. v10 stays on the fast path up to the bf16
range.

![v7/v8 predict from a sample and pick a path; v10 runs one fast pass and checks](images/m16_power/v10_vs_v7_v8.svg)

*Figure 9. v7 / v8 predict from a sample of scores and then pick a path (fixed origin, split or online, plus repair dispatches). v10 runs the zero-origin pass for every workgroup and checks the real row sums once.*

| gbt350 GPU 3, 1,000 W | M32 | m16_v7 | m16_v10 | v10 vs. v7 |
|---|---|---|---|---|
| S8192 Normal | 1,060 | 1,161 (fixed path) | 1,180 | +1.6% |
| S8192 Stress | 1,017 | 995 (split path) | 1,166 | +17.2% |
| Qwen L0 | 1,075 | 1,171 | 1,199 | +2.4% |
| Qwen L1 | 1,060 | 1,047 (24% online) | 1,186 | +13.2% |
| S2048 Stress | 872 | 724 | 976 | +34.9% |

- **On Stress, the split pass is most of the loss.** Half of the sequence runs the online loop
  there, and its packed `v_pk_*` instructions (~1,020 cycles per 2 tiles) cannot run under an MFMA.
  The loop takes about 6,600 cycles instead of about 4,840. The split pass accounts for 13.3% of
  the 16.3% gap; the probe and repair dispatches account for 3%.
- **On Normal the gap is small fixed costs.** The probe in every workgroup costs 0.6%, and four
  follow-up dispatches that find no work cost 0.3%.
- **A higher clock does not save v7.** Its online loop keeps the MFMA less busy, so its slowest
  XCD runs 6.6% faster than v10, but it needs 25% more cycles.

---

## 5. Measured performance

### 5.1 MI350X (gbt350 GPU 3, 1,000 W)

All kernels in one run: 3 shuffled rounds, 8 rotating input sets.

| Workload | WGs | M32 | m32_v3 | **m16_v10** | v10 vs. M32 | Mean XCD MHz (M32 / v3 / v10) |
|---|---|---|---|---|---|---|
| B32 S8192 Normal | 8,192 | 1,056.3 | 1,051.6 | **1,177.3** | +11.5% | 1,259 / 1,343 / 1,477 |
| B32 S4096 Normal | 4,096 | 995.3 | 988.5 | **1,094.0** | +9.9% | 1,260 / 1,349 / 1,467 |
| B32 S2048 Normal | 2,048 | 898.5 | 879.0 | **973.3** | +8.3% | 1,275 / 1,370 / 1,500 |
| B4 S4096 Normal | 512 | 978.8 | 966.4 | **1,074.4** | +9.8% | 1,294 / 1,375 / 1,489 |
| B2 S2048 Normal | 128 | **647.8** | 616.6 | 629.7 | −2.8% | 1,964 / 1,984 / 2,023 |
| B1 S2048 Normal | 64 | **379.2** | 351.7 | 351.1 | −7.4% | 2,188 / 2,185 / 2,183 |
| B32 S8192 Stress | 8,192 | 1,012.5 | 1,028.3 | **1,159.4** | +14.5% | 1,261 / 1,312 / 1,450 |
| B32 S4096 Stress | 4,096 | 953.9 | 971.9 | **1,082.1** | +13.4% | 1,277 / 1,325 / 1,451 |
| B32 S2048 Stress | 2,048 | 863.6 | 866.8 | **963.6** | +11.6% | 1,296 / 1,349 / 1,481 |
| B4 S4096 Stress | 512 | 941.0 | 954.9 | **1,066.1** | +13.3% | 1,306 / 1,347 / 1,476 |
| B2 S2048 Stress | 128 | 626.6 | 618.7 | **631.2** | +0.7% | 1,990 / 1,980 / 2,019 |
| B1 S2048 Stress | 64 | **358.6** | 349.6 | 347.7 | −3.1% | 2,185 / 2,178 / 2,173 |

All 8 gbt350 cards, S8192 Normal: m16_v10 leads M32 by 11.4%–15.9%. The largest gain is on the card
with the highest voltage and the widest XCD clock spread.

### 5.2 MI355X (m01-29 GPU 1, 1,400 W)

| Workload | WGs | M32 | m32_v3 | **m16_v10** | v10 vs. M32 | Mean XCD MHz (M32 / v10) | Board W (M32 / v10) |
|---|---|---|---|---|---|---|---|
| B32 S8192 Normal | 8,192 | 1,177.8 | 1,163.1 | **1,350.2** | +14.6% | 1,478 / 1,754 | 1,316 / 1,321 |
| B32 S4096 Normal | 4,096 | 1,152.6 | 1,173.7 | **1,308.1** | +13.5% | 1,523 / 1,787 | 1,378 / 1,380 |
| B32 S2048 Normal | 2,048 | 1,049.3 | 1,034.2 | **1,162.0** | +10.7% | 1,606 / 1,854 | 1,396 / 1,390 |
| B4 S4096 Normal | 512 | 1,060.2 | 1,063.3 | **1,221.2** | +15.2% | 1,559 / 1,794 | 1,324 / 1,341 |
| B2 S2048 Normal | 128 | **744.9** | 720.6 | 736.5 | −1.1% | 2,263 / 2,382 | 1,256 / 1,118 |
| B1 S2048 Normal | 64 | **406.7** | 380.3 | 379.7 | −6.6% | 2,385 / 2,388 | 817 / 691 |
| B32 S8192 Stress | 8,192 | 1,148.9 | 1,171.4 | **1,366.1** | +18.9% | 1,504 / 1,746 | 1,326 / 1,348 |
| B32 S4096 Stress | 4,096 | 1,108.4 | 1,143.7 | **1,296.4** | +17.0% | 1,546 / 1,771 | 1,379 / 1,379 |
| B32 S2048 Stress | 2,048 | 1,008.5 | 1,015.2 | **1,154.3** | +14.5% | 1,629 / 1,842 | 1,396 / 1,393 |
| B4 S4096 Stress | 512 | 1,021.6 | 1,040.1 | **1,204.5** | +17.9% | 1,580 / 1,785 | 1,327 / 1,338 |
| B2 S2048 Stress | 128 | 708.5 | 707.3 | **733.7** | +3.6% | 2,285 / 2,381 | 1,256 / 1,129 |
| B1 S2048 Stress | 64 | **385.4** | 379.5 | 379.0 | −1.7% | 2,388 / 2,389 | 804 / 697 |

### 5.3 bg-1w300 (1,000 W) and Qwen1.5-1.8B inputs

| bg-1w300, B32 H8 | M32 | m16_v10 | v10 vs. M32 |
|---|---|---|---|
| S8192 Normal / Stress | 940.9 / 903.8 | 1,088.0 / 1,057.2 | +15.6% / +17.0% |
| S4096 Normal / Stress | 901.5 / 862.1 | 1,016.8 / 1,002.9 | +12.8% / +16.3% |
| S2048 Normal / Stress | 823.8 / 781.2 | 902.3 / 882.6 | +9.5% / +13.0% |
| B1 S2048 Normal (64 WGs) | 384.2 | 357.1 | −7.0% |

| Qwen1.5-1.8B, B32 H8 S8192 | M32 | m32_v3 | m16_v10 | v10 vs. M32 |
|---|---|---|---|---|
| bg-1w300 1,000 W · L0 | 951.2 | 974.8 | 1,106.8 | +16.4% |
| bg-1w300 1,000 W · L1 | 942.9 | 960.5 | 1,082.0 | +14.7% |
| MI355X 1,400 W · L0 | 1,223.7 | 1,242.3 | 1,409.7 | +15.2% |
| MI355X 1,400 W · L1 | 1,203.6 | 1,213.9 | 1,391.9 | +15.7% |

### 5.4 Lead versus GPU fill

H = 8, D = 128, Normal. The clock ratio is measured on the slowest XCD. The cycle ratio hardly
changes with fill, while the clock ratio grows from 1.0 to about 1.2 as the GPU fills.

| S · WGs | Busy CUs | MI350X v10 vs. M32 (clock / cycle ratio) | MI355X v10 vs. M32 (clock / cycle ratio) |
|---|---|---|---|
| S2048 · 64 | 25% | −8.4% (0.99 / 1.08) | −7.4% (1.00 / 1.08) |
| S2048 · 128 | 50% | −4.0% (1.03 / 1.08) | −0.1% (1.09 / 1.09) |
| S2048 · 192 | 75% | +8.4% (1.17 / 1.08) | +8.0% (1.17 / 1.09) |
| S2048 · 256 | 100% | +10.1% (1.19 / 1.08) | +12.8% (1.20 / 1.07) |
| S4096 · 256 | 100% | +10.4% (1.16 / 1.06) | +15.8% (1.22 / 1.05) |
| S8192 · 512 | 100% | +11.3% (1.18 / 1.06) | +13.9% (1.20 / 1.05) |

### 5.5 Main loop against its lower bound

ATT on gbt350, S8192 Normal, cycles per 2-tile loop:

| | M32 | m32_v3 | m16_v10 |
|---|---|---|---|
| Lower bound: MFMA issue cycles of both waves | 4,096 | 4,096 | 4,352 (incl. 256 for RSM) |
| VALU cycles / VALU window, per wave | 1,392 / 1,536 | 892 / 1,536 | 640 / 1,088 |
| Measured | 4,672 | 4,853 | 4,840 |
| Gap (stalls inside MFMA clusters / cluster hand-off) | 576 (446 / 129) | 757 (339 / 418) | 488 (260 / 227) |

VALU fits its window in all three kernels. The remaining gap is measured and split, but not traced to
single instructions, so no loop is proven shortest.

### 5.6 Accuracy

- **Normal.** Across both 12-case runs, the maximum error of m16_v10 is equal to or below M32 in
  8 cases, and slightly higher in 4 Normal cases (at most 0.00063 vs. 0.00054).
- **Edge cases.** The correctness suite covers bhsd/bshd, GQA, N = 192/256/320, fp16,
  `scale_on_q=False`, Stress, overflow (Q × 40) and underflow reruns, CTAs that rerun alongside
  CTAs that do not, and NaN in K. All pass, and results are deterministic at short N.
- **With and without the online-pass fix (§3.5).** `fmha_v4_m16.py` against `fmha_v4.py` (M32), bg-1w300,
  Normal inputs, B1 H64 and B32 H8. Measured with an earlier fix that rewrote the assembly; the output of the
  current one is bit-identical. The error is against an fp32 reference. The check is the one
  `bench.py` uses (`_check_output`): limit = max(10⁻³, 2 ULP of the largest output) + 10⁻³ relative.
  Every launch comes right after a large matmul, which is when the wrong rows appear.

| Path | S | Limit | M32 max | Without the fix: failed | Without: max | With the fix: failed | With: max |
|---|---:|---:|---:|---:|---:|---:|---:|
| bf16, default (zero origin) | 1024 | 0.0075 | 0.00320 | 0 / 40 | 0.00362 | 0 / 40 | 0.00362 |
| bf16, default (zero origin) | 2048 | 0.0055 | 0.00299 | 0 / 40 | 0.00205 | 0 / 40 | 0.00205 |
| bf16, default (zero origin) | 4096 | 0.0042 | 0.00149 | 0 / 40 | 0.00133 | 0 / 40 | 0.00133 |
| bf16, default (zero origin) | 8192 | 0.0025 | 0.00100 | 0 / 40 | 0.00095 | 0 / 40 | 0.00095 |
| bf16, `speculate=False` | 1024 | 0.0075 | 0.00320 | **17 / 40** | **0.352** | 0 / 40 | 0.00320 |
| bf16, `speculate=False` | 2048 | 0.0055 | 0.00299 | **26 / 40** | **0.518** | 0 / 40 | 0.00299 |
| bf16, `speculate=False` | 4096 | 0.0042 | 0.00149 | **29 / 40** | **0.147** | 0 / 40 | 0.00149 |
| bf16, `speculate=False` | 8192 | 0.0025 | 0.00100 | **29 / 40** | **0.095** | 0 / 40 | 0.00100 |
| fp16 (always online) | 1024 | 0.0010 | 0.00032 | **18 / 40** | **0.500** | 0 / 40 | 0.00032 |
| fp16 (always online) | 2048 | 0.0010 | 0.00026 | **16 / 40** | **0.314** | 0 / 40 | 0.00026 |
| fp16 (always online) | 4096 | 0.0010 | 0.00018 | **23 / 40** | **0.162** | 0 / 40 | 0.00018 |
| fp16 (always online) | 8192 | 0.0010 | 0.00011 | **26 / 40** | **0.121** | 0 / 40 | 0.00011 |

  - **Without the fix, the online pass fails the check.** 184 of 320 launches fail. The max error is
    0.03–0.52 per case, 36–1,800× the M32 error and about as large as the largest outputs. The table
    shows the worse of the two shapes.
  - **`bench.py` shows it too.** Its fp16 check (B1 H64 S8192) fails in 8 of 10 fresh processes without
    the fix and in 0 of 4 with it. One launch per process is checked, so it can also pass by luck.
  - **The mean error hides it.** Only 5–560 rows per failed launch are wrong. The mean rises by 0.1%–2.5% in
    11 of the 16 online cases, and at most 2× (fp16, S1024). Look at the max error.
  - **bf16 default is not affected.** 0 of 160 launches fail, with or without the fix. In 160 launches with
    forced reruns, no wrong row was seen, but the rerun pass has the same invalid instructions.
  - **With the fix, the error equals M32.** On the online pass max and mean errors are the same (within 2%).
    On the zero-origin pass the max error is 0.63–1.13× M32 and the mean is within 0.4%.

---

## 6. Control experiment: the same design on 32×32 (m32_v3)

`fmha_v4_m32_v3.py` is m16_v10 with only the MFMA-dependent parts changed:

- `instr_shape=[32,32,16]`;
- the fmha_v4 LDS padding (K `[[512,8]]`, V `[[512,32]]`);
- a VALU row sum instead of RSM.

RSM is twice as expensive on 32×32: the `ones` operand must be 32 wide, so half of each MFMA is
wasted. A VALU row sum is cheap there, because a row spans only 2 lanes. The first port kept RSM
(`m32_v3-rsm`) and ran 3.9% slower.

| Main loop, 2 tiles | MFMA | MFMA cycles | VALU (v_exp) | VGPR / spill |
|---|---|---|---|---|
| m16_v10 | 128 + 8 RSM | 2,176 | 96 (64) | 256 / 12 (rerun pass only) |
| m32_v3-rsm | 64 + 8 RSM | 2,304 | 96 (64) | 256 / 1 |
| m32_v3 | 64 | 2,048 | 159 (64) | 248 / 0 |

Geomean over the 8 power-bound cases of §5.1 (TF/GHz = TFLOPS ÷ mean XCD clock, the inverse of
cycles):

| | TF | XCD clock | TF/GHz |
|---|---|---|---|
| m16_v10 vs. m32_v3 | +11.4% | +9.5% | +1.8% |
| m32_v3 vs. m32_v3-rsm | +3.9% | +1.1% | +2.8% |
| m32_v3 vs. M32 | +0.1% | +5.3% | −5.0% |
| m16_v10 vs. m32_v3 at Fmax (B1) | −0.4% | −0.2% | −0.2% |

- **The MFMA shape costs almost no cycles when the design is held fixed.** All of m16_v10's +11.4%
  over m32_v3 is clock.
- **Zero-origin speculation does not help 32×32.**
  - On 32×32 the online max is cheap (1 permlane swap per row), and fmha_v4 already hides it in the
    VALU slots.
  - The rest of the v10 structure (Q re-read from LDS, 3-tile drain, end check) costs about 5%
    cycles. On 32×32 the clock gain does not pay for this.
  - m32_v3 therefore ties M32 overall (geomean +0.1%).

---

## 7. Platform notes: what actually limits the clock

### 7.1 MI350X at 1,000 W: board power

At 1,000 W the board cap acts first. VDD3 reads 216–221 A at S8192 and 191–195 A at S2048, and
at most 230 A in an MFMA loop, far from 300 A. The PPT counter is active 100% of the time in full FMHA
grids. The power row of §2.2 applies.

### 7.2 MI355X at 1,400 W: rail current and board power together

- **VDD3 is the rail that runs out first.** With 8 heads (B32 H8, S8192) the GFX rail VDD3 reaches
  ≈ 300 A while the board is still at 1,310–1,380 W. It reads 299–300 A whenever this case or the
  synthetic loop is clocked down, and ≤ 287 A at Fmax. The 300 A limit is inferred from the
  readings; AGT does not flag it.
- **With 64 heads or more the board does reach 1,400 W** at S8192. See the two head-count tables below.
- **It is a mixed limit.**
  - In FMHA the PPT counter is also active, 69%–83% of the time at B32 H8 S8192 and 26%–79% at
    S2048, so the power limiter acts as well.
  - At S2048 VDD3 reads 287–300 A and the board draws 1,324–1,390 W, because HBM/SoC/IO take
    51–83 W more than at S8192.
  - M32 on S2048 Stress sits at both limits at once: 300 A and 1,390 W.
- **The current limit shows up on two XCDs.** From 1,000 W to 1,400 W on the same MI355X card,
  with M32:
  - XCDs 6 and 7 gain only 14% in clock, while the other six gain 23%–31%.
  - XCDs 6 and 7 become the slowest, so they set TFLOPS.
  - m16_v10 lifts them by 20%. Its slowest XCD gains +20.4% over M32 at 1,400 W vs. +17.3% at 1,000 W.
  - The mean clock does not gain more: +15.6% vs. +18.1%.

  So the larger MI355X lead comes at least partly from *where* the limit acts, and the pure-TDC
  exponent of §2.2 is not proven by this data.

**Head count decides whether the board reaches 1,400 W.** S8192 Normal, B×H = 256, so work and total
memory are the same in every row. Warm card, GPU 1 (0000:15:00.0). XCD, AID (base dies) and HBM power
come from the `pm_metrics` energy counters. PPT is the share of time the board power limiter is
active. m16_v10 is the mean of a rising and a falling H sweep; M32 is one sweep.

| H | Heads per XCD | HBM BW | Board W | XCD W | AID + HBM W | PPT | VDD3 A | Mean MHz | m16_v10 TFLOPS | M32 board W | M32 TFLOPS | Lead |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.5 | 4% | 1,343 | 876 | 207 | 80% | 300 | 1,743 | 1,364 | 1,334 | 1,190 | +14.6% |
| 8 | 1 | 4% | 1,344 | 883 | 197 | 78% | 300 | 1,753 | 1,372 | 1,325 | 1,189 | +15.4% |
| 16 | 2 | 4% | 1,353 | 881 | 206 | 82% | 300 | 1,752 | 1,376 | 1,331 | 1,189 | +15.7% |
| 32 | 4 | 4% | 1,363 | 876 | 220 | 83% | 300 | 1,751 | 1,376 | 1,344 | 1,190 | +15.6% |
| 64 | 8 | 10% | 1,396 | 847 | 283 | 95% | 300 | 1,725 | 1,364 | 1,384 | 1,189 | +14.7% |
| 128 | 16 | 31% | 1,398 | 731 | 420 | 99% | 273 | 1,600 | 1,234 | 1,400 | 1,105 | +11.7% |
| 256 | 32 | 55% | 1,400 | 606 | 558 | 100% | 234 | 1,414 | 1,115 | 1,400 | 1,016 | +9.7% |

- **Rule.** Board = XCD + AID + HBM + other, and other is about 265 W (236–248 W at H ≥ 128). VDD3 at
  300 A holds the XCDs at about 880 W. So the board reaches 1,400 W only if AID + HBM draw at least
  1,400 − 880 − 265 ≈ 255 W.
- **H sets AID + HBM power.** `remap_xcd` gives each XCD H/8 heads. K and V of one head are 4 MB at
  S8192, so H heads keep 4·H MB in use. Up to H = 32 that fits in the 256 MB MALL and HBM is almost
  idle. H = 64 is just at 256 MB. Above it, K/V come from HBM. (The MALL step is inferred from the HBM
  bandwidth, not measured directly.)
- **Three regions.** H ≤ 32: current-bound, board below 1,400 W. H = 64: both limits at once.
  H ≥ 128: power-bound only; memory takes power from the XCDs, so VDD3, clock and TFLOPS all fall.
  Cycles stay within 1.3% in all rows.
- **1,400 W is not the fastest point.** TFLOPS is highest at H = 8–32, where the board is below the cap.
- **Other cards.** B1 H64 reaches 1,400 W on 7 of the 8 cards of the node; 0000:f5:00.0 reads
  1,386–1,394 W. A cold card reads up to 60 W less for the first 10–20 s.

**Power and current by batch size, sequence length and head count.** m16_v10, Normal, same card,
2026-12-28. Mean of a rising and a falling H sweep, 6 s per row and sweep. Figure 10 shows the trend, the
table below has the numbers.

![MI355X board power, VDD3 current and TFLOPS against the head count H for B 1 and 32 and S 2048, 4096 and 8192](images/m16_power/mi355x_h_sweep.svg)

*Figure 10. m16_v10 on MI355X at the 1,400 W cap, one group per B and S, H = 8 to 256 from left to right. S4096 and S8192, few heads: the XCDs draw 820–885 W and VDD3, one of the four GFX rails, sits near 300 A, so in most runs the current limits the clock (A) before the board reaches 1,400 W. Many heads: K and V no longer fit in the MALL, AID + HBM draw more, the XCDs and VDD3 get less, and the 1,400 W board limit acts instead (W). XCD = compute die, AID = base die, HBM = memory. A\*: the average is below 300 A, most likely only the peaks inside a launch reach it (inferred).*

Columns of the table:

- WGs = B·H·S/256 workgroups on 256 CUs. HBM BW = share of the HBM bandwidth in use.
- p95 = 95th percentile of the board power in 20 ms steps. PPT = share of time the power limiter acts.
- VDD0–VDD3 are the four GFX rails, SOC is the sum of the two SoC rails.
- Speedup vs. M32 = TFLOPS of m16_v10 ÷ TFLOPS of M32 (`fmha_v4.py`) − 1. It comes from a separate run on the
  same card, where both kernels ran one after the other on the same inputs. There m16_v10 was within 1.3% of
  the TFLOPS in this table. 16 of the B1 rows are the mean of two sweeps, the other rows are one sweep. Two
  sweeps differ by up to 3 points.
- Bold = at the limit: VDD3 at 300 A, or board power. Board power counts if the mean or the p95 reaches
  1,400 W, or if PPT is active at least 85% of the time while VDD3 is below 298 A.

| B | S | H | WGs | HBM BW | Board W, mean / p95 | XCD / AID / HBM W | PPT | VDD0 / 1 / 2 A | VDD3 A | SOC A | Mean MHz | TFLOPS | Speedup vs. M32 | Clock limited by |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2048 | 8 | 64 | 1% | 714 / 720 | 427 / 114 / 50 | 0% | 116 / 116 / 114 | 135 | 60 | 2,389 | 403 | −7% | none: Fmax |
| 1 | 2048 | 16 | 128 | 2% | 1,160 / 1,174 | 773 / 130 / 54 | 0% | 211 / 214 / 204 | 242 | 73 | 2,382 | 784 | 0% | none: Fmax |
| 1 | 2048 | 32 | 256 | 3% | 1,274 / 1,290 | 822 / 146 / 61 | 12% | 254 / 251 / 241 | 278 | 88 | 1,842 | 1,114 | +12% | current peaks* |
| 1 | 2048 | 64 | 512 | 13% | 1,358 / 1,371 | 815 / 181 / 113 | 53% | 250 / 252 / 240 | 279 | 123 | 1,839 | 1,110 | +12% | current peaks* |
| 1 | 2048 | 128 | 1,024 | 14% | **1,393 / 1,403** | 814 / 214 / 114 | 90% | 252 / 256 / 244 | 285 | 157 | 1,811 | 1,142 | +11% | board power |
| 1 | 2048 | 256 | 2,048 | 42% | **1,400 / 1,410** | 659 / 282 / 222 | 100% | 220 / 219 / 212 | 241 | 241 | 1,590 | 1,047 | +8% | board power |
| 1 | 4096 | 8 | 128 | 1% | 1,221 / 1,236 | 836 / 117 / 51 | 3% | 228 / 232 / 222 | 265 | 63 | 2,379 | 895 | +4% | none: Fmax |
| 1 | 4096 | 16 | 256 | 2% | 1,285 / 1,301 | 851 / 127 / 56 | 13% | 262 / 265 / 254 | 290 | 71 | 1,786 | 1,223 | +16% | current peaks* |
| 1 | 4096 | 32 | 512 | 7% | 1,351 / 1,365 | 851 / 151 / 87 | 45% | 263 / 268 / 255 | 293 | 93 | 1,781 | 1,232 | +16% | current peaks* |
| 1 | 4096 | 64 | 1,024 | 8% | 1,381 / 1,391 | 857 / 173 / 87 | 75% | 267 / 272 / 259 | **298** | 113 | 1,775 | 1,258 | +13% | VDD3 current |
| 1 | 4096 | 128 | 2,048 | 18% | **1,400 / 1,408** | 789 / 219 / 137 | 100% | 250 / 259 / 245 | 292 | 163 | 1,726 | 1,245 | +11% | board power |
| 1 | 4096 | 256 | 4,096 | 54% | **1,400 / 1,409** | 610 / 293 / 260 | 100% | 212 / 209 / 206 | 231 | 256 | 1,483 | 1,073 | +9% | board power |
| 1 | 8192 | 8 | 256 | 1% | 1,281 / 1,307 | 868 / 114 / 53 | 26% | 269 / 274 / 262 | **298** | 60 | 1,752 | 1,293 | +17% | VDD3 current |
| 1 | 8192 | 16 | 512 | 4% | 1,338 / 1,353 | 877 / 129 / 70 | 37% | 274 / 280 / 266 | **299** | 74 | 1,751 | 1,320 | +13% | VDD3 current |
| 1 | 8192 | 32 | 1,024 | 4% | 1,364 / 1,379 | 882 / 145 / 70 | 55% | 281 / 287 / 273 | **300** | 86 | 1,745 | 1,352 | +12% | VDD3 current |
| 1 | 8192 | 64 | 2,048 | 8% | **1,400 / 1,406** | 863 / 174 / 91 | 100% | 278 / 284 / 270 | **300** | 114 | 1,743 | 1,367 | +16% | VDD3 and board |
| 1 | 8192 | 128 | 4,096 | 31% | **1,400 / 1,419** | 730 / 230 / 189 | 100% | 238 / 245 / 236 | 273 | 179 | 1,601 | 1,237 | +12% | board power |
| 1 | 8192 | 256 | 8,192 | 55% | **1,400 / 1,418** | 608 / 294 / 260 | 100% | 212 / 211 / 205 | 234 | 256 | 1,416 | 1,114 | +10% | board power |
| 32 | 2048 | 8 | 2,048 | 14% | **1,396 / 1,404** | 844 / 168 / 123 | 93% | 257 / 263 / 251 | 294 | 113 | 1,852 | 1,175 | +9% | board power |
| 32 | 2048 | 16 | 4,096 | 14% | **1,400 / 1,405** | 843 / 169 / 125 | 99% | 259 / 265 / 251 | **298** | 114 | 1,852 | 1,193 | +7% | VDD3 and board |
| 32 | 2048 | 32 | 8,192 | 14% | **1,399 / 1,406** | 844 / 170 / 124 | 99% | 258 / 264 / 252 | **299** | 114 | 1,862 | 1,192 | +10% | VDD3 and board |
| 32 | 2048 | 64 | 16,384 | 14% | **1,398 / 1,407** | 824 / 190 / 125 | 96% | 255 / 261 / 248 | 297 | 132 | 1,829 | 1,183 | +9% | board power |
| 32 | 2048 | 128 | 32,768 | 14% | **1,371 / 1,392** | 779 / 218 / 125 | 87% | 242 / 250 / 236 | 285 | 160 | 1,780 | 1,153 | +10% | board power |
| 32 | 2048 | 256 | 65,536 | 39% | **1,386 / 1,412** | 650 / 283 / 217 | 95% | 217 / 215 / 210 | 244 | 241 | 1,589 | 1,043 | +7% | board power |
| 32 | 4096 | 8 | 4,096 | 8% | 1,382 / 1,392 | 878 / 142 / 95 | 74% | 277 / 282 / 269 | **300** | 88 | 1,784 | 1,308 | +13% | VDD3 current |
| 32 | 4096 | 16 | 8,192 | 8% | 1,379 / 1,388 | 875 / 142 / 94 | 77% | 277 / 282 / 269 | **300** | 88 | 1,785 | 1,309 | +13% | VDD3 current |
| 32 | 4096 | 32 | 16,384 | 8% | 1,378 / 1,388 | 859 / 157 / 95 | 86% | 273 / 279 / 266 | **300** | 99 | 1,778 | 1,311 | +14% | VDD3 current |
| 32 | 4096 | 64 | 32,768 | 8% | 1,354 / 1,387 | 822 / 179 / 94 | 91% | 261 / 270 / 256 | **299** | 118 | 1,754 | 1,284 | +12% | VDD3 current |
| 32 | 4096 | 128 | 65,536 | 23% | **1,373 / 1,410** | 735 / 228 / 161 | 96% | 244 / 241 / 241 | 271 | 174 | 1,633 | 1,216 | +13% | board power |
| 32 | 4096 | 256 | 131,072 | 53% | **1,381 / 1,414** | 596 / 293 / 260 | 96% | 208 / 204 / 200 | 229 | 255 | 1,442 | 1,062 | +8% | board power |
| 32 | 8192 | 8 | 8,192 | 4% | 1,349 / 1,358 | 884 / 124 / 75 | 80% | 284 / 290 / 277 | **300** | 71 | 1,754 | 1,378 | +16% | VDD3 current |
| 32 | 8192 | 16 | 16,384 | 4% | 1,346 / 1,361 | 873 / 132 / 74 | 88% | 282 / 288 / 274 | **300** | 77 | 1,755 | 1,382 | +15% | VDD3 current |
| 32 | 8192 | 32 | 32,768 | 4% | 1,345 / 1,374 | 859 / 149 / 74 | 92% | 279 / 286 / 271 | **300** | 89 | 1,750 | 1,380 | +16% | VDD3 current |
| 32 | 8192 | 64 | 65,536 | 13% | **1,373 / 1,407** | 812 / 187 / 119 | 97% | 266 / 267 / 259 | 296 | 127 | 1,678 | 1,341 | +17% | board power |
| 32 | 8192 | 128 | 131,072 | 31% | **1,368 / 1,401** | 705 / 236 / 190 | 96% | 241 / 239 / 233 | 262 | 183 | 1,555 | 1,231 | +15% | board power |
| 32 | 8192 | 256 | 262,144 | 54% | **1,389 / 1,406** | 596 / 296 / 264 | 98% | 210 / 208 / 203 | 229 | 259 | 1,398 | 1,106 | +10% | board power |

\* Both averages are below their limits, but the clock is below Fmax. These launches last 0.06–0.22 ms with
idle gaps in between, so the current most likely reaches 300 A only inside a launch (inferred).

- **Few heads, S4096 and S8192: current first.** VDD3 sits at 300 A and the XCDs at 820–885 W. AID + HBM
  draw only 170–270 W, so the board average stays at 1,280–1,380 W.
- **H = 256: board power only.** AID + HBM draw 500–560 W, the XCDs fall to 600–660 W and VDD3 to
  229–244 A. TFLOPS is 8–20% below the best H of the group. With a full grid (WGs ≥ 2,048), cycles per FLOP
  change by less than 5% within a group, so the loss comes from the clock, not from waiting for memory.
- **Speedup over M32.** 12–17% at S8192 up to H = 128, and 7–10% at H = 256 for every B and S, where HBM and the
  base dies take the power. With 128 workgroups or fewer (B1: H8 and H16 at S2048, H8 at S4096) m16_v10
  runs at Fmax and M32 within 8% of it, so the lower power of 16×16 helps little: −7% to +4%.
- **Where the board limit takes over.** B1: H = 128, 128 and 64 for S2048, S4096 and S8192. B32: H = 8, 128
  and 64. HBM traffic starts to rise when K and V in use (H·S·512 bytes) reach the 256 MB of the MALL:
  H = 256, 128 and 64 for S2048, S4096 and S8192.
- **B32 S2048 reaches 1,400 W already at H = 8.** Short sequences read and write more data per FLOP. HBM is
  at 14% and AID + HBM at 291 W. With B1 and few heads all test inputs fit in the MALL.
- **B32 with H ≥ 64: the mean is 9–37 W below the p95.** One launch takes 4–250 ms and the power drops at
  times within it, most likely when the faster XCDs wait for the slowest one (inferred).
- **Repeatability.** The two sweeps agree within 1.2% TFLOPS and 17 W for B32, and within 3.6% and 45 W for
  B1. The rising B1 sweep started with light loads, so the card was cooler.
- **Tensor size limit.** The kernel computes offsets in int32, so a tensor with more than 2³¹ elements (4 GiB
  in bf16) reads a wrong address and faults. B32 H256 S4096 and B32 H128/H256 S8192 were therefore run as 2
  or 4 launches over slices of the batch. `fmha_v4.py` and `fmha_v4_m16.py` compute offsets the
  same way.

### 7.3 Same script on both machines

`align_cmp.py` was run with the same 11 inputs and 4 rounds on both machines:

- **At 1,000 W on both machines** (MI350X and MI355X), cycles (slowest-XCD clock ÷ TFLOPS) agree
  within 1.0%, and m16_v10 leads m32_v3 by 11.4% on both (8-case mean).
- **At 1,400 W** the MI355X lead grows to 14.9%. Driver and power firmware still differ between the
  machines.
- **Open:** on MI350X at 128 WGs, m16_v10 runs at 92% of Fmax with only 801 W and no PPT activity.
  The cause is unknown.

### 7.4 Card-to-card variation at the same cap

- **Same firmware, different voltage.** The 8 gbt350 cards share VBIOS and firmware, yet need
  0.736–0.778 V at 1,400 MHz.
- **bg-1w300 needs more.** It needs 0.830 V at 1,400 MHz, about 80 mV more than the gbt350 average.
  It therefore runs about 12%–14% slower at 1,000 W (M32 S8192: ~1,164 vs. ~1,264 MHz mean). Its
  Fmax is the same (~2.2 GHz at low load).
- **The slowest XCD sets the run time.** M32 TFLOPS divided by the slowest XCD clock varies by only
  0.1% across the 8 gbt350 cards. Cards whose slowest XCD lags the mean more gain more from
  m16_v10.
- **α differs mainly through the voltage.** Use the α of the card class you ship on: 1.43 vs. 1.59
  over the capped band.
  - α = 1 + 2·(f/V)·(dV/df), so a lower voltage gives a higher α at the same mV/MHz slope. This
    explains about 0.05 of the 0.16 gap.
  - The rest comes from a steeper V-f slope on gbt350, whose cause is unknown.

![Voltage vs clock per card, and voltage at 1,400 MHz vs idle power](images/m16_power/vf_cards.png)

*Figure 11. Left: measured GFX voltage against clock, bg-1w300 and the 8 gbt350 cards. Right: the same cards at 1,400 MHz against idle board power (one idle reading per card).*

---

## 8. Pricing instructions, traffic and spills under the cap

### 8.1 Where can an instruction hide?

**Size of the co-execution window.** Back-to-back `v_mfma_f32_32x32x16_bf16` (32 cycles each) were
run with K independent `v_fma_f32` after each MFMA (8 VGPRs, no RAW hazards, no `s_nop`):

| K | 0 | 1–4 | 5–6 | 7 | 8 |
|---|---|---|---|---|---|
| Cycles per MFMA | 32.06 | 33.02–35.02 | 39.02 | 43.02 | 48.02 |

A 32×32×16 MFMA hides about 24 cycles of VALU, i.e. 6 VALU slots of 4 cycles each. Beyond that, each
VALU adds 4 cycles. A 16×16×32 MFMA (16 cycles) leaves 8 cycles, i.e. 2 slots. This is where the
"room" of §4.1 comes from.

Cycles added per 32×32 MFMA by 1 / 2 extra instructions. The test was run on bg-1w300 with 4 busy
CUs, at Fmax, so these are pure cycle effects.

| Instruction | Same wave (co-exec window) | Other wave (ping-pong) |
|---|---|---|
| `v_fma`, `v_cvt_pk_bf16`, `v_mov` | 0 / +1 | +2 / +2 |
| `s_mul` | 0 / 0 | 0 / 0 |
| `v_exp_f32` | +3 / +7 | +2 / +2 |
| `v_permlane32_swap` | +5 / +10 | +2 / +4 |
| `v_pk_fma_f32` | +7 / +17 | +13 / +21 |
| `ds_read_b128` | +19 / +28 | 0 / +6 |

- `v_pk_*` does not hide anywhere on gfx950.
- `ds_read` hides only behind the other wave, because a wave has to wait for its own data.
- Hiding removes the cycles, not the charge. In a deep cap, a hidden `v_fma` still costs
  τ/(τ+4) ≈ 40% of an exposed one (§2.5).

![Hidden VALU at constant cycles lowers clock and TFLOPS](images/m16_power/coexec_exp1.png)

*Figure 12. Exp. 1: K hidden `v_fma_f32` per MFMA at ~constant cycles, 1,000 W cap, near-constant operands (so the clock starts near Fmax). bg-1w300 (one run) and gbt350 (median of 8 cards, band = min–max), same binary. No cycles are added, yet clock and TFLOPS fall as hidden VALUs are added (−20% to −23% TFLOPS at K = 6 on 512×4).*

![Same VALU moved from the MFMA shadow onto the critical path](images/m16_power/coexec_exp2.png)

*Figure 13. Exp. 2: 4 MFMA + 24 VALU fixed, M of the 6 VALU per MFMA moved from the MFMA shadow onto the critical path. Moving them adds cycles and raises the clock; with 256×8 ping-pong, TFLOPS barely changes until the last step (M = 6). The 512×4 series zigzags, so this test is weak; the pure `s_nop` series of §2.5 is the clean one.*

### 8.2 Spills and off-XCD traffic

Synthetic kernel already on the 1,000 W cap, pushed from 0 to many spills (model in §2.7). The
results are the same on bg-1w300 and all 8 gbt350 cards.

| Spill kind | Latency L | Uncore steal S | XCD charge R |
|---|---|---|---|
| scratch, footprint in L2 | 48%–66% of the loss | ≈ 0 | 14%–42% |
| scratch that leaves the XCD | 46%–60% | 38%–45% | 5%–13% |
| AGPR copies | ~55% | 0 | ~45% |
| hidden traffic that misses L2 | 5%–15% | 75%–100% | 7%–21% |

![Spill sweep: TFLOPS, power by domain, split](images/m16_power/spill_sweep.png)

*Figure 14. (a) TFLOPS against live values. Scratch spills collapse throughput both capped and uncapped (latency), while AGPR copies cost ≤ 6%. (b) Power by domain at 256 CUs: the socket stays at the cap; once scratch bytes leave the XCD (≥ 144 B/lane), AID and HBM take 150–340 W from the XCDs, yet the clock (numbers on top) rises, because stalls dilute the MFMA activity. (c) Split of Δ ln TFLOPS per point. Dots: measured; diamonds: predicted with no fitted parameter.*

![Hidden memory traffic: L2 hit vs miss](images/m16_power/spill_traffic.png)

*Figure 15. (a) Throughput against hidden 256-B memory ops per wave-iteration. Capped, L2-missing traffic costs 5%–60%; the same 1 GB-ring traffic uncapped (64 CUs, dashed) costs almost nothing until the memory system backs up. (b) Split: L2-hit traffic pays latency and XCD charge only; L2-missing traffic is dominated by the uncore steal. (c) For points with little cycle change, the slowest-XCD clock follows the XCD budget with slope 1/α.*

![Spill results on 8 gbt350 cards vs bg-1w300](images/m16_power/spill_cards.png)

*Figure 16. (a) TFLOPS relative to no spill against live values, 256 CUs capped: the 8 gbt350 curves (orange) lie on the bg-1w300 curve (blue). (b) Split of Δ ln TFLOPS per level; left bar bg-1w300, right hatched bar gbt350 median; the error bar on the measured dot spans the 8 cards. (c) Hidden 256-B memory ops per wave-iteration: traffic that misses L2 (1 GB ring, solid) costs the same on every card; L2 hits (dashed) cost little.*

- **0.5 scratch op per wave-iteration already costs −8.1%.** That is one load and one store per
  16 MFMAs. Register count alone is free: 250–256 VGPRs without loop spills cost 0%.
- **The clock misleads.** The worst spill point runs at 1,493 MHz, faster than the 1,333 MHz of
  the no-spill kernel, yet delivers ×0.29 of its TFLOPS. Stalls dilute the MFMA activity and hide
  the steal.
- **Off-XCD bytes are expensive.** A byte that misses L2 costs about 200 pJ, one that hits L2 about
  8 pJ. Fully hidden store + load traffic that misses L2, at 1 op per wave-iteration, still costs −28.7%
  ln TFLOPS through the steal alone.
- **Price list in idle-cycle equivalents:**

  | Placement | Idle-cycle equivalent |
  |---|---|
  | recompute | ≈ 3 per VALU |
  | AGPR copy | ≈ 3 |
  | LDS | `ds_read_b128` τ 6.4, plus a write |
  | scratch op in L2 | 110–230 |
  | scratch op that leaves L2 | 230–390 |

![Price ladder of instruction and spill placements](images/m16_power/spill_ladder.png)

*Figure 17. Price of each placement. The power part (solid) is paid even when the latency is hidden; the hatched part is the exposed cycles measured in this code. Compute and LDS rows are τ from §2.5; spill and memory rows come from the spill study (base C₀ = 290 cycles, 2 waves/SIMD; 146 cycles, 1 wave/SIMD for AGPR copies).*

### 8.3 Scheduling rules that follow

1. **Check the regime first.** Below `N*` (§2.6), every τ is 0 and only the critical path counts.
2. **Hide when the same instruction would otherwise be exposed.** But hidden ≠ free under the cap.
3. **Keep added bookkeeping only if it pays.** Instructions added to remove stalls (pipelining,
   split waitcnts, LDS re-reads) stay only if the stall cycles saved on the slowest wave exceed
   `Σ τ_i`.
4. **Delete redundant hidden work in this order:** LDS traffic first, then fp32 VALU. SALU is not
   worth touching. A skipped critical-path MFMA is worth 32 issue cycles + τ ≈ 72 cycles on
   bg-1w300.
5. **Treat a scratch op in a capped main loop as a bug.** If registers overflow, prefer recompute or
   AGPRs (1 wave/SIMD, 512 registers) over scratch.
6. **Judge by TFLOPS and the cycle/clock split, never by the clock alone.**
7. **Do not trust per-region slack averaged over the whole loop.** Budget VALU per `s_barrier` phase:
   a loop with 512 cycles of average slack can still have phases that are 100% full.
8. **Gate `s_nop` pacing by MFMA shape.** Two `s_nop 7` in the mem stage help 32×32 (they delay LDS
   returns past the head of the dot cluster). On 16×16 they inject pure stall; gating them to
   windows > 8 cycles cut 63 cycles per 2 tiles.

---

## 9. Selection rules and open questions

| Regime | Use |
|---|---|
| ≥ 160 busy CUs on average (S ≥ 2048 with B·H large enough), bf16 | **m16_v10** |
| ~128 busy CUs | tie within ~4%; either |
| ≤ 64 busy CUs (decode, small batch) | **M32** (`fmha_v4.py`) |
| fp16, or scores beyond the bf16-safe range (≈ ±60…127 log2) | M32, or m16_v10 with its online rerun (~2.1× for those CTAs) |

**Open questions.**

- Not measured: causal attention, D = 64 / 256, and several kernels sharing one GPU.
- Not proven: that the main loop is shortest. The gap to the MFMA bound is 11% (§5.5).
- Not measured: `C_eff` of m16_v10 on MI355X. The measured clock ratio there (1.13–1.19) is below
  the 1.23 predicted from v7's `C_eff` ratio.
- A host-side switch to M32 for small grids would cover the small-grid losses. It is not implemented.

---

## 10. History of the 16×16 kernels

The intermediate kernels were removed from the tree after this note was written. They remain in git
history:

| Kernel(s) | Idea | Commit |
|---|---|---|
| `fmha_v4m16.py` | rebuilt first 16×16 port of fmha_v4 (online softmax): ρ_C ≈ 1.35, lost −4.8% | 1be85dd |
| `fmha_v4_m16_v1.py` | zero-origin pass + end check + in-kernel rerun, range `2⁻¹⁰ … 2¹⁸` | 1be85dd |
| `fmha_v4_m16_v2.py` | adds a sampled probe and an early online softmax for Stress | 1044beb |
| `fmha_v4_m16_v3.py`, `v4` | scalar-seeded probe, tile-local split high/low Stress pass | 985cdb4, 13eeb41 |
| `fmha_v4_m16_split.py` | shared split-pass helpers for v3–v7 | 985cdb4 |
| `fmha_v4_m16_v5.py`, `v6` | inline guard-miss replay, unified v6, `s_nop` pacing gated in LlirSched v16 | b9a4e40, 657b798 |
| `fmha_v4_m16_v7.py` | zero-spill compact queue, 5 dispatches, 16 MiB workspace | 8f1273d |
| `fmha_v4_m16_v8.py` | self-contained general v7 | 29e49dd, 30d501b |
| `fmha_v4_m16_v8_opt.py`, `fmha_v4_m16_v9.py` | v8 tuning and the single-kernel r1–r3 rewrites that led to v10 | d2a79d4 |
| `fmha_v4_m32_v1.py`, `fmha_v4_m32_v2.py` | 32×32 ports of the v7 design (probe, split Stress pass, repair dispatches); superseded by `fmha_v4_m32_v3.py` (§6) | 29e49dd |

The full investigation, including the bilingual write-up, figures and raw data, lives outside this
repository with the #2275 working files (`fmha-scheduling.html` and its evidence folders).
