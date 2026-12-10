# Qwen4-35B-A3B MI100: rc5 W4 vs W8 and the W4 MoE limit (2026-12-09)

All timings: 150 W cap, TP4, warmed, median TPOT, one boot per cell unless stated. Boot-to-boot noise is 0.3-0.4 ms.
Image for rc5 and W8: `v0.35.0rc0.dev-qwen4-r7rc5-serve` (42c4c8787509).

## 1. Summary

- **rc5 is numerically exact and much faster than rc4 for W4 at high concurrency.** Every rc5 output is bit-identical
  to rc4 W4 (dump windows 104/104, greedy 64/64, unit tests 159 passed). W4 c32 TPOT went from 50.55 to 40.15 ms
  without MTP (−21 %) and from 66.53 to 41.54 ms with MTP (−38 %).
- **The target "W4 >= W8 at every concurrency" is met at c1 and not met at c32.** Without MTP, W4 is 3 % slower at
  c32. With MTP, W4 is 17 % slower at c32.
- **No int4 kernel on gfx908 closes the c32 MTP gap.** The open sweep of the int4 Triton MoE kernel (P1 step 0) found
  no config that reaches the W8 time per MoE layer at M 64-256 (int4 is 1.33-1.42x W8). Item 2 (Triton int4 above
  M 34, opt-in, numerics change) is the fastest W4 option at c32 MTP (38.25 ms), still 8 % behind W8.
- **W8 config to use:** GPTQ 8-bit on the CK path, image `v0.35.0rc0.dev-qwen4-r7rc5-serve` (42c4c8787509), TP4,
  `--attention-backend TRITON_ATTN`, MTP on: `--speculative-config '{"method":"qwen4_exp_mtp","num_speculative_tokens":3}'`
  `--max-model-len 32768`, env `VLLM_GFX908_GDN_FUSED_SPEC=1`, 150 W cap. It is the fastest path at c32 (35.47 ms);
  W4 rc5 is the fastest at c1 (8.86 ms MTP).
- MTP heads on both Hub repos are Qwen's 12-07 update (HF commits 8dfd4078 W4, 77544944 W8).

## 2. Side-by-side (TPOT ms median; output tok/s where measured)

| Path | no-MTP c1 | no-MTP c32 | MTP c1 | MTP c32 | GSM8K c64 8-shot |
|---|---:|---:|---:|---:|---|
| W4 base (rc4, exact) | 10.34 | 50.55 / 608 | 8.62 | 66.51 / 450 | 90.4 % (452/500) |
| **W4 rc5 (exact, default)** | **10.50** | **40.15 / 760** | **8.86** | **41.54 / 706** | 90.4 % by bit-identity to base |
| W4 item 2 (opt-in, Triton int4 above M 34) | 10.61 | 51.13 / 572 | 8.50 | 38.25 / 739 | 90.0 % (450/500); McNemar vs base p = 0.845 |
| W8 (CK path) | 12.76 (re-time) | 38.86 / 787 (re-time) | 9.66 | 35.47 / 751 | 88.2 % (441/500, 12-08 r7c8-ck-ll) |
| **W4 rc5 / W8** | **0.82** | **1.03** | **0.92** | **1.17** | |

Different boots and hives: differences under 0.4 ms are noise. Item 2 no-MTP c32 runs the same HIP kernel as base
(decode M 32 <= 34), so it equals base within noise. W8 no-MTP cells are from a clean re-time boot.

## 3. rc5 gate verdicts

| Check | Result |
|---|---|
| Unit tests in the image | PASS, 159 passed, 0 skipped |
| Dump windows W8 / W4 | PASS 104/104, PASS 104/104 |
| Greedy c1 W8 / W4 | PASS 64/64, PASS 64/64 |
| PLE host memory | PASS, max worker RssAnon 15.09 GiB |
| Hit counter | FAIL as filed (the clause assumed one decode M per window). Per actual step M: PASS on all 4 W4 windows (128/128, 130/130, 50/50, 76/76 steps). |

## 4. Why W4 trails W8 at c32 MTP, and P1 step 0

rc5 gate traces, c32 MTP decode, rank 0: kernel time per output token W4 1.700 ms vs W8 1.329 ms (+0.371). The MoE
term is +0.244 ms/token: W4 runs the grouped GEMV plus two split-K reduce kernels (889 ms), W8 one Triton fused-MoE
GEMM (430 ms). W4's dense quant GEMV is faster than W8's (−0.097 ms/token).

**P1 step 0 (measure only; rules filed first): FAIL, 0 of 3 M pass.**
Criterion: int4 open pick <= served W8, per MoE layer (w13 + w2), median of 3 routing seeds.

| M (tokens/step) | int4 open best | int4 served (item 2) | W8 served | int4 / W8 | rel_rms vs fp64 |
|---:|---:|---:|---:|---:|---:|
| 32 (context) | 774 µs | 814 µs | 566 µs | 1.37 | 2.37e-3 |
| 64 | 909 µs | 948 µs | 681 µs | 1.33 | 1.67e-3 |
| 128 | 1132 µs | 1138 µs | 797 µs | 1.42 | 1.67e-3 |
| 256 | 1200 µs | 1209 µs | 869 µs | 1.38 | 1.67e-3 |

852 configs timed per M (stage 1 tiles x warps, stage 2 GROUP_M x waves x kpack x stages), 0 invalid. The open search
gains only 0.5-4 % over the config the serve already uses. **No int4 Triton config on gfx908 reaches W8 per layer, so
W4 < W8 at c32 MTP with today's kernels.** P2 (fold the w13 silu reduce into the w2 GEMV, exact) was analysed and
dropped: with the served split of 40, every w2 block would re-read its K-slice of all 40 partials, about 2x the reads
of the reduce kernel it removes.

## 5. Provisional 12-tier finals, rc5 W4 (hive 1)

- no-MTP: single user 10.79 ms, decode stress 10.43, c32 38.79, c64 63.97, c128 110.83; no preemptions.
  Tier 2 "Long Context (16K)": **not measured**.
- MTP: single user 8.57, decode stress 7.73, c32 34.13 / 540 tok/s, c64 63.15.
  - tier 2 Long Context (16K): 16.21 ms (mean 15.90) / 152 tok/s (re-time);
  - tier 5 c=2: 11.05 ms (mean 11.21) / 155 tok/s (re-time);
  - tier 11 c=128: **not measured**.
- W8 12-tier finals on rc5: not run.
