# Achievements log

Verified results only: re-measured (≥2 process launches or `moelab.compare`), guard ok. Newest first.
Entries that do not meet this rule are marked in place (see the 2026-11-10 verification pass).
Hardware: Apple M4 Pro, 48 GB, unless stated. Details and caveats: `docs/RESULTS.md`.

## 2026-12-23 — correction: Qwen4 is about 1.4x against a tuned MLX, not 1.6x

The 1.58-1.60x of round 35 holds at MLX's default buffer limits. With larger limits plain mlx-lm gets faster by itself, and our kernels gain almost nothing from them. Context 46, same bits in every run, M4 Pro on battery. `runs/r41/`.

| limits (ops / MB) | stock | all kernels | gain |
|---|---|---|---|
| 50 / 50 (default), two launches | 17.68 / 16.63 ms | 11.06 / 10.72 ms | 1.60x / 1.55x |
| 200 / 2048, two launches | 14.97 / 15.19 ms | 10.55 / 10.88 ms | **1.42x / 1.40x** |
| 1000 / 4096, one launch | 14.96 ms | 10.67 ms | 1.40x |

- **Model:** the real Qwen4 with only the first 10,007 rows of each n-gram table: 20 GB, not 32. The layers, weights and kernels are the real ones. The whole model at tuned limits is not measured: the guard stopped that run while loading, because swap grew.
- **Long context is open:** at 4033 tokens the tuned runs were stopped twice at the 23 GB limit, because large buffers hold more memory in the prefill. The 1.66-1.67x at 4033 is a default-limit number.
- **Noise:** the default-limit runs were noisy (stock 16.6 to 18.6 ms).
- **Rule from now on:** report both baselines, default and tuned.

## 2026-12-23 — full Qwen3.6-35B-A3B: attention kernel 1.04-1.05x, all kernels 1.18x against a tuned MLX

Real model, 4-bit, M4 Pro on battery, MLX 0.33.0, same bits in every run, peak 19.8-21.5 GB, swap unchanged. `runs/r40/`.

**The small mlx-lm change alone** (`scripts/r38_real.py`, two launches each):

| prompt | main | change | gain |
|---|---|---|---|
| 64 tokens | 11.21 / 11.25 ms | 10.70 / 10.72 ms | 1.047x / 1.046x |
| 2048 tokens | 11.51 / 11.55 ms | 11.03 / 11.07 ms | 1.043x / 1.044x |

**All kernels, context 46, by MLX buffer limits** (ops / MB; one launch, two for the last row):

| limits | stock | attention | attention + MoE | whole step |
|---|---|---|---|---|
| 50 / 50 (default) | 11.11 ms | 1.043x | 1.184x | 1.235x |
| 50 / 2048 | 10.84 ms | 1.052x | 1.166x | 1.208x |
| 200 / 2048 | 10.66 / 10.63 ms | 1.038x | 1.137x / 1.134x | 1.182x / 1.176x |

**Best against best: 10.63-10.66 -> 8.97-9.00 ms, about 1.18x** for the whole step and 1.14x for the two blocks. The 1.23x of round 34 holds only at the default limits.

## 2026-12-23 — MLX sometimes copies the KV cache for one token (cause of a shrinking gain)

- **Seen:** on the real Qwen3.5-2B the one-kernel attention gave 1.04x at 64 tokens and 1.01-1.02x at 2048. The kernel does the same work at any length.
- **Cause:** a command buffer keeps its inputs alive until it finishes. If it still holds the KV cache, the next token cannot write in place and MLX copies the array. Fewer ops per token mean fewer, longer buffers.
- **Check:** with `MLX_MAX_OPS_PER_BUFFER=25` the gain at 2048 is back at 1.038x (one launch per setting). In a plain attention model (1.7B shape, 512 tokens) the default limit copies 3-5 key arrays per token and 25 copies none: 5.00 / 5.03 -> 4.69 / 4.69 ms, two launches. At 1024-4096 tokens the difference is about 2%, at 8192 about 1%. `scripts/r39_copy.py`, `runs/r39/`.
- **Not separated:** how much of the 6% is the copy and how much is the more frequent commit.
- **Prior art:** the limits are discussed in mlx#4521 (other direction: larger limits are faster on launch-heavy models). I found no report of the copies; keyword search only.

### Our gains against a tuned baseline (stand-in, context 46, one launch per setting)

mlx#4521 reports that on an M5 Max a larger MB limit takes away most of the gain of fused expert kernels. On the M4 Pro:

| ops / MB limit | stock | attention kernel | MoE block | both |
|---|---|---|---|---|
| 50 / 50 (default) | 10.97 ms | 1.041x | 1.120x | 1.183x |
| 50 / 2048 | 10.74 ms | 1.045x | 1.100x | 1.159x |
| 25 / 2048 | 10.80 ms | 1.048x | 1.099x | 1.161x |
| 200 / 2048 | 10.66 ms | 1.038x | 1.091x | 1.138x |

**Best against best: 10.66 -> 9.27 ms, 1.15x.** The older full-model results (Qwen4 1.58-1.67x, Qwen3.6 1.23x) were measured at the default limits only. Both are now checked in the entries above.

## 2026-12-23 — one-kernel attention as a small mlx-lm change, on a real model

`gated_delta_net_step`, for Qwen3.5 and Qwen3.6. Real Qwen3.5-2B, 4-bit, MLX 0.33.0, M4 Pro: 1.038x / 1.040x at a 64-token prompt (two launches), 1.03x at 1024, 1.01-1.02x at 2048; 1.032-1.042x over a 1024-token answer. Stand-in of the Qwen3.6 shape at 4000 tokens: 1.041x / 1.039x. Same bits everywhere. 31 of 31 broken versions are caught; 11 tests pass on MLX 0.33.0 and 0.32.4. `scripts/r38_*.py`, `runs/r38/`.

- **Prior art:** closed PR mlx-lm#1741 fused the convolution part for 1.7-2.2%.
- **Not checked:** other chips. The full Qwen3.6 is in the entry above.

## 2026-12-23 — linear attention of Qwen3.6 in one kernel, and the gain over a long answer (stand-in)

One kernel does everything between the four projections and `out_proj` for one token. It never reads quantized weights. `scripts/r37_one_kernel.py`, `runs/r37/`. Stand-in of the Qwen3.6 shape with repeated layers, M4 Pro, MLX 0.33.0, two launches each.

| what | gain | same bits |
|---|---|---|
| one kernel, no weight decoding | 1.043x / 1.047x | yes |
| two kernels with weight decoding (round 26) | 1.034x / 1.041x | yes |
| one kernel + MoE block, answer of 768 tokens | 1.183x / 1.185x | yes |

- **The gain does not fade in a long answer:** 1.180-1.187x in each stretch of 128 tokens, both launches.
- **Not checked yet:** the full Qwen3.6, other weight formats, other chips.

## 2026-12-23 — Qwen3.6, piece by piece: two blocks alone give 1.18x of the 1.23x, bit-identical (stand-in)

Which piece would be worth a small pull request? Each arm replaces one block's `__call__` for one token and leaves the rest of mlx-lm (main bd0c171, with its packed delta kernel) as it is. `scripts/r36_parts.py`, `runs/r36/`. Two launches at context 46, one at 4000.

| piece | context 46 | context 4000 | same bits |
|---|---|---|---|
| attention block (linear attention) | 1.04x / 1.04x | 1.04x | yes |
| MoE block | 1.13x / 1.12x | 1.12x | yes |
| both blocks | 1.18x / 1.17x | 1.17x | yes |
| whole step of round 34 | 1.23x / 1.23x | 1.22x | yes |
| mlx-lm #2053 (experts) | 1.05x / 1.05x | - | no |
| mlx-lm #2053 + #2054 (experts, router) | 1.12x (one launch) | 1.11x | no |
| layers traced once, no kernel of ours | 1.00x / 1.00x | - | yes |

- **The MoE block is no faster than #2053 + #2054 in a way that matters:** 9.78 against 9.85 ms. Its advantage is equal bits. Different bits in #2053 and #2054 are not an error; they are tested against float32.
- **Nobody has the attention block open,** and it adds to either MoE version.
- **Tracing the layers does nothing here,** as on Qwen3-MoE. On Qwen4 it gave 1.06-1.09x.

## 2026-12-23 — the whole Qwen4-35B-A3B at default MLX limits (about 1.4x against tuned limits): 1.58-1.60x on a short chat, 1.66-1.67x at 4033 tokens, bit-identical

All kernels of rounds 26 to 34 on the whole 4-bit model (31.3 GB, nothing cut), one chat, the whole step from token to token, 4 rounds of 64 tokens. Two launches. `scripts/r29_time.py`, `runs/r35/whole_1.json`, `whole_2.json`.

| arm | context 46, ms | gain | context 4033, ms | gain |
|---|---|---|---|---|
| stock mlx-lm | 16.79 / 17.05 (59 tok/s) | 1.00x | 18.89 / 19.14 (53 tok/s) | 1.00x |
| round 26 | 11.74 / 11.78 | 1.43x / 1.45x | 13.24 / 13.36 | 1.43x / 1.43x |
| all kernels | 10.59 / 10.68 (94 tok/s) | **1.58x / 1.60x** | 11.41 / 11.50 (87 tok/s) | **1.66x / 1.67x** |

- **Bits:** tokens, log-probabilities and caches equal stock in both launches and at both contexts.
- **Quiet:** the rounds of an arm agree within about 1%. Chrome closed, on power, swap unchanged (6049 MB), peak 32.5 GB.
- **Holds for** this GPU (M4 Pro), macOS 26.6.2, MLX 0.33.0, one chat, decode only. Not compared in speed with oMLX or mlx-serve.
- **Cut tables, for smaller machines:** with the n-gram tables cut to 10,007 rows the same test needs 21 GB and gives 1.53x / 1.54x and 1.63x / 1.63x (`TRIM=1`, `runs/r35/full_*`). So the cut makes the gain look smaller, not larger.

## 2026-12-22 — all 40 layers of the real Qwen4 are bit-identical, checked in 1.8 GB instead of 33 GB

A layer needs only the output of the layer before it. So the check keeps one real layer in memory: a real text through stock, the next 32 tokens through all kernels of rounds 26 to 34, then the next layer. `scripts/r35_layers.py`, `r35_lookup.py`, `runs/r35/`.

| context | layers equal (outputs and caches) | logits that differ | peak memory |
|---|---|---|---|
| 46 | 40 of 40 | 0 | 1.5 GB |
| 4000 | 40 of 40 | 0 | 1.8 GB |

- **It can fail:** with a broken expert sum all 3 tested layers differ, from layer 0 on.
- **It is the real model:** the mean probability of the real next word piece is 0.33 at context 4000 (chance: 0.000004).
- **The n-gram tables (12 GB) stay on disk.** Both arms read the same rows, so the row numbers of the lookup kernel are checked apart, at the real table sizes: 0 of 32,128 differ, 3 broken versions caught.
- **Speed:** the entry above.

## 2026-12-22 — full Qwen3.6: 1.23x with the attention state written every 4th token, bit-identical

Every linear-attention layer reads and writes a 2.1 MB state for each token. Now it writes only every 4th token. In between, the kernel gives out what changed (the key, the correction and the decay of each head, 20 KB) and the next tokens repeat those updates in registers, in the same order and rounding. The layers write in turns. Same machine and model as below; two launches. `scripts/r34_*.py`, `runs/r34/`.

| arm | context 46, ms | gain | context 4000, ms | gain |
|---|---|---|---|---|
| stock mlx-lm | 10.95 / 10.97 | 1.00x | 11.53 / 11.56 | 1.00x |
| round 33 | 9.16 / 9.17 | 1.20x / 1.20x | 9.74 / 9.78 | 1.18x / 1.18x |
| + late state | 8.90 / 8.92 (112 tok/s) | **1.23x / 1.23x** | 9.47 / 9.50 (105 tok/s) | **1.22x / 1.22x** |

- **Bits:** tokens, log-probabilities and caches equal stock on the full model. Layer by layer, the state is compared after each of 24 tokens: 0 differences. 4 broken kernels, 4 caught (`check.txt`).
- **The estimate was too low:** 0.16 ms from parts, 0.26 ms measured.
- **Rhythm (stand-in, one launch each):** every 2nd token 8.98 ms, 3rd 8.89, 4th 8.87, 6th 8.88.
- **The price:** between writes the cache is behind. `flush()` must run before other code reads, saves or trims it.
- **The idea is not new.** DeltaLog (arXiv 2608.15533, August 2026) defers the same state write, also on Qwen3.6-35B-A3B: a dense base and a log of small updates, merged every 8th token. I built this before finding the paper.
- **What differs here:** DeltaLog sums the log in closed form and calls its results "tolerance-equivalent" (output error up to 0.3%); here the updates are replayed in the original order and the bits are equal. DeltaLog reports 64 to 256 conversations on an H200 (1.08-1.20x per token), no result for one conversation; here it is one conversation on Apple. No mention of layers writing in turns was found there.

**The same on Qwen4 (stand-in, two launches; bits on the real layers above, full-model time pending).** Tokens, log-probabilities and caches equal stock.

| context | stock | round 33 | + late state | gain |
|---|---|---|---|---|
| 46 | 15.61 / 15.60 | 10.77 / 10.73 | 10.43 / 10.44 | **1.50x / 1.50x** |
| 4033 | 17.61 / 17.55 | 11.54 / 11.53 | 11.27 / 11.20 | **1.56x / 1.57x** |

## 2026-12-22 — full Qwen3.6: 1.20x with the shared expert running during the router, bit-identical

The two router launches read almost nothing, so the memory waits. The shared expert does not depend on the router: its gate and up rows now run beside the router matmul, its down rows beside the top-8 choice. Same arithmetic, another launch. Same machine and model as the entry below; two launches. `scripts/r33_*.py`, `runs/r33/`.

| arm | context 46, ms | gain | context 4000, ms | gain |
|---|---|---|---|---|
| stock mlx-lm | 10.99 / 10.97 | 1.00x | 11.53 / 11.50 | 1.00x |
| kernels of round 31 | 9.40 / 9.39 | 1.17x / 1.17x | 9.92 / 9.93 | 1.16x / 1.16x |
| + overlap | 9.20 / 9.17 (109 tok/s) | **1.20x / 1.20x** | 9.69 / 9.73 (103 tok/s) | **1.19x / 1.18x** |

- **Per block:** 98.9 -> 94.1 and 97.6 -> 92.8 us on uncached weights.
- **Bits:** tokens, log-probabilities and caches equal stock at both contexts. 7 broken kernels, 7 caught (`check.txt`), with 2000 shared gates compared one by one.
- **Prior art (three sources read, not a full search):** hiding small work behind the weight stream is known. MonoMoE (arXiv 2609.04244) does it inside one kernel and shows a baseline where the shared expert's gate runs beside the expert projections. TensorRT-LLM plans to run the router beside the first expert product. None of the three describes the shared expert running during the router.

**The same on Qwen4 (stand-in, two launches): about 1% more.** Here the router reads its bf16 weights as stored and widens them itself, so the second copy in float32 is not needed. Full model pending.

| context | stock | all kernels so far | + overlap | gain |
|---|---|---|---|---|
| 46 | 15.52 / 15.61 | 10.84 / 10.83 | 10.72 / 10.72 | **1.45x / 1.46x** |
| 4033 | 17.51 / 17.48 | 11.61 / 11.59 | 11.49 / 11.48 | **1.53x / 1.52x** |

Bits equal, 6 broken kernels caught (`check_qwen4.txt`). One of them, a more precise `exp`, passed the first test: the rounding of the block's output hid it. The weights are now also compared in float32.

**Dropped (round 32): coded scales in the whole step.** Same bits, but 9.47 -> 9.77 ms on the stand-in. The expert kernels lose 316 us per token; everything else together gains about 90 us, 1%. `r32_ablation.py`, one launch.

## 2026-12-22 — the kernels carry over: full Qwen3.6-35B-A3B, one chat, 1.15-1.16x faster, bit-identical

The full 4-bit model (`mlx-community/Qwen3.6-35B-A3B-4bit`, 20.4 GB) on real text. M4 Pro on mains, macOS 26.6.2, MLX 0.33.0, mlx-lm main bd0c171, Chrome open but idle, swap did not move, peak 20.4 GB. Greedy, 3 interleaved rounds of 64 tokens, two launches. `scripts/r31_*.py`, `runs/r31/`.

ms per token (tok/s), launch 1 / 2:

| arm | context 46 | gain | context 4000 | gain |
|---|---|---|---|---|
| stock mlx-lm | 10.73 / 10.95 (92) | 1.00x | 11.49 / 11.49 (87) | 1.00x |
| kernels + traced layers | 9.24 / 9.43 (107) | **1.16x / 1.16x** | 9.95 / 9.94 (101) | **1.15x / 1.16x** |

- **Bits:** 64 tokens, their raw log-probabilities and all cache arrays equal stock at both contexts. 40 of 40 layers on the fast path.
- **The checks can fail:** 11 broken kernels, 11 caught (`check.txt`). The first version of the test missed one: the shared gate is one number per block, so 48 cases were too few; it now has 3000.
- **What had to change:** silu instead of sigmoid in the gated norm, an 8-bit router, softmax before the top 8, bf16 expert weights and sums. No hyper-connections. About 200 lines.
- **Why less than on Qwen4 (1.43x):** Qwen3.6 has fewer small operations. A token must read 1.80 GB, 7.9 ms at 228 GB/s (`r31_floor.py`). Stock has 3.0 ms above that, the kernels 1.5 ms. On Qwen4 it is 7.8 ms and 2.7 ms.
- **Not measured:** other chips, sampling, batches, other engines. The prompt is not faster.

### Tried on the way

- **The scales of MLX 4-bit weights are redundant.** `mx.quantize` stores bias = the edge of a group and scale = bf16(edge / whole number). Checked: all 580 million groups read from Qwen4 and all 510 million of Qwen3.6 follow this or have bias 0. A 4-bit code can replace the 16-bit scale: 4.2% fewer bytes, same weights. Whether this is known was not searched.
- **It saves about 3% of a matmul, same bits.** With a table of reciprocals: lm_head 1104 -> 1068 us, `in_proj_qkv` 50.2 -> 48.6, `out_proj` 31.7 -> 30.7. With a division instead of the table everything gets slower. In the whole step it did not pay off (round 32, above).
- **A wrong conclusion, corrected the same day.** The first test read one matrix again and again, so it sat in a cache, and there the coded scales looked slower on small matrices (23 -> 26 us). With a new layer each step, as in the model, they win (`r31_cold.py`, two launches).
- **Writing the attention state later:** the write costs 10 us per layer, replaying a missed step 1-2 us. Built in round 34, above.
- **The norm with one simdgroup instead of 16:** same bits, slower (8.2 against 4.3 us).
- **Moving pointers instead of computed addresses:** 3-6% on a plain matmul with uncached weights, nothing on the expert kernels.

## 2026-12-22 — long context on Qwen4: 1.51x at 4033 tokens, bit-identical (stand-in, full model pending)

Kernels for the full attention with its index, and for the n-gram layer. Same machine and versions, Chrome open, two launches. `scripts/r29_*.py`, `runs/r29/`. ms per token:

| context | stock | round 26 | + attention + n-gram | gain |
|---|---|---|---|---|
| 46 | 15.65 / 15.58 | 11.20 / 11.16 | 10.96 / 10.86 | **1.43x / 1.44x** |
| 4033 | 18.14 / 17.50 | 12.74 / 12.57 | 11.59 / 11.60 | **1.55x / 1.51x** |

- **Bits:** 0 differences in outputs and caches for caches of 5 to 12,000 tokens; 0 of 153,600 picked blocks over 300 score sets with ties. 16 broken kernels caught.
- **How:** the picked keys are read in place, not copied first (gather + attention 70 us -> read 28 us + join 7 us).
- **A slow spot in MLX:** the n-gram layer uses a depthwise `conv1d` with dilation, which has no short path: 217 us for 8192 channels x 4 taps, 9 us by hand.
- **Wrong guesses:** picking the top blocks by counting ranks was slower than MLX's sort (33-154 against 19-30 us). Sharing one read of the keys between 4 or 8 heads doubled the time; 2 heads is best. Tracing the n-gram layer gave nothing.

## 2026-12-22 — guessing one token ahead on Qwen4: exact is possible, but no gain on ordinary text (estimate)

Kernels for several tokens in which each token keeps the bits of its own one-token step: 0 differences for 1, 2, 3, 4 and 8 tokens on real weights. `scripts/r30_*.py`, `runs/r30/`.

- **Cost, 1 -> 2 tokens (us):** linear attention 108 -> 144, experts 93 -> 180, hyper-connection 9 -> 23, lm_head 1101 -> 1414. Each token has its own 8 experts, so their bytes are read twice.
- **Sum of the parts:** a two-token step costs about 1.56x a one-token step. With the model's own guessing head (about 2 ms) and 70% correct guesses this gives 0.91-0.98x; at 89% (code) 1.01-1.09x. The head's cost and hit rates come from other people's reports, not from this machine.
- **So:** dropped for ordinary text. It stays useful where a guess is free, such as copying text from the prompt.
- 4 and 8 tokens are worse than one by one in some kernels: the registers run out.

## 2026-12-22 — full Qwen4-35B-A3B, one chat: every token 1.42-1.43x faster, output bit-identical to mlx-lm

The whole 4-bit model (31.3 GB) on real text, the kernels of round 26 unchanged. M4 Pro 48 GB on mains, macOS 26.6.2, MLX 0.33.0, mlx-lm main bd0c171, no VM or Chrome, swap did not move, peak 32.6 GB. Greedy, 4 interleaved rounds of 128 tokens, two launches. `scripts/r27_full_qwen4.py`, `runs/r27/`.

ms per token (tok/s), launch 1 / 2:

| arm | context 46 | gain | context 4033 | gain |
|---|---|---|---|---|
| stock mlx-lm | 16.65 / 16.66 (60) | 1.00x | 18.50 / 18.59 (54) | 1.00x |
| kernels + traced layers | 11.97 / 11.93 (84) | 1.39x / 1.40x | 13.36 / 13.35 (75) | 1.39x / 1.39x |
| + router cast once | 11.62 / 11.64 (86) | **1.43x / 1.43x** | 13.04 / 13.03 (77) | **1.42x / 1.43x** |

- **Bits:** tokens, raw log-probabilities and all cache arrays equal stock for 96 tokens on 4 prompts (English, Polish, code, 4033-token document), and for 1000 tokens on the code prompt (`bits.json`, `bits_1000.json`).
- **The fast path really ran:** 40 of 40 layers, asserted by the script.
- **The baseline is fair:** plain `mlx_lm generate`, with none of this code, gives 60.2 tok/s on the same prompt; the script gives 60.1.
- **The stand-in was honest:** it predicted 1.37-1.42x.
- **Not measured:** other chips, sampling, batches, oMLX and mlx-serve on this machine. The prompt itself is not faster: it runs the stock path.
- The checkpoint names its type `qwen4_moe`, which mlx-lm main does not know; it loads as `qwen4_exp`, weights unchanged.

## 2026-12-22 — guessing tokens on Qwen4 is not lossless with stock code (probe, no gain claimed)

Full Qwen4, synchronous steps, two launches (`scripts/r28_*.py`, `runs/r28/`).

- **Cost against the fused one-token step (13.5 ms when synchronous):** stock with 1 token 1.43x, with 2 tokens 1.85x, with 4 tokens 2.63x. Against stock's own one-token step, 2 tokens cost 1.29x.
- **Bits:** a stock step with 2 to 4 tokens differs from one-token steps by 9-10% in the logits; the top token is equal in 43-44 of 48 positions. Guessing with it would change the answer.
- **It is rounding, not a bug:** with every float in float32 both widths agree to 8e-7 on the first 12 layers. In checkpoint precision both are equally far from float32 (4.5-5.0%).
- **So:** exact guessing needs two-token kernels that repeat the one-token arithmetic. Not built.

## 2026-12-22 — Qwen4-35B-A3B, one chat: ~1.4x faster per token with bit-identical output (stand-in)

Three sets of Metal kernels for one token, layers traced once, and router weights cast to float32 once. M4 Pro on mains, macOS 26.6.2, MLX 0.33.0, mlx-lm main bd0c171. Code: `scripts/r26_{hyper,moe,delta,model}.py`; results: `runs/r26/`.

**Stand-in, not the full model:** 4 real layers x 10, random embedding and lm_head, one random n-gram layer with small tables. The full model is in the entry above.

With the n-gram layer and MLX's default buffer cache (`r26_full_check.py`), ms per token:

| context | launch | stock | kernels + traced layers | + router cast once |
|---|---|---|---|---|
| 64 | 1 | 16.05 | 11.80 (1.36x) | 11.61 (**1.39x**) |
| 64 | 2 | 16.16 | 11.79 (1.37x) | 11.41 (**1.42x**) |
| 4096 | 1 | 17.76 | 13.19 (1.35x) | 12.94 (**1.37x**) |

Ratios are medians of same-round ratios. The 4096 row has one launch here; an earlier one without the n-gram layer also gave 1.37x.

Step by step, without the n-gram layer (`ladder_{1,2}.json`): traced layers 1.09x / 1.06x; + hyper-connections 1.19x / 1.18x; + MoE block 1.35x / 1.31x; + linear attention 1.41x / 1.36x; + router cast 1.46x / 1.41x. The cast alone on stock: 1.05x / 1.01x, close to noise.

- **Proof of no loss.** Raw bits of 96 generated tokens, all their log-probabilities and all 102 cache arrays equal stock, at both contexts, also for a prompt of one token. Each kernel is checked on real weights of 10 layers (`bit_checks.txt`).
- **The checks can fail.** 19 mutants, each with one changed rounding or order of additions, are all detected (`mutants.txt`, `bit_checks.txt`). The first MoE check missed one (experts added in reverse) because the final rounding to bf16 hides it; the sum is now also compared in float32. One further mutant, the order of the 16 partial sums in the RMS norm, was not detected and is confirmed only by reading the code.
- **A review by a separate agent broke the first version.** The real model has an n-gram layer in layer 2, and the guard would have sent every step to the stock path: 1.0x. Fixed and tested, with guards for other formats, batches and a first token without state.
- **Bit identity holds for this machine, OS and MLX version.** The kernels are compiled at run time and copy the arithmetic of MLX 0.33.0; rerun the checks after any update.
- **Not new: the fusion itself.** oMLX (Apache-2.0) already fuses the same parts with fewer dispatches, mlx-serve most of them. I found no claim there of bit identity with mlx-lm for the whole step; that, the mutation tests and an M4 Pro ablation may be ours. No comparison of speed with these engines was made.

### The same on Qwen3-MoE: 1.06x, bit-identical

Stand-in: first 4 layers x 12, real embedding and lm_head (`scripts/r26_qwen3.py`). Router (softmax, top 8, normalisation) in one kernel and experts in two: **1.066x / 1.065x** at context 64 and **1.064x** at 2048 (one launch). Traced layers alone: 1.00x, not needed here. Backlog #30 is therefore not confirmed: the gain of traced layers does not carry over to Qwen3.

### Tried and dropped

- Smaller thread groups for the norm of the hyper-connections: 3.2-3.3 us for 4, 8 or 16 simdgroups.
- Splitting the long rows of the `down` matmul between simdgroups, same order of additions: 7.4 -> 7.1 us, noise.
- The first version of the micro-benchmark gave a negative time. It now runs each kernel right after its own empty chain (`r26_micro.py`).

## 2026-12-22 — a bug in mlx-lm main: Kimi K3 keeps old weights in its one-token step

`KimiK3DeltaAttention` compiles its one-token step with the weights as constants. After `update()` (new weights, an adapter) the prompt path uses the new weights and the token path the old ones. Reproduced on a tiny random layer (`scripts/r26_kimi_stale.py`). Fix: `mx.compile(..., inputs=self)`, one line, plus a test that fails on main (`docs/upstream/kimi_k3_stale_weights.patch`). Cost in an isolated layer: 504 -> 517 us per step. No existing report found by keyword search. Loading adapters before the first token, as the command line and the server do, is not affected.

## 2026-12-22 — Qwen4-35B-A3B, one chat: the processor is a bottleneck; compiled layers give ~1.1x with bit-identical output

Speed stand-in: 4 real layers of the 4-bit model (8 to 11) x 10 = 40 layers, random embedding and lm_head, no n-gram layer. MLX 0.33.0, mlx-lm main bd0c171, M4 Pro on mains, peak 3.6 GB. **Chrome was drawing in the background, so the runs are noisy** (stock 15.8 to 17.5 ms between launches); gains are medians of same-round ratios. `scripts/r25_*.py`, `runs/r25/`.

- **Where the time goes.** A step takes 16-17 ms; the main thread computes for 10-12 ms of it, on about 5,700 small operations per token. Reading all weights at 228 GB/s would take 8.2 ms (estimate from sizes).
- **Correction (same day):** "the processor is a bottleneck" is not proven. Compiled layers and early dispatch do not add up, and most of the step is on the GPU: fusing kernels saved about three times more than tracing layers.
- **Compiled layers** (`r25_compiled.py`): each decoder layer is traced once and reused, weights and state are inputs. CPU time 12.0 -> 8.5 ms per step, step 1.14x / 1.10x / 1.05x in three launches.
- **Proof of no loss:** logits of 16 single-token steps are bit-identical to stock for compiled layers, early dispatch, the raised MB limit, and all three together.
- **Not bit-identical:** the fused expert kernels of #2053 / #2054. With them and compiled layers 1.20x / 1.18x, but logits differ by 2-3% on the stand-in (rounding, passed through 40 layers; its random lm_head makes the top token unstable, 14-16 of 16 equal). Needs a check against fp32 before it may be called lossless.
- **Early dispatch** (the idea of mlx-lm#2167, my own simple version): 1.02x-1.05x alone, nothing clear on top of compiled layers. That PR reports 1.17-1.18x on Qwen3.8-Flash-Next on an M5 Ultra; the PR itself was not run here.
- **Neuron skipping adds nothing clear on Qwen4** (experts are ~2.5 of 8.2 ms of reading), and it changes outputs.
- **Next:** hyper-connections. Removing them saves about 3.5 ms per step (one launch, rough) while their weights need 0.8 ms to read.
- **Not measured:** the full Qwen4, real text, other models with compiled layers.

## 2026-12-22 — full Qwen3-30B-A3B: every token of one chat 1.20-1.24x faster (approximate), 1.08-1.10x with the exact kernels only

Closes the speed part of backlog #26. The whole model, not the stand-in. MLX 0.33.0, M4 Pro on mains, VM stopped, peak 24.1 GB, swap unchanged at 5.7 GB. Two launches, 5 interleaved rounds of 128 tokens each, greedy; the prompt is not timed. `scripts/r24_full.py`, `runs/r24/full_{1,2}.json`.

ms per token, launch 1 / 2:

| arm | context 29 | vs stock | context 4022 | vs stock |
|---|---|---|---|---|
| stock | 10.47 / 10.83 | 1.00x | 13.38 / 13.40 | 1.00x |
| exact: #2053 + #2054 router + raised MB limit | 9.51 / 9.60 | 1.10x / 1.13x | 12.34 / 12.38 | 1.08x / 1.08x |
| exact + lm_head shortcut | 9.15 / 9.27 | 1.14x / 1.17x | 11.94 / 11.98 | 1.12x / 1.12x |
| exact + skipping 60 / 40 | 8.80 / 9.01 | 1.19x / 1.20x | 11.56 / 11.59 | 1.16x / 1.16x |
| all | 8.44 / 8.49 | **1.24x / 1.28x** | 11.17 / 11.22 | **1.20x / 1.19x** |

Stock was slower in launch 2 at the short context (10.59-10.90 against 10.45-10.54), so quote 1.24x, not 1.28x.

- **Thresholds** come from other documents than the prompts; on the answer 62% of `up` and 43% of `down` were read (target 60 / 40).
- **Ours:** the skipping kernels and the lm_head shortcut: 1.13x on top of the upstream parts at the short context, 1.10x at 4k. #2053 and #2054 are upstream's and unmerged.
- **Answers:** 12 of 12 short questions with one right number for stock, exact and all. That is a weak test: stock already gets everything right. Free answers to 3 prompts are readable, and their NLL under the stock model is 0.233 / 0.033 / 0.190 against stock's own 0.184 / 0.028 / 0.202 (English / code / Polish). They leave the stock text after 11 to 172 tokens; the exact arm also leaves it, after 11 to 252, from rounding alone.
- **Long context costs 2.9 ms per token** that no expert kernel touches (10.5 -> 13.4 ms at 4k). The next target for whole conversations.
- **Memory:** two copies of `down` (+5.4 GB), because the prompt still uses the stock layout.
- **Not measured:** harder task sets, thinking mode, other models, other chips.

## 2026-12-22 — single chat: guessing tokens from the context makes the batch kernels of #2044 work for one user

Qwen3-30B-A3B-4bit, MLX 0.33.0, M4 Pro on mains, no swap growth. Files: `scripts/r23_*.py`, `runs/r23/`.

**Idea.** One chat normally computes one token per step, so #2044 (T > 1) never runs. If the last few tokens already occur in the context, the tokens that followed them are a free guess. The model checks T tokens in one step and keeps the correct prefix. Guessing this way (prompt lookup) is known; ours are the kernels that make the check cheap on an MoE, and choosing the guess length from the measured step cost.

ms per step that checks T tokens, 2.4 GB stand-in (first 4 real layers x 12), launch 1 / 2; plain decoding is 11.64 / 11.74 ms per token:

| T | gather_qmm (today) | #2044 | gain |
|---|---|---|---|
| 2 | 20.75 / 20.85 | 19.71 / 19.83 | 1.05x |
| 4 | 34.10 / 34.01 | 28.54 / 28.49 | 1.19x |
| 8 | 41.64 / 41.52 | 34.82 / 35.27 | 1.20x / 1.18x |
| 16 | 73.78 / 73.83 | 55.44 / 55.02 | 1.33x / 1.34x |
| 32 | 130.60 / 129.91 | 82.92 / 82.68 | 1.58x / 1.57x |

Wall clock for one chat, 600 answer tokens, real git commits of mlx-lm (old file in the prompt, new file as the answer), ms per token, launch 1 / 2:

| text | plain | guess, gather_qmm | guess, #2044 | #2044 vs plain | #2044 vs gather_qmm |
|---|---|---|---|---|---|
| edit: mlx_lm/convert.py | 12.33 / 12.28 | 4.66 / 4.68 | 3.15 / 3.15 | 3.91 / 3.89x | 1.48 / 1.48x |
| edit: tests/test_generate.py | 12.92 / 12.87 | 5.92 / 5.91 | 3.92 / 3.89 | 3.30 / 3.31x | 1.51 / 1.52x |
| prose: README.md | 11.90 / 11.88 | 13.53 / 13.51 | 13.54 / 13.53 | 0.88 / 0.88x | 1.00 / 1.00x |

- **Simulation over 6 files and 3 texts** with these step costs: edits 3.29x (2.26x with gather_qmm), from 2.62x to 4.02x per file; ordinary text 0.86x. The wall clock is up to 12% slower than the simulation.
- **It loses about 12-15% on ordinary text,** because a step that waits for the token cannot prepare the next one while the GPU works (13.7 vs 11.7 ms). Keeping such steps asynchronous should bring this to ~1.00x; that is simulated, not built.
- **Limits.** The text is forced: a real model may not copy the file, and an agent that writes only a diff copies much less. Stand-in, not the full model. The stand-in sees more different experts per step (38 at T = 8, the full model about 28). "Exact" means the model checks every token; rounding differs between step sizes, so greedy output can still diverge, as with any speculative decoding in mlx-lm.
- **#2044 has room left:** adding up the experts inside the `down` kernel saves 7-11% of an expert layer on the Qwen3 shape and 11-19% on the Qwen4 shape (`overhead_2.json`, one launch, random weights). Other GEMV layouts (rows per simdgroup, values per lane) show no clear win over the current ones.
- **Correction to earlier micro-benchmarks:** `mx.depends` alone does not order the kernels of two calls on the GPU, so `r21_micro`, `r21_oproj_micro`, `prefetch_micro_1`, `alu_micro_1`, `tile_cost_1`, `tile_gemv_1` and `overhead_1` measured partly overlapping work. The end-to-end numbers do not use it. Prefetching was measured again with real ordering: 32.0 us cold, 25.9 warm, same verdict.
- **Found on the way:** `mx.quantized_matmul` with a 2-D x and a 3-D w silently returns only batch 0 (`scripts/r23_mlx_qmm_broadcast_bug.py`).

## 2026-12-22 — single chat: a second threshold cuts the error of neuron skipping by a third or more; everything stacked is 1.26x on the stand-in

Follow-up to the entry below; MLX 0.33.0, M4 Pro on mains, VM stopped, no swap growth. Files: `scripts/r22_*.py`, `runs/r22/`. Thesis text: `docs/thesis/rozdzial6b_jedna_rozmowa.md`.

- **Second threshold.** After `up` is read, the real contribution `score * |silu(gate) * up|` is known, so `down` skips on that instead of on the gate alone. No extra work. Reading 60% of `up` and 40% of `down` saves the same bytes (21% of a layer) as 50 / 50, with less damage on held-out text (set 1 / set 2): KL 0.039 / 0.051 -> **0.023 / 0.035**, same top token 91.9 / 88.8% -> **94.4 / 90.8%**, NLL +0.003 / -0.011 against stock.
- **Kernel check** against the formula in stock MLX ops, 3 real layers: 0.3-0.4% relative error at 60 / 40, the same as with no skipping.

ms per token, one chat, 2.5 GB stand-in, launch 1 / 2:

| arm | ms | vs stock | output |
|---|---|---|---|
| stock | 10.52 / 10.51 | 1.00x | exact |
| #2053 | 10.06 / 10.06 | 1.05x / 1.04x | exact |
| #2053 + #2054 router + raised MB limit | 9.49 / 9.52 | 1.11x / 1.11x | exact |
| skipping 60 / 40 | 9.36 / 9.37 | 1.12x / 1.12x | approximate |
| + router | 8.76 / 8.78 | 1.20x / 1.20x | approximate |
| + router + limit | 8.66 / 8.69 | 1.21x / 1.21x | approximate |
| + router + limit + lm_head shortcut | 8.32 / 8.33 | **1.26x / 1.26x** | approximate |

- **Whose parts:** the router and the fused exact kernels are upstream's (#2053, #2054, unreviewed), the limit is mlx#4521; ours are the skipping kernels and the lm_head shortcut on Metal.
- **Killed: reading weights ahead into the system cache.** Exact and always right for attention weights, but `o_proj` from warm cache takes 18.7 us against 23.8 us cold (`runs/r22/prefetch_micro_1.json`, one launch): compute time is close to read time. Bound ~2-5% of a token (estimate).
- **Killed: adding back the mean output lost per expert.** KL 0.039 -> 0.035 but NLL 1.849 -> 1.857.
- **Not measured:** the full model, free-running answers, tasks, other models. The lm_head shortcut lost its gain on the full model once before (at the default limit).

## 2026-12-22 — single chat: skipping weakly gated neurons inside the experts, 1.13x per token on a stand-in (approximate)

Qwen3-30B-A3B-4bit, MLX 0.33.0, M4 Pro **on battery**, a VM running, no swap growth. Files: `scripts/r21_*.py`, `runs/r21/`.

**Idea.** An expert computes `down(silu(gate x) * up x)`. Once the gate row is read, a neuron with a small `score * |silu(gate x)|` is known to add little, so its `up` row and `down` column are not read. All 8 experts and the router stay. The rule is one fixed threshold per layer.

**Kernels.** (1) gate and up in one dispatch, the up row is read only above the threshold; (2) `down` stored by neuron instead of by output (same 4-bit codes, a lossless transpose), because in the stock layout a skipped neuron saves nothing. With threshold 0 the output equals mlx-lm#2053 (max relative error 9e-8).

ms per token through `generate_step`, one chat, 2.4 GB stand-in (first 4 real layers x 12), median of 6 interleaved rounds, launch 1 / 2:

| arm | ms | vs stock | vs #2053 |
|---|---|---|---|
| stock | 10.56 / 10.45 | 1.00x | - |
| #2053 (exact) | 10.18 / 10.08 | 1.04x / 1.04x | 1.00x |
| 70% of neurons kept | 9.81 / 9.71 | 1.08x / 1.08x | 1.04x / 1.04x |
| 50% kept | 9.33 / 9.23 | **1.13x / 1.13x** | 1.09x / 1.09x |
| 35% kept | 8.94 / 8.86 | 1.18x / 1.18x | 1.14x / 1.14x |
| 100% kept (launch 1 only) | 10.66 | 0.99x | 0.96x |

Quality, thresholds calibrated on 3 texts and tested on 6 others (two sets of 1533 tokens, teacher-forced, all 48 layers, set 1 / 2):

| kept | same top token | KL | NLL change |
|---|---|---|---|
| 70% | 96.0 / 94.1% | 0.011 / 0.016 | -0.003 / -0.019 |
| 50% | 91.8 / 88.8% | 0.039 / 0.051 | +0.001 / +0.000 |
| 35% | - / 83.8% | - / 0.112 | - / +0.033 |

- **Scale of the agreement numbers:** noise of half a bf16 step on the expert input already changes 2.5% of the top tokens (KL 0.0045, on the calibration texts).
- **Better than cutting experts** (2026-12-22 entry below, same texts, per-token top-k rule): KL 0.057 / 0.050 (with / without weight norms) at 31% of the expert bytes, against 0.068 for dropping 2 experts (25%) and 0.044 for 2-bit weak experts (22%).
- **Tried and dropped:** weight norms in the importance (no better); skipping weak *inputs* of gate / up (KL ~0.06 for half the bytes saved); skipping `o_proj` inputs (23.5 -> 21.2 us per call at best after tuning, slower inside the first e2e version, and costs quality).
- **Prior art:** CATS (arXiv 2404.08763) and TEAL (2408.14690) for dense models; the same idea inside MoE experts is arXiv 2605.08575 (vLLM, AMD / NVIDIA; up to 1.2x end to end; it does not test Qwen3-30B-A3B). Not our idea. Ours: Metal kernels on 4-bit weights, one token at a time, the lossless transpose, M4 Pro numbers. No Apple measurement found in a short search.
- **Costs:** prompts and batches still use the stock layout of `down`, so the prototype keeps two copies: about +5.4 GB on the full model (estimate). A transposed kernel for several tokens would remove that.
- **Not measured:** the full model, free-running text, task accuracy (code, maths), other models, mains power, the combination with #2054. The speed stand-in's text is meaningless, so speed and quality come from separate runs.

## 2026-12-22 — why a cheaper lm_head gives nothing on the full model: the GPU waits between tokens (known MLX limit)

Qwen3-30B-A3B-4bit, MLX 0.33.0, M4 Pro on mains, greedy. Clean full-model runs (VM stopped, 0 swap-outs, 4 interleaved rounds). Files: `runs/r19/head_e2e_clean_*`, `head_rep48_*`, `cmdbuf_rep48_*`, `combo_rep48_*`, `runs/r20/`.

- **The shortcut alone: no gain.** Drop-in vs stock, launch 1: 1.002 / 0.998 / 0.998 / 0.998x (English, code, Polish, 4k context); launch 2: 0.992 / 0.971 / 1.015x (English, code, 4k). The swap explanation of the entry below was wrong. Killed as a stand-alone change on this model.
- **Even no lm_head at all** (stock answer replayed) gives only 1.024 / 0.991 / 1.023x, while on a 16-layer cut it saves the full 0.77 ms.
- **Cause.** MLX commits a Metal command buffer once its distinct inputs exceed 50 MB and lets about 10 be in flight. One expert tensor of this model is ~100 MB, so buffers close after nearly every expert op, and the main thread blocks in `mx.async_eval` (9.3 ms per token, of which 3.7 ms is CPU work). The look-ahead is then too short to cover the 1.3-1.5 ms that Python needs to build the next token's graph. A cheaper last layer shortens it further, so the saving turns into idle GPU time.
- **Reproduced in 2 GB:** the first 4 real layers repeated 12 times behave like the full model (10.7 ms per token). With `MLX_MAX_MB_PER_BUFFER=100000`, removing lm_head saves 0.70 ms again (0.45 ms at the default in the same series).
- **Both together on this 2 GB stand-in,** ms per token, launch 1 / 2:

| arm | default limits | 50 ops / no MB limit |
|---|---|---|
| stock | 10.56 / 10.69 | 10.46 / 10.42 (1.01x / 1.03x) |
| lm_head shortcut, drop-in | 10.32 / 10.62 | 10.10 / 10.04 (**1.05x / 1.06x**) |

- **Not ours:** the limit is reported in mlx#4521 (5-8% on an M3 Ultra, 12-14% on Qwen3.6-35B-A3B on an M5 Max). MLX kept the default because of prefill memory and added `mx.config` (mlx#4647) to change it at run time. mlx-lm main does not use it yet (searched 2026-12-22). What we add: M4 Pro numbers and the interaction with a cheaper lm_head.
- **#2044 is not an artefact of this limit.** Same stand-in, batched decode, base vs PR head, launch 1 / 2: B=8 1.18x / 1.21x at the default and 1.19x / 1.19x without the MB limit; B=32 1.60x / 1.61x and 1.65x / 1.61x.
- **Not measured:** the full model with raised limits; other models.

## 2026-12-22 — lm_head shortcut inside generate_step: 0.40 ms per token on layer cuts, NOT confirmed on the full model

Qwen3-30B-A3B-4bit, MLX 0.33.0, M4 Pro on mains, greedy, 512 directions, threshold 256. Files: `scripts/r19_head_cut.py`, `scripts/r19_head_e2e.py`, `runs/r19/`.

First 4 / 16 real layers through mlx-lm's own `generate_step`, ms per token (median of 8 / 8 / 6 interleaved rounds):

| arm | 4 layers, launch 1 | 4 layers, launch 2 | 16 layers, 1 launch |
|---|---|---|---|
| stock | 1.597 | 1.586 | 4.144 |
| drop-in (full-size logits) | 1.195 (-0.40) | 1.195 (-0.39) | 3.738 (-0.41) |
| direct (listed rows only) | 1.147 (-0.45) | 1.144 (-0.44) | 3.712 (-0.43) |
| no head at all (bound) | 0.858 (-0.74) | 0.858 (-0.73) | 3.372 (-0.77) |

Full model, **one launch**, 2 rounds of 192 tokens, tok/s:

| prompt | stock | drop-in | direct |
|---|---|---|---|
| English, 28 tokens | 94.5 / 94.6 | 94.6 / 93.6 (0.995x) | 94.9 / 91.4 (0.985x) |
| code, 29 | 93.6 / 93.3 | 95.0 / 95.0 (1.016x) | 94.1 / 94.8 (1.011x) |
| Polish, 29 | 94.8 / 94.9 | 94.4 / 93.4 (0.990x) | 95.6 / 95.2 (1.006x) |
| long, 4021 | 74.5 / 73.8 | 76.5 / 76.8 (1.033x) | 76.0 / 76.0 (1.025x) |

- **Expected from the cuts:** 0.41 ms of a 10.6 ms token, 1.04x short and 1.03x long. The long prompt agrees; the three short ones do not (0.99-1.02x).
- **Suspected at the time, wrong (entry above):** the full run was disturbed. Swap grew from 5.5 to 12 GB around it, and a VM and a browser were running. During the 16-layer run there were no swap-outs. Not repeated, to keep the machine off the memory ceiling.
- **Text:** 3 of 4 answers identical over 192 tokens; the code one differs from token 146 (stock preferred its token by 0.375 in log-probability), i.e. one miss in about 720 free-running tokens.
- **Status:** superseded by the clean runs in the entry above.

## 2026-12-22 — lm_head without reading the whole vocabulary: 2.2x on the head, 4313 of 4315 greedy tokens identical

`lm_head` reads the full vocabulary matrix (175 MB on Qwen3-30B-A3B-4bit) for every generated token, in every model and at every context length. Shortcut: a 4-bit low-rank copy (152k x 512) scores all rows, a Metal kernel lists the ~400-550 best ones, and the stock 4-bit rows give their exact logits. Real head, real hidden states, MLX 0.33.0, M4 Pro on mains, 2 launches. Files: `scripts/r18_*.py`, `runs/r18/`.

| arm | ms per token, launch 1 / 2 | speedup | same greedy token as stock |
|---|---|---|---|
| stock | 0.769 / 0.743 | 1.00x | - |
| 512 directions, threshold 256 | 0.357 / 0.343 | 2.15x / 2.17x | 4313 / 4315 |
| 256 directions, threshold 512 | 0.264 / 0.257 | 2.92x / 2.89x | 4298 / 4315 |

- **Agreement** is teacher-forced on 5 documents (English, licence text, 2 Python files, Polish) that were not used for calibration (3 other documents, 1024 tokens each). The two misses at 512 directions are real misses of the screen (logit gaps 1.1 and 1.4), not ties. Logits of the listed rows equal the stock ones on the 4 rows checked.
- **The calibration is what makes it work.** Plain SVD of the head (SVD-softmax, 2017) keeps the right token among 1024 rows only 56-76% of the time at 512 directions; weighting by the hidden-state covariance gives 98.6-100%.
- **Estimate, not measured:** 0.40 ms of an 11.0 ms token, ~1.04x end to end on Qwen3. gemma-4 has a head of ~415 MB (14% of its token), so ~1.08x there.
- **Cost:** ~44 MB more memory and a calibration of a few seconds per model.
- **Not covered here** (end-to-end and free-running: entry above): sampling with temperature (needs the probability mass of the tail), other models, batches.
- **Prior art:** the idea is known (SVD-softmax 2017; FlashHead arXiv 2603.14591, NVIDIA and CPU; a vector index arXiv 2608.27460, CPU). In a short search we found no Apple GPU or MoE measurement.

## 2026-12-22 — reading fewer expert bytes for weak experts: small gain, visible quality cost

`scripts/r18_expert_quality.py`, Qwen3-30B-A3B-4bit, 1533 tokens (3 texts), one run. Router weights are flat: the 8 chosen experts carry 23% down to 7% of the weight, and only 0.4 experts per token fall below 0.06.

| change | expert bytes saved | NLL (stock 1.859) | same top token |
|---|---|---|---|
| drop the weakest 1 / 2 / 3 | 12.5 / 25 / 37.5% | 1.871 / 1.913 / 1.984 | 94 / 90 / 85% |
| weakest 2 / 4 / 6 read as 2-bit | 11 / 22 / 33% | 1.871 / 1.891 / 1.954 | 95 / 92 / 87% |

- Reading weak experts in 2 bits is better than dropping them at a similar saving (KL 0.044 vs 0.068), but both change 8-10% of the tokens for ~22-25% of the expert bytes. No speed was measured. Kept as a thesis trade-off curve, not as an optimisation.
- **Method:** the forward pass runs one layer at a time from a lazily opened checkpoint: 7-8 s and 0.72 GB peak for the whole 17 GB model (1.5 GB with 10 variants). Quality questions no longer need a full model load.

## 2026-12-21 — killed by arithmetic: lossless entropy coding of the 4-bit weights

Question: single-stream decode is bandwidth-bound, so can a lossless code cut the bytes read per token? Zeroth-order entropy of the stored 4-bit codes, real Qwen3-30B-A3B-4bit, CPU only (no model load): 26 tensors (expert gate / up / down, attention q / o in layers 0, 12, 24, 36, 47, and `lm_head`), first 16 experts or 8192 rows of each. File: `runs/r17/code_entropy_qwen3.json`.

- **Measured:** 3.47–3.74 bits per weight, mean 3.70 (a Gaussian in a 64-wide min/max group predicts ~3.8).
- **Consequence:** an ideal code saves 0.30 of 4.5 stored bits (codes + scale + bias), 6.7% of the bytes. Bytes are ~54% of a token, so the bound is ~3.6% e2e before any decode cost. Not pursued.

## 2026-12-21 — single chat with a long context: #2044 changes nothing (as intended)

`PROMPT=4096 scripts/r15_ab.sh .venv-mlx033 mlx033p4096 1 2`: Qwen3-30B-A3B-4bit, MLX 0.33.0, one request, 4096-token prompt, 256 generated tokens, base `bf0446b` vs PR head `4ce8718`, 2 interleaved launches, mains power. Logs: `runs/r15/mlx033p4096_b1_*.log`.

| | base | PR |
|---|---|---|
| prompt tok/s | 690.4 / 681.2 | 688.7 / 693.4 |
| generation tok/s | 74.4 / 75.6 | 74.7 / 75.7 |

- The prompt goes in 2048-token chunks (load 128, far above the gate), so the stock path runs; decode is one token per step, which the gate also leaves to the stock path.
- First direct measurement of B=1 after the reduction to the batch path: the Python-side gate check on every SwitchGLU call costs nothing visible (differences below the launch-to-launch spread of ~1.5%).
- **Not measured:** contexts beyond 4096 tokens, other models.

## 2026-12-21 — single chat: #2044 shortens the time to first token of a 9–257-token message by 5–36%

`scripts/r16_ttft.py`, real Qwen3-30B-A3B-4bit, MLX 0.33.0, M4 Pro on mains, base `bf0446b` vs PR head `4ce8718`, 2 launches per arm. One chat, no batching: a message of N tokens through `generate_step` (N − 1 tokens in one prefill call, then one decode step), time until the first token, median of 5 warm calls. Real text (the checkout's README). Files: `runs/r16/ttft_mlx033_*.json`.

Empty cache:

| new tokens | base ms | PR ms | faster by |
|---|---|---|---|
| 9 | 61 / 60 | 53 / 55 | 11% (1.12×) |
| 17 | 87 / 86 | 64 / 68 | 24% (1.31×) |
| 33 | 140 / 138 | 89 / 93 | 35% (1.53×) |
| 65 | 179 / 178 | 137 / 136 | 24% (1.31×) |
| 129 | 248 / 248 | 220 / 216 | 12% (1.14×) |
| 257 | 397 / 396 | 377 / 377 | 5% (1.05×) |

Follow-up turn (512 tokens already in the prompt cache):

| new tokens | base ms | PR ms | faster by |
|---|---|---|---|
| 9 | 61 / 61 | 53 / 52 | 14% (1.16×) |
| 17 | 89 / 89 | 68 / 69 | 23% (1.29×) |
| 33 | 144 / 142 | 94 / 95 | 34% (1.52×) |
| 65 | 182 / 181 | 138 / 140 | 24% (1.31×) |
| 129 | 257 / 256 | 224 / 225 | 12% (1.14×) |
| 257 | 420 / 427 | 399 / 398 | 6% (1.06×) |

- The kernels take the prefill call of every layer for all six lengths (T = 8…256, load 0.5…16 on this model).
- **Kernel compilation per token count is not a problem:** the kernels are templated on T, so every new message length compiles them again, but the first call of a length is within −5 to +18 ms of the warm median (+2 ms typical), i.e. inside the run-to-run noise.
- **Absolute saving is small:** 5–50 ms per turn. It matters for many short turns (tool loops), not for one long answer.
- The best case is a ~33-token message (139 → 91 ms). At 257 tokens the gain is 5%; longer prompts fall back to the stock path (load > 24) or gain nothing.
- **Not measured:** other models, MLX 0.32.4, M5 (the gate there keeps the stock path from load 4, i.e. from 64 tokens on this model), decode steps that verify several tokens (speculative decoding, MTP).

## 2026-12-21 — #2044 on the real Qwen3-30B-A3B, MLX 0.33.0 and 0.32.4: the gain holds

`scripts/r15_ab.sh`: `mlx_lm.benchmark -p 128 -g 256 -n 3 -b N`, base `bf0446b` vs PR head `4ce8718`, one process per run, arms interleaved, 2 launches, mains power. Model re-downloaded (the MLX checkpoints had been removed from disk). Logs: `runs/r15/mlx*_b*_*.log`.

| MLX | B | base tok/s | PR tok/s | gain |
|---|---|---|---|---|
| 0.32.4 | 8 | 168.2 / 167.9 | 202.8 / 203.1 | 1.21× |
| 0.32.4 | 32 | 222.8 / 223.8 | 356.8 / 355.9 | 1.60× |
| 0.33.0 | 8 | 198.4 / 198.4 | 234.2 / 233.5 | 1.18× |
| 0.33.0 | 32 | 238.9 / 239.9 | 361.9 / 364.6 | 1.52× |

- Prompt tok/s unchanged in every pair (808–828).
- **Closes an open caveat:** the B=8 / B=32 numbers had not been re-measured since the reduction to the batch path (`61accb9`) and the merge with the new layout (`4ce8718`). On the old MLX they reproduce (was 166 → 200 and 220 → 345).
- **MLX 0.33.0 moved the baseline** (base +18% at B=8, +7% at B=32) and the gain went from 1.21× / 1.60× to 1.18× / 1.52×.
- The synthetic probe below understates the real gain (1.05× / 1.29× on 0.33.0), as expected from its near-uniform routing.
- Memory: peak 20.2 GB at B=32; swap use rose by ~1.4 GB during the last two B=32 runs (a VM of the user was running), free memory 73–75% throughout.
- **Not re-measured:** the other four models (not on disk), the B=1 prefill, M5.

## 2026-12-21 — #2044 on MLX 0.33.0, synthetic layer and load sweep

MLX 0.33.0 (2026-12-18) changed the stock `affine_qmv` loop (mlx#5100), i.e. the baseline of every #2044 number. Checked with `scripts/r15_synth_batch.py`: 4 layers of Qwen3-30B-A3B shape (D=2048, F=768, 128 experts, top-8, affine 4-bit / 64, bf16), random weights, each batch row with its own random tokens, batched decode, ms per step, 2 launches per arm. Arms: `bf0446b` (base) vs `4ce8718` (PR head). On battery. Files: `runs/r15/synth_*.json`.

| MLX | B (load) | base ms | PR ms | gain |
|---|---|---|---|---|
| 0.32.4 | 8 (0.5) | 4.04 / 4.04 | 3.79 / 3.71 | 1.07–1.09× |
| 0.32.4 | 32 (2) | 11.39 / 11.36 | 8.26 / 8.36 | 1.36–1.38× |
| 0.33.0 | 8 (0.5) | 3.56 / 3.54 | 3.41 / 3.37 | 1.04–1.05× |
| 0.33.0 | 16 (1) | 6.02 / 6.01 | 5.26 / 5.27 | 1.14× |
| 0.33.0 | 32 (2) | 10.69 / 10.61 | 8.32 / 8.25 | 1.29× |
| 0.33.0 | 64 (4) | 19.21 / 19.19 | 12.22 / 12.19 | 1.57× |
| 0.33.0 | 128 (8) | 23.18 / 23.17 | 19.20 / 19.22 | 1.21× |
| 0.33.0 | 256 (16) | 35.89 / 35.85 | 34.56 / 34.63 | 1.04× |
| 0.33.0 | 384 (24) | 50.29 / 50.28 | 50.30 / 50.35 | 1.00× |
| 0.33.0 | 512 (32) | 64.03 / 63.97 | 63.99 / 64.15 | 1.00× (gate falls back) |

- **Baseline moved:** the stock path is 12% faster at B=8 and 6% faster at B=32 on 0.33.0. The PR path is unchanged at B=32.
- **Gate still safe for this shape:** no load from 0.5 to 24 is slower than stock; the gain reaches zero exactly at the limit (24). The largest gain is at load 4.
- **Kernels on 0.33.0:** `tests.test_switch_glu_batch` + `tests.test_kernels` 14 OK.
- **Not a model number.** Random weights route almost uniformly, the unfavourable case for grouping: on 0.32.4 this probe gives 1.08× / 1.37× where the real Qwen3 gives 1.21× / 1.60× (entry above).
- **Not checked on 0.33.0:** the small-expert limit (load ≤ 8 when D·F < 1.5M), other shapes, M5.

## 2026-11-30 — upstream #2053 / #2054 measured on M4 Pro (single stream)

`mlx_lm.benchmark -p 128 -g 256 -n 3 -b 1`, base `56230fa` vs PR heads `8467a54` / `04ecae9`, one worktree per arm, 2 interleaved launches each, generation tok/s (mean). **On battery** (power mode normal). Logs: `runs/r14/bench_*_b1_*.log`.

| model | main | #2053 | #2054 |
|---|---|---|---|
| Qwen3-30B-A3B | 90.6 | 97.9 (1.08×) | 93.5 (1.03×) |
| gemma-4-26b-a4b | 78.7 | 83.0 (1.05×) | 78.5 (1.00×) |
| DeepSeek-V2-Lite | 122.5 | 128.7 (1.05×) | 126.7 (1.03×) |
| GLM-4.7-Flash | 66.9 | 68.0 (1.02×) | 69.3 (1.04×) |
| LFM2.5-8B-A1B | 178.4 | 184.7 (1.04×) | 192.0 (1.08×) |

- Prompt tok/s unchanged in every pair (< 3%). Launch-to-launch spread of one arm up to 2.8%, so the 1.02–1.04× entries are near noise.
- About half the gain the author reports on M5 Ultra (#2053: 1.09–1.13×; #2054: Qwen3 1.06×, LFM2.5 1.18×).
- Synthetic Qwen3-shape layer (`scripts/r14_upstream_t1.py`, 2 launches): #2053 1.03×, #2054 1.01–1.03×, both 1.10×; logit error vs main 4e-3 to 1e-2.
- Script fix: the combine arm asserted on the 16-token warm-up and on a model left in training mode.
- **Not done:** rerun on mains power; the two PRs combined on a real model; B > 1.

## 2026-11-30 — #2044 merged with main after the upstream layout change (commit `4ce8718`)

- **Cause of the conflict:** upstream #2082 moved `models/switch_layers.py` → `layers/moe.py`, `SwiGLU` → `layers/common.py`, `gemma4_text.py` → `gemma4_text/layers.py`, and `kernels/__init__.py` no longer re-exports.
- **Resolution:** hook in `layers/moe.py`; `metal_act` tags in the two new files; direct import from `mlx_lm.kernels.switch_glu_batch`; `__all__` added. Kernel code unchanged. Merge commit, no force-push.
- **Checked:** 165 tests OK (`test_switch_glu_batch`, `test_kernels`, `test_models`, `test_model_packages`, `test_tuner_trainer`); black / isort / ruff pass. PR is MERGEABLE, +641, 5 files. No benchmark rerun; no CI checks reported yet.
- **Stale since:** local branch `compose-2053` (built on the old layout); #2053 and #2054 are still open upstream.

## 2026-11-12 — #2044 reduced to the batch path (commit `61accb9`)

- **Removed:** the T = 1 kernels (gate+up GEMV, down GEMV). One token now takes the generic path; upstream #2053 covers it.
- **Moved:** `mlx_lm/models/switch_kernels.py` → `mlx_lm/kernels/switch_glu_batch.py`, entry point `switch_glu_by_expert`; tests in `tests/test_switch_glu_batch.py`. PR size 742 → 637 added lines, 5 files.
- **Checked:** `tests.test_switch_glu_batch` + `tests.test_kernels` 14 tests OK; `tests.test_models` OK (skipped=1). Full suite not rerun. black / isort / ruff at the pinned versions pass.
- **Composition with #2053, by an actual merge** (local branch `compose-2053`, not pushed, **not run**): 3 files conflict in 5 hunks, all adjacent one-line additions (imports, `__all__`, the `metal_act` comment). After the merge `combine` handles T = 1 and falls through to `__call__`, where the batch hook sits, for T > 1.
- **Not re-measured:** the B=8 / B=32 numbers are from before this commit. The T > 1 kernel code is unchanged, so they should hold; B=1 generation is now equal to main by construction. Prefill at B=1 (T = 128) still takes the kernels.
- The PR checkout moved from temporary storage (files were being purged) to a clone next to moe-lab.

## 2026-11-12 — upstream moved: maintainer PRs #2053 and #2054 cover the single-token path and the router

No measurement of ours in this entry. Read from the PR pages and diffs on 2026-11-12.

| PR (ml-explore/mlx-lm) | author, opened | what | their numbers (M5 Ultra, B=1, tok/s) |
|---|---|---|---|
| #2053 | Pierre Ablin, 2026-11-12 00:23 UTC | `SwitchGLU.combine`: one token, two kernels (gate+up+GLU+routing weight; down + weighted sum over experts). Affine 2/3/4/5/6/8-bit, group size 32/64/128, bf16/fp16. 39 model call sites | Qwen3-30B 156.3 → 175.4, DeepSeek-V2-Lite 240.0 → 270.5, Gemma-4-26B 156.7 → 171.2, GLM-4.7-Flash 110.1 → 120.5 |
| #2054 (draft) | same, 00:54 UTC | `softmax_topk`: softmax + top-k + renormalize in one kernel (ties: lowest id); `expert_routing` extended to DeepSeek-V3 groups; 34 MoE blocks | Qwen3-30B 156.3 → 166.1 (1.06×), LFM2.5 328.1 → 388.4 (1.18×), Ling-mini 330.8 → 412.3 (1.25×) |

Consequences:
- **Fused router port: dropped.** #2054 is the same kernel as `moelab/router.py` (same algorithm, same tie rule), wired into more models. Their 1.06× on Qwen3 agrees with our stored 1.17× vs 1.09–1.11×. A second PR from us would be a duplicate. Backlog #7 closed.
- **Our T = 1 path in #2044 is now redundant upstream.** #2053 covers more formats and also fuses the weighted sum, which ours leaves to three small ops. Not compared on the M4 Pro: `scripts/r14_upstream_t1.py` (upstream kernels on a synthetic layer) is written but **not run**; it executes code from the upstream PRs, which the user runs by hand.
- **The T > 1 path of #2044 is not covered by either PR.** #2053 states it targets a single token and names #2044 as the small-batch counterpart. `combine` falls back to `SwitchGLU.__call__` for T > 1, which is where our hook sits, so the two compose: #2053 at T = 1, #2044 at T > 1. Both PRs add the same `metal_act` tag (0 = SwiGLU, 1 = GeGLU).
- **Policy problem with #2044.** `CONTRIBUTING.md` of mlx-lm (since 2026-08-21) prohibits AI-written PR descriptions and requires an AI usage disclosure. The description of #2044 was written by Claude. It has to be rewritten by the author, with the disclosure line. Missed at opening (2026-11-07) and at the update (2026-11-11).

## 2026-11-11 — round 13: cost of one small Metal dispatch (probe)

Question: where can a larger M4 win still come from? Synthetic chain, no model (`scripts/r13_dispatch_probe.py`): 48 "layers", each one 4-bit GEMV (2048 → 4096, 4.7 MB) plus n tiny ops on a 2048-vector. Evidence: `runs/r13/dispatch_probe_*.json`. M4 Pro on AC, one process per setting, no bandwidth guard.

| command buffer (ops) | µs per `rms_norm` | µs per `add` | 48 GEMVs alone |
|---|---|---|---|
| 50 (default), launch 1 / 2 | 2.72 / 2.70 | 1.69 / 1.70 | 1.55 / 1.58 ms |
| 25 | 2.72 | 1.72 | 1.54 ms |
| 200 | 2.72 | 1.61 | 1.67 ms |
| 1000 | 3.22 | 2.18 | 1.68 ms |

- **Measured:** a small op costs 1.7–2.7 µs in a decode-like chain, linear in the number of ops (n = 0–32 per layer).
- **Measured:** larger command buffers do not help here (200: same slope, GEMVs 8% slower; 1000: worse). Backlog #14 is negative on this proxy; it was not run on a real model.
- **Estimate, not measured:** a Qwen3 decode layer issues about 21–31 small ops (counted from the model code), so 48 layers spend roughly 2–3 ms of an 11.4–12.6 ms token on them. Removing ~9 per layer by fusion would save about 1 ms (~8%). This is the lead for backlog #16; no e2e number exists yet.
- **Side observation:** one 4.7 MB GEMV takes 32 µs in the chain (146 GB/s effective, against 224–244 probed), so small dense matrices also pay a fixed cost per call.

### Round 13b: which small ops of a Qwen3-MoE layer are worth fusing (mostly: none)

Synthetic model with the real Qwen3-30B-A3B layer dimensions, 6 layers, 16 experts, random weights (~320 MB, `scripts/r13_layer_ablation.py`), single-stream decode with KV cache, baseline = mlx-lm with the #2044 expert kernels. 5 process launches (`runs/r13/layer_ablation_{1..5}.json`), best of 5–7 rounds each. Baseline: 304–308 µs per layer. "(bound)" variants change the output and only show the most a fused kernel could save.

| change | saved per layer, µs (launches) | share of the layer |
|---|---|---|
| both residual adds removed (bound) | −0.2 / 1.0 / 1.1 / 1.0 / 0.1 | ≤ 0.4% |
| q_norm and k_norm removed (bound) | 2.5 / 4.9 / 0.9 / 2.4 / 0.2 | ≤ 1.6% |
| router tail removed: softmax, argpartition, take, sum, divide (bound) | 25.8 / 21.1 / 23.0 / 21.2 / 21.0 | 7–8% |
| router tail fused (`moelab/router.py`), exact up to tie order | 8.3 / 7.7 / 5.8 / 6.1 / 3.8 | 1–3% |
| same, kernel writes uint32 ids and bf16 weights (no casts) | 8.2 / 4.9 (2 launches) | 2–3% |

- **Killed: backlog #16** (fusing add + norm, q/k norm + RoPE). These ops cost ≤ 2% of a layer together; the kill criterion was 3% e2e. The 1.7–2.7 µs per op from the first probe does not carry over to the real layer.
- **The router tail is the only small-op item that matters:** 21–26 µs per layer. The existing fused router recovers 4–8 µs of it on this model (E = 16). On the real Qwen3 (E = 128) the stored e2e runs show kernels + fused router at 1.17× against 1.09–1.11× for kernels only. The fused router is not part of mlx-lm#2044.
- **A custom `mx.fast.metal_kernel` call costs the same as a built-in op:** 2.71–2.75 µs against 2.70–2.77 µs for `rms_norm` (`dispatch_probe_custom_{1,2}.json`).
- **Per `mx.eval`:** 124–227 µs (`gemv_chain_length.json`, chain lengths 6–48). In decode that is about 2% of a token.
- **Stock dense GEMV:** 212–228 GB/s marginal on the fast path (`gemv_fixed_cost_{1,2}.json`). K = 2880 and 5760 (not multiples of 512) run at 103–105 and 168 GB/s effective: the known K % 512 cliff (backlog #10).

**Layer budget, single stream (estimate from these runs):** a Qwen3 layer reads 31.8 MB of weights, 141 µs at 225 GB/s, which is 54% of the 262 µs measured in the real model. The rest is spread over the router tail (21–26 µs), about five serial weight kernels with a few µs of ramp each, ~10 small ops, attention over the KV cache and the per-token sync. No single remaining item is above 8%.

## 2026-11-11 — audit of the open PR ml-explore/mlx-lm#2044

Question: is the published PR (head `ea3da29`) still correct, and does it make sense on other Apple GPUs (M5, M6)?
Evidence: `runs/r12/pr2044_audit.log`, scripts next to it. Measured on the M4 Pro only.

**Holds (M4 Pro):**
- Kernel path vs stock vs fp32 truth: 1,136 synthetic cases (8 shapes, 4 routings, bf16/fp16), 0 bad. Worst error vs fp32: ours 5.0e-3, stock 7.9e-3. Shape and dtype equal stock.
- Real model (LFM2.5-8B, chat prompt): logits error vs fp32 is 4.7e-2 on the kernel path and 6.2e-2 on stock; generated text identical.
- Raw prompt: the kernel path gives the same text as fp32; bf16 stock is the arm that diverges.
- mlx-lm unit suite: 411 tests on the head, 413 with the fix.

**Wrong in the published PR:**
- **Zero tokens:** the branch raises (Metal library does not build); stock returns an empty array.
- **Top-k > 32 at T = 1:** threadgroup limit exceeded (k = 40). No current model has k > 8.
- **Mixed precision** (fp32 scales, bf16 input): the branch returns bf16, stock fp32. Converted models do not have this mix.
- **PR text:** "prefill unchanged within noise" is false at B=1: prefill is 8–20% faster (unchanged at B=8/32).
- **M5 and later:** from 4 tokens per expert MLX runs `gather_qmm` on the NAX kernels. The published gate (load ≤ 8 or ≤ 24) replaces that path without any measurement against it.

**Fix (commit `42e5d30`, pushed to the PR branch on 2026-11-11; `runs/r12/pr2044_fix.patch`):**
- Fall back on zero tokens, k > 8 and scale dtype ≠ input dtype.
- On GPU generation ≥ 17 use the kernels only at load < 4, where stock still runs `gather_qmv`. M1–M4 gate unchanged.
- Decode at B=32 stays on the kernels for Qwen3, Gemma-4, GLM (load 2) and DeepSeek (3). LFM2.5 (load 4) and the B=1 prefill fall back there.
- PR description replaced (`runs/r12/pr2044_body.md`). It now states why the PR should work on M5 / M6 (same `gather_qmv` baseline below 4, fallback from 4) and lists three checks for someone with that hardware: the kernel unit test, the B=8/B=32 benchmark, and whether the limit of 4 can be raised.

**Not known:**
- Any speed number on M1–M3, base/Max/Ultra, M5 or M6. The M5+ gate is a safety limit, not a measured crossover.
- Upstream now has `mlx_lm/kernels/` (one fused Metal kernel per file, with its own GPU-generation check). The PR module sits in `mlx_lm/models/`; moving it is offered in the PR text, not done.

**Corrected in this log:** the 2026-11-10 pass changed the upstream B=1 range to 1.03–1.09×. The log gives 1.033–1.084×, so 1.03–1.08× was right.

**Mistake caught during the audit:** I first narrowed the M4 gate to load ≤ 8 from three grid shapes (1.03–1.09× at load 12–24). The stored benchmark shows a real gain there for larger experts (DeepSeek B=1 prefill 1.15× at load 12, LFM2.5 1.08× at load 16), so the measured gate was restored.

## 2026-11-10 — verification pass over this log

Independent re-check of the entries below: both test environments, the stored result files, and fresh runs.
Evidence: `runs/r11/` (`verify_kernels.log`, `verify_e2e.log`, `verify_tests.log`, 4 JSONs). Many fresh runs were flagged contended by the guard (antivirus scanner, VM), so for those only the ratio counts.

**Wrong, now corrected:**
- **Round 11 "removing all decode work gains ~3%".** That ablation covered only the MMA path, which carries 37% of the weight bytes on Qwen3 at T=32 (3% at T=8). With decode removed on all three paths the gain is **4–5% at T=32** (table below). The kill of repacking / LUT decoding stands.
- **Round 11 "73% at T=32, 97% at T=8, the 27% gap".** These were single `moelab.slope` launches. Five launches give **69–81% at T=32** and **74–97% at T=8** (floor at an assumed 250 GB/s; probes read 224–244).
- **Round 11 "next suspect: the 1-slot GEMV path".** It is not: that path runs at ~94% of the floor (per-tile table below).

**Weakened:**
- Qwen3.6 layer speedup at T=32: log said 1.21×; two fresh compares give 1.15× and 1.16× (both contended).
- Gemma-4 layer speedup came from a single-launch grid (1.66× / 1.90×); `moelab.compare` gives 1.63× [1.62–1.67] at T=32 and 1.88× [1.87–1.89] at T=64 (guard ok).
- "1.48× faster than llama.cpp" holds only at 32 clients. At 8 clients it is 0.99×, at 1 client 1.05× (`runs/r8/`).
- Server table, Gemma-4 at 32 clients: 1.43× is the mean of two rounds at 1.32× and 1.54×. Qwen3.6: 1.09–1.18×. The server JSONs store no guard status.
- GLM-4.7-Flash batch numbers (1.12× / 1.27×) come from one launch.
- Test count: 778 is the `.venv-latest` (mlx-lm 0.32.2) number. On the pinned `.venv` (0.31.3) 5 `lfm2_moe` tests failed on a fixture kwarg that only newer mlx-lm has, and `pytest tests` failed at collection without jax. Both fixed: now 786 pass on `.venv` and 778 on `.venv-latest` (`runs/r11/verify_tests.log`).

**Confirmed:**

| claim | log | re-check |
|---|---|---|
| server, 32 clients, Qwen3 / gpt-oss / DeepSeek | 1.32–1.38× | 1.38× / 1.38× / 1.32× (stored JSON) |
| single stream, Qwen3 / gpt-oss / DeepSeek | 1.17× / 1.10× / 1.12× | 1.17× / 1.10× / 1.12× (stored); Qwen3 fresh 1.18× |
| Qwen3 BatchGenerator, B=32 | 1.54–1.60× | 1.60× fresh (B=1 1.18×, B=8 1.21×) |
| Gemma-4 BatchGenerator, B=8 / B=32 | 1.25× / 1.70× | 1.25× / 1.69× fresh (219 → 371 tok/s) |
| Qwen3.6 single chat, fused router | 1.106× | 1.16× fresh (contended; the log value stays) |
| layer, DeepSeek-V2-Lite, T=1 / 8 / 32 | — | 1.17× / 1.33× / 1.66× (guard ok) |
| layer, Qwen3, T=1 / 8 / 32 | — | 1.17–1.21× / 1.11× / 1.53–1.54× (contended) |
| T=1 share of the bandwidth floor | 93–100% | Qwen3 94.5%, DeepSeek 93.5% (guard ok; gpt-oss not re-run) |

**Decode ablation on all paths** (`scripts/r11_ablations.py`, 4 launches × 4 rounds, speedup of "no decode" over the unchanged kernel):

| shape | T=8 | T=16 | T=32 | guard |
|---|---|---|---|---|
| Qwen3-30B | 1.039× [1.02–1.06] | 1.034× [1.03–1.08] | 1.054× [1.04–1.06] | contended (90%) |
| DeepSeek-V2-Lite | — | — | 1.046× [1.04–1.05] | ok |

"No decode" (`nda`) keeps one xor per weight and the multiply-accumulate. A harsher variant (`ndb`) that also lets the compiler drop the per-weight multiplies on the GEMV paths gives 1.07–1.09× at T=32; that is an upper bound, not a decode cost.

**Efficiency by tile size** (`scripts/r11_tile_efficiency.py`, Qwen3 shape; routing built so every touched expert serves exactly n tokens; % of the bytes floor at the probed 230 GB/s; guard ok):

| tokens per expert | kernel path | stock | ours | ours, no decode |
|---|---|---|---|---|
| 1 | 1-slot GEMV | 91% | **94%** | 96% |
| 2 | 2-slot GEMV | 60% | **66%** | 68% |
| 3 | 8×8 MMA | 40% | **60%** | 62% |
| 4 | 8×8 MMA | 30% | **59%** | 61% |
| 8 | 8×8 MMA | 15% | **55%** | 57% |

- The T=32 gap sits in the 2-slot path (~66%) and the MMA path (55–60%). The 1-slot path is bandwidth-bound.
- Decode costs 2–5% on every path.
- On the 2-slot path, `ndb` reaches 83%: dropping the per-weight multiplies gains ~26%. That path is bound by multiply-accumulate work, which makes it the best lead for the T=32 gap.

**Not re-measured in this pass:** LFM2.5 and GLM-4.7 runs, gpt-oss MXFP4, the accuracy tables, the Gemma-4 / Qwen3.6 server runs, the expert-cache simulation, the prefill and 8-/6-bit probes.

## 2026-11-10 — round 11: where the T=32 time goes (weight decoding is not it)

Kernel-only harness (`moelab.compare`, `moelab.slope`), Qwen3-30B shape, bf16, uniform routing, M4 Pro on battery (guard ok).
Ablations are timing-only copies of `metal_q4_tiles_v2` with deliberately wrong outputs.

| ablation (MMA path) | T=8 | T=16 | T=32 |
|---|---|---|---|
| no bit shuffle (`pg`/`pu`/`pw` repack) | 1.00–1.02× | 1.00–1.02× | 1.00× |
| no shuffle and no dequant (`q\|0x6400` → `P^s`) | 1.00–1.04× | 1.01–1.03× | **1.027×** |
| +256 empty threadgroup rows | — | — | 0.98× (CI 0.91–1.01) |

- **Killed: weight repacking and LUT/T-MAC decoding.** Removing the decode work on the MMA path gains ~3% at T=32; on all paths it is 4–5% (verification pass above). No decode scheme can recover the gap to the floor, which is 19–31% at T=32 across launches (`moelab.slope`; the first single launch read 73% of the floor at T=32 and 97% at T=8).
- **Not the cause: empty threadgroups.** Non-leader slots launch threadgroups that exit at once; 256 extra empty rows cost ≤2%.
- **Where the gap sits:** per-stage timing (`scratchpad stages.py`, noisy) puts gate_up at ~70% of its own floor at T=32 (~87% at T=8). Down is ~80%. Next suspects: the 2-slot GEMV path and the 8×8 MMA tiles (the 1-slot path was ruled out by the verification pass: ~94% of the floor).
- This corrects round 10's "ALU-bound on weight decoding" wording: the path is not bandwidth-bound at T=32, but decode ALU is not the limiter.

## 2026-11-08 — round 10: T=32 search (killed), expert-cache feasibility, MXFP4 for mlx-lm

**T=32 tile search** (background agent, kill criterion ≥ 5%): **killed.**
- The best change, a scalar N-slot down path for tiles of 2–3 slots, gives only +2–3%, and the gemma4 / qwen3.6 CIs include 1.0. It is not merged.
- **Key finding:** with 3–8 slots per tile, the 8×8 MMA path sits at ~60–65% of the bytes floor for any n, so it is ALU-bound by weight decode, not memory-bound. Removing the activation loads gains only 6%, and removing the dequant only 10%. (Later re-measured: 55–60% of the floor, and decode is 2–5%, so "bound by weight decode" is wrong; see round 11 and the verification pass.)
- Dead hypotheses: compacting the tile list (empty threadgroups are cheap), down SGK/LPR tuning, fusing the combine kernel (≤ 1%).
- The agent's worktree branch `worktree-agent-a571ee52ffbaad921` holds the N-slot down path.

**Expert cache for models larger than RAM** (simulated on real Qwen3 routing): a cache of 30% of experts gives 86% LRU hits and 94% optimal (Belady). The user chose to stay on kernels, so this is backlog #12.

**Speculative decoding for single-stream MoE: killed.** Qwen3.5/3.6 recurrent caches are not trimmable in mlx-lm.

**gpt-oss MXFP4 for mlx-lm** (follow-up to #2044):
- On real gpt-oss-20b weights, per-slot outputs (what `SwitchGLU` returns) cost almost nothing vs our dedicated k-summed path: layer speedup vs stock 1.09× (T=1), 1.52× (T=8), 1.84× (T=32).
- Branch `Tigerly1/mlx-lm:moe-kernels-mxfp4` adds MXFP4 pair/group kernels with biases and SwigluOAI to `switch_kernels.py`. 414 mlx-lm tests pass, including the new MXFP4 match/gradient/fallback tests.
- The `mlx_lm benchmark` A/B is **not yet valid**: it ran on battery while the antivirus scanner used 356% CPU, and main itself varied 2× between passes. It needs a re-run on AC.

## 2026-11-07 — upstream: PRs to ml-explore/mlx-lm

- **2026-11-08 update:** PR 1 (#2043) was closed to make room. **PR 2 is open as [ml-explore/mlx-lm#2044](https://github.com/ml-explore/mlx-lm/pull/2044).** The empty-prompt fix stays on the fork (`server-reject-empty-prompt`) for later.
- **PR 1 opened:** [ml-explore/mlx-lm#2043](https://github.com/ml-explore/mlx-lm/pull/2043), "server: reject empty prompts instead of ending the generation thread".
  - The bug: one empty prompt kills the batched server for every client.
  - The new test fails on main and passes with the fix; all 44 server tests pass.
- **PR 2 ready, not opened:** "SwitchGLU: grouped-expert Metal kernels for small batches of 4-bit experts".
  - Branch `Tigerly1/mlx-lm:moe-grouped-expert-kernels`, body in `docs/upstream/PR2_body_final.md`.
  - The full mlx-lm suite passes (411 tests); a gradient-through-custom_function test covers LoRA training.
  - **mlx-lm's own `mlx_lm benchmark`** (main vs branch, 2 passes), B=32:

    | model | speedup |
    |---|---|
    | Gemma-4 | **1.71×** |
    | Qwen3-30B | 1.56× |
    | DeepSeek-V2-Lite | 1.55× |
    | GLM-4.7-Flash | 1.40× |
    | LFM2.5 | 1.38× |

    B=1 is 1.03–1.08× (`runs/r9/upstream_mlx_lm_benchmark.log`).
  - GitHub refused to create it right after PR 1 (`CreatePullRequest` permission error; REST 404). This is probably a limit for first-time contributors. Open it once #2043 is reviewed, or from the web link.
- **Measurement pitfall caught before publishing:** the first A/B run `cd`'d into the branch checkout, so `python -m` loaded the branch in both arms (identical numbers). Fixed by running from a neutral directory and printing which code is imported.

## 2026-11-07 — round 9c: one patch for every MoE in mlx-lm; Gemma-4 / Qwen3.6 on a real server

- **Universal patch** (`moelab/universal.py`): replaces `SwitchGLU` itself. Each (token, expert) slot is a row with k=1, and at T=1 the k-slot GEMV runs without its k-reduction (`run_slots`, v4 `NORED`). Routing, weighting and shared experts stay the model's own code. `moelab.generate` / `moelab.serve` select it automatically for any 4-bit g64 SwitchGLU model without a dedicated patch.
- **Exactness:** with the bit-identical fallback as the kernel, logits equal stock on tiny models of 6 families with different routers: Qwen3-MoE, Qwen3.5, Gemma-4, LFM2-MoE, GLM-4.7-Flash, DeepSeek-V2. In total 778 tests pass (`.venv-latest`, mlx-lm 0.32.2).
- **Cost vs a dedicated patch** (Qwen3, kernels only, no fused router): 1.075× / 1.076× vs 1.086×.

**New families,** single stream (`--chat`, 2 launches) and concurrent requests (BatchGenerator):

| model | 1 chat | B=8 | B=32 |
|---|---|---|---|
| LFM2.5-8B-A1B 4-bit | 1.040× / 1.038× | 1.25× / 1.31× | **1.49× / 1.52×** (556 → 846 tok/s) |
| GLM-4.7-Flash 4-bit | 1.033× / 1.034× | 1.12× (1 launch) | **1.27×** (180 → 229 tok/s, 1 launch) |

- **Quality** on model-native text: PPL within 1%, top-1 agreement within noise. Two contended GLM runs were discarded and re-measured.

**Real `mlx_lm.server`** (`moelab.serve`, 256 tokens per reply, 2 rounds):

| model | 1 client | 8 clients | 32 clients |
|---|---|---|---|
| Gemma-4-26B-A4B | 1.11× | 1.18× | **1.43×** (152 → 218 tok/s; median reply 53 → 38 s; rounds 1.32× and 1.54×) |
| Qwen3.6-35B-A3B | 1.07× | 1.08× | 1.13× (179 → 203 tok/s; 38 → 35 s; rounds 1.09× and 1.18×) |

The server result files carry no guard status.

On the server, Qwen3.6 gains less than in BatchGenerator (1.24×) because a larger share of server time is prefill, which our kernels do not touch.

## 2026-11-07 — round 9b: MMA tiles on every 4-bit shape, Gemma-4 at 32 requests 1.25× → 1.70×

- **The cause.** The MMA expert tiles were gated on D, F % 128. Gemma-4 (F=704) therefore fell to scalar tiles, which are 2× slower than stock at load 4. The MMA kernels only need D, F % 64, which always holds with group-64 quantization.
- **Verification:** correct on F=704, 192 and D=320 at T=3–64; 530 kernel tests pass.
- **Layer level** (Gemma-4 shape): T=32 goes from 1.28× to **1.63×** [1.62–1.67], and T=64 reaches 1.88× (`moelab.compare`, 3 launches, guard ok; the first single-launch grid read 1.66× / 1.90×).
- **Load policy re-measured** (`runs/r9/grid_q4_mma64.json`): the "≤ 4 for non-%128" special case is gone. Gemma crosses at load 24–32, Qwen3.6 at load 8–12, which matches the existing rule.
- **Random-shape sweep:** 60 cases, all correct, median 1.21×, min 0.986×. The guard flagged contention at 92%, so this counts as a screen only.
- **Gemma-4 BatchGenerator,** 2 launches: B=8 **1.25×**, B=32 **1.70×** (232 → 394 tok/s).
- **Batched accuracy vs fp32** (`scripts/r9_batch_truth.py`): median logit error is ours 0.013 / 0.021 / 0.024 vs stock 0.028 / 0.027 / 0.025 at B=1 / 8 / 32. Argmax agreement is equal within one sequence.

## 2026-11-07 — round 9: the MoE models people actually run locally

**Choosing targets from data.** We ranked the 400 most-downloaded mlx-community repos and looked at the MoE models among them.
- The two most-downloaded MoE families had no moe-lab support:
  - Qwen3.5/3.6-35B-A3B (`qwen3_5_moe`): ~87k downloads;
  - Gemma-4-26B-A4B: ~35k downloads.
- Support existed only for gpt-oss, Qwen3-MoE and DeepSeek-V2.

**New support:**
- **Gemma-4:** int4 kernels gain a GeGLU activation (template `ACT`, tanh-GELU exactly as `nn.gelu_approx`) on every path: T=1 GEMV, scalar tiles, MMA tiles, and the fallback. The fused router is wired too (top-k → softmax → per-expert scale).
- **Qwen3.5/3.6:** gated shared expert added.

**Single-stream decode** (`--chat` prompt, 512 tokens, 2 launches):

| model | kernels | kernels + fused router |
|---|---|---|
| Gemma-4-26B-A4B 4-bit | 1.085× / 1.086× | **1.103× / 1.103×** (72.3 → 79.8 tok/s) |
| Qwen3.6-35B-A3B 4-bit | 1.031× / 1.029× | **1.106× / 1.105×** (83.8 → 92.7 tok/s) |

For Qwen3.6 the fused router matters: with E=256, the stock softmax plus argpartition is a large share of a step.

**Concurrent requests** (BatchGenerator, kernels + fused router, 2 launches, `runs/r9/batch_*`):

| model | B=1 | B=8 | B=32 |
|---|---|---|---|
| Gemma-4-26B-A4B | 1.106× / 1.109× | 1.139× / 1.140× | **1.251× / 1.254×** (230 → 290 tok/s) |
| Qwen3.6-35B-A3B | 1.105× / 1.103× | 1.095× / 1.093× | **1.240× / 1.242×** (289 → 358 tok/s) |

These gains are smaller than the 1.5–1.6× on the older models. The cause is structural, and the layer level shows it (compare, T=32: Qwen3.6 1.15–1.21×, Gemma-4 1.28×):
- **Qwen3.6:** with E=256 there is about 1 token per expert at B=32, so little weight reuse.
- **Gemma-4:** F=704 is not a multiple of 128, so T>1 ran on the scalar tiles instead of MMA. Fixed in round 9b: 1.70×.

**Accuracy** (`scripts/r9_layer_error.py`): per layer on real activations, against fp32 truth on the same inputs.

| model | our error | stock error | our layer closer to fp32 |
|---|---|---|---|
| Gemma-4 | 2.6e-3 | 5.1e-3 | 100% of 1,920 calls |
| Qwen3.6 | 3.2e-3 | 5.6e-3 | 100% of 2,560 calls |

- **Teacher-forced test** on model-native text, generated by the fp32 arm: PPL is equal within 1% across all arms. Top-1 agreement differences are within the noise of one 400-token text.

**Corrected harness pitfalls** (they would have produced false conclusions):
- **Raw-text perplexity on Gemma-4-IT:** PPL is ~300 on the corpus, which makes argmax agreement meaningless. We now use model-native text (`--quality-text`, `scripts/r9_native_text.py`).
- **Raw prompt on Gemma-4-IT:** the model falls into a "-----" loop and amplifies any perturbation, so all three arms disagree. We now use a chat prompt (`--chat`).
- **Tiny random models:** logits tolerance tests on them are meaningless, since even fp32 experts differ from stock by 4–14%. The patch tests now require exact equality with the bit-identical fallback, and mutation-checked: removing the shared expert fails.

**Ruled out (measured, not worth doing):**
- **8-bit and 6-bit kernels.** At T=1, stock already reads at 229–245 GB/s in 8-bit and 210–243 GB/s in 6-bit, the same level as our 4-bit kernel (239–255). The weights differ per call, so the SLC cache does not help (`scripts/r9_bits_probe.py`). The best case is a few percent.
- **Prefill MoE:** MoE is 55% of a Qwen3 4k-token prefill. But the layer already runs at 4.0 TFLOP/s against a 4.8 TFLOP/s dense-qmm ceiling for the same work, so the best case is ~1.10× prefill. Routing skew changes nothing (real vs random states: 1859 vs 1862 ms).
- **Further single-stream gains on Qwen3:** we are at ~75% of the bytes/bandwidth ceiling (105 of ~140 tok/s; corrected 2026-12-22, one token reads 1.71 GB, not 1.9). The rest is non-MoE (attention, lm_head, dispatch).

## Earlier (rounds 1–8, summary)
- **Concurrent serving:** real `mlx_lm.server` with 32 clients is 1.32–1.38× faster on Qwen3-30B-A3B, gpt-oss-20b and DeepSeek-V2-Lite. On Qwen3 it is 1.48× faster than llama.cpp at 32 clients (0.99× at 8 clients, 1.05× at 1 client).
- **Single stream:** Qwen3 1.17×, gpt-oss 1.10×, DeepSeek-V2-Lite 1.12×. T=1 kernels reach 93–100% of the bandwidth floor (re-measured: Qwen3 94.5%, DeepSeek 93.5%).
- **Load policy:** load = T·k/E decides kernel vs fallback; the fallback is bit-identical to mlx-lm.
- **Withdrawn after checking:** "router picks 9% wrong", "gain vanishes at long context", "decode is CPU-bound".
