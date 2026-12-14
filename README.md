# oSplashMLX

Run local language models on Apple Silicon with a native C++ and Metal
engine, DFlash2 speculative decoding and an OpenAI-compatible API.
oSplashMLX builds on [Splash 1.7.7](https://github.com/incoai/splash)
and draws on [oMLX](https://github.com/jundot/omlx) for ideas in serving
and mixed quantization. The project is licensed under Apache 2.0.

[![Qwen4 oQ5e on a 48 GiB M5 Pro. 140.5 generation tokens per second with the 28 GiB profile and fixed verification.](docs/release-notes/1.8.0.svg)](docs/performance.md#choosing-a-memory-budget)

**[Get 1.8.0](https://github.com/alexanderisgood/oSplashMLX/releases/tag/1.8.0)** ·
[Start a local server](#local-qwen4-profile-for-a-48-gib-mac) ·
[Reproduce the results](docs/performance.md#repeating-the-http-comparison)

## What's New in oSplashMLX

- **Less temporary GPU memory.** Prefill and decode share scratch space
  while their commands run in sequence. The engine releases those buffers
  along with the weights on an idle or explicit memory release.
- **Long prompts and edits.** The server can tokenize independent chunks
  of a Qwen prompt in parallel and reuse token IDs up to an unchanged word
  boundary. See [long prompts and edits](docs/server.md#long-prompts-and-edits).
- **Apple10+ (M5) Metal 4 NAX kernels.** The two-barrier register-response
  compact WY GDN path (`ChunkedWYCompact`) runs by default for chunks of 64
  tokens or more. Other changes include a lean M32 INT8 prefill tile for dense
  and MoE projections, one-pass fused `hyper_up_mix_af8g64`, a four-simdgroup
  in-place MoE expert matrix kernel, and a 256-thread, 4 KiB `hyper_norm_int8`.
- **Rounds 5 and 6 kernel optimizations.** Apple10+ INT8 NAX dense and MoE
  prefill covers all 167 `af6g64` modules in `Qwen4-35B-A3B-oQ5e-mtp`. GDN gate,
  sparse and dense attention reduce, and MoE gate+up producers now fuse 80
  standalone prefill INT8 activation quantization dispatches. Round 6 adds
  bit-exact `uchar4` → `float4` fast dequantization for `af8g32`, `af8g64`, and
  `af8g128`, plus 4-column burst load pipelining in `matrix_sums`. Compile-time
  codebook-free `moe_gguf` removes 2 KiB of unused shared memory and the init
  barrier from affine and K-quant MoE dispatches. The two-fragment
  `hyper_up_mix_m32` reads weights once for `17..32` rows on `af8g64` and
  `af6g64`. Other updates eliminate bank conflicts in `moe_int8`, vectorize
  loads in `gguf_prefill_int8_tile`, hoist branch loads in `hyper_norm_int8`,
  and vectorize `moe_combine` with `bfloat4`.
- **Speculative decoding and scheduling.** Nucleus-aligned DFlash2 verification
  and EWMA-adaptive `StepCosts` guide decoding and scheduling. Draft selection
  checks attention geometry and the causal mask, pairing Qwen4-35B-A3B with the
  causal 16Q/2KV RadixArk DFlash2 draft.
- **Durable mid-reply caching and memory governor.** The cache keeps evictable
  checkpoints every 1,024 reply tokens and after thinking closes, letting
  clients resume after a mid-reply edit. The memory governor manages these
  checkpoints according to memory pressure. Set
  `--reply-checkpoint-tokens` to a multiple of 32 to change the interval or to
  zero to keep only the rolling policy. The default prefill recovery interval
  is 4,096 tokens, or two full 2,048-token chunks.
  Qwen4 MLX affine checkpoints default to `--activations auto` for
  eligible INT8 prefill, and Qwen4 GGUFs default to BF16 activations.

## Apple Silicon compatibility

The [engine's device check](runtime/metal/DeviceCapabilities.hpp) requires
macOS 26.4 or later and Apple GPU family 9 or later. The
`kernel-selection --library` test checks pipeline lookup for 15 simulated
GPU configurations on the local device.

- **M3 and M4 (Apple9)** automatically select non-NAX Metal kernel plans and
  support reply checkpoints, geometry-checked draft selection, nucleus-aligned
  DFlash2, EWMA `StepCosts`, and `--activations auto`.
- **M5 and later (Apple10+)** also enable the Metal 4 NAX
  paths, including compact two-barrier WY GDN and fused Qwen4 hyper/MoE kernels.

## Build and serve

Use an Apple Silicon Mac on macOS 26.4 or later, Xcode with the Metal toolchain,
and Python 3.12–3.14 for the server. From this checkout, run

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
make -j10 osplashmlx
./splash serve --model mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --model-dir /models/Qwen4-35B-A3B-oQ4e-mtp \
  --draft-model /models/RadixArk--Qwen4-35B-A3B-Dflash2 \
  --served-model-name qwen4 --port 18080
```

Substitute the two local model paths. `Qwen4-35B-A3B-oQ5e-mtp` is the recommended
5-bit mixed-precision checkpoint for Macs with 48 GiB or more. The launcher
starts the server and prepares its Python environment. The build produces
`build/osplashmlx` and `build/osplashmlx.metallib` alongside the original
`build/splash` and `build/splash.metallib` paths. For upstream setup and the
desktop app, see the [Splash documentation](docs/README.md).

### Local Qwen4 profile for a 48 GiB Mac

If oMLX already has `mlx-community/Qwen4-35B-A3B-oQ5e-mtp` and
`RadixArk/Qwen4-35B-A3B-Dflash2` under `~/.omlx/models`, run

```sh
./dev/serve-qwen4
```

On each start the profile runs this checkout's `./splash`, which checks
the engine and Metal build and prepares the Python environment. A bare
`splash` command can select a different installation on `PATH`.
First setup and dependency updates may need network access
for Python packages. It loads the local models without contacting the
Hugging Face Hub and starts the text-only server at
`http://127.0.0.1:18080/v1`. Requests can use the alias `qwen4`.
Responses report the full model ID by default. It uses a 30 GiB
engine budget, up to four concurrent requests, a 72K context limit and
an in-memory KV cache. It leaves the original weights in place. Its
model links and thinking key live under
`~/Library/Application Support/oSplashMLX` by default.

Set `SPLASH_MODEL_DIR` and `SPLASH_DRAFT_DIR` for other local paths,
`SPLASH_PORT` for another port or `SPLASH_DATA_DIR` for an absolute path
to the data directory. Additional `serve` options go after the command.

The 30 GiB profile normally keeps all routed experts in memory on a 48 GiB
M5 Pro. Check for `"streamed_experts": null` in `/status`. To leave more
room for other apps, try one of these smaller budgets. Each fixes the
expert store at the chosen size and reads missing experts from the SSD.

```sh
./dev/serve-qwen4 --max-memory 26G --expert-memory 16G
./dev/serve-qwen4 --max-memory 22G --expert-memory 12G --ple-memory 56M
```

On M5 and later, add `--activations auto-streamed` to either command to
use INT8 arithmetic for eligible [streamed experts](docs/server.md#streamed-experts)
during long prompts. Look for `streamed INT8 expert prefill enabled` at
startup. This flag alone leaves expert placement unchanged.

Switching between resident and streamed experts or changing activations
can change answers. For A/B runs, keep both settings the same, add
`--verify-rows all` and run one request at a time with the same seed and
cache history. The default verification policy adapts to measured timings.

## Verified Benchmarks (Apple M5 Pro · 20-core GPU · 48 GiB)

### Local Qwen4 oQ5e comparison

With a 12 GiB expert cache and a 22 GiB engine budget, oSplashMLX 1.8.0
finished six requests **7.7% sooner** than the [previous checkout](https://github.com/alexanderisgood/oSplashMLX/commit/2f2957f4757cea94ffca85beb5634ee0264871e3).
Across eight fresh launches, all 48 replies matched, including tool arguments.

| Six completed requests | Original | 1.8.0 |
| --- | ---: | ---: |
| Total request time | 25.47 s | 23.51 s |
| Mean time to first output | 979 ms | 845 ms |
| Generation after first output | 106.3 tokens/s | 112.9 tokens/s |
| Server CPU time | 32.41 s | 17.48 s |
| Peak native memory | 17.50 GiB | 16.73 GiB |

The same six requests reached **131.4 tokens/s** with a 26 GiB engine
budget and **140.5 tokens/s** with a 28 GiB budget on the optimized build.
Both used fixed verification and generated 2,088 tokens. For the 28 GiB
result, use the [local model setup](#local-qwen4-profile-for-a-48-gib-mac) and run

```sh
./dev/serve-qwen4 --max-memory 28G --expert-memory 18G --verify-rows all
```

See the [benchmark conditions and tradeoffs](docs/performance.md#local-qwen4-on-m5-pro)
for the launch order, sampling settings, concurrent streams, long prompts
and limits of these comparisons. The default profile uses adaptive verification.

### Earlier oQ4e results

Round 4 measurements used `Qwen4-35B-A3B-oQ4e-mtp` on an idle M5 Pro with the
official lossless Qwen4 sampling settings (`temp=1.0`, `top_p=0.95`,
`top_k=20`, and `xhigh` reasoning effort) and `--seed 42`. Dashes mark
unrecorded measurements.

With batched concurrency (`--max-concurrent-requests 4`), Round 4 warmup steps
took 24.52 ms at one lane, 29.85 ms at two, 40.49 ms at three, and 45.66 ms at
four. The multi-lane timings imply about 1.65×–2.15× the aggregate decode
throughput of one lane for parallel agent workloads.

| Scenario | Metric | oSplashMLX | Splash 1.7.7 | oMLX 0.8.5 |
| --- | --- | ---: | ---: | ---: |
| **Reasoning (4K)** | TTFT | **1.374 s** | 1.684 s | 3.635 s |
| | Cold prefill | **2,973 tok/s** | 2,427 tok/s | — |
| | Decode | **123.4 tok/s** | 113.7 tok/s | 67.0 tok/s |
| **Multiturn 1 (2K → 2,304)** | Cold prefill | **3,184 tok/s** | — | — |
| | Decode | **210.8 tok/s** | 126.8 tok/s | 79.3 tok/s |
| **Multiturn 2 (mid-reply edit)** | TTFT | **0.265 s** | 0.721 s | 1.146 s |
| | Decode | **109.0 tok/s** | — | — |
| **Code (8K)** | Cold prefill | **2,863 tok/s** | — | — |
| | Decode | **100.0 tok/s** | — | — |
| **Long context (16K)** | Cold prefill | **2,817 tok/s** | — | — |
| | Decode | **178.9 tok/s** | — | 57.3 tok/s |
| **Long context (Cold 64K · 67.4K → 384)** | TTFT | **27.072 s** | 32.046 s | 36.820 s |
| | Cold prefill | **2,490.2 tok/s** | 2,103.5 tok/s | 1,831.0 tok/s |
| | Decode | **150.0 tok/s** | 133.6 tok/s | 55.7 tok/s |
| | Physical footprint | **24.04 GiB** | — | 27.61 GiB |

### Round 6 vs Round 4 (`Qwen4-35B-A3B-oQ5e-mtp`, `--max-concurrent-requests 4`)

**Live HTTP server on an idle M5 Pro**

- Cold 16K prefill (`~16.0K` prompt tokens) — `2,702.2 → 2,814.9 tok/s` (**+4.2%**)
- Cold 64K prefill (`63,905` prompt tokens) — `25.370 s` (`2,518.9 tok/s`) →
  `24.645 s` (`2,593.0 tok/s`) (**+2.9%**, `-725 ms`)
- 4-lane aggregate decode (4 concurrent × 256 tokens) — `215.0 → 221.7 tok/s`
  (**+3.1%**), with mean per-lane decode `59.7 → 64.1 tok/s` (**+7.4%**)

**Deterministic fused GPU `decode-profile --attribute off`** (reverse-order
A/B, 2,048 prompt tokens, `fp32` state)

- Prefill 2,048 rows — `618.60 ms → 605.26 ms` (**+2.2%**)
- B1 decode cycle median fused GPU — `28.94 ms → 26.94 ms` (**-6.9%**)
- B2 decode cycle median fused GPU — `33.26 ms → 26.27 ms` (**-21.0%**)
- B3 decode cycle median fused GPU — `40.64 ms → 34.88 ms` (**-14.2%**)
- B4 `28-32` row step class (`hyper_up_mix_m32`) — `48.54 ms → 44.33 ms` (**-8.7%**)

## Compare live servers

Use a Git clone for the benchmark scripts and full test suite. GitHub's
automatically generated source archives omit development files.

Use the same Mac, target weights, tokenizer, chat template, context limit,
sampling settings and idle machine conditions for each backend. Record the
backend version, draft and precision settings with the results. Start each
server with an empty prefix cache and wait until it reports ready. Keep it
running for both turns of the multiturn scenario.

```sh
python3 dev/benchmarks/osplashmlx_bench.py --url http://127.0.0.1:18080 \
  --model qwen4 --label oSplashMLX --seed 42 --scenarios all --output runs/osplashmlx.json
```

Repeat against the Splash 1.7.7 and oMLX 0.8.5 endpoints with their own labels
and output paths. Pass `--pid` with the native inference PID to sample peak RSS
every 100 ms. Use `--scenarios reasoning,multiturn,code,longctx` to select
workloads and `--long-tokens 65536` for a larger journal. Each run writes JSON
and a sibling Markdown table. Compare the JSON files with

```sh
python3 dev/benchmarks/osplashmlx_bench.py --compare runs/osplashmlx.json \
  runs/splash-1.7.7.json runs/omlx-0.8.5.json
```

Add `--output PATH` to save the comparison as a Markdown file.

To compare two builds on identical requests, start both with the same weights,
an empty cache and `--verify-rows all`. Use the same seed, scenarios and order.
Add `--check-responses` to `--compare` to fail on sampling, prompt, token count,
finish reason or response differences. This check requires `stop` or `length`
and compares reasoning token counts when reported. The benchmark hashes reasoning and
visible content separately within a single digest after timing ends. It saves
neither text. Older results without this digest still work for timing comparisons.

For a [four-run comparison](docs/performance.md#repeating-the-http-comparison),
use `--abba` with `--compare` and pass the files in original, optimized,
optimized, original order. This checks the responses and the number of cached
prompt tokens reported for each request. It reports first-token time,
generation time per token and elapsed time. The report marks timings
as inconclusive when the gap between repeats exceeds 5% of their mean.

Every request streams at temperature 1.0, top-p 0.95, top-k 20 and xhigh
reasoning effort. TTFT runs from sending the request to the first nonempty
content or reasoning delta. Cold prefill divides reported prompt tokens by
TTFT and includes HTTP and scheduler time. A reported cache hit or a warm
turn leaves that cell blank. Decode divides completion tokens after the first
by elapsed time from that first delta to stream completion. The second agent
turn replays 70% of the first reply by character count, preserving its reasoning
field, then changes the tail. The JSON records actual usage and available
cache-reuse details so differences in generated lengths or history rendering
are visible.

## Use the API

OpenAI Chat Completions, Responses and Completions, and Anthropic Messages,
with streaming, tool calls, JSON Schema output, and base64 images and PDFs:

```bash
curl http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]
  }'
```

Reasoning follows the model default; `"reasoning_effort": "none"` turns it off
in Chat. Anthropic Messages requests ask for reasoning with `thinking`.
Flint and Inkling-2-Mini decide for themselves whether to reason: Inkling-2-Mini
still reasons briefly when asked for none.
[Reasoning settings](docs/server.md#default-reasoning-effort) ·
[Tool calls](docs/api.md#tool-calls) ·
[API details](docs/api.md)

## Models

Splash supports these model families, with a matching DFlash2 draft selected
automatically:

| Model | GGUF example | MLX 4-bit |
| --- | --- | --- |
| Qwen4-35B-A3B | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | `mlx-community/Qwen4-35B-A3B-4bit` |
| Qwen3.8-27B | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` | `mlx-community/Qwen3.8-27B-4bit` |
| Qwen3.6-35B-A3B | `unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M` | `mlx-community/Qwen3.6-35B-A3B-4bit` |
| Ornith-1.5-122B | `unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL` | `ornith-ai/Ornith-1.5-122B-MLX-4bit` |
| Qwen3.8-Flash-Next | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0` | `mlx-community/Qwen3.8-Flash-Next-4bit` |
| Flint | `unsloth/flint-GGUF:UD-Q4_K_XL` | `mlx-community/flint-mixed-3-4bit` |
| Inkling-2-Mini | `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M` | `mlx-community/Inkling-2-Mini-4bit` |

Unsloth GGUF variants span **1–8 bits**, including mixed-precision UD formats
up to `UD-Q8_K_XL`, whose BF16 tensors load too. Whole-BF16 and F16 models are
not supported: the installer refuses a GGUF whose projections and experts are
all BF16, F16 or F32.
[Prism ML Ternary Bonsai 2](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf)
and [2.5](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) are also
supported in PQ2_0 (7.2 GB), including vision. Inkling-2-Mini also loads
from its release, `thinkingmachines/Inkling-2-Mini`. Pass
`OWNER/REPO:VARIANT` to `--model`, as in the quick start. MLX targets can be
affine 2–8-bit, including mixed precision, mxfp4, mxfp8 or nvfp4. NVIDIA's and
unsloth's NVFP4 checkpoints and NVFP4 GGUFs also load. Smaller Qwen3.8-27B,
Qwen3.6-35B-A3B and Inkling-2-Mini variants, and Qwen4-35B-A3B UD-Q4_K_M, run on
[24 GB Macs](docs/performance.md#smaller-ggufs-on-24-gb-macs).
[27B variants](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) ·
[35B variants](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) ·
[Ornith-1.5-122B variants](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF/tree/main) ·
[Flash-Next variants](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main) ·
[Qwen4-35B-A3B variants](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) ·
[Inkling-2-Mini variants](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main)

Qwen4-35B-A3B uses [RadixArk's draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
Vision and the tokenizer come from the target model's source.
[Model loading and compatibility](docs/models.md#upstream-model-loading) ·
[Supported formats](docs/models.md#gguf-targets)

To serve files already on this Mac, pass the target's GGUF file or GGUF/MLX
directory directly, and a compatible local DFlash2 draft:

```bash
./splash serve --model local/qwen \
  --model-dir /models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --draft-model /models/Qwen3.8-27B-DFlash2
```

This prepares local files without contacting the Hub; `--model` is the name
reported by the API. Omit `--draft-model` to use the family's draft from the
Hub cache, or add `--mmproj /models/mmproj-BF16.gguf` for a GGUF's vision.
See [local model files](docs/models.md#local-model-files) for details.

## Settings

Memory and context are sized automatically, up to the model's native context
window. You can pass these limits and cache options to `./splash serve`.

| Option | Purpose |
| --- | --- |
| `--max-memory 28G` | Cap Metal memory use. |
| `--idle-release off` | Keep the model in memory while idle (default: release after 10m). |
| `--max-context 100K` | Set the context limit. Up to `1M` tokens. |
| `--language-only` | Skip vision; serve text only. |
| `--kv-format bf16` | Use BF16 KV cache. Default: 8-bit (INT8). |
| `--state-format bf16` | Use BF16 recurrent states, half the size. Default: FP32. |
| `--cached-states exact` | Cache recurrent states unquantized. Default: 8-bit (INT8). |
| `--activations bf16` | Keep GPU activations in BF16. Inkling-2 and non-affine Qwen4-35B-A3B checkpoints default to `bf16`. Other checkpoints default to `auto`. |
| `--activations auto-streamed` | Extend `auto` to eligible [streamed experts](docs/server.md#streamed-experts) during prompt processing. This can change answers and uses a separate persistent cache. |
| `--disable-ane` | Prefill on the GPU alone. Default: the 27B also uses the Neural Engine. |
| `--max-cache-disk 16G` | Cap the SSD cache (default: auto, up to 32 GiB; `0` turns it off). |
| `--persistent-cache` | Keep the SSD cache across restarts. Off by default. |

Use `--max-memory` to leave room for other applications.
The server listens on localhost without authentication by default. For LAN
access, authentication, browser apps on other origins, and other options, see
[server configuration](docs/server.md#server-configuration) or
`./splash serve --help`.
[KV precision](docs/server.md#kv-cache-precision) ·
[SSD cache](docs/server.md#ssd-cache) ·
[Advanced memory settings](docs/server.md#memory-and-context)

## Upstream Splash measurements

Measured with Splash 1.0 on an M5 Pro (16-core GPU, 48 GB), using its model
packages and selected SPEED-Bench coding prompts over HTTP. Ratios compare
with the next-fastest engine measured in that benchmark. Qwen3.8-Flash-Next
(`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`) was measured the same way
with this release on an M5 Pro (20-core GPU, 64 GB); its ratios compare with
Strata serving the same GGUF on that Mac.

| Metric | Qwen3.6-35B-A3B | Qwen3.8-27B | Qwen3.8-Flash-Next |
| --- | ---: | ---: | ---: |
| Decode · short prompt | 210 tok/s (1.7×) | 74 tok/s (2.0×) | 95 tok/s (1.3×) |
| Prefill · 32K prompt | 2,011 tok/s (1.3×) | 363 tok/s (1.2×) | 1,312 tok/s (1.3×) |
| Cached time to first token · 32K replay | 123 ms (6.6×) | 282 ms (7.3×) | 171 ms (212×) |
| Aggregate decode · 4 concurrent short prompts | 357 tok/s (2.0×) | 170 tok/s (3.9×) | 171 tok/s (2.4×) |

[Launch benchmarks](https://inco.ai/blog/splash/) ·
[Measurement details](docs/performance.md#splash-10-launch-benchmarks) ·
[Run benchmarks locally](docs/validate.md#local-benchmarks)

### GGUF against llama.cpp

Same Unsloth UD-Q4_K_M weights on Metal. Decode speed in tok/s:

| Model | Engine | M5 Pro, 20-core GPU | M3 Max, 40-core GPU |
| --- | --- | ---: | ---: |
| 27B | llama.cpp | 16 | 17 |
| | llama.cpp with MTP | 27 | 20 |
| | **Splash** | **74** | **92** |
| 35B-A3B | llama.cpp | 69 | 66 |
| | **Splash** | **175** | **209** |

That is **2.5–3.2×** as fast on the 35B and **4.5–5.3×** on the 27B
(**2.7–4.6×** against MTP).

**Closely matches llama.cpp's predictions.**

| Next-token agreement ↑ | 27B | 35B-A3B |
| --- | ---: | ---: |
| llama.cpp: CPU vs. GPU | 97.8% | 96.5–96.9% |
| llama.cpp: single-token vs. batched | 99.65–99.75% | 97.95% |
| **Splash vs. llama.cpp** | **99.30–99.45%** | **97.83–98.14%** |

Splash uses BF16 KV and `--disable-ane` in this comparison.
[Benchmark details](docs/performance.md#gguf-against-llamacpp)

## Design

Each supported model pairs a trained DFlash2 draft with Metal kernels for its
shapes. The runtime, scheduler, cache, and API are shared. Weights are
converted to the kernels' layouts as they load, with no copy on disk; kernels
ship precompiled in the upstream distribution.
[How Splash works](https://inco.ai/blog/splash/)

## Verification

Round 6 passed a full `-Wall -Wextra -Werror` build, `make test-engine-cpu`
(59/59 CPU test targets), `make test-sanitizers` (ASan/UBSan + TSan), and the
Python server tests. Metal verification covered `kernel-selection --library`
(1,445 pipelines and 5,490 golden groups), `gguf-dequant` (all 48 formats
bit-exact), `qwen4-kernels`, `linear-plan`, `gdn-metal`, `gdn-decode`,
`paged-attention-plan`, `attention-variants`, `gguf-moe`, and `gguf-projection`.

## More

- [Documentation](docs/README.md) covers configuration, the API, internals,
  building, and testing.
- [Issues and feedback](https://github.com/alexanderisgood/oSplashMLX/issues)
- Upstream projects include [Splash](https://github.com/incoai/splash)
  (Apache-2.0) and [oMLX](https://github.com/jundot/omlx).
  [MTPLX v3](https://github.com/youssofal/MTPLX/releases/tag/v3.0.0)
  also informed the work on streamed experts and table reads.
- oSplashMLX uses Apache-2.0. GGUF kernels include MIT-licensed material from
  llama.cpp, and model weights carry their own licenses.
  [LICENSE](LICENSE) · [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)
