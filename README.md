# oSplashMLX

oSplashMLX runs agentic coding workloads locally on Apple Silicon. It builds on
Splash 1.7.7's C++/Metal engine and DFlash2 decoder, with MLX mixed-quantization
and serving insights from oMLX 0.8.5. The primary target is
`Qwen4-35B-A3B-oQ4e-mtp` on a 20-core M5 Pro with 48 GiB of unified memory.

- **Draft selection.** The installer and engine match the draft's attention
  geometry and causal mask to the target family. Qwen4-35B-A3B takes the causal
  16Q/2KV RadixArk DFlash2 draft.
- **Conversation reuse.** Prefill recovery points are spaced at 2,048 tokens.
  During decode, the cache retains an ordinary state every 1,024 reply tokens
  and at the first eligible captured page through a thinking close. A client
  that edits an earlier reply can resume from that page. The governor can evict
  these states. Set `--reply-checkpoint-tokens` to a multiple of 32 to change
  the reply interval, or to zero to keep only the rolling policy.
- **Qwen4 prefill.** MLX affine checkpoints select `--activations auto` by
  default, enabling eligible INT8 prefill kernels. Qwen4 GGUFs keep their
  BF16 activation default. An explicit activation setting takes precedence.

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

Substitute the two local model paths. The launcher starts the server and
prepares its Python environment. The build produces `build/osplashmlx` and
`build/osplashmlx.metallib` alongside the original `build/splash` and
`build/splash.metallib` paths. For upstream setup and the desktop app, see the
[Splash documentation](docs/README.md).

## Compare live servers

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
  runs/splash-1.7.7.json runs/omlx-0.8.5.json --output runs/comparison.md
```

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
splash serve --model local/qwen \
  --model-dir /models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --draft-model /models/Qwen3.8-27B-DFlash2
```

This prepares local files without contacting the Hub; `--model` is the name
reported by the API. Omit `--draft-model` to use the family's draft from the
Hub cache, or add `--mmproj /models/mmproj-BF16.gguf` for a GGUF's vision.
See [local model files](docs/models.md#local-model-files) for details.

## Settings

Memory and context are sized automatically, up to the model's native context
window. To set your own limits or cache options, add these to `splash serve`:

| Option | Purpose |
| --- | --- |
| `--max-memory 28G` | Cap Metal memory use. |
| `--idle-release off` | Keep the model in memory while idle (default: release after 10m). |
| `--max-context 100K` | Set the context limit. Up to `1M` tokens. |
| `--language-only` | Skip vision; serve text only. |
| `--kv-format bf16` | Use BF16 KV cache. Default: 8-bit (INT8). |
| `--state-format bf16` | Use BF16 recurrent states, half the size. Default: FP32. |
| `--cached-states exact` | Cache recurrent states unquantized. Default: 8-bit (INT8). |
| `--activations bf16` | Use BF16 activations. Default: auto. |
| `--disable-ane` | Prefill on the GPU alone. Default: the 27B also uses the Neural Engine. |
| `--max-cache-disk 16G` | Cap the SSD cache (default: auto, up to 32 GiB; `0` turns it off). |
| `--persistent-cache` | Keep the SSD cache across restarts. Off by default. |

Use `--max-memory` to leave room for other applications.
The server listens on localhost without authentication by default. For LAN
access, authentication, browser apps on other origins, and other options, see
[server configuration](docs/server.md#server-configuration) or
`splash serve --help`.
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

## More

- [Documentation](docs/README.md): configuration, API, internals, building, and testing.
- [Issues and feedback](https://github.com/incoai/splash/issues)
- [Apache-2.0](LICENSE). GGUF kernels include MIT-licensed material from
  llama.cpp; see [third-party notices](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
