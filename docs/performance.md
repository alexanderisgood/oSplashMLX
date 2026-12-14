# Performance

[Back to oSplashMLX](../README.md#compare-live-servers)

## Local Qwen4 on M5 Pro

We compared the original checkout at
`2f2957f4757cea94ffca85beb5634ee0264871e3` with
`src-a0eb1924684040c649f9bc156b6d4e3b6d1263366db1ded8417b96c5f958a478`.
The reference matched all 1,001 tracked files in that commit. We checked
the Python server, native executable and Metal libraries before and after
each measured launch. Both builds ran on the same 48 GiB M5 Pro with a
20-core GPU on macOS 27, on AC power with Low Power Mode off.

### Completed answers and fixed output limits

Each workload used eight fresh HTTP servers, four per build. The first
group ran original, optimized, optimized, original. The second ran optimized, original, original, optimized. For each request we compared the input, output digest,
token counts, finish reason and cached prompt length. The digests include
reasoning, visible output and any tool name and arguments. They exclude
transport IDs. We used synthetic prompts and never ran generated code
or invoked a tool.

- The **six completed requests** covered writing tests, revising code,
  writing in French, CSV, a constrained JSON object and a tool call. They used
  6,478 input tokens, no prompt cache hits and 2,088 output tokens per
  launch. Five ended normally and one ended with a tool call. The engine
  had a 22 GiB limit, a 12 GiB expert cache and a 56 MiB table cache.
- The **five capped requests** covered reasoning, coding, a two-turn
  conversation and a long prompt. They used 34,541 input tokens including
  3,072 cached tokens and generated 4,352 tokens per launch. All five
  reached the output limit during reasoning. The engine had a 26 GiB
  limit, a 16 GiB expert cache and automatic table sizing.

All runs used the same local Qwen4 oQ5e target and DFlash2 draft, four
slots, a 72K context limit, no disk KV cache, seed 42, the model's default
activation policy and `--verify-rows all`. Each launch used independent
APFS clones of the four shards containing the streamed table. Other files
stayed linked to the same local checkpoint. We left the system file cache
intact. Thermal and memory pressure samples stayed nominal and normal.

The same requests produced identical output hashes across all eight launches
of each workload. The table covers 48 completed replies and 40 capped replies.

| Measure | Complete, original | Complete, optimized | Change | Capped, original | Capped, optimized | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Elapsed (s) | 25.47 | 23.51 | −7.7% | 49.97 | 46.24 | −7.5% |
| First token (s) | 0.979 | 0.845 | −13.7% | 2.470 | 2.131 | −13.7% |
| Generation (tokens/s) | 106.3 | 112.9 | +6.3% | 115.5 | 122.2 | +5.7% |
| Server CPU (s) | 32.41 | 17.48 | −46.1% | 54.40 | 19.30 | −64.5% |
| Instructions (billions) | 331.72 | 69.54 | −79.0% | 682.04 | 85.93 | −87.4% |
| Read charges (GB) | 139.36 | 98.24 | −29.5% | 147.35 | 65.71 | −55.4% |
| Native peak (GiB) | 17.50 | 16.73 | −4.4% | 22.03 | 21.03 | −4.5% |
| Process energy (J) | 125.4 | 42.3 | Inconclusive | 239.0 | 52.8 | −77.9% |
| Planned scratch (MiB) | 1,583.609 | 761.625 | −51.9% | 1,583.609 | 761.625 | −51.9% |
| Expert slots | 5,684 | 5,816 | +2.3% | 7,670 | 7,802 | +1.7% |

Elapsed time sums the timed requests within a launch. It excludes setup,
model loading and warmup. First token measures the wait for the first
streamed output. We average these times over the four launches of each
build. For generation we pool tokens after the first in each response
and divide by the remaining streaming time.

We check each launch order separately. The repeat spread is the larger
gap between two measurements of the same build divided by their mean.
We use time per token to compare generation. To count a gain in both
orders, each order must show at most 5% spread and an improvement larger
than both 2% and twice its spread. The two cache sizes served different
workloads, so the table alone cannot tell you which cache size to use.

The largest within-order spread in total time was 0.76%. Both orders
showed gains for elapsed time, first token, generation and server CPU time.
The energy spread for completed answers reached 8.84%, so the two
energy averages in that column are descriptive only.

CPU time, instructions, read charges and energy are changes in
`proc_pid_rusage` counters (RUSAGE_INFO_V6) summed across the HTTP and
native server processes during each request. Read charges may differ
from physical SSD traffic. Process energy cannot establish whole-Mac
power consumption or battery life. Peak footprint is the mean of the
observed per-launch peaks of the native process. Driver memory, other
apps and reclaimable file pages can also affect system memory pressure.

The optimized build reuses temporary Metal buffers across stages, narrows
speculative expert reads and reduces CPU polling between GPU submissions.
Planned scratch covers shared prefill and decode memory. Freed space can
fund more expert slots and KV pages within the same limit. The timing
comparisons measure the combined effect of the changes.

### Choosing a memory budget

On the optimized build, four fresh launches ran the same six completed
requests with 16, 18, 18 and 16 GiB of expert cache. Both profiles used
automatic table sizing. The text, tool arguments and token counts matched
the earlier six-task runs. Each column averages two launches.

| Optimized build | 26 GiB limit, 16 GiB experts | 28 GiB limit, 18 GiB experts |
| --- | ---: | ---: |
| First output | 628 ms | 560 ms |
| Six requests | 19.61 s | 18.17 s |
| Generation | 131.4 tokens/s | 140.5 tokens/s |
| Peak native footprint | 20.75 GiB | 22.68 GiB |
| Read charges | 45.60 GB | 29.02 GB |

Run one profile from the 1.8.0 checkout with the [local Qwen4 model files](../README.md#local-qwen4-profile-for-a-48-gib-mac).

```sh
./dev/serve-qwen4 --max-memory 26G --expert-memory 16G --verify-rows all
./dev/serve-qwen4 --max-memory 28G --expert-memory 18G --verify-rows all
```

The 140.5 tokens/s result includes a larger expert cache. We did not
complete a matched original-build comparison at that size. The default
launcher uses a 30 GiB budget and adaptive verification. Its generated
text can vary even on repeated launches of the same build.

### Startup, long prompts and concurrency

- **Warm launch.** With a prepared model and one untimed launch per build,
  four fresh launches in ABBA order took 6.19 → 4.70 seconds from invoking
  `./splash serve` to the first visible text. The 96-token French replies
  matched. The measurement includes the normal build check, loading and
  warmup. It excludes the initial build and checkpoint preparation.
- **Long input.** For 67,413 prompt tokens without a cache hit, time to the
  first token fell from 30.06 to 25.60 seconds in ABBA order. A separate
  six-launch comparison with an optional INT8 arm measured 27.86 → 23.36
  seconds with the default activation policy. Both builds matched through
  384 output tokens. Adding `--activations auto-streamed` reduced the wait
  to 20.04 seconds in the latter comparison and changed the output.
- **Four simultaneous requests.** Two groups of four CSV conversions on
  each of four fresh servers in BAAB order generated 1,776 tokens per launch.
  Aggregate throughput from the first request to the last completed stream
  in each group rose from 247.8 to 290.9 tokens/s. All 32 replies matched
  byte for byte and parsed into the expected records. A separate mixed
  workload produced the expected records in all 48 replies, but three JSON replies
  differed in exact text. We excluded that workload from speed comparisons.

These comparisons used a 12 GiB expert cache, a 22 GiB limit, a 56 MiB
table cache and fixed verification. The first two used AC power. The
four-stream result used the same power source throughout its timed run.

### Checking output and memory use

Native checks on the local text model covered checkpoint capture,
restoration, spilled attention history and isolation between simultaneous
requests. The real-model runtime check and the separate two-to-eight-lane
isolation check passed. The wider regression and sanitizer matrix was
only partially run for this release.

Output hashes check reproducibility for these fixtures. They do not
evaluate the quality of generated code or prose. Changing the arithmetic,
verification policy or cache history can change a reply.

### Editing a long prompt

For repeated edits to a long text prompt, the [optional edit checkpoint](server.md#long-prompts-and-edits)
keeps a reusable prefix when the memory plan allows it. Enable it for a
single active request at a time with exact cached states and disk caching off.

```sh
OSPLASHMLX_KEEP_EDIT_CHECKPOINT=1 ./dev/serve-qwen4 \
  --max-memory 22G --expert-memory 12G --ple-memory 56M \
  --cached-states exact --verify-rows all
```

In a 17,039-token example, the engine restored 8,192 tokens on the first
revision and 8,768 on the second. An unchanged follow-up reused 17,024
tokens, leaving 15 to process. All eight outputs in the fixed-verification
fixture matched the original. Exact states need more memory than the
default INT8 states. The checkpoint can be evicted under pressure.

### Repeating the HTTP comparison

Open two terminals at the root of the optimized Git checkout. Its history
must include the original commit. Start on an idle Mac with
the [local Qwen4 files](../README.md#local-qwen4-profile-for-a-48-gib-mac)
and port 18080 free. Keep power and Low Power Mode unchanged. Each build
supplies its own Python server, native engine and Metal libraries. Both
use the same Python environment and prepared checkpoint. The client uses
an unauthenticated loopback server. Use a fresh shell without `SPLASH_API_KEY`,
`SPLASH_REASONING_EFFORT`, `SPLASH_DEFAULT_REASONING_EFFORT`,
`SPLASH_THINKING_TOKEN_BUDGET` or `SPLASH_THINKING_END_TEXT` overrides.

In the server terminal, build both engines and prepare the checkpoint.
Stop if any command fails. Leave the two paths under `$HOME/.omlx/models`
as shown for the default layout, or substitute the local directories.

```sh
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
candidate=$PWD
original=$(mktemp -d)
git archive 2f2957f4757cea94ffca85beb5634ee0264871e3 | tar -x -C "$original"
make -j3 -C "$original" all
make install-environment
make -j3 all
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SPLASH_DATA_DIR="$original/data"
unset OSPLASH_GDN_WY OSPLASHMLX_PLE_FILE_CACHE OSPLASHMLX_REPLY_CHECKPOINT_TOKENS
unset OSPLASHMLX_KEEP_EDIT_CHECKPOINT
model=mlx-community/Qwen4-35B-A3B-oQ5e-mtp
draft=RadixArk/Qwen4-35B-A3B-Dflash2
py="$candidate/.venv/bin/python"
bundle=$(PYTHONPATH="$candidate" "$py" -P -m install.local --language-only \
  --draft-model "$HOME/.omlx/models/$draft" "$HOME/.omlx/models/$model")
test -d "$bundle" || printf '%s\n' "$bundle" >&2

serve_trial() {
  engine="$1"
  shift
  PYTHONPATH="$engine" "$py" -u -P -m server.server "$bundle" \
    --binary "$engine/build/splash" --model "$model" --served-model-name qwen4 \
    --host 127.0.0.1 --port 18080 --max-context 72K --max-concurrent-requests 4 \
    --max-cache-disk 0 --allow-idle-sleep --verify-rows all "$@"
}
serve_completed() {
  serve_trial "$1" --max-memory 22G --expert-memory 12G --ple-memory 56M
}
serve_capped() {
  serve_trial "$1" --max-memory 26G --expert-memory 16G
}
```

Check that `$bundle` names a directory before starting either server.
In the client terminal, prepare a fresh results directory. The client
records server status before and after each run, outside the timed requests.

```sh
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
base=http://127.0.0.1:18080
runs=$(mktemp -d)
printf 'Results in %s\n' "$runs"
record_trial() {
  trial="$runs/$1"
  shift
  mkdir "$trial" &&
    curl -fsS "$base/status" > "$trial/ready.json" &&
    .venv/bin/python -m "$@" --output "$trial/run.json" &&
    curl -fsS "$base/status" > "$trial/done.json"
}
record_completed() {
  record_trial "$1" dev.benchmarks.qwen4_replay
}
record_capped() {
  record_trial "$1" dev.benchmarks.osplashmlx_bench --url "$base" --timeout 120 \
    --model qwen4 --seed 42 --scenarios reasoning,code,multiturn,longctx \
    --long-tokens 16384 --label "$1"
}
compare_trials() {
  .venv/bin/python -m "$@" --compare \
    "$runs/A1/run.json" "$runs/B1/run.json" "$runs/B2/run.json" "$runs/A2/run.json"
}
```

For each row, start the server, wait for `Ready`, then run the client
once. After the client exits, press Control-C once in the server terminal.
Wait for shutdown and let the Mac cool before the next row. Launch a
fresh server even between B1 and B2.

| Server terminal | Client terminal |
| --- | --- |
| `serve_completed "$original"` | `record_completed A1` |
| `serve_completed "$candidate"` | `record_completed B1` |
| `serve_completed "$candidate"` | `record_completed B2` |
| `serve_completed "$original"` | `record_completed A2` |

In the client terminal run `compare_trials dev.benchmarks.qwen4_replay`.
The six requests use temperature zero, seed 42 and reasoning effort
`none`. They omit `top_p` and `top_k`, so both servers supply the Qwen4
defaults of 0.95 and 20. The first five should finish with `stop`, the last with
`tool_calls`. The recorded output counts were 541, 352, 470, 313, 128
and 284. None reused cached prompt tokens, even though the first two
shared a cache salt. The replay checks that the requests and responses
match across runs. It never runs generated code or invokes tools.

For the five capped requests, save the path to the previous results and
set `runs=$(mktemp -d)` in the client terminal. Repeat the table with `serve_capped` and `record_capped`, then
run `compare_trials dev.benchmarks.osplashmlx_bench --abba`. This profile
uses automatic table sizing, temperature 1.0, top-p 0.95, top-k 20,
seed 42 and `xhigh` reasoning. Check that each `finish_reason` is `length`
and that completion counts are 768, 512, 2304, 384 and 384. The cached
prompt counts should be 0, 0, 0, 3072 and 0. Matching early stops can
pass the general comparison but would change this workload.

For each workload, repeat with a fresh results directory in **B1, A1, A2,
B2** launch order. Keep the same `compare_trials` command. The script
assigns the first and last files to the original build regardless of when
they were recorded. Compare the output hashes across both orders. A
passing comparison can include changes within the margin.

Check the two status snapshots per launch. Confirm that
`identity.cache.build_id` matches the intended engine's
`build/engine/build-identity.json`, `identity.cache.activations` is `auto`,
`verify_rows` is `all` and
`memory_plan.budget.configured_memory_limit_bytes` matches the profile.
The budget's `shared_prefill_bytes` plus `shared_decode_bytes` gives the
planned temporary GPU storage. Exclude trials with a stale status, an
engine restart, a weight restore, thermal throttling or elevated memory
pressure. Check that `instance.id` stays the same within a launch and
changes between launches. The `requests.completed` counter should rise from zero to six
or five.

For a separate comparison with resident experts, choose a fresh results
directory and use `serve_trial "$original" --max-memory 30G` and the
matching candidate command with the capped client. Check that
`streamed_experts` is null. The table can still stream. Adaptive verification
(`--verify-rows auto`) can change sampled replies even with a fixed seed.

These commands repeat the HTTP workloads. The recorded experiment also
gave the four large table shards distinct APFS clone identities on each
launch, checked status after every request and collected macOS process
counters separately. The replay reuses one model directory, so operating
system file caching can affect repeat timings.

### Streamed table reads

The following two sections describe earlier experiments on intermediate builds.

Each 96-byte Qwen4 table row in the local oQ5e checkpoint needs 80 bytes of
codes, 8 bytes of scales and 8 bytes of biases. These come from three
different offsets. The new reader lets macOS reuse scale and bias pages,
with read-ahead off. Each 16 KiB coefficient page can supply 2,048 rows.
The codes still use uncached reads.

Two experiments repeated the five capped requests on AC power. Each
compared the optimized engine before this change (A) with a prototype
using the new reader (B). Every launch used distinct APFS clones of the
four shards containing the table. The other files stayed linked to the
same local checkpoint. The system page cache stayed intact. Across each
set of four runs, all response hashes, cached token counts, output counts
and draft acceptance counts matched. Each server generated 4,352 tokens.

| Seed and order | Native read charges A → B | CPU instructions for both server processes A → B |
| --- | ---: | ---: |
| 83, BAAB | 5.49 → 3.71 GB (−32.4%) | 39.41 → 31.26 billion (−20.7%) |
| 42, ABBA | 6.04 → 3.98 GB (−34.2%) | 43.05 → 33.62 billion (−21.9%) |

Each cell compares two-run means. The larger repeat spread stayed below
0.3% for read charges and 2% for instructions. The read counter measures
bytes charged to the native process by macOS during the requests. It
includes other reads and cannot measure physical SSD traffic. These runs
did not establish a change in generation speed or energy use.

The coefficient payload eligible for the file cache was 2.38 GiB, outside
the engine budget. macOS can reclaim the pages. The current reader also
checks that this payload fits within 5% of physical memory. See
[PLE table streaming](server.md#ple-table-streaming) for the status field,
fallback conditions and opt-out.

### Local checkpoint preparation

On the same Mac, preparing the local target and draft in two fresh
installation directories per version took 16.18 and 15.64 seconds on
the original build, then 4.88 and 4.87 seconds with parallel hashing.
The resulting assembly IDs agreed. Filesystem caches may have been warm.
These times exclude downloading, compilation, GPU loading and inference.

In a separate ABBA test, a previous assembly already held records for 17
files. Five APFS clones with new file identities required rehashing
11,806,646,259 bytes. The two policies produced identical records and
reused all 12 unchanged digests. Parallel rehashing cut the mean time for
this step from 3.887 to 1.746 seconds (−55.1%, 1.2% repeat spread).
Total process CPU time rose from 3.880 to 4.088 seconds (+5.4%).
With no changes, checking the records took about 28–29 µs in both cases.

## Splash 1.0 launch benchmarks

Measured for the Splash 1.0 release (September 2026) on an M5 Pro (16-core
GPU, 48 GB), serving the Qwen3.8-27B and Qwen3.6-35B-A3B Splash packages:
selected SPEED-Bench coding prompts over HTTP, a 1,024-token output limit,
reasoning on (medium for the 27B). The ratio in each cell is against the
next-fastest engine we measured. At the time, the MLX 4-bit models prepared to
the packages' target weights, byte for byte but for the 27B's 48 per-layer GDN
decay vectors, each within a float ULP, and decoded within 0.5% of them on this
M5 Pro ([upstream loading](../dev/benchmarks/upstream-loading.md)). MLX targets
now load into the weight layout of GGUF targets and run on the same kernels,
which [GGUF against llama.cpp](#gguf-against-llamacpp) measures.

| Metric | Qwen3.6-35B-A3B | Qwen3.8-27B |
| --- | ---: | ---: |
| Decode · short prompt | 210 tok/s (1.7×) | 74 tok/s (2.0×) |
| Prefill · 32K prompt | 2,011 tok/s (1.3×) | 363 tok/s (1.2×) |
| Cached time to first token · 32K replay | 123 ms (6.6×) | 282 ms (7.3×) |
| Aggregate decode · 4 concurrent short prompts | 357 tok/s (2.0×) | 170 tok/s (3.9×) |

Splash 1.0 led on every measure at every prompt length we tested, and the lead
grew with load: 3.8× at four concurrent 32K requests on the 35B. The
[launch post](https://inco.ai/blog/splash/) has the method and the full
comparison against oMLX, Lily, uzu, and Ollama.

For repeatable measurements on your Mac, see [local benchmarks](validate.md#local-benchmarks).

## GGUF against llama.cpp

We compared Splash with llama.cpp (e6ab7c1, Metal) on the same Unsloth
UD-Q4_K_M files. For accuracy, both read the same text, 16,384 positions of
prose, code and chat, and at each position we compared the tokens they rank
first:

| Same token ranked first | Qwen3.8-27B | Qwen3.6-35B-A3B |
| --- | ---: | ---: |
| Splash and llama.cpp | 99.30–99.45% | 97.83–98.14% |
| llama.cpp on the CPU and on Metal | 97.8% | 96.5–96.9% |
| llama.cpp one token at a time and batched | 99.65–99.75% | 97.95% |

The positions where they differ are near-ties: there, llama.cpp's two best
tokens are a median 0.03–0.10 nats apart, against 2.6–2.7 nats over all
positions. Splash's perplexity is 0.1–0.4% (27B) and 0.1–0.9% (35B) above
llama.cpp's; llama.cpp's CPU backend is 1.7–1.8% above its Metal on the 27B.
Splash's figures cover an M5 Pro and an M3 Max with `--kv-format bf16` and
`--disable-ane`; the INT8 cache with bf16 queries (`--activations bf16`)
gives 99.23–99.25% and 97.92–97.94% on the M5 Pro.

Speed uses the selected SPEED-Bench coding prompts described above, with
greedy sampling. llama-server runs with its default settings, which do not
speculate, and for the 27B also
with the MTP draft Unsloth ships:

| Decode tok/s | M5 Pro, 20-core GPU | M3 Max, 40-core GPU |
| --- | ---: | ---: |
| Qwen3.6-35B-A3B · Splash | 175 | 209 |
| Qwen3.6-35B-A3B · llama.cpp | 69 | 66 |
| Qwen3.8-27B · Splash | 74 | 92 |
| Qwen3.8-27B · llama.cpp | 16 | 17 |
| Qwen3.8-27B · llama.cpp with MTP | 27 | 20 |

Splash decodes 2.5–3.2× as fast as llama.cpp on the 35B and 4.5–5.3× on
the 27B (2.7–4.6× against its MTP); the ratios are of the unrounded rates.
Prefilling a 2,048-token chunk, it runs at 559 tok/s against 374 on the 27B
and 3,662 against 1,968 on the 35B on the M5 Pro, and at 245 against 193 and
1,814 against 1,575 on the M3 Max.

## Smaller GGUFs on 24 GB Macs

Measured on a 24 GB M6 (12-core GPU), with each model's DFlash2 draft:

| Unsloth GGUF | Code decode | Advertised context limit |
| --- | ---: | ---: |
| `Qwen3.8-27B-GGUF:UD-IQ3_XXS` | 43.5 tok/s | 53,241 tokens (81,913 with `--language-only`) |
| `Qwen3.6-35B-A3B-GGUF:UD-Q2_K_XL` | 145 tok/s | 256K tokens |
| `Inkling-2-Mini-GGUF:UD-IQ3_XXS` | 68–79 tok/s | 160,785 tokens (197,649 with `--language-only`) |

Inkling-2-Mini's row is four 256-token answers to a code prompt over two
starts, with its vision tower loaded and its experts, 10.2 GiB, all in memory;
prose answers decoded at 53 to 59 tokens a second, and a 2,890-token prompt
prefilled in 2.6 s.

`Qwen4-35B-A3B-GGUF:UD-Q4_K_M`, the desktop app's recommended model from 24 GB
Macs up, serves on them too: its routed experts and its 11.5 GB PLE table
stream from the SSD (`--expert-memory` and `--ple-memory` auto), so it decodes
more slowly than on a Mac of 36 GB or more.
It has no row above, as it has not been measured on a 24 GB Mac; measured under
a 24 GB Mac's memory budget on an M5 Max, it loaded and passed every check.

The context column reports capacity, not the prompt length of the decode
measurement. The SSD cache, on by default, sets its state staging aside within
this memory: on the M6 it costs the 27B 4,096 tokens of advertised context,
which `--max-cache-disk 0` gives back (57,337 tokens, 86,009 with
`--language-only`). Coding agents need about 100K tokens (Claude Code's own
prompt is about 33K, and at 64K it compacted repeatedly and stopped), so serve
the 27B with `--language-only` for them; with `--disable-ane` and
`--max-cache-disk 0` as well it advertises 102,393 tokens.

Splash grows into free memory only while macOS reports no memory pressure and
its spare memory, the free, file-backed and purgeable pages and half of what
compressing other applications would free, keeps a reserve of 7% of the Mac's
memory (2 to 7 GiB) and a 1 GiB margin, 3 GiB on these Macs. It gives cached
memory back when that spare memory runs short of the margin, not for macOS's
warning alone, but a request in service still takes the memory it needs within
`--max-memory`, so these models leave other applications little room. A request that cannot get memory waits for it,
and so do the requests of its priority or below that the scheduler would start
after it. While an earlier request is at work, as one prefilling a prompt near
the context limit can be for many minutes, they wait with no time limit; without
one, the request refused memory fails after 30 s with `resource_timeout`: close
memory-heavy applications, or serve with `--language-only`. To bound the wait,
give requests a `timeout`, or serve with `--request-timeout`, which bounds the
long request too. A streaming request receives a keepalive every 2 s while it
waits; a non-streaming one receives nothing until its answer, so a client's
read timeout may end it first.
Critical memory pressure can suspend a long request; the
[SSD cache](server.md#ssd-cache), on by default, keeps its progress and
cached prefixes, and writes whenever memory runs short: serving
Ternary-Bonsai-2-27B PQ2_0 to six clients' mixed traffic for 30 minutes, a
16 GiB SSD cache on the M6 wrote 26 GB, about 50 GB an hour, and read 36 GB.
`--max-cache-disk-writes` sets a write budget to spare the drive, such as
`25G` a day on a 256 GB Mac: once it is spent, the cache writes nothing and
keeps to memory until the budget refills.

See [the low-bit GGUF measurements](https://github.com/incoai/splash/pull/160)
for the workloads, memory pressure, SSD settings and limitations, and
[the Bonsai measurements](https://github.com/incoai/splash/pull/166) for PQ2_0.
