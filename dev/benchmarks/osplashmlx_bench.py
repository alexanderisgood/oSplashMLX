#!/usr/bin/env python3
"""Stream comparable agent workloads against an OpenAI-compatible chat endpoint."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import threading
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SCENARIOS = ("reasoning", "multiturn", "code", "longctx")
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, reasoning_effort="xhigh")
# Approximate Qwen token costs per generated record. Usage from the endpoint
# supplies every measured token count.
RECORD_COST = {"reasoning": 39, "multiturn": 39, "code": 82, "longctx": 37}
REQUESTS = {
    "reasoning": (
        "Audit the scheduler trace below. A writer can retire a generation after its final reader releases it. "
        "Find the earliest release which races a reader. Derive the invariant, give a minimal counterexample "
        "with happens-before edges, and propose a fix that preserves concurrent reads."
    ),
    "multiturn": (
        "You are reviewing an inference server after a live incident. Reconstruct how overlapping requests "
        "cause the trace below. Write a detailed incident review covering ownership, cancellation, replay, "
        "memory accounting and verification. Give each failure a concrete timeline and finish with a JSON "
        "tool request to inspect the responsible function. Aim for 1800 to 2200 tokens."
    ),
    "code": (
        "Refactor this multi-file C++ cache and its Python caller. Each shard releases its read guard before "
        "the asynchronous callback consumes the borrowed page. Preserve the Python API and batching. Give "
        "a minimal patch for the common interface, one migration example and a deterministic regression test."
    ),
    "longctx": (
        "Read the complete storage migration journal. Reconcile the mismatched checksums with the parent "
        "transactions. Identify the earliest corrupt shard, its last good parent, and the smallest rollback "
        "set. Cite evidence from the beginning, middle and end."
    ),
}


def record(scenario, i):
    if scenario == "code":
        return (
            f"// shards/s{i}.cpp\nFuture Shard{i}::read(Key k) {{\n"
            "  auto guard = cache.pin(k);\n  auto page = guard.view();\n"
            "  return queue.submit([page] { return decode(page); });\n}\n"
            f"# clients/shard_{i}.py\nasync def fetch_{i}(key):\n"
            f"    return await pool.shards[{i}].read(key)\n"
        )
    if scenario == "longctx":
        checksum = (i * 17 + 11) % 997
        return (
            f"txn {i} parent {max(0, i - 1)} shard {i % 31} region {i % 7}: "
            f"copied page {i % 83}, expected checksum {checksum}, "
            f"verified {(checksum + (i % 127 == 63)) % 997}.\n"
        )
    return (
        f"Epoch {i}: reader {i % 19} pins page {i % 43} generation {i % 13}; "
        f"writer {i % 5} publishes generation {i % 13 + 1}. "
        f"Reader fence reports {('pending', 'complete', 'pending')[i % 3]}; "
        f"reclaimer {('holds', 'holds', 'retires')[i % 3]} the old page.\n"
    )


def prompt(scenario, target):
    count = max(1, (target - 65) // RECORD_COST[scenario])
    return (
        REQUESTS[scenario] + "\n\n" + "".join(record(scenario, i) for i in range(count))
    )


def _rss_gib(pid):
    try:
        rss_kib = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)], text=True, stderr=subprocess.PIPE
        )
    except (FileNotFoundError, PermissionError):
        return None
    return int(rss_kib) / 1024**2


def _physical_footprint_gib(pid, base_url):
    if base_url:
        root = (
            base_url.rstrip("/").removesuffix("/chat/completions").removesuffix("/v1")
        )
        try:
            with urlopen(root + "/status", timeout=1) as response:
                status = json.load(response)
            size = status["memory_governor"]["host_telemetry"]["phys_footprint_bytes"]
            if (
                type(size) is int
                and size > 0
                and not status.get("transport", {}).get("status_stale")
            ):
                return size / 1024**3
        except (
            OSError,
            HTTPException,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
        ):
            pass

    if sys.platform == "darwin":
        try:
            report = subprocess.check_output(
                ["footprint", "-p", str(pid), "--noCategories", "-f", "bytes"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        # -f bytes prints the kernel ledger in bytes. Some versions show
        # only the per-process Footprint header, followed by the page size.
        for label in ("phys_footprint", "Footprint"):
            match = re.search(
                rf"^[ \t]*{label}:[ \t]*([0-9][0-9,]*)[ \t]*(?:bytes?|B)?[ \t]*(?:\(|$)",
                report,
                re.IGNORECASE | re.MULTILINE,
            )
            if match:
                return int(match[1].replace(",", "")) / 1024**3
    return None


def sample_server_memory_gib(pid, base_url=None):
    """Sample the native inference process serving base_url, in GiB for each available measurement."""
    footprint = _physical_footprint_gib(pid, base_url)
    return {"rss_gib": _rss_gib(pid), "phys_footprint_gib": footprint}


class MemorySampler:
    """Keep peaks during prefill and decode. Slow footprint probes run independently of the 100 ms RSS poll."""

    def __init__(self, pid, base_url):
        self.pid = pid
        self.base_url = base_url
        self.peaks = dict(rss_gib=None, phys_footprint_gib=None)
        self.stop = threading.Event()
        self.threads = []
        self.error = None

    def record(self, key, value):
        if value is not None:
            self.peaks[key] = max(self.peaks[key] or 0, value)

    def poll(self, key, interval, read, args):
        while not self.stop.wait(interval):
            try:
                self.record(key, read(*args))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                self.error = error
                return

    def __enter__(self):
        if self.pid:
            self.peaks = sample_server_memory_gib(self.pid, self.base_url)
            for probe in (
                ("rss_gib", 0.1, _rss_gib, (self.pid,)),
                (
                    "phys_footprint_gib",
                    1,
                    _physical_footprint_gib,
                    (self.pid, self.base_url),
                ),
            ):
                thread = threading.Thread(target=self.poll, args=probe, daemon=True)
                thread.start()
                self.threads.append(thread)
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        for thread in self.threads:
            thread.join()
        if self.pid and exc_type is None:
            if self.error:
                raise RuntimeError(
                    f"Memory sampling failed for PID {self.pid}"
                ) from self.error
            for key, value in sample_server_memory_gib(self.pid, self.base_url).items():
                self.record(key, value)


def events(response):
    """Dispatch SSE data fields on blank lines, ignoring comments and keepalives."""
    fields = []
    for raw in response:
        line = raw.rstrip(b"\r\n")
        if not line:
            if fields:
                yield b"\n".join(fields)
                fields.clear()
        elif line == b"data" or line.startswith(b"data:"):
            fields.append(line[5:].removeprefix(b" "))
    if fields:
        yield b"\n".join(fields)


def stream(args, name, messages, limit, warm=False):
    body = dict(
        model=args.model,
        messages=messages,
        max_tokens=limit,
        stream=True,
        stream_options={"include_usage": True},
        **SAMPLING,
    )
    if args.seed is not None:
        body["seed"] = args.seed
    if name.startswith("multiturn"):
        body["chat_template_kwargs"] = {"preserve_thinking": True}
    payload = json.dumps(body, ensure_ascii=False).encode()
    req = Request(
        args.url,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    first = end = usage = finish_reason = None
    reasoning, content = [], []
    with MemorySampler(args.pid, args.url) as memory:
        start = time.perf_counter()
        with urlopen(req, timeout=args.timeout) as response:
            if response.status != 200:
                raise ValueError(f"{name}: unexpected HTTP status {response.status}")
            for data in events(response):
                now = time.perf_counter()
                if data.strip() == b"[DONE]":
                    end = now
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise ValueError(f"{name}: {chunk['error']}")
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta") or {}
                    thought = (
                        delta.get("reasoning_content") or delta.get("reasoning") or ""
                    )
                    answer = delta.get("content") or ""
                    if first is None and (thought or answer):
                        first = now
                    reasoning.append(thought)
                    content.append(answer)
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
    if end is None or first is None or not usage:
        raise ValueError(
            f"{name}: stream must supply text or reasoning, final usage and [DONE]"
        )
    if finish_reason not in ("stop", "length"):
        raise ValueError(f"{name}: unsuccessful finish_reason {finish_reason!r}")
    inputs, outputs = usage["prompt_tokens"], usage["completion_tokens"]
    if (
        type(inputs) is not int
        or type(outputs) is not int
        or inputs < 1
        or not 1 <= outputs <= limit
    ):
        raise ValueError(f"{name}: invalid token counts in final usage")
    ttft = first - start
    details = usage.get("prompt_tokens_details") or {}
    # Hash after the timed interval. Preserve the boundary between reasoning
    # and visible text, independent of how many SSE chunks carried either.
    thought, answer = "".join(reasoning), "".join(content)
    response_bytes = json.dumps([thought, answer], separators=(",", ":")).encode()
    result = dict(
        scenario=name,
        max_tokens=limit,
        prompt_tokens=inputs,
        completion_tokens=outputs,
        ttft_s=ttft,
        elapsed_s=end - start,
        decode_tok_s=(outputs - 1) / (end - first) if end > first else None,
        cold_prefill_tok_s=None
        if warm or details.get("cached_tokens")
        else inputs / ttft,
        peak_rss_gib=memory.peaks["rss_gib"],
        **memory.peaks,
        usage=usage,
        finish_reason=finish_reason,
        response_sha256=hashlib.sha256(response_bytes).hexdigest(),
        messages_sha256=hashlib.sha256(
            json.dumps(messages, ensure_ascii=False).encode()
        ).hexdigest(),
    )
    return result, thought, answer


def run(args):
    results = []
    for scenario in args.scenarios:
        size, limit = {
            "reasoning": (4096, 768),
            "multiturn": (2048, 2304),
            "code": (8192, 512),
            "longctx": (args.long_tokens, 384),
        }[scenario]
        messages = [{"role": "user", "content": prompt(scenario, size)}]
        first = "multiturn.1" if scenario == "multiturn" else scenario
        row, thought, answer = stream(args, first, messages, limit)
        results.append(row)
        if scenario == "multiturn":
            # Preserve the two API fields and their exact text up to the cut.
            # A cut inside reasoning closes it early in the rendered history.
            total = len(thought) + len(answer)
            kept = int(0.70 * total)
            if not kept:
                raise ValueError("multiturn.1 produced too little text to replay")
            prior = {
                "role": "assistant",
                "content": answer[: max(0, kept - len(thought))]
                + '\n{"tool": "inspect", "scope": "cache"}',
            }
            if thought:
                prior["reasoning_content"] = thought[:kept]
            messages.extend(
                [
                    prior,
                    {
                        "role": "user",
                        "content": "The inspect tool found two live readers. "
                        "Revise the fix and give the next verification command.",
                    },
                ]
            )
            follow, _, _ = stream(args, "multiturn.2", messages, 384, warm=True)
            follow.update(replayed_characters=kept, original_characters=total)
            results.append(follow)
    return dict(
        schema_version=1,
        label=args.label,
        model=args.model,
        url=args.url,
        sampling=SAMPLING,
        seed=args.seed,
        long_tokens=args.long_tokens,
        rss_pid=args.pid,
        results=results,
    )


METRICS = (
    ("prompt_tokens", "Prompt tokens"),
    ("completion_tokens", "Output tokens"),
    ("ttft_s", "TTFT (s)"),
    ("cold_prefill_tok_s", "Cold prefill (tok/s)"),
    ("decode_tok_s", "Decode (tok/s)"),
    ("peak_rss_gib", "Sampled peak RSS (GiB)"),
    ("phys_footprint_gib", "Sampled peak physical footprint (GiB)"),
)


def check_responses(runs):
    """Compare identical workloads and streamed answers without retaining response text."""
    if len(runs) < 2 or not runs[0]["results"]:
        raise ValueError("response comparison needs at least two nonempty runs")
    reference = runs[0]
    reasoning_counts = {}
    for run in runs:
        if (run["sampling"], run["seed"]) != (reference["sampling"], reference["seed"]):
            raise ValueError(f"{run['label']} has different sampling settings or seed")
        if len(run["results"]) != len(reference["results"]):
            raise ValueError(f"{run['label']} has a different number of requests")
        for index, (expected, actual) in enumerate(
            zip(reference["results"], run["results"])
        ):
            name = expected["scenario"]
            for key in ("messages_sha256", "response_sha256"):
                digest = actual.get(key)
                if not isinstance(digest, str) or not re.fullmatch(
                    "[0-9a-f]{64}", digest
                ):
                    raise ValueError(f"{run['label']} has invalid {key} for {name}")
            # A cancelled response can still include usage and [DONE].
            if actual.get("finish_reason") not in ("stop", "length"):
                raise ValueError(
                    f"{run['label']} has no successful finish_reason for {name}"
                )
            for field in (
                "scenario",
                "messages_sha256",
                "max_tokens",
                "prompt_tokens",
                "completion_tokens",
                "finish_reason",
                "response_sha256",
            ):
                if expected[field] != actual[field]:
                    raise ValueError(f"{run['label']} differs on {name} ({field})")
            details = (actual.get("usage") or {}).get("completion_tokens_details") or {}
            count = details.get("reasoning_tokens")
            if count is not None and reasoning_counts.setdefault(index, count) != count:
                raise ValueError(f"{run['label']} differs on {name} (reasoning_tokens)")


def table(runs):
    headers = ["Scenario", "Metric"] + [
        str(run["label"]).replace("|", r"\|") for run in runs
    ]
    columns = [{row["scenario"]: row for row in run["results"]} for run in runs]
    names = dict.fromkeys(name for column in columns for name in column)
    lines = [headers, ["---", "---"] + ["---:"] * len(runs)]
    for name in names:
        for field, title in METRICS:
            values = [col.get(name, {}).get(field) for col in columns]
            lines.append(
                [name, title]
                + [
                    "—"
                    if v is None
                    else f"{v:,.3f}"
                    if isinstance(v, float)
                    else str(v)
                    for v in values
                ]
            )
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def abba_table(runs):
    """Summarize four fresh launches in reference, candidate, candidate, reference order."""
    if __package__:
        from . import abba
    else:
        import abba

    if len(runs) != 4:
        raise ValueError(
            "ABBA requires four runs in original, new, new, original order"
        )
    check_responses(runs)
    if any(run.get("model") != runs[0].get("model") for run in runs):
        raise ValueError("ABBA requires the same served model name in all four runs")
    # A warm prefix can change TTFT without changing a single response byte.
    # Require equivalent work here. Plain --check-responses also supports
    # comparing cache policies with different hit rates.
    cached = []
    for rows in zip(*(run["results"] for run in runs)):
        counts = []
        for row in rows:
            details = (row.get("usage") or {}).get("prompt_tokens_details") or {}
            count = details.get("cached_tokens")
            if count is not None and (
                type(count) is not int or not 0 <= count <= row["prompt_tokens"]
            ):
                raise ValueError(f"{row['scenario']} has invalid cached_tokens")
            counts.append(count)
        if len(set(counts)) != 1:
            raise ValueError(f"{rows[0]['scenario']} differs on cached_tokens")
        cached.append("unknown" if counts[0] is None else str(counts[0]))
    lines = [
        "All four runs matched on requests and streamed responses.",
        "Cached prompt tokens in request order were " + ", ".join(cached) + ".",
        "",
        "| Scenario | Time | Original | New | Change | Spread | Result |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]

    def add(name, metric, times):
        stats = abba.compare(*times)
        if stats["verdict"] == abba.INCONCLUSIVE:
            result = "Inconclusive"
        elif stats["verdict"] == abba.FAIL:
            result = "Slower"
        elif stats["regression"] < -stats["bound"]:
            result = "Faster"
        else:
            result = "Within margin"
        lines.append(
            f"| {name} | {metric} | {stats['baseline']:.3f} | {stats['candidate']:.3f} "
            f"| {stats['regression']:+.1%} | {stats['noise']:.1%} | {result} |"
        )

    for rows in zip(*(run["results"] for run in runs)):
        name = rows[0]["scenario"]
        add(name, "First token (s)", [row["ttft_s"] for row in rows])
        if rows[0]["completion_tokens"] > 1:
            rates = [row["decode_tok_s"] for row in rows]
            if not all(abba.positive(rate) for rate in rates):
                raise ValueError(f"{name} has a missing or invalid generation rate")
            add(name, "Generation (ms/token)", [1000 / rate for rate in rates])
        add(name, "Request (s)", [row["elapsed_s"] for row in rows])
    if len(runs[0]["results"]) > 1:
        add(
            "All",
            "Sum of requests (s)",
            [sum(row["elapsed_s"] for row in run["results"]) for run in runs],
        )
    lines.extend(
        [
            "",
            "Lower times are better. Spread is the larger relative gap between repeats. "
            f"Above {abba.NOISE_LIMIT:.0%}, timing is inconclusive. Other changes must exceed "
            f"both {abba.REGRESSION_FLOOR:.0%} and twice the spread to count.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:18080",
        help="base URL, /v1 or full chat endpoint",
    )
    parser.add_argument("--model")
    parser.add_argument("--label", default="oSplashMLX")
    parser.add_argument(
        "--pid",
        type=int,
        help="native inference process serving --url (RSS every 100 ms, footprint every second)",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--timeout", type=float, default=900, help="socket timeout in seconds"
    )
    parser.add_argument("--long-tokens", type=int, default=16384)
    parser.add_argument(
        "--scenarios", default="all", help="all or a comma-separated selection"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="run JSON path or stem, or Markdown path with --compare",
    )
    parser.add_argument("--compare", nargs="+", type=Path, metavar="JSON")
    parser.add_argument(
        "--abba",
        action="store_true",
        help="with --compare, check responses and summarize four runs in original, new, new, original order",
    )
    parser.add_argument(
        "--check-responses",
        action="store_true",
        help="with --compare, require matching prompts, token counts and streamed responses",
    )
    args = parser.parse_args()
    try:
        if (args.check_responses or args.abba) and not args.compare:
            parser.error("--check-responses and --abba require --compare")
        if args.compare:
            runs = [
                json.loads(path.read_text(encoding="utf-8")) for path in args.compare
            ]
            if args.abba:
                if len({path.resolve() for path in args.compare}) != 4:
                    parser.error("--abba needs four distinct run files")
                report = abba_table(runs)
            else:
                if args.check_responses:
                    check_responses(runs)
                report = table(runs)
            if args.output:
                if args.output.resolve() in {p.resolve() for p in args.compare}:
                    parser.error("comparison output must differ from its inputs")
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(report, encoding="utf-8")
        else:
            if not args.model or not args.output:
                parser.error("a live run requires --model and --output")
            args.scenarios = (
                SCENARIOS if args.scenarios == "all" else args.scenarios.split(",")
            )
            if (
                set(args.scenarios) - set(SCENARIOS)
                or len(set(args.scenarios)) != len(args.scenarios)
                or args.long_tokens < 128
                or args.timeout <= 0
                or (args.pid is not None and args.pid <= 0)
            ):
                parser.error("invalid scenarios, token target, timeout or PID")
            args.url = args.url.rstrip("/")
            if not args.url.endswith("/chat/completions"):
                args.url += (
                    "/chat/completions"
                    if args.url.endswith("/v1")
                    else "/v1/chat/completions"
                )
            result = run(args)
            output = (
                args.output
                if args.output.suffix == ".json"
                else Path(str(args.output) + ".json")
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            report = table([result])
            output.with_suffix(".md").write_text(report, encoding="utf-8")
        print(report, end="")
    except HTTPError as error:
        parser.exit(
            1, f"HTTP {error.code}: {error.read(2048).decode(errors='replace')}\n"
        )
    except (
        HTTPException,
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as error:
        parser.exit(1, f"benchmark failed: {error}\n")


if __name__ == "__main__":
    main()
