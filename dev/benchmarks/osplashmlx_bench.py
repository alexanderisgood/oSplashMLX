#!/usr/bin/env python3
"""Stream comparable agent workloads against an OpenAI-compatible chat endpoint."""

import argparse
import hashlib
import json
import subprocess
import threading
import time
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
        return (f"txn {i} parent {max(0, i - 1)} shard {i % 31} region {i % 7}: "
                f"copied page {i % 83}, expected checksum {checksum}, "
                f"verified {(checksum + (i % 127 == 63)) % 997}.\n")
    return (f"Epoch {i}: reader {i % 19} pins page {i % 43} generation {i % 13}; "
            f"writer {i % 5} publishes generation {i % 13 + 1}. "
            f"Reader fence reports {('pending', 'complete', 'pending')[i % 3]}; "
            f"reclaimer {('holds', 'holds', 'retires')[i % 3]} the old page.\n")


def prompt(scenario, target):
    count = max(1, (target - 65) // RECORD_COST[scenario])
    return REQUESTS[scenario] + "\n\n" + "".join(record(scenario, i) for i in range(count))


class RssSampler:
    """Sample in a separate thread, including while the socket waits for prefill."""

    def __init__(self, pid):
        self.pid = pid
        self.peak = None
        self.stop = threading.Event()
        self.thread = None
        self.error = None

    def sample(self):
        rss_kib = int(subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(self.pid)], text=True, stderr=subprocess.PIPE
        ).strip())
        self.peak = max(self.peak or 0, rss_kib / 1024**2)

    def poll(self):
        while not self.stop.wait(0.1):
            try:
                self.sample()
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                self.error = error
                return

    def __enter__(self):
        if self.pid:
            self.sample()
            self.thread = threading.Thread(target=self.poll, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        if self.thread:
            self.thread.join()
            if exc_type is None:
                if self.error:
                    raise RuntimeError(f"RSS sampling failed for PID {self.pid}") from self.error
                self.sample()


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
    body = dict(model=args.model, messages=messages, max_tokens=limit, stream=True,
                stream_options={"include_usage": True}, **SAMPLING)
    if args.seed is not None:
        body["seed"] = args.seed
    if name.startswith("multiturn"):
        body["chat_template_kwargs"] = {"preserve_thinking": True}
    payload = json.dumps(body, ensure_ascii=False).encode()
    req = Request(args.url, data=payload, headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    first = end = usage = finish_reason = None
    reasoning, content = [], []
    with RssSampler(args.pid) as rss:
        start = time.perf_counter()
        with urlopen(req, timeout=args.timeout) as response:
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
                    thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    answer = delta.get("content") or ""
                    if first is None and (thought or answer):
                        first = now
                    reasoning.append(thought)
                    content.append(answer)
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
    if end is None or first is None or not usage:
        raise ValueError(f"{name}: stream must supply text or reasoning, final usage and [DONE]")
    inputs, outputs = usage["prompt_tokens"], usage["completion_tokens"]
    if type(inputs) is not int or type(outputs) is not int or min(inputs, outputs) < 1:
        raise ValueError(f"{name}: invalid token counts in final usage")
    ttft = first - start
    details = usage.get("prompt_tokens_details") or {}
    result = dict(scenario=name, max_tokens=limit, prompt_tokens=inputs, completion_tokens=outputs,
                  ttft_s=ttft, elapsed_s=end-start, decode_tok_s=(outputs-1)/(end-first) if end > first else None,
                  cold_prefill_tok_s=None if warm or details.get("cached_tokens") else inputs/ttft,
                  peak_rss_gib=rss.peak, usage=usage, finish_reason=finish_reason,
                  messages_sha256=hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest())
    return result, "".join(reasoning), "".join(content)


def run(args):
    results = []
    for scenario in args.scenarios:
        size, limit = {"reasoning": (4096, 768), "multiturn": (2048, 2304),
                       "code": (8192, 512), "longctx": (args.long_tokens, 384)}[scenario]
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
            prior = {"role": "assistant",
                     "content": answer[:max(0, kept-len(thought))] + '\n{"tool": "inspect", "scope": "cache"}'}
            if thought:
                prior["reasoning_content"] = thought[:kept]
            messages.extend([prior, {"role": "user", "content": "The inspect tool found two live readers. "
                                      "Revise the fix and give the next verification command."}])
            follow, _, _ = stream(args, "multiturn.2", messages, 384, warm=True)
            follow.update(replayed_characters=kept, original_characters=total)
            results.append(follow)
    return dict(schema_version=1, label=args.label, model=args.model, url=args.url, sampling=SAMPLING,
                seed=args.seed, long_tokens=args.long_tokens, rss_pid=args.pid, results=results)


METRICS = (("prompt_tokens", "Prompt tokens"), ("completion_tokens", "Output tokens"),
           ("ttft_s", "TTFT (s)"), ("cold_prefill_tok_s", "Cold prefill (tok/s)"),
           ("decode_tok_s", "Decode (tok/s)"), ("peak_rss_gib", "Sampled peak RSS (GiB)"))


def table(runs):
    headers = ["Scenario", "Metric"] + [str(run["label"]).replace("|", r"\|") for run in runs]
    columns = [{row["scenario"]: row for row in run["results"]} for run in runs]
    names = dict.fromkeys(name for column in columns for name in column)
    lines = [headers, ["---", "---"] + ["---:"] * len(runs)]
    for name in names:
        for field, title in METRICS:
            values = [col.get(name, {}).get(field) for col in columns]
            lines.append([name, title] + ["—" if v is None else f"{v:,.3f}" if isinstance(v, float)
                                         else str(v) for v in values])
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18080", help="base URL, /v1 or full chat endpoint")
    parser.add_argument("--model")
    parser.add_argument("--label", default="oSplashMLX")
    parser.add_argument("--pid", type=int, help="native inference process to sample every 100 ms")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--timeout", type=float, default=900, help="socket timeout in seconds")
    parser.add_argument("--long-tokens", type=int, default=16384)
    parser.add_argument("--scenarios", default="all", help="all or a comma-separated selection")
    parser.add_argument("--output", type=Path, help="run JSON path or stem, or Markdown path with --compare")
    parser.add_argument("--compare", nargs="+", type=Path, metavar="JSON")
    args = parser.parse_args()
    try:
        if args.compare:
            runs = [json.loads(path.read_text(encoding="utf-8")) for path in args.compare]
            report = table(runs)
            if args.output:
                if args.output.resolve() in {p.resolve() for p in args.compare}:
                    parser.error("comparison output must differ from its inputs")
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(report, encoding="utf-8")
        else:
            if not args.model or not args.output:
                parser.error("a live run requires --model and --output")
            args.scenarios = SCENARIOS if args.scenarios == "all" else args.scenarios.split(",")
            if (set(args.scenarios) - set(SCENARIOS) or len(set(args.scenarios)) != len(args.scenarios)
                    or args.long_tokens < 128 or args.timeout <= 0 or (args.pid is not None and args.pid <= 0)):
                parser.error("invalid scenarios, token target, timeout or PID")
            args.url = args.url.rstrip("/")
            if not args.url.endswith("/chat/completions"):
                args.url += "/chat/completions" if args.url.endswith("/v1") else "/v1/chat/completions"
            result = run(args)
            output = args.output if args.output.suffix == ".json" else Path(str(args.output) + ".json")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            report = table([result])
            output.with_suffix(".md").write_text(report, encoding="utf-8")
        print(report, end="")
    except HTTPError as error:
        parser.exit(1, f"HTTP {error.code}: {error.read(2048).decode(errors='replace')}\n")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"benchmark failed: {error}\n")


if __name__ == "__main__":
    main()
