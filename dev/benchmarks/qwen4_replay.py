"""Replay six completed requests on a fresh local Qwen4 server.

Run python -m dev.benchmarks.qwen4_replay --output A1.json once per launch.
Keep the model, memory settings and --verify-rows all fixed across launches.
Use --compare A1.json B1.json or --compare A1.json B1.json B2.json A2.json
to compare equivalent work offline. Response hashes check reproducibility.
Generated code and tool calls are never executed.
"""

import argparse
import hashlib
import json
import re
import time
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from dev.benchmarks import abba
from dev.benchmarks.osplashmlx_bench import events


def workload():
    cases = {}

    def add(case, prompt, budget, *, salt=None, **options):
        cases[case] = dict(
            model="qwen4",
            temperature=0,
            reasoning_effort="none",
            max_tokens=budget,
            seed=42,
            messages=[{"role": "user", "content": prompt}],
            cache_salt=salt or f"test-{case}",
            stream=True,
            stream_options={"include_usage": True},
            **options,
        )

    # Only the first two requests share a cache salt. A hit is not guaranteed.
    fees = "".join(
        f"    'zone-{z:03d}': ({100 + z * 3}, {2 + z % 8}),\n" for z in range(128)
    )
    shipping = f"""The following text is the complete file shipping.py from a Python 3.13 project.

TARIFFS = {{
{fees}}}

def quote(zone, grams, *, express=False):
    if type(grams) is not int:
        raise TypeError("grams must be an integer")
    if grams < 1 or grams > 50_000:
        raise ValueError("weight outside range")
    if zone not in TARIFFS:
        raise KeyError(zone)
    base, step = TARIFFS[zone]
    extra_blocks = max(0, (grams - 1) // 500)
    price = base + step * extra_blocks
    return price + 120 if express else price

"""
    add(
        "tests",
        f"{shipping}Write a pytest file that imports quote from shipping and tests normal prices, 500 and 501 gram "
        "boundaries, a second zone, express, invalid values and an unknown zone. Use separate test functions. "
        "Give only the Python file. Do not repeat TARIFFS.",
        1536,
        salt="w23-shipping",
    )
    add(
        "revision",
        f"{shipping}Add a typed quote_many function below quote. It accepts an iterable of dictionaries with zone and "
        "grams, optionally express, and returns a list of integer prices in input order. Include a clear docstring, "
        "indexed errors for bad rows, and three short doctest examples with exact prices. Give only the new "
        "Python code, including any imports it needs.",
        1536,
        salt="w23-shipping",
    )
    add(
        "french",
        "Écris en français une note pratique pour une équipe de bibliothécaires qui migre vers un nouveau catalogue. "
        "Prévois un titre, quatre sous-titres courts et un exemple concret de recherche par auteur. "
        "Couvre la formation, les essais avec les lecteurs, les notices en double et le retour à l'ancien catalogue. "
        "Environ 350 mots. Utilise des sous-titres Markdown de niveau 2.",
        1536,
    )
    cities = (
        "Bristol Oslo Berlin Tokyo Lisbon London Lyon Brussels Vienna Kyoto Glasgow "
        "Prague Montreal Toronto Paris Marseille Naples Rome York Seoul Leeds Cardiff "
        "Boston Geneva Dublin Perth Oporto Riga Zurich Cork Siena Reims"
    )
    jobs = "\n".join(
        f"Job T{i:02d} | city {city} | tickets {10 + i}"
        for i, city in enumerate(cities.split(), 1)
    )
    add(
        "csv",
        "Convert this list to CSV. Use the header id,city,tickets and preserve every entry in order. "
        f"Output only CSV, without commentary or a Markdown fence.\n{jobs}",
        1152,
    )
    tasks = {
        f"task_{i:02d}": ("waiting", "open", "closed")[i % 3] for i in range(1, 19)
    }
    status = {"type": "string", "enum": ["open", "waiting", "closed"]}
    schema = dict(
        type="object",
        properties=dict.fromkeys(tasks, status),
        required=list(tasks),
        additionalProperties=False,
    )
    prompt = "Copy the status of every listed task. Keep each identifier exactly as written.\n"
    prompt += "\n".join(f"{key} = {value}" for key, value in tasks.items())
    add(
        "object",
        prompt + "\nReturn one JSON object.",
        768,
        response_format=dict(
            type="json_schema",
            json_schema=dict(name="task_report", strict=True, schema=schema),
        ),
    )
    function = dict(
        name="format_tasks",
        description="Format the task statuses into an offline report.",
        parameters=schema,
        strict=True,
    )
    add(
        "tool",
        prompt + "\nUse format_tasks once.",
        768,
        tools=[dict(type="function", function=function)],
        tool_choice=dict(type="function", function={"name": "format_tasks"}),
        parallel_tool_calls=False,
    )
    return cases


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def read_answer(response, started, case):
    first = end = usage = finish = None
    text, reasoning, tools = [], [], {}
    for event in events(response):
        now = time.perf_counter()
        if event.strip() == b"[DONE]":
            end = now
            break
        chunk = json.loads(event)
        if chunk.get("error"):
            raise ValueError(f"{case} returned a stream error")
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
            answer = delta.get("content") or ""
            calls = delta.get("tool_calls") or []
            if first is None and (thought or answer or calls):
                first = now
            text.append(answer)
            reasoning.append(thought)
            for call in calls:
                tool = tools.setdefault(call["index"], {"name": "", "arguments": ""})
                for key in tool:
                    tool[key] += (call.get("function") or {}).get(key) or ""
            finish = choice.get("finish_reason") or finish
    if first is None or end is None or not usage:
        raise ValueError(f"Incomplete stream for {case}")
    if finish != ("tool_calls" if case == "tool" else "stop"):
        raise ValueError(f"Unexpected finish for {case}")
    result = dict(
        content="".join(text), reasoning="".join(reasoning), tools=list(tools.values())
    )
    if result["reasoning"]:
        raise ValueError(f"Unexpected reasoning for {case}")
    if case == "tool":
        if len(tools) != 1 or result["tools"][0]["name"] != "format_tasks":
            raise ValueError("Expected one format_tasks call")
        if not isinstance(json.loads(result["tools"][0]["arguments"]), dict):
            raise ValueError("Expected a JSON object for format_tasks arguments")
    elif tools or not result["content"].strip():
        raise ValueError(f"Expected a text answer for {case}")
    return dict(
        prompt=usage["prompt_tokens"],
        output=usage["completion_tokens"],
        cached=usage["prompt_tokens_details"]["cached_tokens"],
        finish=finish,
        ttft=first - started,
        seconds=end - started,
        response_sha256=digest(result),
    )


def run(port):
    rows = []
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    for case, body in workload().items():
        data = json.dumps(body, ensure_ascii=False).encode()
        with closing(HTTPConnection("127.0.0.1", port, timeout=120)) as connection:
            started = time.perf_counter()
            connection.request("POST", "/v1/chat/completions", data, headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    raise ValueError(f"{case} returned HTTP {response.status}")
                answer = read_answer(response, started, case)
        rows.append(dict(case=case, input_sha256=digest(body), **answer))
    return rows


def report(runs):
    """Check the entire workload before reporting any timing comparisons."""
    # The original capture harness wrapped its rows in a labelled run.
    runs = [run["results"] if isinstance(run, dict) else run for run in runs]
    cases = workload()
    totals, lines = [], []
    for number, rows in enumerate(runs, 1):
        total = delay = generated = 0
        for case, row, reference in zip(cases, rows, runs[0], strict=True):
            if row["case"] != case or row["input_sha256"] != digest(cases[case]):
                raise ValueError(f"Changed request for {case}")
            if row["finish"] != ("tool_calls" if case == "tool" else "stop"):
                raise ValueError(f"Unexpected finish for {case}")
            if row.get("expected", True) is not True:
                raise ValueError(f"Failed answer check for {case}")
            inputs, outputs, cached = row["prompt"], row["output"], row["cached"]
            if (
                any(type(n) is not int for n in (inputs, outputs, cached))
                or inputs < 1
                or not 1 < outputs <= cases[case]["max_tokens"]
                or not 0 <= cached <= inputs
            ):
                raise ValueError(f"Invalid token counts for {case}")
            digest_text = row.get("response_sha256")
            if not isinstance(digest_text, str) or not re.fullmatch(
                "[0-9a-f]{64}", digest_text
            ):
                raise ValueError(f"Invalid response_sha256 for {case}")
            for key in ("prompt", "output", "cached", "response_sha256"):
                if row[key] != reference[key]:
                    raise ValueError(f"Run {number} differs on {case} ({key})")
            ttft, elapsed = row["ttft"], row["seconds"]
            if not abba.positive(ttft) or not abba.positive(elapsed) or ttft >= elapsed:
                raise ValueError(f"Invalid timing for {case}")
            total += elapsed
            delay += ttft
            generated += outputs - 1
        totals.append(total)
        lines.append(
            f"Run {number} took {total:.3f} s. "
            f"Mean time to first token {delay / len(rows):.3f} s. "
            f"Generation {generated / (total - delay):.2f} tokens/s."
        )
    if len(runs) == 4:
        lines.append(abba.describe(abba.compare(*totals)))
    elif len(runs) == 2:
        lines.append(f"Elapsed time changed by {totals[1] / totals[0] - 1:+.2%}.")
    hits = ", ".join(f"{row['case']} {row['cached']}" for row in runs[0])
    return f"Cached prompt tokens by request were {hits}.\n" + "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="local server port (default 18080)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="new JSON path for one live run")
    mode.add_argument("--compare", nargs="+", type=Path, metavar="JSON")
    args = parser.parse_args(argv)
    try:
        if args.compare:
            paths = args.compare
            if args.port is not None or len(paths) not in (2, 4):
                parser.error("use --compare with two or four runs and no port")
            if len({p.resolve() for p in paths}) != len(paths):
                parser.error("use distinct run files")
            print(report([json.loads(p.read_text(encoding="utf-8")) for p in paths]))
            return
        port = 18080 if args.port is None else args.port
        if not 0 < port < 65536 or args.output.exists():
            parser.error("use a port from 1 to 65535 and a new output file")
        rows = run(port)
        summary = report([rows])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(rows, output, indent=2)
            output.write("\n")
        print(summary)
    except (HTTPException, OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Replay failed. {error}\n")


if __name__ == "__main__":
    main()
