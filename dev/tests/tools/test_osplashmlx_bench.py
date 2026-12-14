import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from dev.benchmarks import osplashmlx_bench as bench


class ResponseComparisonTests(unittest.TestCase):
    def request(self, *deltas, status=200, finish="stop"):
        chunks = [{"choices": [{"delta": delta}]} for delta in deltas]
        chunks.append(
            {
                "choices": [{"finish_reason": finish}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7},
            }
        )
        stream = (
            "".join(f"data: {json.dumps(chunk)}\r\n\r\n" for chunk in chunks)
            + "data: [DONE]\n\n"
        )
        args = SimpleNamespace(
            url="http://localhost/v1/chat/completions",
            pid=None,
            timeout=1,
            model="x",
            seed=42,
        )
        response = io.BytesIO(stream.encode())
        response.status = status
        with patch.object(bench, "urlopen", return_value=response):
            result, _, _ = bench.stream(
                args, "code", [{"role": "user", "content": "test"}], 16
            )
        return result

    def test_live_incomplete_or_unsuccessful_stream(self):
        for options in (dict(status=206), dict(finish=None), dict(finish="cancelled")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.request({"content": "partial"}, **options)

    def test_matching_malformed_digests_are_rejected(self):
        row = self.request({"content": "sample"})
        for key in ("messages_sha256", "response_sha256"):
            for digest in (None, "foo", "g" * 64, 123):
                broken = dict(row, **{key: digest})
                run = dict(label="A", results=[broken], sampling={}, seed=42)
                with (
                    self.subTest(key=key, digest=digest),
                    self.assertRaisesRegex(ValueError, key),
                ):
                    bench.check_responses([run, dict(run, label="B")])

    def test_digest_is_independent_of_chunking(self):
        combined = self.request({"reasoning_content": "analyze", "content": "naïve"})
        split = self.request(
            {"reasoning": "ana"},
            {"reasoning": "lyze"},
            {"content": "na"},
            {"content": "ïve"},
        )
        self.assertEqual(combined["response_sha256"], split["response_sha256"])
        self.assertNotIn("analyze", json.dumps(combined))
        self.assertNotIn("naïve", json.dumps(combined, ensure_ascii=False))

    def test_digest_preserves_reasoning_boundary_and_nuls(self):
        a = self.request({"reasoning": "a\0", "content": "b"})
        b = self.request({"reasoning": "a", "content": "\0b"})
        self.assertNotEqual(a["response_sha256"], b["response_sha256"])

    def test_compare_checks_workload_and_response_but_allows_different_timings(self):
        row = self.request({"content": "hello"})
        run = dict(label="A", results=[row], sampling=bench.SAMPLING, seed=42)
        other = dict(run, label="B", results=[dict(row, ttft_s=0.125)])
        bench.check_responses([run, other])
        for field in (
            "scenario",
            "messages_sha256",
            "max_tokens",
            "prompt_tokens",
            "completion_tokens",
            "finish_reason",
            "response_sha256",
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                bench.check_responses(
                    [run, dict(other, results=[dict(row, **{field: "different"})])]
                )
        for change in (dict(seed=43), dict(sampling={}), dict(results=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.check_responses([run, dict(other, **change)])

    def test_incomplete_comparisons_are_rejected(self):
        old = dict(label="old", results=[{"scenario": "code"}], sampling={}, seed=None)
        empty = dict(old, results=[])
        for runs in ([], [old], [empty, empty], [old, old]):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                bench.check_responses(runs)

    def test_identical_unfinished_responses_are_rejected(self):
        row = self.request({"content": "partial"})
        for reason in (None, "cancelled", "tool_calls"):
            broken = dict(row, finish_reason=reason)
            run = dict(label="A", results=[broken], sampling=bench.SAMPLING, seed=42)
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, "finish_reason"),
            ):
                bench.check_responses([run, dict(run, label="B")])

    def test_compare_reasoning_counts_where_reported(self):
        row = self.request({"reasoning_content": "work", "content": "answer"})
        first = dict(label="A", results=[row], sampling=bench.SAMPLING, seed=42)

        def reported(label, count):
            usage = dict(
                row["usage"], completion_tokens_details={"reasoning_tokens": count}
            )
            return dict(first, label=label, results=[dict(row, usage=usage)])

        bench.check_responses([first, reported("B", 1), reported("C", 1)])
        with self.assertRaisesRegex(ValueError, "reasoning_tokens"):
            bench.check_responses([first, reported("B", 1), reported("C", 2)])

    def test_abba_compares_times_and_marks_noisy_generation(self):
        row = self.request({"content": "sample"})
        runs = [
            dict(
                label=str(index),
                sampling=bench.SAMPLING,
                seed=42,
                results=[
                    dict(
                        row,
                        ttft_s=ttft,
                        elapsed_s=ttft + 6 / rate,
                        decode_tok_s=rate,
                    )
                ],
            )
            for index, (ttft, rate) in enumerate(
                [(0.2, 100), (0.1, 200), (0.1, 100), (0.2, 100)]
            )
        ]
        report = bench.abba_table(runs)
        with self.assertRaisesRegex(ValueError, "served model"):
            bench.abba_table([dict(runs[0], model="other"), *runs[1:]])
        self.assertIn("0.200 | 0.100 | -50.0% | 0.0% | Faster", report)
        self.assertIn("10.000 | 7.500 | -25.0% | 66.7% | Inconclusive", report)
        with self.assertRaisesRegex(ValueError, "four runs"):
            bench.abba_table(runs[:3])
        runs[2]["results"][0]["decode_tok_s"] = 0
        with self.assertRaisesRegex(ValueError, "generation rate"):
            bench.abba_table(runs)
        runs[2]["results"][0]["response_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "response_sha256"):
            bench.abba_table(runs)

    def test_abba_checks_cache_reuse_even_for_matching_text(self):
        row = self.request({"content": "answer"})

        def trial(count):
            usage = dict(row["usage"], prompt_tokens_details={"cached_tokens": count})
            return dict(
                label="trial",
                sampling=bench.SAMPLING,
                seed=42,
                results=[
                    dict(row, usage=usage, ttft_s=0.2, elapsed_s=0.3, decode_tok_s=60)
                ],
            )

        self.assertIn("request order were 2.", bench.abba_table([trial(2)] * 4))
        self.assertIn("unknown", bench.abba_table([trial(None)] * 4))
        for different in (0, 3, None):
            runs = [trial(2), trial(different), trial(2), trial(2)]
            bench.check_responses(runs)
            with self.assertRaisesRegex(ValueError, "differs on cached_tokens"):
                bench.abba_table(runs)
        for invalid in (-1, 6, 0.5, True):
            with self.assertRaisesRegex(ValueError, "invalid cached_tokens"):
                bench.abba_table([trial(invalid)] * 4)

    def test_abba_one_token_has_no_decode_interval(self):
        row = dict(self.request({"content": "x"}), completion_tokens=1)
        runs = [
            dict(
                label=str(index),
                sampling=bench.SAMPLING,
                seed=42,
                results=[
                    dict(row, ttft_s=ttft, elapsed_s=ttft + 0.1, decode_tok_s=None),
                    dict(row, scenario="other", ttft_s=1, elapsed_s=2, decode_tok_s=0),
                ],
            )
            for index, ttft in enumerate([0.2, 0.3, 0.3, 0.2])
        ]
        report = bench.abba_table(runs)
        self.assertNotIn("Generation", report)
        self.assertIn("0.200 | 0.300 | +50.0% | 0.0% | Slower", report)
        self.assertIn("2.300 | 2.400 | +4.3% | 0.0% | Slower", report)
        self.assertIn("Within margin", report)
