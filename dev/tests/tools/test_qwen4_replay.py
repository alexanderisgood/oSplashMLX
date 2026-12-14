import io
import json
import unittest
from unittest.mock import patch

from dev.benchmarks import qwen4_replay as replay


def stream(*deltas, finish="stop", done=True):
    chunks = [{"choices": [{"delta": delta}]} for delta in deltas]
    usage = dict(
        prompt_tokens=10,
        completion_tokens=7,
        prompt_tokens_details={"cached_tokens": 2},
    )
    chunks.append({"choices": [{"finish_reason": finish}], "usage": usage})
    data = "".join(f"data: {json.dumps(chunk)}\r\n\r\n" for chunk in chunks)
    response = io.BytesIO((data + ("data: [DONE]\n\n" if done else "")).encode())
    response.status = 200
    return response


class ReplayTests(unittest.TestCase):
    def test_fixed_requests_in_cache_order(self):
        cases = replay.workload()
        self.assertEqual(
            list(cases), ["tests", "revision", "french", "csv", "object", "tool"]
        )
        self.assertEqual(
            [replay.digest(body) for body in cases.values()],
            [
                "2d32897a249b1b51fe8522783e2f076d34bc1347b313701fc14790c7ad1e8ce3",
                "34a99b0cd937b693d44199d46f743211cb5f4ecc988b07bf7e048ed0ea4674b1",
                "6936cc73a116bfa1ee26e08dd5c190bd9290609c62829670c1e7b98e9622230d",
                "72f88a6e238fdaaacb64876ecad9e8a0eee4c4714fce8c8ac62b459355496301",
                "310d07aa73c322bd62f8e8556b9fac27e0c303aa4207bfa6a4c414559bba9713",
                "a4d262057c30962d36c5a7e09aff9d02a9e68dd523376124c2f123fe4557f82e",
            ],
        )

    def test_tool_fragments_preserve_arguments_and_ignore_ids(self):
        def part(name, args, identifier):
            function = dict(name=name, arguments=args)
            return {"tool_calls": [dict(index=0, id=identifier, function=function)]}

        def read(*parts):
            response = stream(*parts, finish="tool_calls")
            return replay.read_answer(response, 0, "tool")["response_sha256"]

        digest = read(part("format_tasks", '{"x":2}', "call_1"))
        self.assertEqual(
            digest, read(part("format_", '{"x":', "2"), part("tasks", "2}", ""))
        )
        self.assertNotEqual(digest, read(part("format_tasks", '{"x":3}', "call_1")))

    def test_empty_or_truncated_streams_fail(self):
        for case, response in (
            ("tests", stream({"reasoning_content": "only thoughts"})),
            ("tests", stream({"reasoning": "unexpected", "content": "answer"})),
            ("tests", stream({"content": "partial"}, finish="length")),
            ("tests", stream({"content": "partial"}, finish=None)),
            ("tests", stream({"content": "partial"}, done=False)),
            ("tool", stream({"tool_calls": [{"index": 0}]}, finish="tool_calls")),
        ):
            with self.assertRaises(ValueError):
                replay.read_answer(response, 0, case)

    def test_invalid_tool_arguments_are_rejected(self):
        for arguments in ("{", "null", "[]"):
            function = dict(name="format_tasks", arguments=arguments)
            tool = dict(index=0, function=function)
            response = stream({"tool_calls": [tool]}, finish="tool_calls")
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                replay.read_answer(response, 0, "tool")

    def test_local_replay_and_offline_comparison(self):
        tool = dict(index=0, function=dict(name="format_tasks", arguments="{}"))
        responses = [stream({"content": "private text"}) for _ in range(5)]
        responses.append(stream({"tool_calls": [tool]}, finish="tool_calls"))
        with (
            patch.object(replay, "HTTPConnection") as local,
            patch.object(replay.time, "perf_counter", side_effect=range(24)),
        ):
            local.return_value.getresponse.side_effect = responses
            rows = replay.run(18080)
        self.assertEqual(local.call_count, 6)
        for call in local.call_args_list:
            self.assertEqual(call.args, ("127.0.0.1", 18080))
        self.assertNotIn("private text", json.dumps(rows))
        self.assertNotIn("format_tasks", json.dumps(rows))
        faster = [dict(row, seconds=2) for row in rows]
        report = replay.report([rows, faster])
        self.assertIn("Generation 3.00 tokens/s", report)
        self.assertIn("Generation 6.00 tokens/s", report)
        self.assertIn("-33.33%", report)
        self.assertIn("PASS", replay.report([rows, faster, faster, rows]))
        self.assertEqual(report, replay.report([{"results": rows}, faster]))

        for change in (
            dict(expected=False),
            dict(input_sha256="0" * 64),
            dict(response_sha256=None),
            dict(response_sha256="0" * 64),
            dict(finish="length"),
            dict(cached=1),
            dict(prompt=11),
            dict(output=6),
            dict(ttft=3),
        ):
            changed = [dict(rows[0], **change), *rows[1:]]
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay.report([rows, changed])
        with self.assertRaises(ValueError):
            replay.report([rows, rows[:-1]])
