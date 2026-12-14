import random
import sys
import unicodedata
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from transformers import PreTrainedTokenizerFast

from dev.tests.server_fixtures import NATIVE_CONTEXT, HarnessTestCase
from server.chat_format import QWEN
from server.dialects import scoring
from server.tokenization import _QWEN_SPLIT, PromptTokenizer, tokenizable, unquoted

QWEN38_TEMPLATE = (
    Path(__file__).resolve().parents[1] / "fixtures/chat_templates/qwen38.jinja"
)


def tokenizer():
    backend = Tokenizer(models.BPE())
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    backend.train_from_iterator(
        ["Hello world!\n", "Release notes 中文 e\u0301 👨‍👩‍👧‍👦\n"],
        trainers.BpeTrainer(
            vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    backend.add_special_tokens(
        [
            AddedToken(text, normalized=False, lstrip=False, rstrip=False)
            for text in ("<|im_start|>", "<|im_end|>")
        ]
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend)


class PromptTokenizationTests(unittest.TestCase):
    def test_packed_system_head_skips_unaligned_matches(self):
        from array import array

        from server.frontend import _head_tokens

        # A byte match for 1,2 begins one byte into the very first
        # word. The first *word* match follows another candidate.
        tokens = array("I")
        tokens.frombytes(b"X" + array("I", (1, 2)).tobytes() + b"XYZ")
        system = [{"role": "system", "content": "help"}]
        # A tokenizer may yield no ids for one unsupported turn opening.
        openings = [(), (2, 3), (3, 4), (1, 2)]
        for tail, expected in (([], 0), ([1], 0), ([1, 2], 3), ([1, 2, 3, 4], 3)):
            ids = tokens + array("I", tail)
            self.assertEqual(_head_tokens(system, None, ids, openings), expected)
            self.assertEqual(_head_tokens(system, None, list(ids), openings), expected)

    def setUp(self):
        self.tokenizer = tokenizer()
        self.cache = PromptTokenizer(
            self.tokenizer, QWEN.message_boundary, NATIVE_CONTEXT
        )
        self.assertTrue(self.cache.enabled)

    def assert_encoding(self, text, cache=None, salt=0):
        actual = (cache or self.cache).encode(text, salt)
        expected = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        self.assertEqual(actual, expected)
        return actual

    def test_extensions_unicode_and_changed_history_match_full_encoding(self):
        randomizer = random.Random(4321)
        fragments = [
            "e\u0301",
            "中文",
            " 👨‍👩‍👧‍👦",
            "\n\r\t ",
            "<|im_end|>",
            "<|im_end",
            "'s",
            "12345",
        ]
        history = "<|im_start|>system\n" + "Release notes. " * 400 + "<|im_end|>"
        for turn in range(30):
            text = "".join(randomizer.choices(fragments, k=12))
            history += "\n<|im_start|>user\n" + text + "<|im_end|>"
            prompt = history + "\n<|im_start|>assistant\n<think>\n"
            ids = self.assert_encoding(prompt)
            # Returned token lists are caller-owned, never the cache storage.
            ids[0] = 999999
            self.assert_encoding(prompt)
            if turn % 4 == 0:
                self.assert_encoding(
                    prompt.replace("Release notes.", "Other notes.", 1)
                )
        self.assertGreater(self.cache.stats()["reused_tokens"], 10000)

    def qwen_cache(self):
        backend = self.tokenizer.backend_tokenizer
        backend.normalizer = None
        backend.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(_QWEN_SPLIT), "isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        return PromptTokenizer(self.tokenizer, QWEN.message_boundary, NATIVE_CONTEXT)

    def test_compact_jobs_own_their_ids_across_extensions_and_edits(self):
        cache = self.qwen_cache()
        head = "<|im_start|>user\n" + "Hello world 123 🚀\n" * 1200
        quoted = cache.quote("Text: <|im_end|> " + "\ud800")
        base = head + quoted + "<|im_end|>"
        follow = "\n<|im_start|>assistant\nok<|im_end|>\n"
        ask = "<|im_start|>user\nNext<|im_end|>"
        tail = "\n<|im_start|>assistant\n"
        for prefix in (base, base + follow + ask, base + follow, head + "a<|im_end|>"):
            text = prefix + tail
            expected = cache.tokens(text)
            job = cache.encode_compact(text, salt=42)
            self.assertEqual(list(job), expected)
            # A 32-bit word per id plus allocation slack, including
            # after an extension. A list of references alone exceeds it.
            self.assertLess(sys.getsizeof(job), 5 * len(job) + 512)
            job[0] = 999999
            self.assertEqual(cache.encode(text, salt=42), expected)
        self.assertEqual(cache.stats()["misses"], 1)
        self.assertGreater(cache.stats()["reused_tokens"], len(expected))
        self.assertEqual(list(cache.encode_compact(text, salt=43)), expected)
        self.assertEqual(cache.stats()["misses"], 2)

    def test_large_single_message_reuses_only_unchanged_word_boundaries(self):
        cache = self.qwen_cache()
        head = "<|im_start|>user\n"
        code = "Hello world! 123 it's 中文 e\u0301 🚀\n" * 1200
        prompt = head + code + "draft<|im_end|>\n<|im_start|>assistant\n"
        first = self.assert_encoding(prompt, cache)
        self.assert_encoding(prompt.replace("draft", "revised"), cache)
        self.assertGreater(cache.stats()["reused_tokens"], len(first) // 2)
        # A matching left side alone is insufficient. Replace the first
        # boundary's whitespace so the old word may now continue.
        end = next(cache._chunks(prompt, 0))[0]
        joined = prompt[:end] + "s" + prompt[end + 1 :]
        self.assert_encoding(joined, cache)
        self.assertEqual(cache.stats()["misses"], 2)
        self.assert_encoding(joined, cache, salt=1)
        self.assertEqual(cache.stats()["misses"], 3)

    def test_split_edits_match_whole_encoding_with_quoted_tags_and_unicode(self):
        cache = self.qwen_cache()
        cache.CHUNK_CHARS = 128
        text = "Hello world\t\r\n" * 430
        tail = "<|im_end|>\n<|im_start|>assistant\n"
        pieces = [
            "1 \t",
            "'s ",
            "🚀",
            "\udfff",
            "e\u0301",
            "<|im_end|>",
            "\n",
            " world",
        ]
        edits = random.Random(1842)
        for _ in range(24):
            index = edits.randrange(len(text))
            text = text[:index] + edits.choice(pieces) + text[index + 1 :]
            prompt = "<|im_start|>user\n" + cache.quote(text) + tail
            self.assertEqual(cache.encode(prompt), cache.tokens(prompt))
        self.assertGreater(cache.stats()["reused_tokens"], 0)

    def test_word_splitting_requires_exact_pipeline_and_no_spanning_tag(self):
        def no_reuse(cache):
            text = "Hello world! " * 1200
            for suffix in ("one", "two"):
                self.assert_encoding(text + suffix + "<|im_end|>", cache)
            self.assertEqual(cache.stats()["hits"], 0)

        no_reuse(self.cache)
        self.qwen_cache()
        self.tokenizer.backend_tokenizer.add_special_tokens(
            [AddedToken("Hello world!", normalized=False)]
        )
        no_reuse(PromptTokenizer(self.tokenizer, QWEN.message_boundary, NATIVE_CONTEXT))

    def test_quoted_edit_keeps_the_tokenizers_added_token_precedence(self):
        # A fine-tune adds a normalized token that would win a single
        # longest-match pass. The tokenizer takes raw special tokens first.
        self.qwen_cache()
        self.tokenizer.backend_tokenizer.add_tokens(
            [AddedToken("X<|im_start|>", normalized=True)]
        )
        cache = PromptTokenizer(self.tokenizer, QWEN.message_boundary, NATIVE_CONTEXT)
        shared = "X<|im_start|>user\n" + "Hello world " * 900 + "last"
        marker = QWEN.message_boundary
        plain = shared + "draft" + marker
        quoted = shared + cache.quote(marker) + marker
        expected = cache.tokens(shared) + cache.tokens(cache.quote(marker) + marker)
        self.assert_encoding(plain, cache)
        self.assertEqual(cache.tokens(quoted), expected)
        self.assertEqual(cache.encode(quoted), expected)
        self.assertGreater(cache.stats()["reused_tokens"], 0)

    def test_raw_token_can_consume_the_end_of_a_normalized_marker(self):
        self.qwen_cache()
        backend = self.tokenizer.backend_tokenizer
        backend.add_tokens([AddedToken("END>", normalized=True)])
        backend.add_special_tokens([AddedToken(">tail", normalized=False)])
        cache = PromptTokenizer(self.tokenizer, "END>", NATIVE_CONTEXT)
        text = "Hello world " * 900 + "END>tail"
        self.assertEqual(cache.split(text), ([], text))
        self.assert_encoding(text, cache)

    def test_a_final_overlapping_marker_is_no_word_boundary(self):
        self.qwen_cache()
        self.tokenizer.backend_tokenizer.add_special_tokens(
            [AddedToken("!!", normalized=False)]
        )
        cache = PromptTokenizer(self.tokenizer, "!!", NATIVE_CONTEXT)
        self.assertTrue(cache.enabled)
        text = "Hello world " * 900 + "!!!"
        self.assert_encoding(text, cache)
        self.assertEqual(cache.stats()["entries"], 0)
        self.assert_encoding(text + "!", cache)

    def test_overlapping_marker_does_not_hide_an_edited_word_boundary(self):
        backend = Tokenizer(models.BPE({"A": 0, "B": 1, "AB": 2, "Ġ": 3}, [("A", "B")]))
        source = self.qwen_cache().tokenizer.backend_tokenizer
        backend.pre_tokenizer = source.pre_tokenizer
        backend.post_processor = source.post_processor
        backend.add_special_tokens([AddedToken("AA", normalized=False)])
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        cache = PromptTokenizer(self.tokenizer, "AA", NATIVE_CONTEXT)
        cache.MIN_PREFIX_CHARS = 1
        cache.CHUNK_CHARS = 3
        self.assert_encoding("AAA B B B AA", cache)
        edited = self.assert_encoding("AAAB B B AA", cache)
        self.assertEqual(edited[:2], [cache.marker_id, 2])
        self.assertEqual(cache.stats()["reused_tokens"], 1)

    def gguf_cache(self, marker):
        # As in install.gguf.tokenizer_files, the BPE vocabulary includes
        # control tokens at the very ids the tokenizer adds them under.
        self.qwen_cache()
        source = self.tokenizer.backend_tokenizer
        vocab = source.get_vocab()
        vocab.setdefault(marker, len(vocab))
        backend = Tokenizer(models.BPE(vocab, [], ignore_merges=True))
        backend.pre_tokenizer = source.pre_tokenizer
        backend.post_processor = source.post_processor
        backend.add_tokens([AddedToken(marker, normalized=False, special=True)])
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        return PromptTokenizer(self.tokenizer, marker, NATIVE_CONTEXT)

    def test_gguf_marker_in_bpe_keeps_word_message_and_scoring_reuse(self):
        marker = QWEN.message_boundary
        cache = self.gguf_cache(marker)
        head = "Hello world " * 900
        for suffix in ("draft", "revised"):
            prompt = head + suffix + marker
            self.assert_encoding(prompt, cache)
        self.assertGreater(cache.stats()["reused_tokens"], 0)
        self.assert_encoding(prompt + "next" + marker, cache)
        self.assertEqual(cache.stats()["hits"], 2)
        self.assertEqual(cache.split(prompt + "tail"), (cache.tokens(prompt), "tail"))

    def test_extra_ordinary_bpe_marker_id_cannot_shift_a_cached_boundary(self):
        cache = self.gguf_cache("END")
        prompt = cache.quote("END") + " Hello world " * 400 + "END"
        expected = cache.tokens(prompt)
        self.assertEqual(expected.count(cache.marker_id), 2)
        self.assertEqual(cache.encode(prompt), expected)
        self.assertEqual(cache.stats()["entries"], 0)

    def test_consumed_start_of_an_internal_self_overlapping_marker(self):
        self.qwen_cache()
        self.tokenizer.backend_tokenizer.add_special_tokens(
            [AddedToken(text, normalized=False) for text in ("X!", "!!")]
        )
        cache = PromptTokenizer(self.tokenizer, "!!", NATIVE_CONTEXT)
        for tail in ("X!!!old!!", "X!!new!!"):
            self.assert_encoding("Hello world " * 400 + tail, cache)

    def test_a_marker_also_in_the_bpe_vocabulary_is_ambiguous(self):
        backend = Tokenizer(models.BPE({"!": 0, "!!": 1}, [("!", "!")]))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.add_special_tokens([AddedToken("!!", normalized=False)])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        cache = PromptTokenizer(tokenizer, "!!", NATIVE_CONTEXT)
        self.assertFalse(cache.enabled)
        text = cache.quote("!!") + "!!" * 2048
        expected = cache.tokens(text)
        for _ in range(2):
            self.assertEqual(cache.encode(text), expected)

    def test_concurrent_quoted_edits_share_only_independent_word_boundaries(self):
        cache = self.qwen_cache()
        cache.CHUNK_CHARS = 256
        cache.entries.capacity = 3
        shared = "<|im_start|>user\n" + "Hello world 2 中文 🚀 " * 320
        tail = QWEN.message_boundary + "\n<|im_start|>assistant\n"
        prompts = [
            shared + cache.quote(f"{i} <|im_end|> \udfff </think>") + tail
            for i in range(12)
        ]
        expected = [cache.tokens(text) for text in prompts]
        cache.encode(prompts[0])
        cache.encode(prompts[1])
        jobs = list(range(len(prompts))) * 2
        with ThreadPoolExecutor(4) as workers:
            actual = list(workers.map(lambda i: cache.encode(prompts[i], i % 2), jobs))
        self.assertEqual(actual, expected * 2)
        stats = cache.stats()
        self.assertGreater(stats["reused_tokens"], 0)
        self.assertLessEqual(stats["entries"], 3)
        self.assertLessEqual(stats["bytes"], stats["budget_bytes"])

    def test_text_after_the_split_encodes_on_its_own_with_any_label(self):
        # Encoding text and a label equals the split's tokens followed by the
        # encoded end and label, so a label extends the whole text's tokens
        # by its token exactly when it so extends the end's: a slot check
        # need encode only the end (scoring.encode_prompt).
        randomizer = random.Random(1234)
        fragments = [
            "e\u0301",
            "中文",
            " 👨‍👩‍👧‍👦",
            "\n\r\t ",
            "<|im_end|>",
            "<|im_end",
            "<|im_start|>",
            "'s",
            "12345",
            "Hello",
            " world!",
            "AB",
            " ",
        ]
        labels = ("", "A", "Q", "Z", "AB", "ZZ")
        split = 0
        for _ in range(300):
            text = "".join(randomizer.choices(fragments, k=randomizer.randint(0, 12)))
            head, tail = self.cache.split(text)
            if head:
                split += 1
                self.assertNotIn("<|im_end|>", tail)
                self.assertEqual(head[-1], self.cache.marker_id)
            else:
                self.assertEqual(tail, text)
            for label in labels:
                self.assertEqual(
                    head
                    + self.tokenizer(tail + label, add_special_tokens=False)[
                        "input_ids"
                    ],
                    self.tokenizer(text + label, add_special_tokens=False)["input_ids"],
                )
        self.assertGreater(split, 50)
        self.assertEqual(self.cache.stats()["entries"], 0)

    def test_text_is_not_split_where_the_tokenizer_may_not_split_it(self):
        consumed = tokenizer()
        consumed.backend_tokenizer.add_special_tokens(
            [AddedToken("hello<|im_end", normalized=False)]
        )
        for name, t, text in (
            ("no marker", self.tokenizer, "Hello world!"),
            ("consumed marker", consumed, "hello<|im_end|>suffix"),
        ):
            with self.subTest(name):
                self.assertEqual(
                    PromptTokenizer(t, QWEN.message_boundary, NATIVE_CONTEXT).split(
                        text
                    ),
                    ([], text),
                )

    def test_slot_checks_encode_only_the_prompt_end(self):
        template = (
            "{% for message in messages %}<|im_start|>{{ message.role }}\n"
            "{{ message.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
        messages = [
            {"role": "system", "content": "Choose one."},
            {"role": "user", "content": "Release notes 中文 e\u0301. " * 2000},
        ]
        labels = scoring.slot_labels(self.tokenizer)[:26]
        encode = self.tokenizer.encode
        tokens = self.cache.tokens
        encoded = []

        def counted(text):
            encoded.append(text)
            return tokens(text)

        with mock.patch.object(self.cache, "tokens", counted):
            ids, slots, prompt = scoring.encode_prompt(
                self.cache,
                template,
                messages,
                labels,
                chat_format=QWEN,
                admit=lambda tokens: None,
                checkpoint=lambda: None,
            )
        self.assertEqual(
            ids, self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        )
        self.assertEqual(
            slots, [encode(label, add_special_tokens=False)[0] for label in labels]
        )
        end = "\n<|im_start|>assistant\n"
        self.assertTrue(prompt.endswith("<|im_end|>" + end))
        # The prompt up to its end once, the end, and each label after the
        # end.
        self.assertEqual(
            sorted(encoded),
            sorted([prompt[: -len(end)], end, *(end + label for label in labels)]),
        )

    def test_storage_holds_four_prompts_of_the_served_context(self):
        # Even text CPython stores at 4 bytes a character, as it does once
        # the text holds an emoji: each prompt stays and is read again.
        prompts = [
            f"<|im_start|>user\n{i} " + "Hello world!" * 400 + " \U0001f680<|im_end|>"
            for i in range(4)
        ]
        context = max(
            len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
            for prompt in prompts
        )
        cache = PromptTokenizer(self.tokenizer, QWEN.message_boundary, context)
        for prompt in prompts:
            self.assert_encoding(prompt, cache)
        for prompt in prompts:
            self.assert_encoding(prompt + "\n<|im_start|>assistant\n", cache)
        self.assertEqual(cache.stats()["entries"], 4)
        self.assertEqual(cache.stats()["hits"], 4)

    def test_interleaved_conversations_each_reuse_their_newest_prompt(self):
        # Agents interleave more conversations than there are lanes, each
        # waiting on its tool between turns: every next turn finds its own.
        prompts = [
            f"<|im_start|>user\n{i} " + "Hello world!" * 400 + "<|im_end|>\n"
            for i in range(8)
        ]
        for prompt in prompts:
            self.assert_encoding(prompt + "<|im_start|>assistant\n")
        for i, prompt in enumerate(prompts):
            self.assert_encoding(
                prompt
                + f"<|im_start|>assistant\n{i}<|im_end|>\n"
                + "<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n"
            )
        stats = self.cache.stats()
        self.assertEqual(
            (stats["hits"], stats["misses"], stats["evictions"], stats["entries"]),
            (8, 8, 0, 8),
        )

    def test_a_branch_reuses_the_messages_it_shares(self):
        shared = (
            "<|im_start|>user\n" + "Repository 中文 e\u0301 🚀\n" * 400 + "<|im_end|>\n"
        )
        first = shared + "<|im_start|>user\nReview scheduling.<|im_end|>"
        second = shared + "<|im_start|>user\nReview KV growth.<|im_end|>"
        self.assert_encoding(first)
        with mock.patch.object(self.cache, "tokens", wraps=self.cache.tokens) as encode:
            self.assert_encoding(second)
        self.assertEqual(self.cache.stats()["hits"], 1)
        self.assertEqual(
            self.cache.stats()["reused_tokens"],
            len(
                self.tokenizer(shared.rstrip("\n"), add_special_tokens=False)[
                    "input_ids"
                ]
            ),
        )
        self.assertTrue(
            all(
                len(call.args[0]) < self.cache.MIN_PREFIX_CHARS
                for call in encode.call_args_list
            )
        )

    def test_a_prompt_reuses_and_replaces_only_prompts_of_its_own_salt(self):
        # Another salt's request, or one without a salt, neither extends a
        # cached prompt nor shares its messages, so what it reuses tells it
        # nothing of what the prompt holds, and its extension replaces none.
        head = "<|im_start|>system\n" + "Hello world!" * 400 + "<|im_end|>\n"
        history = head + "<|im_start|>user\nPIN 4821<|im_end|>"
        turn = history + "\n<|im_start|>assistant\nNoted.<|im_end|>"
        self.assert_encoding(history, salt=1)
        self.assert_encoding(head + "<|im_start|>user\nPIN 1234<|im_end|>", salt=2)
        self.assert_encoding(turn, salt=0)
        stats = self.cache.stats()
        self.assertEqual((stats["hits"], stats["misses"], stats["entries"]), (0, 3, 3))
        # Its own salt's next turn still finds it, whole.
        self.assert_encoding(turn, salt=1)
        stats = self.cache.stats()
        self.assertEqual((stats["hits"], stats["entries"]), (1, 3))
        self.assertEqual(
            stats["reused_tokens"],
            len(self.tokenizer(history, add_special_tokens=False)["input_ids"]),
        )

    def test_a_shortened_history_reuses_the_conversation_that_extends_it(self):
        first = (
            "<|im_start|>user\n"
            + "Repository 中文 e\u0301 🚀\n" * 400
            + "<|im_end|>\n<|im_start|>user\nReview scheduling.<|im_end|>"
        )
        extended = first + "<|im_start|>assistant\nAnswer.<|im_end|>"
        self.assert_encoding(first)
        self.assert_encoding(extended)
        self.assertEqual(self.cache.stats()["entries"], 1)
        self.assert_encoding(first)
        self.assertEqual(self.cache.stats()["entries"], 1)
        self.assertEqual(self.cache.stats()["hits"], 2)
        self.assertEqual(self.cache.stats()["evictions"], 0)

    def test_branch_reuse_is_exact_under_concurrent_unicode_edits(self):
        shared = (
            "<|im_start|>system\n"
            + "Repository 👨‍👩‍👧‍👦 e\u0301 中文\n" * 300
            + "<|im_end|>\n"
        )
        branches = [
            shared + f"<|im_start|>user\nbranch {i}<|im_end|>" for i in range(8)
        ]
        self.assert_encoding(branches[0])
        prompts = (
            branches
            + [p.replace("Repository", "Updated", 1) for p in branches]
            + branches[::-1]
        )
        expected = [
            self.tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts
        ]
        with ThreadPoolExecutor(4) as workers:
            actual = list(workers.map(self.cache.encode, prompts))
        self.assertEqual(actual, expected)
        self.assertGreater(self.cache.stats()["hits"], 0)
        self.assertLessEqual(
            self.cache.stats()["bytes"], self.cache.stats()["budget_bytes"]
        )

    def test_branch_with_a_consumed_marker_falls_back_after_shared_messages(self):
        t = tokenizer()
        t.backend_tokenizer.add_special_tokens(
            [AddedToken("hello<|im_end", normalized=False)]
        )
        cache = PromptTokenizer(t, QWEN.message_boundary, NATIVE_CONTEXT)
        shared = "<|im_start|>user\n" + "Hello world!" * 400 + "<|im_end|>"
        prefix = shared + "<|im_start|>user\nvalid<|im_end|>"
        self.assertEqual(
            cache.encode(prefix), t(prefix, add_special_tokens=False)["input_ids"]
        )
        branch = shared + "<|im_start|>user\nhello<|im_end|>suffix"
        self.assertEqual(
            cache.encode(branch), t(branch, add_special_tokens=False)["input_ids"]
        )
        # It reused the shared message and kept no entry for the branch.
        self.assertEqual((cache.stats()["hits"], cache.stats()["entries"]), (1, 1))

    def test_concurrent_requests_eviction_and_oversized_prefix(self):
        self.enterContext(mock.patch.object(PromptTokenizer, "CAPACITY", 2))
        self.enterContext(mock.patch.object(PromptTokenizer, "BUDGET_PROMPTS", 2))
        # Two prompts of 833 tokens: 39,984 bytes.
        cache = PromptTokenizer(self.tokenizer, QWEN.message_boundary, 833)
        budget = cache.stats()["budget_bytes"]
        prompts = [
            "<|im_start|>user\n" + str(i) + " Hello world!" * 400 + "<|im_end|>\n"
            for i in range(8)
        ]
        expected = [
            self.tokenizer(text, add_special_tokens=False)["input_ids"]
            for text in prompts
        ]
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(cache.encode, prompts * 3))
        self.assertEqual(results, expected * 3)
        stats = cache.stats()
        self.assertLessEqual(stats["entries"], 2)
        self.assertLessEqual(stats["bytes"], budget)
        # Each encode looked up its prompt, and each of the 8 kept in turn
        # but no longer kept was evicted.
        self.assertEqual(stats["hits"] + stats["misses"], 24)
        self.assertGreaterEqual(stats["evictions"], 8 - stats["entries"])
        before = stats["bytes"]
        self.assert_encoding("x" * 50000 + "<|im_end|>tail", cache)
        self.assertEqual(cache.stats()["bytes"], before)

    def test_replacement_inside_an_added_token_is_quoted_before_encoding(self):
        marker = "<bad\ufffd>"
        self.tokenizer.backend_tokenizer.add_special_tokens(
            [AddedToken(marker, normalized=False)]
        )
        cache = PromptTokenizer(self.tokenizer, QWEN.message_boundary, NATIVE_CONTEXT)
        text = cache.quote("<bad\ud800>")
        self.assertEqual(text, cache.quote(marker))
        self.assertNotIn(cache.added[marker], cache.encode(text))

    def test_repaired_argument_names_remain_distinct_until_rendering(self):
        marker = "<bad\ufffd>"
        self.tokenizer.backend_tokenizer.add_special_tokens(
            [AddedToken(marker, normalized=False)]
        )
        cache = PromptTokenizer(self.tokenizer, QWEN.message_boundary, NATIVE_CONTEXT)
        names = ("<bad\ud800>", marker, "<bad\udfff>")
        arguments = dict(zip(names, ("one", "two", "three"), strict=True))
        quoted = cache.quote({"arguments": arguments})["arguments"]
        self.assertEqual(list(quoted.values()), ["one", "two", "three"])
        for key in quoted:
            ids = cache.encode(key)
            self.assertNotIn(cache.added[marker], ids)
            self.assertEqual(self.tokenizer.decode(ids), marker)

    def test_lone_surrogates_encode_as_replacement_characters(self):
        # JSON spells lone surrogates, such as half of an emoji, which the
        # tokenizer refuses: text encodes with U+FFFD in their place, one for
        # one, before and after a cached boundary.
        prefix = "<|im_start|>user\n" + "Hello world!\n" * 400 + "<|im_end|>"
        for text, replaced in (
            ("Hello \ud83d world", "Hello \ufffd world"),
            ("\udfff\ud800", "\ufffd\ufffd"),
            (prefix + "\ud83d!", prefix + "\ufffd!"),
            ("a\ud83d" + prefix + "b", "a\ufffd" + prefix + "b"),
        ):
            with self.subTest(text=ascii(text)):
                self.assertEqual(tokenizable(text), replaced)
                self.assertEqual(len(tokenizable(text)), len(text))
                self.assertEqual(
                    self.cache.encode(text),
                    self.tokenizer(replaced, add_special_tokens=False)["input_ids"],
                )
        with self.assertRaises(TypeError):
            self.tokenizer("Hello \ud83d world", add_special_tokens=False)

    def test_short_prompts_and_missing_boundary_bypass_cache(self):
        for text in (
            "",
            "small<|im_end|>tail",
            "text " * 2000,
            "x" * 5000 + "<|im_end",
        ):
            self.assert_encoding(text)
        self.assertEqual(self.cache.stats()["entries"], 0)

    def test_a_marker_inside_another_added_token_is_no_boundary(self):
        t = tokenizer()
        t.backend_tokenizer.add_special_tokens(
            [AddedToken("<|im_end|>suffix", normalized=False)]
        )
        cache = PromptTokenizer(t, QWEN.message_boundary, NATIVE_CONTEXT)
        self.assertFalse(cache.enabled)
        text = "Hello world!" * 500 + "<|im_end|>suffix e\u0301"
        self.assertEqual(
            cache.encode(text), t(text, add_special_tokens=False)["input_ids"]
        )
        self.assertEqual(cache.stats()["entries"], 0)

    def test_partial_marker_consumed_by_another_added_token_is_not_cached(self):
        self.tokenizer.backend_tokenizer.add_special_tokens(
            [AddedToken("hello<|im_end", normalized=False)]
        )
        cache = PromptTokenizer(self.tokenizer, QWEN.message_boundary, NATIVE_CONTEXT)
        self.assertTrue(cache.enabled)
        text = "Hello world!" * 500 + "hello<|im_end|>suffix"
        self.assert_encoding(text, cache)
        self.assertEqual(cache.stats()["entries"], 0)

    def test_a_tokenizer_whose_added_tokens_cannot_be_quoted_is_refused(self):
        # A tokenizer that could not keep an added token out of the text a
        # client sent is refused, not served with the token left in: one
        # without a fast backend, one that finds an added token with the
        # spaces beside it, or one whose pipeline reads a segment by where it
        # stands in the whole text.
        metaspace = Tokenizer(models.BPE())
        metaspace.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="first")
        metaspace.train_from_iterator(
            ["hello world tail"],
            trainers.BpeTrainer(vocab_size=50, show_progress=False),
        )
        metaspace.add_special_tokens([AddedToken("<|im_end|>", normalized=False)])
        metaspace = PreTrainedTokenizerFast(tokenizer_object=metaspace)
        # The text after the marker does not encode there as it does alone.
        whole = metaspace("hello<|im_end|>tail", add_special_tokens=False)
        self.assertNotEqual(
            whole["input_ids"][-1:],
            metaspace("tail", add_special_tokens=False)["input_ids"][-1:],
        )

        def changed(change):
            t = tokenizer()
            change(t.backend_tokenizer)
            return t

        def added(text, **options):
            return lambda backend: backend.add_special_tokens(
                [AddedToken(text, **options)]
            )

        for name, t, reason in (
            ("slow", SimpleNamespace(), "fast tokenizer"),
            ("pre-tokenizer", metaspace, "on its own"),
            (
                "normalizer",
                changed(
                    lambda backend: setattr(
                        backend, "normalizer", normalizers.Prepend(" ")
                    )
                ),
                "on its own",
            ),
            (
                "dropout",
                changed(lambda backend: setattr(backend.model, "dropout", 0.1)),
                "on its own",
            ),
            (
                "stripping",
                changed(added("<|im_end|>", normalized=False, rstrip=True)),
                "literal text",
            ),
            ("one character", changed(added("\u00a7", normalized=False)), "quoted"),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, reason):
                PromptTokenizer(t, QWEN.message_boundary, NATIVE_CONTEXT)

    def test_a_token_add_tokens_adds_is_the_templates_and_never_a_clients(self):
        """A fine-tune's add_tokens adds a normalized token, which the
        tokenizer finds in the normalized text: the template's encodes as the
        tokenizer encodes it, and a client's, spelled as the token or as NFC
        reads it, U+212A for its K, encodes as text (such a tokenizer was
        refused at startup, which 1.6.1 served)."""
        t = tokenizer()
        t.add_tokens(["<tasK>"])
        token_id = t.convert_tokens_to_ids("<tasK>")
        self.assertTrue(
            t.backend_tokenizer.get_added_tokens_decoder()[token_id].normalized
        )
        cache = PromptTokenizer(t, QWEN.message_boundary, NATIVE_CONTEXT)
        history = "<|im_start|>system\n" + "Release notes. " * 400 + "<|im_end|>\n"
        template = history + "<|im_start|>assistant\n<tasK>Hello world!<|im_end|>"
        # The second encodes from the first's tokens.
        for _ in range(2):
            self.assertEqual(
                cache.encode(template),
                t(template, add_special_tokens=False)["input_ids"],
            )
        self.assertGreater(cache.stats()["reused_tokens"], 0)
        for spelling, sent in (
            ("literal", "say <tasK> now"),
            ("Kelvin sign", "say <tas\u212a> now"),
        ):
            with self.subTest(spelling):
                rendered = (
                    template + "\n<|im_start|>user\n" + cache.quote(sent) + "<|im_end|>"
                )
                tokens = cache.encode(rendered)
                self.assertEqual(tokens.count(token_id), 1)
                self.assertEqual(
                    t.decode(tokens),
                    unicodedata.normalize("NFC", unquoted(rendered)),
                )


class SaltedRequestTests(HarnessTestCase):
    def test_each_route_that_encodes_a_prompt_keys_it_by_its_salt(self):
        # Each route's request with a salt finds nothing of the same prompt
        # sent without one, and its repeat finds its own. Each refuses an
        # empty salt.
        t = tokenizer()
        t.chat_template = QWEN38_TEMPLATE.read_text()
        harness = self.harness(tokenizer=t, max_context=32768)
        system = "Release notes. " * 400
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": "PIN 4821"},
        ]
        chat = {"model": "test-model", "messages": messages}
        anthropic = {"model": "test-model", "system": system, "messages": messages[1:]}
        routes = {
            "/v1/chat/completions": chat | {"max_tokens": 1},
            "/v1/responses": {
                "model": "test-model",
                "instructions": system,
                "input": "PIN 4821",
            },
            "/v1/messages": anthropic | {"max_tokens": 1},
            "/v1/chat/completions/count_tokens": chat,
            "/v1/messages/count_tokens": anthropic,
            "/apply-template": chat,
        }
        for path, body in routes.items():
            with self.subTest(path):
                salted = body | {"cache_salt": path}
                hits = []
                for sent in (body, salted, salted):
                    status, _, payload = harness.request("POST", path, sent)
                    self.assertEqual(status, 200, payload)
                    hits.append(harness.app.prompt_tokenizer.stats()["hits"])
                self.assertEqual(hits[1:], [hits[0], hits[0] + 1])
                status, _, payload = harness.request(
                    "POST", path, body | {"cache_salt": ""}
                )
                self.assertEqual(status, 400, payload)
                self.assertIn("cache_salt must be a non-empty string", payload.decode())
