"""Prompt tokenization: a rendered prompt's tokens, in which only the text
the chat template wrote reads as a token the tokenizer adds, and bounded token
reuse at literal message boundaries and independent Qwen word boundaries."""

import json
import re
import secrets
import sys
import threading
from array import array

from tokenizers import Tokenizer

from .lru import LRUCache

# A surrogate code point. Request text keeps a lone one that JSON spells, such
# as half of an emoji ("\ud83d") a client cut, but the tokenizer refuses any
# text that holds one, and the request with it.
_SURROGATE = re.compile("[\ud800-\udfff]")


def tokenizable(text):
    """text with each surrogate code point as U+FFFD, as a UTF-8 decoder reads
    an invalid byte. One character replaces one, so offsets into text hold."""
    return text if text.isascii() else _SURROGATE.sub("\ufffd", text)


# The mark PromptTokenizer.quote sets after the first character of an added
# token that begins in what a client sent: a text no request can hold, as its
# 128 random bits are drawn when the server starts, and of characters that a
# template's JSON or trimming of the text leaves as they are.
QUOTE = f"__splash_quoted_{secrets.token_hex(16)}__"


def unquoted(text):
    """`text` without its quote marks: the text the model reads."""
    return text.replace(QUOTE, "")


def added_tokens(tokenizer):
    """The tokens `tokenizer` adds beside its model's vocabulary, by their
    text: a chat template's turn and role tokens, its tags, an image's pad.
    It splits its input at each before anything else reads the text, and
    PromptTokenizer keeps that split from the text a client sent. A
    ValueError names what it cannot keep it from: a tokenizer without a fast
    backend, an added token that takes the spaces beside it or stands only
    as a word, which its literal text does not find, or that QUOTE cannot
    go inside, and a pipeline where the text between two added tokens does
    not encode on its own. A normalized one, as add_tokens adds them, is
    found in the normalized text, its literal text among others
    (PromptTokenizer.literal). A tokenizer that adds none splits nothing."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ValueError("tokenizer must be a fast tokenizer")
    tokens = {}
    for token_id, token in backend.get_added_tokens_decoder().items():
        text = token.content
        if token.lstrip or token.rstrip or token.single_word:
            raise ValueError(
                f"tokenizer must find the added token {text!r} as its literal text"
            )
        # The mark follows the token's first character, and its own text
        # must not complete a token with the characters around it.
        if (
            len(text) < 2
            or text in QUOTE
            or any(
                QUOTE.startswith(text[-length:]) or QUOTE.endswith(text[:length])
                for length in range(1, len(text))
            )
        ):
            raise ValueError(f"tokenizer adds a token that cannot be quoted: {text!r}")
        tokens[text] = token_id
    if tokens and not _encodes_segments_alone(backend):
        raise ValueError(
            "tokenizer must encode the text between two added tokens on its own"
        )
    return tokens


def _encodes_segments_alone(backend):
    """Whether the text between two literal added tokens encodes as it does
    alone: byte-level BPE after regex splits, Qwen's one or Flint's three,
    each of which reads a segment on its own, and no normalizer or NFC.
    Another pipeline may not: for example, Metaspace's prepend_scheme="first"
    depends on whether a segment starts the complete input, not just a
    split. A post-processor has no part in it: prompts encode without the
    tokenizer's own special tokens, and it adds no other."""
    if type(backend.model).__name__ != "BPE" or backend.model.dropout:
        return False
    if backend.pre_tokenizer is None:
        return False
    pre = json.loads(backend.pre_tokenizer.__getstate__())
    parts = pre["pretokenizers"] if pre.get("type") == "Sequence" else [pre]
    if [part.get("type") for part in parts] != ["Split"] * (len(parts) - 1) + [
        "ByteLevel"
    ] or parts[-1].get("add_prefix_space"):
        return False
    return (
        backend.normalizer is None
        or json.loads(backend.normalizer.__getstate__()).get("type") == "NFC"
    )


# Qwen's exact pre-tokenizer. A split before ASCII whitespace immediately
# after an ASCII letter or digit is independent: a word, contraction or
# number ends there, and neither the whitespace rules nor the optional
# prefix of the following word can take the preceding letter or digit.
# No added token may span the split. QUOTE has no whitespace either.
_QWEN_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_WORD_END = re.compile(r"[A-Za-z0-9](?=[ \t\n\r])")


def _keeps_input_ids(backend):
    """The backend returns the input's ids with all added tokens intact."""
    return (
        not backend.truncation
        and not backend.padding
        and not backend.encode_special_tokens
        and (
            backend.post_processor is None
            or type(backend.post_processor).__name__ == "ByteLevel"
        )
    )


def _can_split_words(backend, added):
    """Only this isolated split followed by byte BPE, with no normalization
    or per-input processing that could change a chunk's token ids."""
    if not _keeps_input_ids(backend):
        return False
    if backend.normalizer is not None or any(
        re.search(r"[ \t\n\r]", token) for token in added
    ):
        return False
    parts = json.loads(backend.pre_tokenizer.__getstate__()).get("pretokenizers", [])
    return (
        len(parts) == 2
        and parts[0]
        == {
            "type": "Split",
            "pattern": {"Regex": _QWEN_SPLIT},
            "behavior": "Isolated",
            "invert": False,
        }
        and parts[1].get("type") == "ByteLevel"
        and parts[1].get("use_regex") is False
        and parts[1].get("add_prefix_space") is False
    )


def _rest_pattern(rests):
    """A pattern for what follows an added token's first character where the
    token begins in a text: the rest of one, each of `rests`, or as much of
    a rest as the text holds where it ends first, which what follows the
    text in a prompt could complete. It reads the characters that rests
    share once: 1 MB of markup takes 1.7 ms with Flint's 144 tokens, where
    trying each rest in turn took 23 ms."""
    shared = {}
    for rest in rests:
        node = shared
        for character in rest:
            node = node.setdefault(character, {})
        # A token ends here: nothing more to read.
        node[""] = {}

    def pattern(node):
        if "" in node:
            return ""
        following = "|".join(
            re.escape(character) + pattern(after) for character, after in node.items()
        )
        return rf"(?:\Z|{following})"

    return pattern(shared)


class PromptTokenizer:
    """Encodes rendered prompts so that only the chat template's own text
    reads as a token the tokenizer adds (added_tokens). A tokenizer finds an
    added token wherever the text spells it, so one that a message only
    quotes, as a tool result showing a parser's `tool_call_start =
    "<tool_call>"` does, would reach the model as the control token, and a
    `<|im_end|>` in a document as the end of its turn. `quote` marks each
    where it begins in what a client sent, before the template renders it;
    `encode` reads the template's text between two of the tokens the template
    wrote as ordinary text, a marked token as its characters.

    It reuses a cached prompt's tokens up to a message end: a `marker`, the
    chat template's special token at a message boundary
    (ChatFormat.message_boundary), where the tokenizer splits its input. A
    prompt that extends a cached prompt reuses it whole; any other prompt
    reuses the longest run of whole messages it shares with a
    cached prompt, which keeps where each of its markers ends. With Qwen's
    split, a long message also keeps independent word boundaries so that an
    edit near its end can reuse most of that message too. So a branch
    of a conversation, or a return to an earlier turn, reuses the messages
    they share: on an M5 Max a 13.8K-token Qwen3.8 prompt whose last
    message differs encodes in 0.30 ms where it took 9.9 ms. It keeps up
    to CAPACITY prompts, in storage for BUDGET_PROMPTS of `max_context`
    tokens, the served context. A cached prompt is its text
    with its marks, which say how it encodes, so a conversation that quotes
    a tag reuses its tokens as any other does: a later turn of a 66K-token
    one tokenizes in 1.0 ms either way. A prompt reuses and replaces only
    the cached prompts of its own cache salt (request_fields.cache_salt), as
    the engine shares cached KV only among requests of one salt: what a
    request reuses, which /status counts, would otherwise tell it whether
    another salt's conversation holds the messages it sends."""

    MIN_PREFIX_CHARS = 4096
    CHUNK_CHARS = 4096
    # A conversation keeps one prompt, its newest, and each branch of it its
    # own, so the count bounds the conversations whose next turn reuses it,
    # and agents interleave more of them than there are lanes: with 4, eight
    # coding agents on 4 lanes reused 6% of their 44K-token prompts, each
    # miss encoding one in 27 ms; with 16 every turn found its prompt, 1.8 ms
    # a request.
    CAPACITY = 16
    # The storage, which bounds the memory however many prompts it holds.
    BUDGET_PROMPTS = 4
    # The bytes a kept prompt takes per token, at most: the token's 4 and its
    # text, up to about 5 characters (code's; prose's are 4) at the 4 bytes
    # CPython stores each of a text that holds any past U+FFFF, as an emoji.
    BYTES_PER_TOKEN = 24

    def __init__(self, tokenizer, marker, max_context):
        self.tokenizer = tokenizer
        self.marker = marker
        self.added = added_tokens(tokenizer)
        self._replacement_in_token = any("\ufffd" in text for text in self.added)
        backend = tokenizer.backend_tokenizer
        # Whether the tokenizer finds its added tokens as their literal text
        # alone. A normalized one, as add_tokens adds them, it finds in the
        # normalized text, where NFC makes another spelling of it the token
        # too, as U+212A for a K, which no mark breaks: such a tokenizer's
        # prompts all encode as the text between the template's tokens.
        raw, normalized = [], []
        for token in backend.get_added_tokens_decoder().values():
            (normalized if token.normalized else raw).append(token.content)
        self.literal = backend.normalizer is None or not normalized
        # GGUF keeps even its control tokens in the BPE vocabulary.
        # An id shared with BPE can also occur as ordinary text. Only use
        # it when every literal marker must be an added token, then check
        # that the encoded chunk has no extra copies of the id.
        marker_id = self.added.get(marker)
        self._marker_in_model = (
            marker_id is not None and backend.model.id_to_token(marker_id) is not None
        )
        prefixes = tuple(marker[:i] for i in range(1, len(marker)))
        overlaps = marker.endswith(prefixes)
        consumed = any(
            text != marker and text.endswith(prefixes) for text in (raw or normalized)
        )
        self.enabled = (
            [text for text in self.added if marker in text] == [marker]
            and (not raw or marker in raw)
            # With X! and !!, X!!! has a different marker position in
            # the tokenizer's output and a left-to-right literal search.
            and not (overlaps and consumed)
            and (
                not self._marker_in_model
                or (not overlaps and not consumed and _keeps_input_ids(backend))
            )
        )
        self.marker_id = marker_id if self.enabled else None
        # With marker "AA" the last A of "AAA " can end a word, yet
        # suffix matching would mistake it for a second message end.
        self._split_words = (
            self.enabled and not overlaps and _can_split_words(backend, self.added)
        )
        # Where an added token begins in a text, to mark it there: for each
        # first character of one, that character before the rest of any, or
        # before the text's end where that comes first (_rest_pattern).
        rests = {}
        for text in self.added:
            rests.setdefault(text[0], []).append(text[1:])
        self._begins = [
            (first, re.compile(f"{re.escape(first)}(?={_rest_pattern(rest)})"))
            for first, rest in rests.items()
        ]
        if self.added:
            # The tokenizer finds raw tokens first, then normalized tokens
            # in the gaps, even without a normalizer. Each pass takes the
            # longest token at a position. A quote elsewhere in a prompt
            # must not change this order for the part the cache reuses.
            self._patterns = [
                re.compile(
                    "("
                    + "|".join(map(re.escape, sorted(group, key=len, reverse=True)))
                    + ")"
                )
                for group in (raw, normalized)
                if group
            ]
            # The tokenizer's own normalizer, pre-tokenizer and model, which
            # it shares, without its added tokens: how it encodes ordinary
            # text.
            self._plain = Tokenizer(backend.model)
            if backend.normalizer is not None:
                self._plain.normalizer = backend.normalizer
            self._plain.pre_tokenizer = backend.pre_tokenizer
        self.entries = LRUCache(
            self.BUDGET_PROMPTS * max_context * self.BYTES_PER_TOKEN, self.CAPACITY
        )
        self.hits = self.misses = self.reused_tokens = 0
        self.lock = threading.Lock()

    @staticmethod
    def _marked(begun):
        """The first character of a token that begins, with the mark after
        it. A function, as `sub` looks a replacement text up by a hash of
        its whole pattern at every call: 2 to 4 microseconds for these."""
        return begun[0] + QUOTE

    def _quote_key(self, key):
        # A template iterates the argument names of a history call. Two
        # different keys may have the same spelling after surrogate repair.
        # Find the marks in that spelling but keep both keys until rendering.
        if not isinstance(key, str) or not _SURROGATE.search(key):
            return self.quote(key)
        key = key.replace("\x00", "\ufffd")
        visible = tokenizable(key)
        starts = {
            match.start()
            for first, begins in self._begins
            if first in visible
            for match in begins.finditer(visible)
        }
        return "".join(
            char + QUOTE if i in starts else char for i, char in enumerate(key)
        )

    def quote(self, value):
        """`value`, what a request gives its chat template (messages, tool
        definitions, template variables), with QUOTE inside every added
        token that a string or a key of it begins: one it spells whole, and
        one its end cuts off, which what the template writes next could
        complete, as the `>` Qwen's templates write after a call's name
        would, or the next of a message's text parts. A U+0000 is U+FFFD
        first: a text that holds one inside a token spells no token to mark,
        and a template that deletes the character, as Flint's does, would
        write the token whole. The template renders the marked text as it
        renders any other, and no longer finds a tag there itself."""
        if isinstance(value, str):
            if "\x00" in value:
                value = value.replace("\x00", "\ufffd")
            # A surrogate may become the last missing character of an
            # added token when the template's output is encoded.
            if self._replacement_in_token:
                value = tokenizable(value)
            for first, begins in self._begins:
                # Few strings hold the character at all: looking for it
                # first quotes a 66K-token conversation of 2,600 strings in
                # 0.24 ms, where searching each took 0.40 ms.
                if first in value:
                    value = begins.sub(self._marked, value)
            return value
        if isinstance(value, dict):
            quote_key = self._quote_key if self._replacement_in_token else self.quote
            return {quote_key(key): self.quote(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.quote(item) for item in value]
        return value

    def tokens(self, text):
        """The tokens of `text`, a rendered prompt or a part of one that
        encodes on its own. Without a mark it encodes as the tokenizer
        encodes it, where that finds its added tokens as their literal text
        alone (literal). Otherwise each added token it still spells whole is
        the template's, and the text between two of them, its marks taken
        out, encodes as ordinary text: what the tokenizer does with a text
        it splits at those tokens alone."""
        text = tokenizable(text)
        if QUOTE not in text and self.literal:
            if self._split_words:
                return self.tokenizer.backend_tokenizer.encode_batch_fast(
                    [text], add_special_tokens=False
                )[0].ids
            return self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return next(self._quoted_chunks([text]))

    def _split_added(self, text):
        parts = self._patterns[0].split(text)
        if len(self._patterns) == 1:
            return parts
        split = self._patterns[1].split
        result = split(parts[0])
        for token, gap in zip(parts[1::2], parts[2::2]):
            result.append(token)
            result.extend(split(gap))
        return result

    def _quoted_chunks(self, chunks):
        """One batch for every ordinary run across all chunks, including
        when a single quoted marker requires this path for a large prompt."""
        pieces = [self._split_added(chunk) for chunk in chunks]
        ordinary = [unquoted(part) for parts in pieces for part in parts[::2]]
        plain = iter(self._plain.encode_batch_fast(ordinary, add_special_tokens=False))
        for parts in pieces:
            tokens = next(plain).ids
            for token in parts[1::2]:
                tokens.append(self.added[token])
                tokens.extend(next(plain).ids)
            yield tokens

    def _chunks(self, prefix, start):
        """Character end and ids of each independent chunk. A single batch
        lets the tokenizer work on the chunks in parallel. Keep the same
        treatment of quoted tags across the entire batch as in tokens()."""
        ends = []
        if self._split_words:
            cursor = start
            while len(prefix) - cursor >= 2 * self.CHUNK_CHARS:
                word = _WORD_END.search(prefix, cursor + self.CHUNK_CHARS - 1)
                if word is None:
                    break
                cursor = word.end()
                ends.append(cursor)
        if not ends:
            yield len(prefix), self.tokens(prefix[start:])
            return
        ends.append(len(prefix))
        parts = [
            tokenizable(prefix[left:right]) for left, right in zip([start, *ends], ends)
        ]
        if any(QUOTE in part for part in parts):
            yield from zip(ends, self._quoted_chunks(parts))
            return
        # Qwen's postprocessor can trim offsets but never changes ids.
        # No request here needs offsets, the attention mask or type ids.
        encoded = self.tokenizer.backend_tokenizer.encode_batch_fast(
            parts, add_special_tokens=False
        )
        for end, item in zip(ends, encoded, strict=True):
            yield end, item.ids

    def encode(self, text, salt=0):
        """The tokens of the rendered prompt `text` (tokens), reusing a
        cached prompt of its request's cache salt `salt`, zero for none."""
        ids = self.encode_compact(text, salt)
        return ids.tolist() if isinstance(ids, array) else ids

    def encode_compact(self, text, salt=0):
        """Caller-owned ids for a job. Keep the cache's uint32 layout on a
        cacheable prompt, including its extension. Short and unsplittable
        prompts keep the tokenizer's list."""
        boundary = text.rfind(self.marker)
        if not self.enabled or boundary < 0:
            return self.tokens(text)
        boundary += len(self.marker)
        if boundary < self.MIN_PREFIX_CHARS:
            return self.tokens(text)
        prefix = text[:boundary]
        with self.lock:
            # An extension, an agent's ordinary request, reuses the longest
            # cached prompt it extends, whole: one comparison a prompt, which
            # stops at the first character that differs. Only a prompt that
            # extends none, which would encode from its start, compares
            # message by message: over 16 cached 42K-token prompts that
            # share a head, every request doing so took 0.21 ms more on an
            # M5 Max. A shorter cached prompt the prompt extends is taken
            # even where another shares more of its messages: that needs a
            # stale entry beside a longer branch, and costs encode time,
            # never a token. Either looks only at the prompts of its salt.
            key = max(
                (
                    kept
                    for owner, kept in self.entries
                    if owner == salt and prefix.startswith(kept)
                ),
                key=len,
                default=None,
            )
            # How many of its messages: all ([:None]) of one the prompt extends.
            shared = None
            reused_chars = 0 if key is None else len(key)
            if key is None:
                for (owner, kept), (_, ends, _) in self.entries.items():
                    if owner != salt:
                        continue
                    count = start = 0
                    for end in ends:
                        if prefix[start:end] != kept[start:end]:
                            break
                        # The word on the left is unchanged. The edit may
                        # have removed the whitespace that ended it.
                        if (
                            self._split_words
                            and not kept.endswith(self.marker, 0, end)
                            and not _WORD_END.match(prefix, end - 1)
                        ):
                            break
                        count, start = count + 1, end
                    if start > reused_chars:
                        key, shared, reused_chars = kept, count, start
            if key is None:
                self.misses += 1
                tokens, char_ends, token_ends = array("I"), array("Q"), array("Q")
            else:
                cached_tokens, char_ends, token_ends = self.entries.get((salt, key))
                char_ends, token_ends = char_ends[:shared], token_ends[:shared]
                tokens = cached_tokens[: token_ends[-1]]
                self.hits += 1
                self.reused_tokens += len(tokens)
        if reused_chars < boundary:
            # The rest of the prefix encodes in one call: one call per message
            # took a cold 800-message, 15.9K-token Qwen3.8 prompt from 11.9 to
            # 17.1 ms on an M5 Max. Each literal marker must have exactly
            # one corresponding id. A different added token may consume
            # part of a marker, or ordinary BPE may yield an extra id.
            end = reused_chars
            for limit, ids in self._chunks(prefix, reused_chars):
                # Search the new ids in the tokenizer's list. Only these
                # words need packing, even when the cached head is 128K.
                base, index = len(tokens), -1
                previous = len(char_ends)
                tokens.fromlist(ids)
                while (marker := prefix.find(self.marker, end, limit)) >= 0:
                    end = marker + len(self.marker)
                    try:
                        index = ids.index(self.marker_id, index + 1)
                    except ValueError:
                        return self.tokens(text)
                    char_ends.append(end)
                    token_ends.append(base + index + 1)
                if (
                    self._marker_in_model
                    and ids.count(self.marker_id) != len(char_ends) - previous
                ):
                    return self.tokens(text)
                if end < limit:
                    # The last marker rfind saw may overlap a previous
                    # one, as "!!" does in "!!!". A final chunk that
                    # did not end at a marker is not reusable.
                    if limit == boundary:
                        return self.tokens(text)
                    # A word boundary inside a message.
                    end = limit
                    char_ends.append(end)
                    token_ends.append(len(tokens))
            # The cache owns just the prefix. The caller may append a
            # generation prompt or change any of its ids after this.
            entry = (tokens[:], char_ends, token_ends)
            size = sys.getsizeof(prefix) + sys.getsizeof(entry)
            size += sum(map(sys.getsizeof, entry))
            if size <= self.entries.budget_bytes:
                with self.lock:
                    # An extension replaces the prompt it extends, whose
                    # message ends it holds; a branch keeps its own.
                    if key is not None and prefix.startswith(key):
                        self.entries.pop((salt, key))
                    self.entries.put((salt, prefix), entry, size)
        tokens.extend(self.tokens(text[boundary:]))
        return tokens

    def split(self, text):
        """`text` cut just past its last marker where the tokenizer splits it
        there: the tokens before the cut, and the text after it, which
        encodes on its own (tokens). No tokens and all of `text` where it
        does not."""
        boundary = text.rfind(self.marker)
        if self.enabled and boundary >= 0:
            boundary += len(self.marker)
            head = self.tokens(text[:boundary])
            # As in encode, another added token may consume part of the
            # marker, which is then no boundary.
            if head and head[-1] == self.marker_id:
                return head, text[boundary:]
        return [], text

    def stats(self):
        with self.lock:
            return {
                "enabled": self.enabled,
                "entries": len(self.entries),
                "bytes": self.entries.bytes,
                "budget_bytes": self.entries.budget_bytes,
                "capacity": self.entries.capacity,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.entries.evictions,
                "reused_tokens": self.reused_tokens,
            }
