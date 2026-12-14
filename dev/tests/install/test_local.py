import contextlib
import dataclasses
import fcntl
import io
import json
import os
import re
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

from dev.tests.fixture_files import write_safetensors
from dev.tests.installer_fixtures import (
    DENSE,
    DRAFT_COMMIT,
    GGML,
    MOE,
    PROCESSOR,
    FakeHub,
    cached_snapshot,
    draft_dir,
    family_config,
    fixture,
    mlx_target,
    pins,
    prepared_towers,
    selection,
    tensor_table,
    vision_fixture,
    write_gguf,
    write_target,
)
from install import assembly, families, hub, local, models, upstream

GGUF_REPO = "unsloth/Qwen3.6-35B-A3B-GGUF"


CHECK_VISION = upstream.check_vision  # the engine's, which tests stand in for


class LocalModelTest(unittest.TestCase):
    """prepare_local_model, which must never reach the network: every way out
    of this process to the Hub, or anywhere, fails the test."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        # Resolved, as prepare_local_model names the files it prepares.
        self.root = Path(temporary.name).resolve()
        self.models = self.root / "models"
        self.cache = self.root / "hub"
        prepared_towers(self)

        def offline(name):
            def refuse(*args, **options):
                raise AssertionError(f"prepare_local_model used the network: {name}")

            return refuse

        for name, replacement in (
            ("huggingface_hub.constants.HF_HUB_CACHE", str(self.cache)),
            ("huggingface_hub.constants.HF_HUB_OFFLINE", False),
            ("socket.socket.connect", offline("socket.connect")),
            ("socket.create_connection", offline("socket.create_connection")),
            ("huggingface_hub.HfApi", offline("HfApi")),
            ("huggingface_hub.HfFileSystem", offline("HfFileSystem")),
            ("huggingface_hub.snapshot_download", offline("snapshot_download")),
            ("huggingface_hub.hf_hub_download", offline("hf_hub_download")),
        ):
            patch = mock.patch(name, replacement)
            patch.start()
            self.addCleanup(patch.stop)

    def prepare(self, target, draft=None, **options):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return local.prepare_local_model(
                target, draft, models_dir=self.models, **options
            )

    def gguf(self, path, family=MOE):
        """A loadable GGUF target of family at path."""
        path.parent.mkdir(parents=True, exist_ok=True)
        return write_target(
            path, fixture(native=True, family=family), tensor_table(family)
        )

    @staticmethod
    def projector(path, kind="F32"):
        """A vision projector at path, of one tensor of kind."""
        path.parent.mkdir(parents=True, exist_ok=True)
        return write_gguf(path, vision_fixture(), [("v.patch_embd.weight", GGML[kind])])

    def cache_main(self, repo_id, commit):
        """Record commit as repo_id's main branch in the Hub cache, as a
        download of the branch does."""
        refs = self.cache / hub.folder_name(repo_id) / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(commit)

    def split_gguf(self, directory, name, count):
        """A loadable GGUF target split into count parts, NAME-0000K-of-0000N."""
        directory.mkdir(parents=True, exist_ok=True)
        header = fixture(native=True)
        tensors = tensor_table()
        split = {"split.count": count, "split.tensors.count": len(tensors)}
        for number in range(count):
            values = (header if number == 0 else {}) | split | {"split.no": number}
            write_target(
                directory / f"{name}-{number + 1:05d}-of-{count:05d}.gguf",
                values,
                tensors[number::count],
            )

    def test_a_gguf_and_its_draft_are_prepared_as_the_engine_loads_them(self):
        target = self.gguf(self.root / "downloads" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        prepared = self.prepare(target, draft)
        record = assembly.verify(prepared, full=True)
        # The selection link of these files names the directory, which lies
        # with Splash's other installations.
        link = models.local_selection_link(self.models, target, draft, None, False)
        self.assertEqual(link.resolve(), prepared)
        self.assertEqual(prepared.parent, self.models / ".resolved")
        self.assertEqual(
            (record["model"], record["family"], record["target_format"]),
            (str(target), MOE.name, "gguf"),
        )
        self.assertEqual(record["vision_format"], "none")
        self.assertEqual(
            record["sources"],
            {
                "target": {"repo": str(target), "revision": None},
                "draft": {"repo": str(draft), "revision": None},
            },
        )
        self.assertEqual(
            sorted(record["files"]),
            [
                "config.json",
                "draft/config.json",
                "draft/model.safetensors",
                "target/model-Q4_K_M.gguf",
                "tokenizer/chat_template.jinja",
                "tokenizer/config.json",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
            ],
        )
        self.assertEqual((prepared / "target/model-Q4_K_M.gguf").readlink(), target)
        self.assertEqual(
            models.read_json(prepared / "config.json")["text_config"][
                "num_hidden_layers"
            ],
            40,
        )
        # The GGUF's directory names the same target: the projector beside it
        # is not loaded unless mmproj names it, and the files of a
        # subdirectory, such as a draft's, are not the target's.
        self.projector(target.parent / "mmproj-F32.gguf")
        nested = draft_dir(target.parent / "DFlash2", MOE)
        record = assembly.verify(self.prepare(target.parent, nested))
        self.assertIn("target/model-Q4_K_M.gguf", record["files"])
        self.assertEqual(record["vision_format"], "none")

    def test_a_gguf_projector_is_loaded_when_mmproj_names_it(self):
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        # A projector may lie anywhere, under any name.
        mmproj = self.projector(self.root / "vision" / "tower.gguf")
        prepared = self.prepare(target, draft, mmproj=mmproj)
        record = assembly.verify(prepared, full=True)
        self.assertEqual(record["vision_format"], "gguf")
        self.assertEqual((prepared / assembly.GGUF_VISION).readlink(), mmproj)
        self.assertIn("vision_config", models.read_json(prepared / "config.json"))
        # Only a clip GGUF of BF16, F32 or F16 weights is one; and a model that
        # serves text only loads none.
        quantized = self.projector(self.root / "vision" / "q8.gguf", "Q8_0")
        text = self.gguf(self.root / "vision" / "text.gguf")
        for mmproj_path, refusal in (
            (
                quantized,
                rf"{quantized} \(clip: Q8_0\) is not a vision projector Splash "
                "loads.*; omit mmproj to serve text only",
            ),
            (text, rf"{text} \(qwen35moe: F32, Q4_K, .*\) is not a vision projector"),
            (target, f"{target} is named as one of the target's files"),
        ):
            with (
                self.subTest(mmproj=mmproj_path.name),
                self.assertRaisesRegex(models.ModelError, refusal),
            ):
                self.prepare(target, draft, mmproj=mmproj_path)
        with self.assertRaisesRegex(
            models.ModelError, f"{mmproj} is a vision projector, which a model"
        ):
            self.prepare(target, draft, mmproj=mmproj, language_only=True)

    def test_without_a_draft_the_familys_is_taken_from_the_hub_cache(self):
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        remedy = (
            f"download {MOE.draft_repo}, or pass the directory of a {MOE.name} "
            "DFlash2 draft as draft"
        )
        with self.assertRaisesRegex(
            models.ModelError,
            f"cannot resolve {MOE.draft_repo}: no draft was given, and preparing "
            "local files asks no Hub; the Hub cache records no commit for the "
            f"default branch; {remedy}",
        ):
            self.prepare(target)
        cached_snapshot(
            self.cache, MOE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, MOE)
        )
        self.cache_main(MOE.draft_repo, DRAFT_COMMIT)
        prepared = self.prepare(target)
        self.assertEqual(
            assembly.verify(prepared)["sources"]["draft"],
            {"repo": MOE.draft_repo, "revision": DRAFT_COMMIT},
        )
        # Its snapshot is pinned, as an installation's are.
        self.assertEqual(pins(self.cache), [DRAFT_COMMIT])
        # A download of a newer draft moves the branch, which preparing again
        # follows: the newer draft is pinned in place of the older one, and
        # the directory it replaces is removed.
        newer = "e" * 40
        cached_snapshot(self.cache, MOE.draft_repo, newer, lambda p: draft_dir(p, MOE))
        self.cache_main(MOE.draft_repo, newer)
        self.assertEqual(
            assembly.verify(self.prepare(target))["sources"]["draft"],
            {"repo": MOE.draft_repo, "revision": newer},
        )
        self.assertEqual(pins(self.cache), [newer])
        self.assertFalse(prepared.exists())
        # A branch naming a commit the cache does not hold is refused: no
        # other commit stands in for it.
        missing = "f" * 40
        self.cache_main(MOE.draft_repo, missing)
        with self.assertRaisesRegex(
            models.ModelError, f"the Hub cache has no snapshot of {missing}; {remedy}"
        ):
            self.prepare(target)

    def test_inkling_s_checkpoint_serves_its_tower_without_a_processor(self):
        # An MLX conversion of Inkling 2 keeps its tower under transformers'
        # names and saves no processor, whose class takes its defaults alone;
        # its release's states them (transformers' Inkling2ImageProcessor).
        family = families.named("Inkling-2-Mini")
        shards = {
            "model.vision_tower.layers.0.lambda_1": "model-00001-of-00002.safetensors",
            "model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "lm_head.weight": "model-00002-of-00002.safetensors",
        }
        target = mlx_target(self.root / "Inkling-2-Mini-4bit", family)
        (target / "model.safetensors").unlink()
        (target / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": shards})
        )
        for name in set(shards.values()):
            (target / name).write_text(name)
        draft = draft_dir(self.root / "draft", family)
        prepared = self.prepare(target, draft)
        record = assembly.verify(prepared, full=True)
        self.assertEqual(
            (record["target_format"], record["vision_format"]),
            ("mlx-affine", "safetensors"),
        )
        self.assertEqual(
            sorted(p.name for p in (prepared / "vision").iterdir()),
            ["model-00001-of-00002.safetensors"],
        )
        processor = {
            "image_processor_type": "Inkling2ImageProcessor",
            "size": {"height": 40, "width": 40},
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "rescale_factor": 1 / 255,
            "do_convert_rgb": True,
            "do_normalize": True,
            "do_rescale": True,
        }
        (target / "processor_config.json").write_text(
            json.dumps({"image_processor": processor})
        )
        self.prepare(target, draft)

        def served(why=None):
            """The vision format target is prepared with, saying why it serves
            text only where it does."""
            with (
                contextlib.redirect_stdout(io.StringIO()) as output,
                contextlib.redirect_stderr(io.StringIO()) as warnings,
            ):
                prepared = local.prepare_local_model(
                    target, draft, models_dir=self.models
                )
            self.assertEqual(warnings.getvalue(), "")
            if why is not None:
                self.assertRegex(
                    output.getvalue(),
                    f"{re.escape(str(target))} serves text only: {why}",
                )
            else:
                self.assertNotIn("serves text only", output.getvalue())
            return assembly.verify(prepared)["vision_format"]

        # A tower the encoder does not take: Inkling 2, which 1.7.2 served as
        # text only, serves text, saying why (ModelFamily.text_fallback).
        (target / "processor_config.json").write_text(
            json.dumps(
                {"image_processor": processor | {"size": {"height": 32, "width": 32}}}
            )
        )
        self.assertEqual(
            served("unsupported vision preprocessing configuration"), "none"
        )
        # Its RoPE: a config may state transformers' axial one over 10,000,
        # which the encoder runs, and no other base.
        (target / "processor_config.json").write_text(
            json.dumps({"image_processor": processor})
        )
        config = json.loads((target / "config.json").read_text())
        for theta, vision in ((20_000.0, "none"), (10_000.0, "safetensors")):
            config["vision_config"]["rope_parameters"] = {
                "rope_type": "axial",
                "rope_theta": theta,
            }
            (target / "config.json").write_text(json.dumps(config))
            with self.subTest(theta=theta):
                self.assertEqual(
                    served(".*rope_theta" if vision == "none" else None), vision
                )

    def test_an_inkling_tower_the_engine_refuses_serves_text(self):
        # The engine's own check (its vision-check) binds the tower's
        # tensors, of which this checkpoint holds one.
        family = families.named("Inkling-2-Mini")
        shards = {
            "model.vision_tower.embeddings.patch_embedding.weight": "vision.safetensors",
            "model.language_model.embed_tokens.weight": "text.safetensors",
        }
        target = mlx_target(self.root / "Inkling-2-Mini-4bit", family)
        (target / "model.safetensors").unlink()
        (target / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": shards})
        )
        write_safetensors(
            target / "vision.safetensors",
            {
                "model.vision_tower.embeddings.patch_embedding.weight": (
                    [1024, 1200],
                    "BF16",
                    bytes(2 * 1024 * 1200),
                )
            },
        )
        (target / "text.safetensors").write_text("text")
        draft = draft_dir(self.root / "draft", family)
        with (
            mock.patch.object(upstream, "check_vision", CHECK_VISION),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            prepared = local.prepare_local_model(target, draft, models_dir=self.models)
        refusal = (
            "its vision tower: missing source tensor: "
            "model.vision_tower.embeddings.position_embedding.weight"
        )
        self.assertIn(f"{target} serves text only: {refusal}.", output.getvalue())
        self.assertEqual(assembly.verify(prepared)["vision_format"], "none")

    def test_a_projector_the_engine_refuses_is_refused_by_name(self):
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        mmproj = self.projector(self.root / "vision" / "tower.gguf")
        upstream.check_vision.side_effect = models.VisionError(
            "its vision tower: vision metadata mismatch: clip.vision.block_count"
        )
        # Named, it is refused, also for a family that serves text instead.
        for text_fallback in (False, True):
            patched = tuple(
                dataclasses.replace(family, text_fallback=text_fallback)
                if family.name == MOE.name
                else family
                for family in families.FAMILIES
            )
            with (
                self.subTest(text_fallback=text_fallback),
                mock.patch.object(families, "FAMILIES", patched),
                self.assertRaisesRegex(
                    models.VisionError,
                    f"^cannot prepare {target}: its vision tower: vision metadata "
                    "mismatch: clip.vision.block_count; omit mmproj to serve text only$",
                ),
            ):
                self.prepare(target, draft, mmproj=mmproj)

    def test_an_mlx_target_serves_images_with_its_own_tower(self):
        shards = {
            "vision_tower.blocks.0.attn.qkv.weight": "model-00001-of-00002.safetensors",
            "language_model.model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "language_model.lm_head.weight": "model-00002-of-00002.safetensors",
        }
        target = mlx_target(self.root / "Qwen3.8-27B-4bit", DENSE)
        (target / "model.safetensors").unlink()
        (target / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": shards})
        )
        for name in set(shards.values()):
            (target / name).write_text(name)
        draft = draft_dir(self.root / "draft", DENSE)
        with self.assertRaisesRegex(
            models.ModelError,
            "is missing: preprocessor_config.json or processor_config.json. .*; "
            "pass language_only=True to serve text only",
        ):
            self.prepare(target, draft)
        # A processor Splash cannot follow refuses the vision alone, as does
        # a tower configuration the engine refuses.
        (target / "preprocessor_config.json").write_text(
            json.dumps(PROCESSOR | {"patch_size": 14})
        )
        with self.assertRaisesRegex(
            models.VisionError,
            "unsupported vision preprocessing configuration; pass "
            "language_only=True to serve text only",
        ):
            self.prepare(target, draft)
        (target / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))
        config = json.loads((target / "config.json").read_text())
        tower = config["vision_config"] | {"depth": 1}
        (target / "config.json").write_text(
            json.dumps(config | {"vision_config": tower})
        )
        with self.assertRaisesRegex(
            models.VisionError,
            "vision config.*; pass language_only=True to serve text only",
        ):
            self.prepare(target, draft)
        (target / "config.json").write_text(json.dumps(config))
        prepared = self.prepare(target, draft)
        record = assembly.verify(prepared, full=True)
        self.assertEqual(
            (record["target_format"], record["vision_format"]),
            ("mlx-affine", "safetensors"),
        )
        self.assertEqual(
            sorted(p.name for p in (prepared / "vision").iterdir()),
            ["model-00001-of-00002.safetensors"],
        )
        self.assertEqual(
            sorted(p.name for p in (prepared / "target").iterdir()),
            sorted(set(shards.values())),
        )
        self.assertEqual(
            sorted(p.name for p in (prepared / "tokenizer").iterdir()),
            ["config.json", "tokenizer.json", "tokenizer_config.json"],
        )
        self.assertEqual(
            models.read_json(prepared / "draft/config.json"),
            family_config(DENSE, "draft/config.json"),
        )
        # Text only, the tower is left out; mmproj names a GGUF's projector.
        record = assembly.verify(self.prepare(target, draft, language_only=True))
        self.assertEqual(record["vision_format"], "none")
        self.assertFalse(any(name.startswith("vision/") for name in record["files"]))
        mmproj = self.projector(self.root / "mmproj-F32.gguf")
        with self.assertRaisesRegex(
            models.ModelError,
            f"cannot prepare {target}: {mmproj} is a GGUF target's vision "
            "projector; an MLX target keeps its vision tower in its checkpoint",
        ):
            self.prepare(target, draft, mmproj=mmproj)

    def test_a_split_gguf_is_named_by_any_part_or_its_directory(self):
        directory = self.root / "UD-Q4_K_M"
        self.split_gguf(directory, "model-UD-Q4_K_M", 3)
        parts = [f"model-UD-Q4_K_M-0000{n}-of-00003.gguf" for n in (1, 2, 3)]
        draft = draft_dir(self.root / "draft", MOE)
        for target in (directory, directory / parts[1]):
            with self.subTest(target=target.name):
                prepared = self.prepare(target, draft)
                assembly.verify(prepared, full=True)
                self.assertEqual(
                    sorted(p.name for p in (prepared / "target").iterdir()), parts
                )
        # Every part must be there, and a directory must hold one target.
        (directory / parts[2]).unlink()
        with self.assertRaisesRegex(
            models.ModelError,
            f"the split GGUF model-UD-Q4_K_M in {directory} is incomplete: "
            f"{parts[0]}, {parts[1]}",
        ):
            self.prepare(directory / parts[0], draft)
        self.split_gguf(directory, "model-UD-Q4_K_M", 3)
        # A projector's part is no target's and passes on alone.
        self.projector(directory / "mmproj-F32-00001-of-00002.gguf")
        self.projector(directory / "mmproj-F32-00002-of-00002.gguf")
        with self.subTest(target="mmproj-F32-00001-of-00002.gguf"):
            self.assertEqual(
                local._split_parts(directory / "mmproj-F32-00001-of-00002.gguf"),
                ["mmproj-F32-00001-of-00002.gguf"],
            )
        self.gguf(directory / "model-Q8_0.gguf")
        with self.assertRaisesRegex(
            models.ModelError,
            f"cannot prepare {directory}: it holds several GGUF targets "
            r"\(model-Q8_0, model-UD-Q4_K_M \(split, 3 parts\)\); pass the "
            "target's file",
        ):
            self.prepare(directory, draft)
        # A whole file beside the parts, such as their merge, is no part but
        # a target of its own, which the directory of their one name selects
        # before the parts, as :VARIANT does.
        (directory / "model-Q8_0.gguf").unlink()
        self.gguf(directory / "model-UD-Q4_K_M.gguf")
        prepared = self.prepare(directory / parts[0], draft)
        self.assertEqual(sorted(p.name for p in (prepared / "target").iterdir()), parts)
        prepared = self.prepare(directory, draft)
        self.assertEqual(
            [p.name for p in (prepared / "target").iterdir()], ["model-UD-Q4_K_M.gguf"]
        )

    def test_a_part_is_its_directory_entry_however_it_is_spelled(self):
        """A part named in another case or Unicode form than its directory
        entry, as a case- and normalization-insensitive file system (APFS)
        finds it, is that entry: its split GGUF's parts are found as the
        directory names them, and only a missing part is refused."""
        directory = self.root / "parts"
        directory.mkdir()
        model = unicodedata.normalize("NFC", "Modèle-Q4_K_M")
        parts = [f"{model}-0000{n}-of-00003.gguf" for n in (1, 2, 3)]
        for part in parts:
            (directory / part).touch()
        spellings = (parts[1].lower(), unicodedata.normalize("NFD", parts[1]))
        if not all((directory / spelling).is_file() for spelling in spellings):
            self.skipTest("the file system tells these spellings apart")
        for spelling in spellings:
            with self.subTest(target=spelling):
                self.assertEqual(local._split_parts(directory / spelling), parts)
        (directory / parts[2]).unlink()
        for spelling in spellings:
            with (
                self.subTest(target=spelling),
                self.assertRaisesRegex(
                    models.ModelError,
                    f"the split GGUF {model} in {directory} is incomplete: "
                    f"{parts[0]}, {parts[1]}$",
                ),
            ):
                local._split_parts(directory / spelling)

    def test_files_splash_cannot_serve_are_refused_by_name(self):
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        weights = self.root / "model" / "notes.txt"
        weights.write_text("")
        empty = self.root / "empty"
        empty.mkdir()
        for arguments, refusal in (
            (
                (self.root / "absent.gguf", draft),
                f"cannot prepare {self.root / 'absent.gguf'}: it does not exist",
            ),
            ((weights, draft), f"cannot prepare {weights}: it is not a GGUF file"),
            ((empty, draft), f"cannot prepare {empty}: it holds no model"),
            (
                (target, target),
                f"cannot prepare {target}: draft {target} is not a directory",
            ),
            (
                (target, draft_dir(self.root / "dense-draft", DENSE)),
                f"{self.root / 'dense-draft'}'s draft configuration is "
                f"incompatible with {MOE.name}: draft config hidden_size mismatch",
            ),
            ((target, empty), f"{empty} does not contain a DFlash2 checkpoint"),
        ):
            with (
                self.subTest(refusal=refusal),
                self.assertRaisesRegex(models.ModelError, refusal),
            ):
                self.prepare(*arguments)
        # A projector is a GGUF file, and a refusal of one names it; one that
        # is no GGUF refuses the vision alone.
        absent, junk = self.root / "absent.gguf", self.root / "junk.gguf"
        junk.write_bytes(b"not a GGUF")
        for mmproj, refusal, kind in (
            (absent, f"mmproj {absent} is not a file", models.ModelError),
            (empty, f"mmproj {empty} is not a file", models.ModelError),
            (
                junk,
                f"{junk}: unsupported GGUF header .*; omit mmproj to serve text only",
                models.VisionError,
            ),
        ):
            with (
                self.subTest(mmproj=mmproj.name),
                self.assertRaisesRegex(kind, f"cannot prepare {target}: {refusal}"),
            ):
                self.prepare(target, draft, mmproj=mmproj)
        # A checkpoint whose index names a shard that is not there.
        mlx = mlx_target(self.root / "mlx", DENSE)
        (mlx / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"lm_head.weight": "model-00002.safetensors"}})
        )
        with self.assertRaisesRegex(
            models.ModelError,
            "checkpoint has missing or unsupported shards: model-00002.safetensors",
        ):
            self.prepare(mlx, draft_dir(self.root / "dense", DENSE), language_only=True)
        # Nothing was published.
        self.assertFalse((self.models / ".resolved").exists())

    def test_edited_source_digest_is_not_republished_as_valid(self):
        target = mlx_target(self.root / "model", DENSE)
        draft = draft_dir(self.root / "draft", DENSE)
        prepared = self.prepare(target, draft, language_only=True)
        original = assembly.verify(prepared, full=True)
        damaged = assembly.verify(prepared)
        damaged["files"]["draft/model.safetensors"]["digest"] = "0" * 64
        (prepared / "model.json").write_bytes(models.json_bytes(damaged))
        repaired = self.prepare(target, draft, language_only=True)
        self.assertEqual(assembly.verify(repaired, full=True), original)
        self.assertEqual(repaired, prepared)

    def test_corrupt_template_report_is_replaced_by_the_repeated_probe(self):
        target = mlx_target(self.root / "model", DENSE)
        draft = draft_dir(self.root / "draft", DENSE)
        expected = {"thinks": True, "efforts": ["high"], "default": "high"}
        with mock.patch.object(upstream, "_reasoning", return_value=expected) as probe:
            prepared = self.prepare(target, draft, language_only=True)
            damaged = assembly.verify(prepared)
            damaged["reasoning"] = {"thinks": False, "efforts": [], "default": None}
            (prepared / "model.json").write_bytes(models.json_bytes(damaged))
            self.assertEqual(self.prepare(target, draft, language_only=True), prepared)
            self.assertEqual(assembly.verify(prepared)["reasoning"], expected)
            self.assertEqual(self.prepare(target, draft, language_only=True), prepared)
            self.assertEqual(probe.call_count, 2)

    def test_unencodable_record_and_unreadable_probe_hint_are_repaired(self):
        target = mlx_target(self.root / "model", DENSE)
        draft = draft_dir(self.root / "draft", DENSE)
        link = models.local_selection_link(self.models, target, draft, None, True)
        expected = {"thinks": True, "efforts": ["high"], "default": "high"}

        def prepare():
            return self.prepare(target, draft, language_only=True)

        with mock.patch.object(upstream, "_reasoning", return_value=expected) as probe:
            prepared = prepare()
            hint = link.with_suffix(".probes")
            # A damaged hint may cost one probe. It cannot block a start.
            hint.write_text('{"x":' + "[" * 2048 + "]" * 2048 + "}")
            self.assertEqual(prepare(), prepared)
            self.assertEqual(prepare(), prepared)
            self.assertEqual(probe.call_count, 2)
            damaged = assembly.verify(prepared)
            damaged["reasoning"]["default"] = "\udfff"
            (prepared / "model.json").write_text(json.dumps(damaged))
            self.assertEqual(prepare(), prepared)
            self.assertEqual(assembly.verify(prepared)["reasoning"], expected)
            self.assertEqual(prepare(), prepared)
            self.assertEqual(probe.call_count, 3)

    def test_unchanged_local_files_reuse_a_successful_template_probe(self):
        target = mlx_target(self.root / "model", DENSE)
        draft = draft_dir(self.root / "draft", DENSE)
        link = models.local_selection_link(self.models, target, draft, None, True)
        first = {"thinks": True, "efforts": ["high"], "default": "high"}
        second = {"thinks": False, "efforts": [], "default": None}

        def prepare():
            return self.prepare(target, draft, language_only=True)

        with mock.patch.object(
            upstream, "_reasoning", side_effect=[None, first, first, second]
        ) as probe:
            # An unavailable probe is retried on identical inputs.
            self.assertIsNone(assembly.verify(prepare())["reasoning"])
            prepared = prepare()
            self.assertEqual(assembly.verify(prepared)["reasoning"], first)
            self.assertEqual(prepare(), prepared)
            self.assertEqual(probe.call_count, 2)

            # A selection predating its record asks again, once.
            os.utime(link, ns=(0, 0), follow_symlinks=False)
            self.assertEqual(prepare(), prepared)
            self.assertEqual(prepare(), prepared)
            self.assertEqual(probe.call_count, 3)

            # A new tokenizer file changes the record. The next preparation
            # still checks every source, even with a successful probe.
            (target / "chat_template.jinja").write_text("new template")
            changed = prepare()
            self.assertNotEqual(changed, prepared)
            self.assertEqual(assembly.verify(changed, full=True)["reasoning"], second)
            (target / "tokenizer_config.json").unlink()
            with self.assertRaisesRegex(models.ModelError, "tokenizer_config.json"):
                prepare()
            self.assertEqual(probe.call_count, 4)

    def test_preparing_again_reads_no_content_until_a_file_changes(self):
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        prepared = self.prepare(target, draft)
        hashed = []
        hash_file = models.hash_file

        def counted(path, digest):
            hashed.append(Path(path).resolve())
            return hash_file(path, digest)

        sources = {target, draft / "config.json", draft / "model.safetensors"}
        with mock.patch.object(models, "hash_file", counted):
            with mock.patch.object(hub, "release") as release:
                self.assertEqual(self.prepare(target, draft), prepared)
                release.assert_not_called()
            self.assertFalse(sources & set(hashed))
            # A new draft is prepared anew, and only its files are read; the
            # directory it replaces stays while a server holds it.
            _, server = assembly.hold(prepared)
            (draft / "model.safetensors").write_bytes(b"retrained")
            hashed.clear()
            again = self.prepare(target, draft)
        self.assertNotEqual(again, prepared)
        self.assertEqual(sources & set(hashed), {draft / "model.safetensors"})
        assembly.verify(again, full=True)
        self.assertTrue(prepared.exists())
        # Released, it goes with the next preparation, and a server started on
        # it is refused.
        server.close()
        self.assertEqual(self.prepare(target, draft), again)
        self.assertFalse(prepared.exists())
        with self.assertRaisesRegex(
            models.ModelError, f"{prepared} names no model Splash prepared"
        ):
            assembly.hold(prepared)

    def test_repair_waits_for_a_server_to_release_the_damaged_assembly(self):
        target = mlx_target(self.root / "model", DENSE)
        draft = draft_dir(self.root / "draft", DENSE)
        report = {"thinks": True, "efforts": ["high"], "default": "high"}
        with mock.patch.object(upstream, "_reasoning", return_value=report):
            prepared = self.prepare(target, draft, language_only=True)
            _, server = assembly.hold(prepared)
            with server:
                damaged = assembly.verify(prepared)
                damaged["reasoning"] = {"thinks": False, "efforts": [], "default": None}
                (prepared / "model.json").write_bytes(models.json_bytes(damaged))
                with self.assertRaisesRegex(models.ModelError, "while in use"):
                    self.prepare(target, draft, language_only=True)
                self.assertTrue(assembly.is_held(prepared))
            self.assertEqual(self.prepare(target, draft, language_only=True), prepared)
            self.assertEqual(assembly.verify(prepared)["reasoning"], report)

    def test_local_option_probes_track_their_own_dependencies(self):
        target = mlx_target(self.root / "model", DENSE)
        draft = draft_dir(self.root / "draft", DENSE)
        engine = self.root / "engine"
        engine.write_bytes(b"one")
        # Both checkouts exist before any preparation. A publication time
        # alone would let the two different probes share the first result.
        other = self.root / "other"
        for name in upstream._PROBE_FILES:
            path = other / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((upstream.ROOT / name).read_bytes())
        (other / "server/chat_templates.py").write_text("# different rules")
        first = {"thinks": True, "efforts": ["high"], "default": "high"}
        second = {"thinks": False, "efforts": [], "default": None}

        def prepare():
            return assembly.verify(self.prepare(target, draft, language_only=True))

        with (
            mock.patch.object(upstream, "BINARY", engine),
            mock.patch.object(
                upstream, "_weights_auto_changes", side_effect=[None, False, True]
            ) as weights,
            mock.patch.object(
                upstream, "_reasoning", side_effect=[first, second, first]
            ) as probe,
        ):
            # Retry an unavailable answer, then reuse a successful False.
            self.assertIsNone(prepare()["quantizable_weights"])
            self.assertIs(prepare()["quantizable_weights"], False)
            self.assertEqual(prepare()["reasoning"], first)
            self.assertEqual((weights.call_count, probe.call_count), (2, 1))
            engine.write_bytes(b"updated engine")
            self.assertIs(prepare()["quantizable_weights"], True)
            self.assertEqual((weights.call_count, probe.call_count), (3, 1))
            with mock.patch.object(upstream, "ROOT", other):
                self.assertEqual(prepare()["reasoning"], second)
                self.assertEqual(prepare()["reasoning"], second)
                with mock.patch("importlib.metadata.version", return_value="changed"):
                    self.assertEqual(prepare()["reasoning"], first)
                    self.assertEqual(prepare()["reasoning"], first)
            self.assertEqual((weights.call_count, probe.call_count), (3, 3))

    def test_missing_package_version_only_disables_template_reuse(self):
        engine = self.root / "engine"
        engine.write_bytes(b"engine")
        with (
            mock.patch.object(upstream, "BINARY", engine),
            mock.patch("importlib.metadata.version", return_value=None) as version,
        ):
            self.assertEqual(set(upstream._local_probe_keys()), {"quantizable_weights"})
            version.side_effect = KeyError("Version")
            self.assertEqual(set(upstream._local_probe_keys()), {"quantizable_weights"})

    def test_probe_keys_require_regular_files(self):
        # The requirements file is only read to identify the probes.
        # As with a broken hint, a pipe or device cannot block publication.
        for name in upstream._PROBE_FILES:
            path = self.root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            if name == "install/requirements.txt":
                path.symlink_to(os.devnull)
            else:
                path.touch()
        with (
            mock.patch.object(upstream, "ROOT", self.root),
            mock.patch("importlib.metadata.version", return_value="1"),
        ):
            self.assertEqual(upstream._local_probe_keys(), {})

    def test_records_probes_and_digests_reject_special_files_on_open(self):
        # A device exercises the same check as a pipe without risking a
        # blocked test if the nonblocking open is accidentally removed.
        prepared = self.models / ".resolved" / "replacement"
        prepared.mkdir(parents=True)
        source = prepared / "model.json"
        source.symlink_to(os.devnull)
        with mock.patch.object(os, "open", wraps=os.open) as opened:
            with self.assertRaisesRegex(models.ModelError, "regular file"):
                models.read_json(source)
            with self.assertRaisesRegex(OSError, "regular file"):
                models.sha256(source)
            self.assertFalse(assembly.is_held(prepared))
            with self.assertRaisesRegex(models.ModelError, "regular file"):
                assembly.hold(prepared)
            self.assertEqual(opened.call_count, 4)
            for call in opened.call_args_list:
                self.assertTrue(call.args[1] & os.O_NONBLOCK)

    @contextlib.contextmanager
    def shard_cache_hint(self):
        with (
            mock.patch("sys.platform", "darwin"),
            mock.patch.object(fcntl, "F_NOCACHE", 1, create=True),
            mock.patch.object(fcntl, "fcntl") as hint,
        ):
            yield hint

    def test_read_ahead_only_for_large_local_safetensors_without_a_digest(self):
        shard = self.root / "large.safetensors"
        small = self.root / "small.safetensors"
        gguf = self.root / "large.gguf"
        cached = self.root / "cached.safetensors"
        blob = self.root / "blobs" / ("a" * 64)
        blob.parent.mkdir()
        blob.write_bytes(b"already identified")
        cached.symlink_to(blob)
        shard.write_bytes(b"a" * (4 << 20) + b"b" * (4 << 20) + b"tail")
        small.write_bytes(b"small")
        gguf.write_bytes(b"gguf")
        # Give the scheduler large sizes while keeping the fixtures small.
        size = 512 << 20
        sizes = {shard: size, small: size - 1, gguf: size, cached: size}
        expected = {path: assembly.file_record(path) for path in sizes}
        with (
            mock.patch.dict(os.environ),
            mock.patch("server.chat_templates.reasoning_dependencies"),
            self.shard_cache_hint() as hint,
        ):
            self.assertEqual(upstream._parallel_file_records(sizes, None), expected)
            hint.assert_not_called()
            actual = upstream._parallel_file_records(sizes, DENSE.name)
            self.assertEqual(actual, expected)
            previous = {"files": {p.name: entry for p, entry in actual.items()}}
            self.assertEqual(
                upstream._file_records(previous, sizes, preload_family=DENSE.name),
                expected,
            )
            hint.assert_called_once()

    def test_unavailable_read_ahead_hashes_the_whole_shard(self):
        from threading import Event

        shard = self.root / "target.safetensors"
        shard.write_bytes(b"all bytes")
        expected = assembly.file_record(shard)

        def record():
            return assembly.file_record(shard, cancelled=Event(), read_ahead=True)

        with self.shard_cache_hint() as hint:
            with mock.patch.object(assembly, "fcntl", object()):
                self.assertEqual(record(), expected)
            with mock.patch("mmap.mmap", side_effect=MemoryError):
                self.assertEqual(record(), expected)
            with mock.patch("threading.Thread.start", side_effect=RuntimeError):
                self.assertEqual(record(), expected)
            hint.assert_not_called()
            hint.side_effect = OSError("cache hint unsupported")
            self.assertEqual(record(), expected)
            hint.assert_called_once()
            shard.unlink()
            shard.symlink_to(os.devnull)
            with self.assertRaisesRegex(OSError, "regular file"):
                record()

    def test_read_ahead_short_reads_eof_and_errors(self):
        from threading import Event

        shard = self.root / "target.safetensors"
        shard.write_bytes(b"abcdefgh")
        expected = assembly.file_record(shard)
        chunks = iter((b"abc", b"defg", b"h", b""))

        def read(buffer):
            chunk = next(chunks)
            buffer[: len(chunk)] = chunk
            return len(chunk)

        cancelled = Event()

        def record():
            return assembly.file_record(shard, cancelled=cancelled, read_ahead=True)

        def cancel(buffer):
            cancelled.set()
            return 1

        with (
            self.shard_cache_hint(),
            mock.patch.object(models, "open_regular_file") as opened,
        ):
            stream = opened.return_value.__enter__.return_value
            stream.readinto.side_effect = read
            self.assertEqual(record(), expected)
            for error in (OSError("read failed"), RuntimeError("read failed")):
                stream.readinto.side_effect = [1, error]
                with self.assertRaises(type(error)) as raised:
                    record()
                self.assertIs(raised.exception, error)
            stream.readinto.side_effect = [1, None]
            with self.assertRaises(BlockingIOError):
                record()
            stream.readinto.side_effect = cancel
            stream.readinto.reset_mock()
            with self.assertRaisesRegex(InterruptedError, "cancelled"):
                record()
            stream.readinto.assert_called_once()

    def test_only_new_local_shards_overlap_imports_with_digests(self):
        from threading import Event, current_thread

        target = mlx_target(self.root / "model", DENSE)
        draft = draft_dir(self.root / "draft", DENSE)
        for directory in (target, draft):
            with (directory / "model.safetensors").open("ab") as stream:
                stream.truncate(8 * 1024 * 1024)
        expected = {"thinks": True, "efforts": ["high"], "default": "high"}
        hashing, imported = Event(), Event()
        overlap = []
        read = assembly.file_record

        def digest(path, *args, **kwargs):
            if kwargs.get("cancelled") is not None:
                hashing.set()
                self.assertTrue(imported.wait(5))
            return read(path, *args, **kwargs)

        def preload():
            overlap.append((current_thread(), hashing.wait(5)))
            imported.set()
            # A speculative failure cannot decide the real probe's result.
            raise ImportError("retry during publication")

        with (
            mock.patch.dict(os.environ),
            mock.patch.object(assembly, "file_record", digest),
            mock.patch("server.chat_templates.reasoning_dependencies", preload),
            mock.patch.object(upstream, "_reasoning", return_value=expected) as probe,
        ):
            prepared = self.prepare(target, draft, language_only=True)
            self.assertEqual(self.prepare(target, draft, language_only=True), prepared)
            record = assembly.verify(prepared, full=True)
            self.assertEqual(record["reasoning"], expected)
        self.assertEqual(overlap, [(current_thread(), True)])
        self.assertEqual(probe.call_count, 1)

    def test_interrupted_preload_cancels_the_shard_readers(self):
        from threading import Event

        paths = [self.root / "first", self.root / "other"]
        for path in paths:
            with path.open("wb") as stream:
                stream.truncate(8 * 1024 * 1024)
        started, aborted = Event(), Event()

        def digest(path, *, cancelled):
            started.set()
            if cancelled.wait(5):
                aborted.set()

        def stop():
            started.wait(5)
            raise models.Stopped(2)

        with (
            mock.patch.dict(os.environ),
            mock.patch.object(assembly, "file_record", digest),
            mock.patch("server.chat_templates.reasoning_dependencies", stop),
            self.assertRaises(models.Stopped),
        ):
            upstream._file_records(None, paths, preload_family=DENSE.name)
        self.assertTrue(aborted.is_set())

    def test_independent_shards_are_recorded_by_path_and_rechecked(self):
        paths = []
        for index in range(3):
            path = self.root / f"large-{index}"
            with path.open("wb") as stream:
                stream.write(bytes([index]))
                stream.truncate((9 + index) * 1024 * 1024)
            paths.append(path)
        expected = {p: assembly.file_record(p) for p in paths}
        records = upstream._file_records(None, iter(paths))
        self.assertEqual(records, expected)
        previous = {"files": {p.name: entry for p, entry in records.items()}}
        changed = paths[1]
        changed.write_bytes(b"updated")
        expected[changed] = assembly.file_record(changed)
        with mock.patch.object(models, "sha256", wraps=models.sha256) as digest:
            self.assertEqual(upstream._file_records(previous, paths), expected)
            digest.assert_called_once_with(changed)

    def test_replacing_two_large_shards_only_queues_the_changed_files(self):
        from threading import Barrier

        paths = [self.root / f"shard-{i}" for i in range(3)]
        for path in paths:
            with path.open("wb") as stream:
                stream.truncate(8 * 1024 * 1024)
        old = {"files": {p.name: assembly.file_record(p) for p in paths}}
        for path in paths[1:]:
            with path.open("ab") as stream:
                stream.write(b"changed")
        expected = {path: assembly.file_record(path) for path in paths}
        pair = Barrier(2)
        read = assembly.file_record

        def together(path, *args, **kwargs):
            self.assertIn(path, paths[1:])
            pair.wait(timeout=5)
            return read(path, *args, **kwargs)

        with mock.patch.object(assembly, "file_record", together):
            self.assertEqual(upstream._file_records(old, iter(paths)), expected)
            current = {"files": {p.name: entry for p, entry in expected.items()}}
            self.assertEqual(upstream._file_records(current, paths), expected)

    def test_digest_worker_shortage_retries_after_joining_active_readers(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        paths = [self.root / "first", self.root / "second"]
        for path in paths:
            with path.open("wb") as stream:
                stream.truncate(8 * 1024 * 1024)
        expected = {path: assembly.file_record(path) for path in paths}
        submit = ThreadPoolExecutor.submit
        record = assembly.file_record
        started, stopped = Event(), Event()

        def limited(pool, function, path, **kwargs):
            if path == paths[1]:
                self.assertTrue(started.wait(5))
                raise RuntimeError("can't start new thread")
            return submit(pool, function, path, **kwargs)

        def read(path, *, cancelled=None):
            if cancelled is not None:
                started.set()
                self.assertTrue(cancelled.wait(5))
                stopped.set()
                raise InterruptedError("cancelled")
            self.assertTrue(stopped.is_set())
            return record(path)

        with (
            mock.patch.object(ThreadPoolExecutor, "submit", limited),
            mock.patch.object(assembly, "file_record", read),
        ):
            self.assertEqual(upstream._file_records(None, paths), expected)

    def test_digest_read_failure_is_not_retried_as_a_worker_shortage(self):
        self.check_reader_cancellation(1, models.ModelError("read failed"))

    def test_parallel_digest_interrupt_stops_active_readers(self):
        self.check_reader_cancellation(0, models.Stopped(2))

    def test_later_shard_failure_cancels_the_longest_digest(self):
        self.check_reader_cancellation(1, OSError("smaller shard failed"))

    def check_reader_cancellation(self, failed, error):
        from threading import Event

        paths = [self.root / "first", self.root / "other"]
        for index, path in enumerate(paths):
            with path.open("wb") as stream:
                stream.truncate((10 - index) * 1024 * 1024)
        started, aborted = Event(), Event()
        file_record = assembly.file_record

        def read(path, *args, **kwargs):
            if path == paths[failed]:
                self.assertTrue(started.wait(5))
                raise error
            started.set()
            # The main thread must signal the other reader before joining it.
            self.assertTrue(kwargs["cancelled"].wait(5))
            with self.assertRaises(InterruptedError):
                file_record(path, *args, **kwargs)
            aborted.set()

        with (
            mock.patch.object(assembly, "file_record", read),
            self.assertRaises(type(error)) as raised,
        ):
            upstream._file_records(None, paths)
        self.assertIs(raised.exception, error)
        self.assertTrue(aborted.is_set())

    def test_a_files_digest_is_read_before_the_installation_lock(self):
        # A file's first digest is read before the installation lock, which
        # installations and starting servers wait for; its record is taken
        # again under the lock, where a file written since is read again.
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        weights = draft / "model.safetensors"
        reads = []
        hash_file = models.hash_file

        def read(path, digest):
            with (self.models / ".install.lock").open("a+b") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    reads.append((path, "locked"))
                else:
                    reads.append((path, "free"))
            value = hash_file(path, digest)
            if path == weights and (weights, "locked") not in reads:
                weights.write_bytes(b"written while it was read")
            return value

        with mock.patch.object(models, "hash_file", read):
            prepared = self.prepare(target, draft)
        for path, expected in (
            (target, ["free"]),
            (draft / "config.json", ["free"]),
            (weights, ["free", "locked"]),
        ):
            self.assertEqual([lock for read, lock in reads if read == path], expected)
        assembly.verify(prepared, full=True)

    def test_local_files_assemble_as_their_hub_installation_does(self):
        # The same files installed from a FakeHub and prepared from the Hub
        # cache the installation left are linked and recorded alike.
        def build(root):
            self.gguf(root / "model-Q4_K_M.gguf")
            self.projector(root / "mmproj-F32.gguf")

        fake = FakeHub(self, self.cache)
        fake.publish(GGUF_REPO, "a" * 40, build)
        fake.publish(MOE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, MOE))
        chosen = selection(self.root, GGUF_REPO + ":Q4_K_M", language_only=False)
        with contextlib.redirect_stdout(io.StringIO()):
            upstream.prepare(chosen)
        installed = assembly.verify(chosen.link)
        snapshot = fake.snapshot(GGUF_REPO, "a" * 40)
        requests, downloads = list(fake.requests), list(fake.downloads)

        def prepare():
            return self.prepare(
                snapshot / "model-Q4_K_M.gguf", mmproj=snapshot / "mmproj-F32.gguf"
            )

        # The installation recorded the commit of its draft's default branch,
        # as a download of the branch does: the family's draft is that one.
        prepared = assembly.verify(prepare())
        self.assertEqual((fake.requests, fake.downloads), (requests, downloads))
        for key in ("family", "target_format", "vision_format", "metadata", "files"):
            self.assertEqual(prepared[key], installed[key], key)
        self.assertEqual(prepared["sources"]["draft"], installed["sources"]["draft"])


if __name__ == "__main__":
    unittest.main()
