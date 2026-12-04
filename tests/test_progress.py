from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image


PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

if "folder_paths" not in sys.modules:
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_folder_paths = lambda _name: []
    sys.modules["folder_paths"] = folder_paths

import nodes


class SyntheticInterrupt(BaseException):
    pass


class RecordingProgressBar:
    instances = []

    def __init__(self, total, node_id=None):
        self.total = total
        self.node_id = node_id
        self.updates = []
        self.__class__.instances.append(self)

    def update_absolute(self, value, total=None):
        self.updates.append((value, self.total if total is None else total))


class FakePipeline:
    def __init__(self, chunks, *, fail=False, tile_size=8, on_call=None):
        self.chunks = chunks
        self.fail = fail
        self.on_call = on_call
        self.call_kwargs = None
        self.config = types.SimpleNamespace(tile_size=tile_size)
        self.transformer = types.SimpleNamespace(config=types.SimpleNamespace(baked_latent_size=None))
        self.upscale_factors = (1, 2, 4)
        self._execution_device = torch.device("cpu")

    def _tile_predictions(self, chunks, prepare, timestep, device, timestep_index, secondary_pipeline):
        for chunk in chunks:
            prepare(chunk)
            if self.fail:
                raise RuntimeError("synthetic tile failure")
            yield chunk, chunk

    def __call__(self, image, *, upscale_factor, **kwargs):
        if self.on_call is not None:
            self.on_call()
        self.call_kwargs = {"upscale_factor": upscale_factor, **kwargs}
        chunks = iter([[chunk] for chunk in self.chunks])
        list(self._tile_predictions(chunks, lambda chunk: chunk, 0.5, self._execution_device, None, None))
        return types.SimpleNamespace(
            images=[image.resize((image.width * upscale_factor, image.height * upscale_factor))]
        )

    def to(self, device):
        self._execution_device = torch.device(device)
        return self

    def set_progress_bar_config(self, **_kwargs):
        pass


class TileProgressTests(unittest.TestCase):
    def setUp(self):
        RecordingProgressBar.instances = []
        self.cache_state = (
            nodes._PIPELINE_CACHE,
            nodes._PIPELINE_CACHE_KEY,
            nodes._PIPELINE_CACHE_DEVICE,
        )
        nodes._PIPELINE_CACHE = None
        nodes._PIPELINE_CACHE_KEY = None
        nodes._PIPELINE_CACHE_DEVICE = None

    def tearDown(self):
        (
            nodes._PIPELINE_CACHE,
            nodes._PIPELINE_CACHE_KEY,
            nodes._PIPELINE_CACHE_DEVICE,
        ) = self.cache_state

    def test_tile_text_is_sent_before_each_tile_and_bar_completes(self):
        fake = FakePipeline([(0, 0), (1, 0), (1, 1)])
        bar = RecordingProgressBar(3, node_id="upscale")
        messages = []

        with mock.patch.object(
            nodes, "_send_progress_text", side_effect=lambda node_id, text: messages.append((node_id, text))
        ):
            nodes._run_with_tile_progress(
                fake,
                Image.new("RGB", (4, 4)),
                factor=2,
                creativity=4,
                overlap=0.25,
                tile_size=8,
                scale_label="x2",
                image_index=1,
                image_total=1,
                tile_count=3,
                completed_before=0,
                total_tiles=3,
                progress_bar=bar,
                node_id="upscale",
            )

        self.assertEqual(
            [text for _, text in messages],
            [
                "Image 1/1 | Tile 1/3 | x2 | CPU",
                "Image 1/1 | Tile 2/3 | x2 | CPU",
                "Image 1/1 | Tile 3/3 | x2 | CPU",
            ],
        )
        self.assertEqual(bar.updates, [(1, 3), (2, 3), (3, 3)])
        self.assertNotIn("_tile_predictions", fake.__dict__)

    def test_single_tile_reports_one_of_one(self):
        fake = FakePipeline([(0, 0)])
        bar = RecordingProgressBar(1)
        messages = []

        with mock.patch.object(nodes, "_send_progress_text", side_effect=lambda _node, text: messages.append(text)):
            nodes._run_with_tile_progress(
                fake,
                Image.new("RGB", (4, 4)),
                factor=2,
                creativity=4,
                overlap=0.25,
                tile_size=8,
                scale_label="x2",
                image_index=1,
                image_total=1,
                tile_count=1,
                completed_before=0,
                total_tiles=1,
                progress_bar=bar,
                node_id="upscale",
            )

        self.assertEqual(messages, ["Image 1/1 | Tile 1/1 | x2 | CPU"])
        self.assertEqual(bar.updates, [(1, 1)])

    def test_method_is_restored_after_an_exception(self):
        fake = FakePipeline([(0, 0)], fail=True)

        with self.assertRaisesRegex(RuntimeError, "synthetic tile failure"):
            nodes._run_with_tile_progress(
                fake,
                Image.new("RGB", (4, 4)),
                factor=2,
                creativity=4,
                overlap=0.25,
                tile_size=8,
                scale_label="x2",
                image_index=1,
                image_total=1,
                tile_count=1,
                completed_before=0,
                total_tiles=1,
                progress_bar=None,
                node_id="upscale",
            )

        self.assertNotIn("_tile_predictions", fake.__dict__)

    def test_batch_progress_and_final_message(self):
        fake = FakePipeline([(0, 0)])
        loaded = nodes.LoadedKandinskyImageSR(fake, torch.device("cpu"), "fake", True)
        images = torch.zeros(2, 4, 4, 3)
        messages = []

        with (
            mock.patch.object(nodes, "ProgressBar", RecordingProgressBar),
            mock.patch.object(nodes, "_send_progress_text", side_effect=lambda _node, text: messages.append(text)),
        ):
            result = nodes.KandinskyImageSRUpscaleMPS().upscale(
                loaded, images, "x2", 4, 0.25, unique_id="upscale"
            )

        self.assertEqual(tuple(result[0].shape), (2, 8, 8, 3))
        self.assertEqual(RecordingProgressBar.instances[0].updates, [(0, 2), (1, 2), (2, 2)])
        self.assertIn("Image 1/2 | Tile 1/1 | x2 | CPU", messages)
        self.assertIn("Image 2/2 | Tile 1/1 | x2 | CPU", messages)
        self.assertEqual(messages[-1], "Complete | 2 image(s) | 2 tile(s) | x2 | CPU")

    def test_tile_count_matches_upstream_grid(self):
        fake = FakePipeline([])
        image = torch.zeros(10, 10, 3)
        self.assertEqual(nodes._count_image_tiles(fake, image, 2, 0.25), 9)
        self.assertEqual(nodes._tile_positions(10, 4, 3), [0, 3, 6])
        self.assertEqual(nodes._device_label(torch.device("mps:0")), "MPS")

    def test_cached_loader_reports_completion(self):
        cached = object()
        old_cache = nodes._PIPELINE_CACHE
        old_key = nodes._PIPELINE_CACHE_KEY
        old_device = nodes._PIPELINE_CACHE_DEVICE
        messages = []
        try:
            nodes._PIPELINE_CACHE = cached
            nodes._PIPELINE_CACHE_KEY = (nodes.HF_MODEL_ID, "cpu", None)
            nodes._PIPELINE_CACHE_DEVICE = torch.device("cpu")
            with (
                mock.patch.object(nodes, "ProgressBar", RecordingProgressBar),
                mock.patch.object(nodes, "_send_progress_text", side_effect=lambda _node, text: messages.append(text)),
            ):
                loaded = nodes._load_pipeline(
                    nodes.HF_MODEL_ID, torch.device("cpu"), False, True, node_id="loader"
                )
        finally:
            nodes._PIPELINE_CACHE = old_cache
            nodes._PIPELINE_CACHE_KEY = old_key
            nodes._PIPELINE_CACHE_DEVICE = old_device

        self.assertIs(loaded.pipeline, cached)
        self.assertEqual(messages, ["Using cached pipeline | kandinskylab/Kandinsky-ImageSR-2.0 | CPU"])
        self.assertEqual(RecordingProgressBar.instances[0].updates, [(1, 1)])

    def test_keep_loaded_false_can_reuse_loader_output(self):
        created = []

        def create_pipeline(*_args, **_kwargs):
            pipeline = FakePipeline([(0, 0)])
            created.append(pipeline)
            return pipeline

        image = torch.zeros(1, 4, 4, 3)
        with mock.patch(
            "kandinsky_image_sr.KandinskyImageSRPipeline.from_pretrained",
            side_effect=create_pipeline,
        ):
            loaded = nodes.KandinskyImageSRLoaderMPS().load("fake-model", "cpu", False, False)[0]
            upscaler = nodes.KandinskyImageSRUpscaleMPS()
            first = upscaler.upscale(loaded, image, "x2", 4, 0.25)
            second = upscaler.upscale(loaded, image, "x2", 4, 0.25)

        self.assertEqual(tuple(first[0].shape), (1, 8, 8, 3))
        self.assertEqual(tuple(second[0].shape), (1, 8, 8, 3))
        self.assertEqual(len(created), 2)
        self.assertIsNone(nodes._PIPELINE_CACHE)

    def test_keep_loaded_false_releases_pipeline_after_failure(self):
        def create_pipeline(*_args, **_kwargs):
            return FakePipeline([(0, 0)], fail=True)

        image = torch.zeros(1, 4, 4, 3)
        with mock.patch(
            "kandinsky_image_sr.KandinskyImageSRPipeline.from_pretrained",
            side_effect=create_pipeline,
        ):
            loaded = nodes.KandinskyImageSRLoaderMPS().load("fake-model", "cpu", False, False)[0]
            with self.assertRaisesRegex(RuntimeError, "synthetic tile failure"):
                nodes.KandinskyImageSRUpscaleMPS().upscale(loaded, image, "x2", 4, 0.25)

        self.assertIsNone(nodes._PIPELINE_CACHE)

    def test_release_does_not_evict_a_newer_cached_pipeline(self):
        newer = FakePipeline([(0, 0)])

        def replace_cache():
            nodes._PIPELINE_CACHE = newer
            nodes._PIPELINE_CACHE_KEY = ("newer", "cpu", None)
            nodes._PIPELINE_CACHE_DEVICE = torch.device("cpu")

        def create_pipeline(*_args, **_kwargs):
            return FakePipeline([(0, 0)], on_call=replace_cache)

        image = torch.zeros(1, 4, 4, 3)
        with mock.patch(
            "kandinsky_image_sr.KandinskyImageSRPipeline.from_pretrained",
            side_effect=create_pipeline,
        ):
            loaded = nodes.KandinskyImageSRLoaderMPS().load("older", "cpu", False, False)[0]
            nodes.KandinskyImageSRUpscaleMPS().upscale(loaded, image, "x2", 4, 0.25)

        self.assertIs(nodes._PIPELINE_CACHE, newer)
        self.assertEqual(nodes._PIPELINE_CACHE_KEY, ("newer", "cpu", None))

    def test_model_switch_releases_old_device_before_loading_replacement(self):
        events = []
        cache_at_load = []

        def create_pipeline(model, *_args, **_kwargs):
            events.append(("load", model))
            cache_at_load.append(nodes._PIPELINE_CACHE)
            return FakePipeline([(0, 0)])

        old_device = torch.device("cpu")
        new_device = torch.device("cuda")
        with (
            mock.patch(
                "kandinsky_image_sr.KandinskyImageSRPipeline.from_pretrained",
                side_effect=create_pipeline,
            ),
            mock.patch.object(
                nodes,
                "_empty_device_cache",
                side_effect=lambda device: events.append(("empty", device)),
            ),
        ):
            nodes._load_pipeline("old-model", old_device, False, True)
            second_load_index = len(events)
            nodes._load_pipeline("new-model", new_device, False, True)

        self.assertEqual(cache_at_load, [None, None])
        old_device_cleanup = events.index(("empty", old_device), second_load_index)
        replacement_load = events.index(("load", "new-model"), second_load_index)
        self.assertLess(old_device_cleanup, replacement_load)
        self.assertEqual(nodes._PIPELINE_CACHE_DEVICE, new_device)

    def test_keep_loaded_false_releases_pipeline_after_cancellation(self):
        def create_pipeline(*_args, **_kwargs):
            return FakePipeline([(0, 0)])

        image = torch.zeros(1, 4, 4, 3)
        with (
            mock.patch(
                "kandinsky_image_sr.KandinskyImageSRPipeline.from_pretrained",
                side_effect=create_pipeline,
            ),
            mock.patch.object(nodes, "_throw_if_interrupted", side_effect=SyntheticInterrupt),
        ):
            loaded = nodes.KandinskyImageSRLoaderMPS().load("fake-model", "cpu", False, False)[0]
            with self.assertRaises(SyntheticInterrupt):
                nodes.KandinskyImageSRUpscaleMPS().upscale(loaded, image, "x2", 4, 0.25)

        self.assertIsNone(nodes._PIPELINE_CACHE)

    def test_keep_loaded_true_reuses_cached_pipeline(self):
        created = []

        def create_pipeline(*_args, **_kwargs):
            pipeline = FakePipeline([(0, 0)])
            created.append(pipeline)
            return pipeline

        image = torch.zeros(1, 4, 4, 3)
        with mock.patch(
            "kandinsky_image_sr.KandinskyImageSRPipeline.from_pretrained",
            side_effect=create_pipeline,
        ):
            loaded = nodes.KandinskyImageSRLoaderMPS().load("fake-model", "cpu", False, True)[0]
            upscaler = nodes.KandinskyImageSRUpscaleMPS()
            upscaler.upscale(loaded, image, "x2", 4, 0.25)
            upscaler.upscale(loaded, image, "x2", 4, 0.25)

        self.assertEqual(len(created), 1)
        self.assertIs(nodes._PIPELINE_CACHE, created[0])

    def test_existing_instance_tile_method_is_restored_after_cancellation(self):
        fake = FakePipeline([(0, 0)])
        original = fake._tile_predictions

        def instance_predictions(chunks, prepare, timestep, device, timestep_index, secondary_pipeline):
            return original(chunks, prepare, timestep, device, timestep_index, secondary_pipeline)

        fake._tile_predictions = instance_predictions
        with (
            mock.patch.object(nodes, "_throw_if_interrupted", side_effect=SyntheticInterrupt),
            self.assertRaises(SyntheticInterrupt),
        ):
            nodes._run_with_tile_progress(
                fake,
                Image.new("RGB", (4, 4)),
                factor=2,
                creativity=4,
                overlap=0.25,
                tile_size=8,
                scale_label="x2",
                image_index=1,
                image_total=1,
                tile_count=1,
                completed_before=0,
                total_tiles=1,
                progress_bar=None,
                node_id="upscale",
            )

        self.assertIs(fake.__dict__["_tile_predictions"], instance_predictions)

    def test_tile_counts_match_upstream_across_shapes_and_factors(self):
        from kandinsky_image_sr.tiling import tile_positions as upstream_tile_positions

        fake = FakePipeline([], tile_size=64)
        for factor in (1, 2, 4):
            lq_tile = 64 // factor
            for overlap in (0.0, 0.25, 0.5):
                stride = max(1, int(lq_tile * (1.0 - overlap)))
                for height, width in ((1, 1), (16, 17), (64, 64), (65, 97), (130, 80)):
                    expected = len(upstream_tile_positions(max(height, lq_tile), lq_tile, stride)) * len(
                        upstream_tile_positions(max(width, lq_tile), lq_tile, stride)
                    )
                    image = torch.zeros(height, width, 3)
                    self.assertEqual(nodes._count_image_tiles(fake, image, factor, overlap), expected)

    def test_remote_loader_uses_pinned_model_revision(self):
        captured = {}

        def create_pipeline(model, **kwargs):
            captured["model"] = model
            captured.update(kwargs)
            return FakePipeline([(0, 0)])

        with mock.patch(
            "kandinsky_image_sr.KandinskyImageSRPipeline.from_pretrained",
            side_effect=create_pipeline,
        ):
            nodes.KandinskyImageSRLoaderMPS().load(nodes.HF_MODEL_ID, "cpu", False, True)

        self.assertEqual(captured["model"], nodes.HF_MODEL_ID)
        self.assertEqual(captured.get("revision"), "124c46dec91d01085e2f13cb791bb8ca04ff5722")

    def test_tile_size_is_passed_and_used_for_progress(self):
        fake = FakePipeline([(0, 0)], tile_size=8)
        loaded = nodes.LoadedKandinskyImageSR(fake, torch.device("cpu"), "fake", True)
        image = torch.zeros(1, 32, 32, 3)

        with mock.patch.object(nodes, "ProgressBar", RecordingProgressBar):
            nodes.KandinskyImageSRUpscaleMPS().upscale(
                loaded,
                image,
                "x2",
                4,
                0.25,
                tile_size=64,
            )

        self.assertEqual(fake.call_kwargs["tile_size"], 64)
        self.assertEqual(RecordingProgressBar.instances[0].total, 1)

    def test_invalid_tile_size_is_rejected_before_pipeline_call(self):
        fake = FakePipeline([(0, 0)])
        loaded = nodes.LoadedKandinskyImageSR(fake, torch.device("cpu"), "fake", True)

        with self.assertRaisesRegex(ValueError, "divisible by 2"):
            nodes.KandinskyImageSRUpscaleMPS().upscale(
                loaded,
                torch.zeros(1, 32, 32, 3),
                "x2",
                4,
                0.25,
                tile_size=63,
            )

        self.assertIsNone(fake.call_kwargs)

    def test_tile_size_input_is_a_regular_integer_widget(self):
        tile_size_input = nodes.KandinskyImageSRUpscaleMPS.INPUT_TYPES()["required"]["tile_size"]
        input_type, options = tile_size_input

        self.assertEqual(input_type, "INT")
        self.assertEqual(options["default"], 1024)
        self.assertEqual(options["min"], 32)
        self.assertEqual(options["max"], 4096)
        self.assertEqual(options["step"], 32)

    def test_baked_bundle_rejects_non_native_tile_size(self):
        fake = FakePipeline([(0, 0)])
        fake.transformer.config.baked_latent_size = 128
        loaded = nodes.LoadedKandinskyImageSR(fake, torch.device("cpu"), "fake", True)

        with self.assertRaisesRegex(ValueError, "requires tile_size=1024"):
            nodes.KandinskyImageSRUpscaleMPS().upscale(
                loaded,
                torch.zeros(1, 32, 32, 3),
                "x1",
                4,
                0.25,
                tile_size=256,
            )

        self.assertIsNone(fake.call_kwargs)

    def test_baked_tile_size_validation_releases_temporary_pipeline(self):
        fake = FakePipeline([(0, 0)])
        fake.transformer.config.baked_latent_size = 128
        loaded = nodes.LoadedKandinskyImageSR(None, torch.device("cpu"), "fake", False, False)
        nodes._PIPELINE_CACHE = fake
        nodes._PIPELINE_CACHE_KEY = ("fake", "cpu", None)
        nodes._PIPELINE_CACHE_DEVICE = torch.device("cpu")

        with self.assertRaisesRegex(ValueError, "requires tile_size=1024"):
            nodes.KandinskyImageSRUpscaleMPS().upscale(
                loaded,
                torch.zeros(1, 32, 32, 3),
                "x1",
                4,
                0.25,
                tile_size=256,
            )

        self.assertIsNone(nodes._PIPELINE_CACHE)


if __name__ == "__main__":
    unittest.main()
