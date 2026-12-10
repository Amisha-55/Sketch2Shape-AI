"""Offline input-mode tests; images are fixtures, not reconstruction evidence."""
import ast
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from sketch2shape.errors import InputError
from sketch2shape.preprocessing import prepare_sketch
from sketch2shape.triposr_inputs import prepare_input, save_prepared_input


def encode(image, format="PNG"):
    stream = BytesIO()
    image.save(stream, format=format)
    return stream.getvalue()


class InputModeTests(unittest.TestCase):
    def test_default_sketch_is_byte_identical_to_existing_preparation(self):
        image = Image.new("RGB", (128, 96), "white")
        ImageDraw.Draw(image).line((20, 20, 100, 75), fill="black", width=3)
        data = encode(image)
        expected = prepare_sketch(data)
        actual = prepare_input(data)
        self.assertEqual(actual.png, expected.png)
        self.assertEqual(actual.edges_png, expected.edges_png)
        self.assertEqual(actual.prepared_sha256, expected.prepared_sha256)
        self.assertEqual(actual.details["crop_box"], expected.crop_box)
        self.assertEqual(actual.details["inverted"], expected.inverted)
        self.assertIsNone(actual.mask_png)

    def test_photo_alpha_preserves_rgb_and_centers_foreground_on_gray(self):
        image = Image.new("RGBA", (160, 120), (255, 255, 255, 0))
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 20, 49, 99), fill=(220, 40, 80, 255))
        draw.rectangle((25, 30, 34, 89), fill=(20, 180, 220, 255))
        with patch("sketch2shape.triposr_inputs.prepare_sketch", side_effect=AssertionError("sketch called")), \
             patch.object(cv2, "Canny", side_effect=AssertionError("Canny called")), \
             patch.object(cv2, "threshold", side_effect=AssertionError("threshold called")), \
             patch.object(cv2, "grabCut", side_effect=AssertionError("alpha does not need GrabCut")):
            result = prepare_input(encode(image), "photo")
        output = np.array(Image.open(BytesIO(result.png)))
        self.assertEqual(output.shape, (512, 512, 3))
        np.testing.assert_array_equal(output[0, 0], [127, 127, 127])
        self.assertTrue(np.any(np.all(output == [220, 40, 80], axis=-1)))
        self.assertTrue(np.any(np.all(output == [20, 180, 220], axis=-1)))
        foreground = np.any(np.abs(output.astype(int) - 127) > 30, axis=-1)
        y, x = np.where(foreground)
        self.assertAlmostEqual((x.min() + x.max()) / 2, 255.5, delta=2)
        self.assertAlmostEqual((y.min() + y.max()) / 2, 255.5, delta=2)
        self.assertAlmostEqual((y.max() - y.min() + 1) / 512, 0.85, delta=0.03)
        self.assertEqual(result.details["crop_box"], (10, 20, 50, 100))
        self.assertEqual(result.details["method"], "provided_alpha")
        self.assertIsNone(result.edges_png)

    def test_opaque_photo_uses_real_grabcut_and_retains_colors(self):
        image = Image.new("RGB", (160, 160), (245, 245, 245))
        draw = ImageDraw.Draw(image)
        draw.rectangle((45, 25, 110, 130), fill=(180, 40, 20))
        draw.rectangle((65, 45, 90, 110), fill=(20, 140, 200))
        result = prepare_input(encode(image, "JPEG"), "photo")
        output = np.asarray(Image.open(BytesIO(result.png)))
        self.assertGreater(np.max(np.ptp(output.astype(int), axis=-1)), 100)
        self.assertEqual(result.details["method"], "opencv_grabcut_rectangle")
        self.assertIsNotNone(result.mask_png)
        self.assertIn("GrabCut", result.details["warnings"][0])
        self.assertEqual(result.png, prepare_input(encode(image, "JPEG"), "photo").png)

    def test_partial_alpha_uses_upstream_midgray_composite(self):
        image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        ImageDraw.Draw(image).rectangle((10, 10, 53, 53), fill=(200, 60, 20, 128))
        result = prepare_input(encode(image), "photo")
        pixel = np.array(Image.open(BytesIO(result.png)))[256, 256]
        expected = (np.array([200, 60, 20]) * (128 / 255) + 127.5 * (127 / 255)).astype(np.uint8)
        np.testing.assert_array_equal(pixel, expected)

    def test_photo_invalid_empty_and_unknown_mode_fail(self):
        for data in (b"bad", encode(Image.new("RGBA", (64, 64), (0, 0, 0, 0)))):
            with self.assertRaises(InputError):
                prepare_input(data, "photo")
        with self.assertRaises(InputError):
            prepare_input(b"", "other")
        def empty_mask(image, mask, *args):
            mask[:] = cv2.GC_BGD
        with patch.object(cv2, "grabCut", side_effect=empty_mask):
            with self.assertRaisesRegex(InputError, "no foreground"):
                prepare_input(encode(Image.new("RGB", (64, 64), "white")), "photo")

    def test_grabcut_failure_is_actionable(self):
        with patch.object(cv2, "grabCut", side_effect=cv2.error("test failure")):
            with self.assertRaisesRegex(InputError, "alpha PNG"):
                prepare_input(encode(Image.new("RGB", (64, 64), "white")), "photo")

    def test_saved_model_input_and_original_rgb_match_preparation(self):
        image = Image.new("RGBA", (80, 64), (0, 0, 0, 0))
        ImageDraw.Draw(image).rectangle((10, 8, 60, 55), fill=(30, 100, 210, 255))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = save_prepared_input(encode(image), "photo", output)
            self.assertEqual((output/"prepared.png").read_bytes(), result.png)
            original = Image.open(output/"original.png")
            self.assertEqual(original.mode, "RGB")
            self.assertEqual(original.size, image.size)
            self.assertEqual(original.getpixel((20, 20)), (30, 100, 210))
            self.assertFalse((output/"edges.png").exists())
            self.assertTrue((output/"foreground-mask.png").is_file())
            json.dumps(result.details)

    def test_photo_working_resolution_is_bounded(self):
        image = Image.new("RGBA", (1600, 1200), (0, 0, 0, 0))
        ImageDraw.Draw(image).rectangle((200, 200, 1000, 900), fill=(30, 100, 210, 255))
        result = prepare_input(encode(image), "photo")
        self.assertEqual(result.details["working_size"], [1024, 768])
        self.assertEqual(Image.open(BytesIO(result.original_png)).size, (1600, 1200))


class InputModeWiringTests(unittest.TestCase):
    def test_runner_cli_choices_default_and_manifest_wiring(self):
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root/"kaggle/triposr_run.py").read_text())
        main = tree.body[-1]
        parser_code = [node for node in main.body if
                       (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "ArgumentParser")
                       or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                           and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "add_argument")]
        import argparse
        namespace = {"argparse": argparse, "Path": Path, "__doc__": "test"}
        exec(compile(ast.Module(body=parser_code, type_ignores=[]), "parser", "exec"), namespace)
        parser = namespace["parser"]
        self.assertEqual(parser.parse_args([]).input_mode, "sketch")
        self.assertEqual(parser.parse_args(["--input-mode", "photo"]).input_mode, "photo")
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        self.assertTrue(any(n.func.id == "generate" and ast.unparse(n.args[-1]) == "args.input_mode" for n in calls))
        self.assertTrue(any(n.func.id == "save_prepared_input" and ast.unparse(n.args[1]) == "input_mode" for n in calls))
        source = ast.unparse(tree)
        self.assertIn("'input_mode': input_mode", source)
        self.assertIn("manifest['preprocessing'] = prepared.details", source)

    def test_notebook_embeds_current_runner_and_photo_helper(self):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root/"notebooks/kaggle_triposr_reconstruction.ipynb").read_text())
        tree = ast.parse("".join(notebook["cells"][1]["source"]))
        bundle = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "BUNDLE" for t in n.targets))
        self.assertEqual(bundle["triposr_run.py"], (root/"kaggle/triposr_run.py").read_text())
        self.assertEqual(bundle["sketch2shape/triposr_inputs.py"], (root/"sketch2shape/triposr_inputs.py").read_text())
        inference = "".join(notebook["cells"][7]["source"])
        self.assertIn('INPUT_MODE = "sketch"', inference)
        self.assertIn('"--input-mode", INPUT_MODE', inference)


if __name__ == "__main__":
    unittest.main()
