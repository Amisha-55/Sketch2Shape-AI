"""Offline explicit-mask tests. No real chair or GPU/model inference."""
from io import BytesIO
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from sketch2shape.errors import InputError
from sketch2shape.triposr_inputs import prepare_input, save_prepared_input


def png(image):
    stream = BytesIO(); image.save(stream, format="PNG"); return stream.getvalue()


def fixture():
    image = Image.new("RGB", (128, 128), (250, 250, 250))
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 20, 97, 60), fill=(255, 255, 255))
    draw.rectangle((30, 61, 38, 108), fill=(180, 70, 30))
    draw.rectangle((89, 61, 97, 108), fill=(180, 70, 30))
    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)
    for box in [(30, 20, 97, 60), (30, 61, 38, 108), (89, 61, 97, 108)]:
        draw.rectangle(box, fill=255)
    return png(image), png(mask)


class PhotoMaskTests(unittest.TestCase):
    def test_explicit_mask_preserves_white_foreground_and_removes_floor(self):
        data, mask = fixture()
        with patch.object(cv2, "grabCut", side_effect=AssertionError("GrabCut must be bypassed")):
            result = prepare_input(data, "photo", foreground_mask_data=mask)
        actual = np.array(Image.open(BytesIO(result.mask_png)))
        self.assertEqual(actual[40, 50], 255)  # white seat is still foreground
        self.assertEqual(actual[80, 60], 0)    # open gap stays open
        self.assertEqual(actual[115, 60], 0)   # floor removed
        self.assertEqual(actual[90, 34], 255)  # thin support retained
        output = np.array(Image.open(BytesIO(result.png)))
        self.assertTrue(np.any(np.all(output == [255, 255, 255], axis=-1)))
        self.assertEqual(result.details["method"], "provided_binary_mask")
        self.assertEqual(result.details["mask_input_sha256"], hashlib.sha256(mask).hexdigest())
        self.assertEqual(result.details["mask_source_size"], [128, 128])
        self.assertIsNone(result.edges_png)

    def test_mask_does_not_restore_transparent_pixels(self):
        data, mask = fixture()
        source = Image.open(BytesIO(data)).convert("RGBA")
        source.putalpha(Image.new("L", source.size, 0))
        with self.assertRaisesRegex(InputError, "no foreground"):
            prepare_input(png(source), "photo", foreground_mask_data=mask)

    def test_invalid_masks_are_rejected_without_automatic_fallback(self):
        data, mask = fixture()
        invalid = [Image.new("L", (64, 64), 0), Image.new("L", (128, 128), 255),
                   Image.new("L", (128, 128), 0), Image.new("L", (128, 128), 128),
                   Image.new("RGB", (128, 128), (255, 0, 0)),
                   Image.new("RGBA", (128, 128), (255, 255, 255, 0))]
        with patch.object(cv2, "grabCut", side_effect=AssertionError("fallback forbidden")):
            for image in invalid:
                with self.subTest(mode=image.mode, size=image.size), self.assertRaises(InputError):
                    prepare_input(data, "photo", foreground_mask_data=png(image))
            with self.assertRaises(InputError):
                prepare_input(data, "photo", foreground_mask_data=b"corrupt")

    def test_mask_in_sketch_mode_is_rejected(self):
        data, mask = fixture()
        with self.assertRaisesRegex(InputError, "only in photo"):
            prepare_input(data, foreground_mask_data=mask)

    def test_valid_wrong_dimensions_are_rejected(self):
        data, _ = fixture()
        mask = Image.new("L", (64, 64), 0)
        ImageDraw.Draw(mask).rectangle((10, 10, 40, 50), fill=255)
        with self.assertRaisesRegex(InputError, "dimensions"):
            prepare_input(data, "photo", foreground_mask_data=png(mask))

    def test_original_size_mask_and_working_size_mask_are_supported(self):
        image = Image.new("RGB", (1600, 1200), (50, 100, 150))
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).rectangle((200, 200, 1200, 1000), fill=255)
        first = prepare_input(png(image), "photo", foreground_mask_data=png(mask))
        working = mask.resize((1024, 768), Image.Resampling.NEAREST)
        second = prepare_input(png(image), "photo", foreground_mask_data=png(working))
        self.assertEqual(first.png, second.png)

    def test_preview_artifacts_and_source_mask_are_saved(self):
        data, mask = fixture()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            result = save_prepared_input(data, "photo", out, foreground_mask_data=mask)
            for name in ("foreground-rgba.png", "foreground-checkerboard.png", "mask-overlay.png", "foreground-mask.png"):
                self.assertTrue((out/name).is_file(), name)
            self.assertEqual((out/"source-mask.png").read_bytes(), mask)
            self.assertEqual((out/"prepared.png").read_bytes(), result.png)
            isolated = Image.open(out/"foreground-rgba.png")
            self.assertEqual(isolated.mode, "RGBA")
            self.assertEqual(isolated.getpixel((60, 115))[3], 0)
            self.assertEqual(isolated.getpixel((50, 40)), (255, 255, 255, 255))
            overlay = Image.open(out/"mask-overlay.png")
            self.assertEqual(overlay.getpixel((50, 40)), (255, 255, 255))
            self.assertNotEqual(overlay.getpixel((60, 115)), (250, 250, 250))

    def test_runner_exposes_photo_only_mask_argument(self):
        import ast
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root/"kaggle/triposr_run.py").read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        options = [n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"]
        self.assertTrue(any(n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--foreground-mask" for n in options))
        generate = next(n for n in calls if isinstance(n.func, ast.Name) and n.func.id == "generate")
        self.assertTrue(any(k.arg == "foreground_mask" and ast.unparse(k.value) == "args.foreground_mask" for k in generate.keywords))


if __name__ == "__main__": unittest.main()
