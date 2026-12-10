"""Offline TripoSR input preparation; photo segmentation uses no learned weights."""
from dataclasses import dataclass
from io import BytesIO
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .errors import InputError
from .preprocessing import decode_image, prepare_sketch


@dataclass(frozen=True)
class PreparedInput:
    png: bytes
    original_png: bytes
    details: dict
    input_sha256: str
    prepared_sha256: str
    edges_png: bytes | None = None
    mask_png: bytes | None = None


def _png(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def prepare_input(data: bytes, input_mode: str = "sketch", *, foreground_mask_data: bytes | None = None) -> PreparedInput:
    if foreground_mask_data is not None and input_mode != "photo":
        raise InputError("A foreground mask is supported only in photo mode.")
    if input_mode not in ("sketch", "photo"):
        raise InputError("Input mode must be sketch or photo.")
    original = decode_image(data)  # Shared format, byte, pixel, EXIF and animation checks.
    if input_mode == "sketch":
        result = prepare_sketch(data)
        details = {
            "method": "existing_prepare_sketch", "original_size": result.original_size,
            "crop_box": result.crop_box, "ink_fraction": result.ink_fraction,
            "inverted": result.inverted, "output_size": [512, 512],
            "background_rgb": [255, 255, 255], "padding": 0.10,
        }
        return PreparedInput(result.png, _png(original), details, result.input_sha256,
                             result.prepared_sha256, edges_png=result.edges_png)

    # Validation already completed; reopen to retain alpha rather than the shared
    # decoder's white composite. Original.png remains the oriented RGB preview.
    with Image.open(BytesIO(data)) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
    rgba.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    pixels = np.asarray(rgba).copy()
    alpha = pixels[:, :, 3]
    mask_source_size = None
    if foreground_mask_data is not None:
        decode_image(foreground_mask_data)  # Shared safe limits and decoding.
        with Image.open(BytesIO(foreground_mask_data)) as source:
            if source.format != "PNG":
                raise InputError("Foreground mask must be a lossless binary PNG.")
            supplied = ImageOps.exif_transpose(source).convert("RGBA")
        array = np.asarray(supplied)
        if np.any(array[:, :, 3] != 255) or not np.all(array[:, :, :3] == array[:, :, :1]):
            raise InputError("Mask must be opaque grayscale: white keeps, black removes.")
        values = array[:, :, 0]
        if not np.all((values == 0) | (values == 255)):
            raise InputError("Mask must contain only 0 and 255; disable antialiasing when editing.")
        if supplied.size not in (original.size, rgba.size):
            raise InputError("Mask dimensions must match the oriented original or working foreground mask.")
        if not np.any(values == 0) or not np.any(values == 255):
            raise InputError("Mask must contain both background and foreground.")
        mask_source_size = list(supplied.size)
        supplied = supplied.resize(rgba.size, Image.Resampling.NEAREST)
        # Intersection respects any existing alpha; a mask cannot restore pixels
        # that the input PNG already marked transparent.
        mask = np.minimum(np.asarray(supplied)[:, :, 0], alpha).astype(np.uint8)
        method = "provided_binary_mask"
    elif np.any(alpha < 255):
        method = "provided_alpha"
        mask = alpha.copy()
    else:
        method = "opencv_grabcut_rectangle"
        height, width = alpha.shape
        margin = max(1, round(min(width, height) * 0.02))
        labels = np.zeros((height, width), dtype=np.uint8)
        background = np.zeros((1, 65), dtype=np.float64)
        foreground = np.zeros((1, 65), dtype=np.float64)
        # A single object must fit inside this rectangle. No Otsu, Canny,
        # grayscale inversion, contour filling, rembg, or downloaded model.
        cv2.setRNGSeed(0)
        try:
            cv2.grabCut(np.ascontiguousarray(pixels[:, :, :3]), labels,
                        (margin, margin, width - 2 * margin, height - 2 * margin),
                        background, foreground, 5, cv2.GC_INIT_WITH_RECT)
        except cv2.error as exc:
            raise InputError("Photo GrabCut failed; use an isolated photo or an alpha PNG.") from exc
        mask = np.where((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD),
                        255, 0).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise InputError("Photo has no foreground; inspect the background or supply an alpha PNG.")
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    if min(box[2] - box[0], box[3] - box[1]) < 2:
        raise InputError("Photo foreground is too small.")
    pixels[:, :, 3] = mask
    cropped = Image.fromarray(pixels).crop(box)
    side = max(cropped.size)
    # Same square-padding / foreground-ratio convention as pinned upstream.
    # Use exclusive maxima (+1) to retain the final foreground row/column.
    padded_side = int(side / 0.85)
    canvas = Image.new("RGBA", (padded_side, padded_side), (0, 0, 0, 0))
    canvas.paste(cropped, ((padded_side - cropped.width) // 2,
                          (padded_side - cropped.height) // 2))
    values = np.asarray(canvas).astype(np.float32) / 255.0
    rgb = values[:, :, :3] * values[:, :, 3:4] + (1 - values[:, :, 3:4]) * 0.5
    prepared = Image.fromarray((rgb * 255).astype(np.uint8)).resize(
        (512, 512), Image.Resampling.LANCZOS)
    png = _png(prepared)
    details = {
        "method": method, "original_size": list(original.size),
        "working_size": list(rgba.size), "working_max_side": 1024,
        "crop_box": box, "crop_coordinates": "EXIF-oriented working image; exclusive maxima",
        "foreground_ratio": 0.85, "square_before_resize": padded_side,
        "background_rgb": [127, 127, 127], "output_size": [512, 512],
        "resize": "Pillow LANCZOS", "model_internal_resize": "unchanged TripoSR bilinear antialias",
        "grabcut_iterations": 5 if method == "opencv_grabcut_rectangle" else None,
        "grabcut_seed": 0 if method == "opencv_grabcut_rectangle" else None,
        "grabcut_border_fraction": 0.02 if method == "opencv_grabcut_rectangle" else None,
        "learned_background_removal": False, "sketch_transformations": False,
        "visual_review": "required: inspect foreground-mask.png and prepared.png before inference",
        "warnings": ["GrabCut assumes one object away from the image border; clutter, shadows, holes and thin legs may be segmented incorrectly."] if method == "opencv_grabcut_rectangle" else [],
        "mask_input_sha256": hashlib.sha256(foreground_mask_data).hexdigest() if foreground_mask_data is not None else None,
        "mask_source_size": mask_source_size,
        "mask_policy": "explicit binary mask intersected with input alpha; no color-based erasure or morphology" if foreground_mask_data is not None else "input alpha or unreviewed GrabCut",
        "mask_review": "pending human review; never inferred from technical validation",
    }
    return PreparedInput(png, _png(original), details, hashlib.sha256(data).hexdigest(),
                         hashlib.sha256(png).hexdigest(), mask_png=_png(Image.fromarray(mask)))


def save_prepared_input(data: bytes, input_mode: str, output: Path, *, foreground_mask_data: bytes | None = None) -> PreparedInput:
    """Write exact model-call RGB pixels and provenance; caller owns a new directory."""
    result = prepare_input(data, input_mode, foreground_mask_data=foreground_mask_data)
    (output / "source-input.bin").write_bytes(data)
    (output / "original.png").write_bytes(result.original_png)
    (output / "prepared.png").write_bytes(result.png)
    if result.edges_png is not None:
        (output / "edges.png").write_bytes(result.edges_png)
    if result.mask_png is not None:
        (output / "foreground-mask.png").write_bytes(result.mask_png)
    if foreground_mask_data is not None:
        (output / "source-mask.png").write_bytes(foreground_mask_data)
    if result.mask_png is not None:
        # Views remain in oriented working-image coordinates to support editing.
        with Image.open(BytesIO(data)) as source:
            original = ImageOps.exif_transpose(source).convert("RGBA")
        original.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        original = original.convert("RGB")
        mask_image = Image.open(BytesIO(result.mask_png)).convert("L")
        original = original.resize(mask_image.size, Image.Resampling.LANCZOS)
        rgba = original.convert("RGBA")
        rgba.putalpha(mask_image)
        (output / "foreground-rgba.png").write_bytes(_png(rgba))
        h, w = np.asarray(mask_image).shape
        yy, xx = np.indices((h, w))
        checker = np.where(((xx // 16 + yy // 16) % 2)[:, :, None], 190, 235)
        checker = Image.fromarray(np.repeat(checker, 3, axis=2).astype(np.uint8)).convert("RGBA")
        checker = Image.alpha_composite(checker, rgba).convert("RGB")
        (output / "foreground-checkerboard.png").write_bytes(_png(checker))
        overlay = np.asarray(original).astype(np.float32)
        excluded = np.asarray(mask_image) == 0
        overlay[excluded] = 0.45 * overlay[excluded] + 0.55 * np.array([255, 0, 180])
        (output / "mask-overlay.png").write_bytes(_png(Image.fromarray(overlay.astype(np.uint8))))
    return result
