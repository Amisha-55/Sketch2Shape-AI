"""Conservative line-art preparation. No learned segmentation or image synthesis."""
from dataclasses import dataclass
from io import BytesIO
import hashlib
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .errors import InputError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
SUPPORTED_FORMATS = {"PNG", "JPEG", "WEBP"}


@dataclass(frozen=True)
class PreparedSketch:
    png: bytes
    edges_png: bytes
    input_sha256: str
    prepared_sha256: str
    original_size: tuple[int, int]
    crop_box: tuple[int, int, int, int]
    ink_fraction: float
    inverted: bool


def validate_prompt(prompt: str | None) -> str:
    if prompt is None:
        return ""
    if not isinstance(prompt, str) or len(prompt) > 1000:
        raise InputError("Prompt must be text of at most 1000 characters.")
    if any(ord(c) < 32 and c not in "\n\r\t" for c in prompt):
        raise InputError("Prompt contains unsupported control characters.")
    return prompt.strip()


def _png(image: Image.Image) -> bytes:
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def decode_image(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise InputError("Image must be non-empty and no larger than 10 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                if source.format not in SUPPORTED_FORMATS:
                    raise InputError("Only PNG, JPEG, and WebP images are supported.")
                w, h = source.size
                if min(w, h) < 32 or w * h > MAX_PIXELS:
                    raise InputError("Image must be at least 32 pixels per side and at most 16 megapixels.")
                if getattr(source, "n_frames", 1) != 1:
                    raise InputError("Animated images are not supported.")
                source.load()
                oriented = ImageOps.exif_transpose(source).convert("RGBA")
                white = Image.new("RGBA", oriented.size, "white")
                return Image.alpha_composite(white, oriented).convert("RGB")
    except InputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise InputError("Image could not be safely decoded.") from exc


def prepare_sketch(data: bytes, size: int = 512, padding: float = 0.10) -> PreparedSketch:
    if not isinstance(size, int) or not 128 <= size <= 2048:
        raise InputError("Output size must be an integer between 128 and 2048.")
    if not 0.02 <= padding <= 0.30:
        raise InputError("Padding must be between 0.02 and 0.30.")
    image = decode_image(data)
    original_size = image.size
    # Limit CV work without changing aspect ratio. No erosion or contour filling:
    # these can destroy narrow chair legs, handles, or interior sketch features.
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    rgb = np.asarray(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    inverted = bool(np.median(border) < 100)
    if inverted:
        rgb = 255 - rgb
        gray = 255 - gray
    if int(gray.max()) - int(gray.min()) < 12:
        raise InputError("Sketch is blank or has insufficient contrast.")
    # Normalize luminance for foreground detection only; preserve the RGB source.
    contrast = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    smooth = cv2.GaussianBlur(contrast, (3, 3), 0)
    _, mask = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_fraction = float(np.count_nonzero(mask) / mask.size)
    if ink_fraction < 0.0002 or ink_fraction > 0.85:
        raise InputError("Sketch has too little foreground or no usable background.")
    # Remove isolated specks from bounding-box estimation only, retaining all
    # substantial components and all original strokes within the resulting crop.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= max(3, mask.size // 200_000))
    keep = keep[keep != 0]
    if count <= 1 or len(keep) == 0:
        raise InputError("No usable sketch strokes found.")
    foreground = np.isin(labels, keep)
    ys, xs = np.where(foreground)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    crop = Image.fromarray(rgb).crop(box)
    inner = max(1, round(size * (1 - 2 * padding)))
    crop.thumbnail((inner, inner), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
    edges = cv2.Canny(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2GRAY), 50, 150)
    prepared = _png(canvas)
    return PreparedSketch(
        png=prepared, edges_png=_png(Image.fromarray(edges)),
        input_sha256=hashlib.sha256(data).hexdigest(),
        prepared_sha256=hashlib.sha256(prepared).hexdigest(),
        original_size=original_size, crop_box=box,
        ink_fraction=ink_fraction, inverted=inverted,
    )
