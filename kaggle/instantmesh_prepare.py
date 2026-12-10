"""CPU-only reviewed-foreground preparation for official Zero123++ white input."""
import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path
from uuid import uuid4
from PIL import Image

from instantmesh_session import ROOT, ensure_kaggle
from sketch2shape.triposr_inputs import save_prepared_input


def white_input(isolated):
    box = isolated.getchannel("A").getbbox()
    if box is None: raise ValueError("No chair foreground.")
    crop = isolated.crop(box); size = int(max(crop.size) / 0.85)
    canvas = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    canvas.paste(crop, ((size-crop.width)//2, (size-crop.height)//2))
    white = Image.new("RGBA", canvas.size, "white")
    prepared = Image.alpha_composite(white, canvas).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    return prepared


def prepare(photo, mask=None):
    ensure_kaggle()
    photo = Path(photo).resolve()
    allowed = (Path("/kaggle/input"), Path("/kaggle/working/inputs"))
    if not any(photo.is_relative_to(p) for p in allowed): raise ValueError("Select a Kaggle input photo.")
    if photo.stat().st_size > 10 * 1024**2: raise ValueError("Photo exceeds 10 MiB.")
    data = photo.read_bytes(); mask_data = None
    from sketch2shape.preprocessing import decode_image
    decode_image(data)  # Validate pixel/format limits before inspecting alpha.
    if mask is not None:
        mask = Path(mask).resolve()
        if not any(mask.is_relative_to(p) for p in allowed): raise ValueError("Select a Kaggle input mask.")
        if mask.stat().st_size > 10 * 1024**2: raise ValueError("Mask exceeds 10 MiB.")
        mask_data = mask.read_bytes()
    else:
        with Image.open(BytesIO(data)) as image:
            if image.mode != "RGBA" or image.getextrema()[3][0] == 255:
                raise ValueError("Opaque photo needs the corrected binary chair mask. No unreviewed GrabCut/rembg fallback.")
    output = ROOT / "previews" / uuid4().hex; output.mkdir(parents=True)
    # Shared existing foreground helper is snapshotted, not modified.
    foreground = output / "foreground"; foreground.mkdir()
    result = save_prepared_input(data, "photo", foreground, foreground_mask_data=mask_data)
    if result.details["method"] not in ("provided_alpha", "provided_binary_mask"):
        raise ValueError("Explicit alpha/mask required.")
    isolated = Image.open(foreground / "foreground-rgba.png").convert("RGBA")
    prepared = white_input(isolated)
    prepared.save(output / "prepared.png")
    record = {"photo_sha256": hashlib.sha256(data).hexdigest(), "foreground": result.details,
              "prepared_sha256": hashlib.sha256((output / "prepared.png").read_bytes()).hexdigest(),
              "background_rgb": [255, 255, 255], "foreground_ratio": 0.85,
              "review": "pending", "model": "Zero123++ v1.2"}
    (output / "input.json").write_text(json.dumps(record, indent=2))
    print("Review directory:", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--mask", type=Path); args = parser.parse_args(); prepare(args.photo, args.mask)
