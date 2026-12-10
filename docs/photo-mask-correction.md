# Correcting the chair photo mask before reconstruction

The user reviewed the genuine photo preparation and reports that GrabCut retained substantial floor/background beneath the chair and near the seat. That mask is rejected for the diagnostic. Photo GPU inference has not been authorized automatically by this update. ControlNet remains deferred.

## Chosen correction

Prefer an actually isolated chair PNG with transparency, preserving the same photograph, viewpoint, colors, legs and open gaps. Alternatively download the existing working-size foreground-mask.png, edit it manually and supply it with the unchanged JPEG. White (255) keeps chair; black (0) removes floor/background, including openings beneath/within the chair. Do not erase white chair surfaces just because they look like the background. Keep mask dimensions/orientation unchanged, disable antialiasing, and save an opaque binary PNG. The code also accepts a mask matching the EXIF-oriented original dimensions and downsamples it with nearest-neighbor. Colored, translucent, nonbinary, empty, all-white, corrupt or mismatched masks stop preparation; no automatic GrabCut fallback occurs.

You can use an existing local image editor; no paid API, additional pretrained segmentation model, or package installation is required. Do not use the earlier contaminated foreground-rgba.png as though it were a corrected isolated photo. A checkerboard displayed in an editor is not sufficient: the file must contain real alpha transparency.

The new --foreground-mask flag is photo-only. A supplied mask bypasses GrabCut and intersects with any existing alpha. No dilation, closing, erosion, automatic whitening/color-key removal or contour filling is applied. Explicit masks cannot restore pixels already made transparent in the source. Foreground colors are preserved apart from documented resizing/compositing. Mid-gray background, 0.85 foreground ratio, model weights and extraction remain unchanged. run.json records the correction method, mask hash/dimensions and pending human review; source-mask.png preserves supplied mask bytes.

## Incremental update in the existing Kaggle session

Upload outputs/triposr-mask-update.json as a new private Kaggle input and attach it without restarting the successful runtime. Keep the old baseline, preview directories, .venv and model directory. Do not rerun original bootstrap/setup/download. This schema-2 package replaces ONLY the two source files from the previously successful photo update. It verifies both hashes before any write and refuses unrecognized existing files. It includes no weights, dependencies, credentials, photo pixels or masks.

```python
from pathlib import Path
import hashlib, json
ROOT = Path("/kaggle/working/sketch2shape-triposr")
assert (ROOT/"setup-status.json").is_file()
assert (ROOT/"download-status.json").is_file()
candidates = list(Path("/kaggle/input").rglob("triposr-mask-update.json"))
assert len(candidates) == 1, candidates
update = json.loads(candidates[0].read_text())
assert update["schema"] == 2
assert set(update["files"]) == {"triposr_run.py", "sketch2shape/triposr_inputs.py"}
changes = []
for name, item in update["files"].items():
    data = item["content"].encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == item["sha256"], name
    compile(item["content"], name, "exec")
    target = ROOT/name
    assert target.resolve().is_relative_to(ROOT.resolve())
    assert target.is_file(), f"Previous photo-mode update required: {name}"
    old = target.read_bytes()
    digest = hashlib.sha256(old).hexdigest()
    assert digest in {item["previous_sha256"], item["sha256"]}, f"Unexpected source: {name}"
    changes.append((name, target, data, old, digest))
for name, target, data, old, digest in changes:
    backup = ROOT/"source-backups"/name/(digest + ".bak")
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        backup.write_bytes(old)
    temporary = target.with_name(target.name + ".mask-update.tmp")
    temporary.write_bytes(data)
    temporary.replace(target)
print("Updated only photo runner/helper; prior versions backed up. No inference executed.")
```

Upload only the supplied project package; internal hashes protect against corruption, not a malicious replacement package.

## Obtain and correct the mask

In the existing Kaggle notebook, PREVIEW should still identify your last photo preview. If unavailable, select its actual directory under ROOT/photo-previews instead. Download foreground-mask.png using the link below. It is in working-image coordinates, which may differ from the original JPEG resolution.

```python
from IPython.display import FileLink, display
assert (PREVIEW/"foreground-mask.png").is_file()
display(FileLink(str(PREVIEW/"foreground-mask.png")))
display(FileLink(str(PREVIEW/"original.png")))
```

Edit the mask as described above and upload chair-mask.png as a new input. Do not resize or crop just one of the mask/photo pair. If choosing a transparent PNG instead, manually isolate this same chair photograph and upload chair-isolated.png. Preserve thin supports and gaps. No GPU inference is needed for either action.

## Preparation-only validation (required)

Run this cell after editing the paths. It creates a new preview without loading torch, TripoSR, or any checkpoint. It requires an explicit mask or a genuinely transparent input; it refuses a return to automatic GrabCut. MASK stays None only for the isolated-alpha route.

```python
import subprocess, json
from uuid import uuid4
from triposr_session import child_env
from IPython.display import display, Image as DisplayImage, FileLink

PHOTO = Path("/kaggle/input/datasets/amisha55/sketch2shape-chair-photo/chair.jpeg")
MASK = Path("/kaggle/input/YOUR-MASK-DATASET/chair-mask.png")  # Set actual path.
# Alternative: PHOTO = Path("/kaggle/input/YOUR-DATASET/chair-isolated.png"); MASK = None
assert PHOTO.is_file()
assert MASK is None or MASK.is_file()
CORRECTED_PREVIEW = ROOT/"photo-previews"/uuid4().hex
code = """
import json,sys
from pathlib import Path
from sketch2shape.triposr_inputs import save_prepared_input
photo=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=False)
mask=Path(sys.argv[3]).read_bytes() if sys.argv[3] else None
r=save_prepared_input(photo.read_bytes(),"photo",out,foreground_mask_data=mask)
(out/"preprocessing.json").write_text(json.dumps(r.details,indent=2))
assert r.details["method"] in ("provided_binary_mask","provided_alpha"), "Use an explicit corrected mask or real alpha PNG."
print("Prepared SHA256:",r.prepared_sha256)
"""
subprocess.run([str(ROOT/".venv/bin/python"),"-c",code,str(PHOTO),str(CORRECTED_PREVIEW),
                str(MASK) if MASK is not None else ""],env=child_env(),cwd=ROOT,check=True)
for name in ("original.png","foreground-mask.png","mask-overlay.png",
             "foreground-checkerboard.png","prepared.png"):
    display(DisplayImage(filename=str(CORRECTED_PREVIEW/name),width=512))
print((CORRECTED_PREVIEW/"preprocessing.json").read_text())
display(FileLink(str(CORRECTED_PREVIEW/"foreground-rgba.png")))
PHOTO_MASK_VISUALLY_APPROVED = False  # Leave False until human review is complete.
RUN_PHOTO_INFERENCE = False
```

Review at full size:
- Floor/background beneath and around the chair must be transparent in the checkerboard view and gray in prepared.png.
- The gap between legs and any seat/back openings must remain open.
- All chair supports, seat/back boundaries, white upholstery and colors must survive.
- Magenta in mask-overlay.png marks excluded pixels; chair parts must not be accidentally marked magenta.

Stop if any condition fails. No numeric mask or GLB validity statistic proves this review passed. Save/share the corrected mask, checkerboard and prepared preview before attempting the 3D diagnostic. The actual photo has not been inspected or corrected by the assistant; this update supplies a controlled correction path, not an assertion of clean segmentation.

## Later inference, deliberately disabled

Only after explicit human acceptance, rerun the same original photo plus the exact same MASK using the revised runner. Do not feed foreground-rgba.png and also apply the original-coordinate mask; their coordinate/color processing histories may differ. Keep the prior preview and baseline runs.

```python
# Do not enable these until the corrected preview is accepted.
PHOTO_MASK_VISUALLY_APPROVED = False
RUN_PHOTO_INFERENCE = False
if RUN_PHOTO_INFERENCE:
    assert PHOTO_MASK_VISUALLY_APPROVED, "Review the corrected preview first."
    env=child_env(); env["HF_HUB_OFFLINE"]="1"; env["TRANSFORMERS_OFFLINE"]="1"
    command=[str(ROOT/".venv/bin/python"),str(ROOT/"triposr_run.py"),
             "--input",str(PHOTO),"--input-mode","photo","--resolution","128","--seed","0"]
    if MASK is not None:
        command += ["--foreground-mask",str(MASK)]
    subprocess.run(command,env=env,cwd=ROOT,check=True)
else:
    print("Inference disabled; preparation only.")
```

No automatic inference, model/API charges or new downloads are introduced. Use the same seed/resolution as the original chair baseline for comparison. A new validated GLB still requires human multi-angle review for recognizable chair form.
