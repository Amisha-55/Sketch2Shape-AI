# TripoSR photograph diagnostic (no new weights or dependencies)

**Follow-up: the user rejected the chair GrabCut preview because it retains floor/background. Use the [explicit mask/alpha correction and incremental update](photo-mask-correction.md) before photo inference. Do not reuse that contaminated preview.**

The user reports Gates 1 and 2 passed and genuine chair-sketch inference produced a valid, watertight slab. This is a failed visual reconstruction, not successful chair fidelity. ControlNet is deferred. Photo reconstruction remains unexecuted until the user runs this diagnostic.

## Preparation compared with pinned upstream

Reference revision: 107cefdc244c39106fa830359024f6a2f1c78871.
- [Official run.py](https://github.com/VAST-AI-Research/TripoSR/blob/107cefdc244c39106fa830359024f6a2f1c78871/run.py): default learned rembg removal, foreground ratio 0.85, alpha composite over 0.5 gray. Its no-remove-bg mode expects an already centered RGB image with gray background.
- [Official tsr/utils.py](https://github.com/VAST-AI-Research/TripoSR/blob/107cefdc244c39106fa830359024f6a2f1c78871/tsr/utils.py): uses supplied transparency when present; crops alpha foreground, square-pads, then adds ratio padding. The model converts RGB to floats and performs bilinear antialiased resizing internally.

Our photo mode follows alpha foreground cropping, square centering, 0.85 occupancy and 0.5-gray compositing (uint8 background 127). It retains the final foreground row/column using exclusive crop bounds, unlike the pinned helper's max-index slice. We validate formats/limits, apply EXIF orientation, cap segmentation work at 1024 pixels per side, and explicitly resize to 512 RGB with Pillow LANCZOS. Internal TripoSR preprocessing is unchanged. prepared.png records the exact RGB PIL image passed to model([image]); it is not a dump of subsequent floating-point tensors.

Important difference: opaque JPEG/RGB input uses existing OpenCV GrabCut, five iterations with deterministic seed 0 and a rectangle inset about 2 percent. This avoids rembg/ONNX installation and automatic checkpoint downloads. GrabCut is not learned semantic background removal: it assumes one object wholly inside the rectangle. Clutter, shadows, foreground-colored backgrounds, white chair parts, thin legs and holes can fail. Do not interpret a bad mask as a fair test of TripoSR. Inspect the mask and prepared RGB before running inference; stop if the chair is damaged or background remains. Supply a manually isolated transparent PNG if needed. No automatic fallback or hidden model download occurs.

Sketch mode is the default and delegates to the existing prepare_sketch unchanged, including its white background and edges.png. Photo mode never calls that function, Otsu/Canny, grayscale conversion or stroke inversion. It preserves foreground color except normal alpha composition/resampling. original.png is the validated EXIF-oriented RGB preview (white-composited for alpha inputs); source-input.bin retains original bytes. foreground-mask.png is in working-image coordinates, not output coordinates. Photo preprocessing details and input_mode are included in run.json. Runs use new UUID directories and never overwrite the baseline.

## Reuse the existing Kaggle session

Do not restart, rerun bootstrap, setup, or download cells. The original notebook bootstrap refuses differing existing source files. Use the small generated outputs/triposr-photo-update.json bundle, which contains ONLY the new runner and input helper, their checksums, and the expected prior runner checksum. No dependencies, model files, environment values, or baseline assets are included.

Upload that JSON as a new private Kaggle input dataset and attach it to the existing notebook/session. If attaching an input would restart your session, stop and preserve its outputs first. Then run the following transfer cell. It verifies both source files before writing, backs up the previous runner by hash, and refuses unexpected local modifications. It touches neither .venv, model/, setup markers nor runs/.

```python
import hashlib, json
from pathlib import Path

ROOT = Path("/kaggle/working/sketch2shape-triposr")
assert (ROOT / "setup-status.json").is_file()
assert (ROOT / "download-status.json").is_file()
candidates = list(Path("/kaggle/input").rglob("triposr-photo-update.json"))
assert len(candidates) == 1, candidates  # Select your exact upload if more than one exists.
update = json.loads(candidates[0].read_text())
assert update["schema"] == 1
assert set(update["files"]) == {"triposr_run.py", "sketch2shape/triposr_inputs.py"}
changes = []
for name, entry in update["files"].items():
    data = entry["content"].encode("utf-8")
    assert hashlib.sha256(data).hexdigest() == entry["sha256"], name
    compile(entry["content"], name, "exec")
    target = ROOT / name
    assert target.resolve().is_relative_to(ROOT.resolve())
    if target.exists():
        old = target.read_bytes()
        allowed = {entry["sha256"]}
        if name == "triposr_run.py":
            allowed.add(update["previous_runner_sha256"])
        assert hashlib.sha256(old).hexdigest() in allowed, f"Unexpected existing source: {name}"
    changes.append((target, data))
backup = ROOT / "runner-backups"
backup.mkdir(exist_ok=True)
runner = ROOT / "triposr_run.py"
old = runner.read_bytes()
saved = backup / (hashlib.sha256(old).hexdigest() + ".py")
if not saved.exists():
    saved.write_bytes(old)
for target, data in changes:
    temporary = target.with_name(target.name + ".photo-update.tmp")
    temporary.write_bytes(data)
    temporary.replace(target)
print("Updated only runner + input helper; original runner backed up.")
```

The JSON checksums detect transfer corruption, not authenticity from an untrusted uploader. Upload only the bundle supplied with this project.

## Preparation-only inspection: no model load or inference

Reuse the existing child_env from triposr_session; it removes HF credentials. All imports below use the already working venv.

```python
import subprocess
from uuid import uuid4
from triposr_session import child_env
from IPython.display import display, Image as DisplayImage

PHOTO = Path("/kaggle/input/datasets/amisha55/sketch2shape-chair-photo/chair.jpeg")
assert PHOTO.is_file()
PREVIEW = ROOT / "photo-previews" / uuid4().hex
code = """
import json,sys
from pathlib import Path
from sketch2shape.triposr_inputs import save_prepared_input
out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=False)
r=save_prepared_input(Path(sys.argv[1]).read_bytes(),"photo",out)
(out/"preprocessing.json").write_text(json.dumps(r.details,indent=2))
"""
subprocess.run([str(ROOT/".venv/bin/python"), "-c", code, str(PHOTO), str(PREVIEW)],
               env=child_env(), cwd=ROOT, check=True)
for name in ("original.png", "foreground-mask.png", "prepared.png"):
    display(DisplayImage(filename=str(PREVIEW/name), width=384))
print((PREVIEW/"preprocessing.json").read_text())
```

Check the full chair, legs, gaps, seat/back proportions and colors. Gray must be background rather than a filled chair-shaped slab. If segmentation fails, do not proceed; share the previews. No unseen chair-photo pixels have been inspected locally.

## Photo inference: user runs only after accepting the preview

Keep APPROVE_INSTALL=False, APPROVE_CHECKPOINT_DOWNLOAD=False, and the original sketch RUN_INFERENCE=False. Run this separate cell once after visual acceptance:

```python
RUN_PHOTO_INFERENCE = False  # Set True only after accepting the preview.
if RUN_PHOTO_INFERENCE:
    env = child_env()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    subprocess.run([
        str(ROOT/".venv/bin/python"), str(ROOT/"triposr_run.py"),
        "--input", str(PHOTO), "--input-mode", "photo",
        "--resolution", "128", "--seed", "0",
    ], env=env, cwd=ROOT, check=True)
else:
    print("Photo inference disabled.")
```

Use the same extraction resolution/seed as the chair-sketch baseline for a controlled comparison; 128 is the conservative first choice if that matches the baseline. Reset RUN_PHOTO_INFERENCE=False afterward. The revised full notebook also passes --input-mode with INPUT_MODE="sketch" by default; use the manual transfer path for an existing session.

Success requires a new run.json with status validated, input_mode photo, recorded preprocessing, model.glb and mesh-report.json. Human review from several angles must still establish recognizable chair geometry. Nonempty/watertight output alone does not pass the diagnostic. Share new run.json, preprocessing previews, mesh-report.json, and your visual assessment; preserve the prior slab run for comparison. GPU preflight/checkpoint hash failures occur before the run directory exists; preprocessing/model failures inside the run record failed and an error type alongside the traceback. No model generation result is claimed here.

## Local verification

Offline tests cover byte-identical default sketch preparation; supplied alpha and mid-gray composition; centering/occupancy; real JPEG GrabCut with synthetic colored fixture; deterministic output; original RGB and exact saved prepared PNG; empty/failed segmentation; bounded working resolution; CLI and manifest wiring; matching notebook source bundle and default-off gates. Synthetic image fixtures are not reconstruction evidence. No new dependencies or weights, Windows environment changes, or GPU inference are part of this update.
