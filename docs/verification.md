# Verification record

Assessment date: 2026-10-31 (Asia/Calcutta).

## Executed

`python -B -m unittest discover -s tests -v`

Result: **27 tests passed**, test-runner duration **0.918 seconds**. This is local utility test duration, not 3D generation latency.

Coverage includes transparent drawings; white strokes on black; RGB retention; padding and repeatability; blank, corrupt, tiny and animated inputs; byte limits and prompt controls; configuration defaults and secret redaction; missing provider adapters; mesh reopening and embedded textures; OBJ geometry; rotated planes; unreferenced depth points; transforms; corrupt/degenerate/non-finite/external-resource meshes; remote-generation gating; explicit prompt capability failures; single submission; resumable timeout; failed/cancelled/missing/corrupt provider outputs; HTTP utility routes.

Test meshes and provider responses are deterministic **offline fixtures** defined inside `tests/test_core.py`. They are never installed as real providers or submitted as generated output.

`python -B -m sketch2shape --help` also executed successfully.

The test client emits a Starlette warning that its HTTPX integration is deprecated. It does not invalidate the passing assertions; no warning was suppressed.

## Not executed or verified

- Fresh virtual-environment installation from the dependency file.
- Paid or free remote reconstruction or image refinement.
- Model weights, CUDA inference, GPU performance or 3D quality.
- Real generated sample output, fidelity comparison, viewer or submission demo.
- Export from an actual reconstruction service.
- Account-specific free-credit grants, credentials, quota or billing permissions.
- CLI output-directory creation on an actual user sketch.

## Live hosted-service metadata

Read-only HTTP GET probes returned:

| Resource | Result |
|---|---|
| `https://huggingface.co/api/spaces/microsoft/TRELLIS.2` | HTTP 200, runtime RUNNING, ZeroGPU; revision `ebf60b20fc5a4607f90a1c11c0aab0ceeda5429d` |
| `https://microsoft-trellis-2.hf.space/gradio_api/info` | HTTP 200; includes `/start_session`, `/preprocess_image`, `/image_to_3d`, `/extract_glb` |
| `https://huggingface.co/api/spaces/tencent/Hunyuan3D-2` | HTTP 200, runtime RUNNING, ZeroGPU; revision `40b9abf02675534b9e80e3150bd97b85c135c8c8` |
| `https://tencent-hunyuan3d-2.hf.space/info` | HTTP 200; includes `/shape_generation`, `/generation_all`, `/on_export_click` |
| `https://tencent-hunyuan3d-2.hf.space/gradio_api/info` | HTTP 404; this Space uses the older `/info` path |

TRELLIS.2 exposes generation and extraction separately, with server session state linking them. Hunyuan exposes separate shape/full-generation paths; its export endpoint defaults `export_texture` to false. These are integration requirements, not evidence that a generation succeeds.

Rerun `python -B tools/probe_hosts.py` to inspect current public metadata without credentials or inference requests. Metadata changes over time and does not establish sufficient GPU quota, successful generation, queue delay, or service availability at judging time.

## Free-access and Kaggle preflight checkpoint ? 2026-10-31

Replacement-token authentication returned HTTP 200; account metadata reported a personal non-Pro user with no organization memberships. Quota lookup returned HTTP 403. This establishes successful authentication but does not establish remaining quota. The user chose Kaggle assessment without changing token permissions. No authenticated inference was submitted.

See [the access report](free-inference-access.md) and [Kaggle hardware notebook](../notebooks/kaggle_hardware_check.ipynb). The notebook performs no installation, model download, network requests or inference. Its GPU eligibility checks were verified with offline fixtures; actual Kaggle allocation remains unverified.

After adding the six Kaggle planning tests, the actual workspace suite ran **41 tests in 0.486 seconds, all passed**. Python and notebook-cell syntax checks passed. These are local verification times, not generation latency. The existing Starlette/HTTPX deprecation warning remains.

Earlier 27-test results above describe the original milestone. The existing failed anonymous TRELLIS.2 attempt still supplies no mesh. No genuine generated GLB, visual fidelity measurement, or full demonstration is claimed.


## Kaggle Python 3.13 compatibility preparation ? 2026-10-31

The user reports Python 3.13.15, torch 2.11.0+cu128, CUDA 12.8 and free T4 x2 hardware. The prepared [TripoSR notebook](../notebooks/kaggle_triposr_reconstruction.ipynb) preserves that GPU stack and uses reviewed CPU isosurface extraction rather than compiling torchmcubes. See [compatibility review](triposr-kaggle-compatibility.md).

The isolated local suite passed 51 tests, including axis/orientation tests and default-off notebook execution gates. All code cells compiled. All three contextual upstream patches were applied to pinned source in a scratch directory and their resulting byte hashes matched expectations.

No Windows dependencies were installed or changed. No Kaggle package installation, checkpoint download, pretrained-model execution, genuine GLB export or GPU timing has been verified. Setup and checkpoint download have separate default-off approval gates. Numerical test fields are not reconstruction assets.

## Kaggle ensurepip diagnostic/recovery revision

The user reports venv creation failed before dependency installation, with only the wrapper error available. Underlying cause is unverified. The updated setup captures redacted ensurepip stdout/stderr in venv-diagnostics.json, handles partial environments and adds default-off project-only pip recovery. See kaggle-venv-recovery.md. Local tests simulate installer calls; no environment creation, dependency installation, checkpoint download or inference is performed by these tests. Kaggle execution remains pending the next user run.


## Photograph diagnostic input mode

The user reports successful Kaggle setup and verified checkpoint download, followed by genuine TripoSR inference of a sparse chair sketch. Its GLB passed integrity/watertightness checks but failed human visual review (thick slab with chair lines). This supersedes earlier execution-pending statements above; no quality success is claimed. ControlNet refinement is deferred.

A backward-compatible photo mode is prepared using supplied alpha or existing OpenCV GrabCut, with documented differences from pinned official preprocessing. See [diagnostic and existing-session transfer](triposr-photo-diagnostic.md). The local suite passes 71 tests including 10 new offline input-mode tests. Python/notebook syntax and default-off execution gates are verified. The actual uploaded chair photograph, its mask, GPU reconstruction, timing and visual quality remain unverified until the user runs the diagnostic. No weights/dependencies were added or downloaded.


## Explicit photo-mask correction follow-up

The user reports successful incremental photo transfer and preparation-only preview, but rejects GrabCut segmentation because it includes substantial floor/background. No photo 3D quality result is established. A photo-only explicit binary mask option now bypasses GrabCut, preserves white foreground, records mask provenance and creates alpha/checkerboard/overlay previews. The existing supplied-alpha route remains available. See [correction instructions](photo-mask-correction.md). All 79 offline tests pass (8 new mask tests); no dependency installation, model download or GPU inference was performed. Actual corrected-chair segmentation remains pending human editing and review.


## Emergency application integration checkpoint

The user reports InstantMesh dependency installation and pip check succeeded, but Gate 1 failed in smoke.log. Exact traceback is pending. No dependency reinstall, Kaggle environment change, InstantMesh checkpoint download or inference was performed during this increment. No real GLB/OBJ/ZIP was found in the project before browser tests; production UI has no bundled asset.

The React/TypeScript application now integrates existing CV preparation, drawing/upload and optional prompt storage with a manual Kaggle request ZIP. It imports RGB refinement images without sketch transformations and validates model imports, rendering them with Three.js and exporting GLB/geometry-only OBJ. Imported data remains provenance/input-match unverified; no remote generation or permanent Kaggle API is claimed.

Actual verification: 102 Python offline tests passed (8 new API integration tests and 3 ControlNet gate/manifest tests), TypeScript/Vite production build passed, and 3 headless Chrome integration tests passed. Browser checks cover the empty/mobile studio, drawing/request export, and a clearly labeled synthetic validator fixture rendered/imported/exported by the app. Those fixtures are not AI outputs and are never shipped as submission examples. Existing Starlette/httpx warning and Vite bundle-size advisory remain non-failing.

A genuine pretrained ControlNet Scribble + SD1.5 GPU stage and separate notebook are implemented with separate default-off download/inference gates, optional/empty-prompt guess mode, exact model manifest, and run evidence. GPU execution, old-library compatibility and refinement quality remain unverified. It reuses the private InstantMesh environment and refuses to proceed until Gate 1 passes; no new dependencies or weights were installed/downloaded locally. See [demo/evaluation instructions](hackathon-demo.md). The complete sketch-to-image-to-recognizable-3D requirement remains blocked on real GPU execution and human review.


## InstantMesh user-verified runtime recovery

The user reports real imports and CUDA rasterization passed with return code 0 after setting source-only PYTHONPATH, system CUDA_HOME/CUDACXX, CUDA target headers and source cwd. This is smoke verification, not pretrained inference. Runtime settings are now permanent in the session helper and notebook bundle. A smoke-only verify command preserves old status and refreshes the Gate 1 marker only on success. The existing download approval and Gate 1 checks remain enforced; no stale-state bypass is introduced. See [exact update/Gate 2 cells](instantmesh-runtime-fix.md). Local regression tests use mocked subprocesses/downloads; no dependencies, checkpoint payloads or GPU inference run locally.


## Real InstantMesh chair demo audit - 2026-11-01

The user supplied examples/generated/instantmesh-chair/model.glb, model.obj, multiview.png and sketch2shape-chair-final.zip during the project audit. The extracted files match their archive members, and original SHA256 values remain unchanged after integration. Both mesh formats pass validation with 27904 vertices, 55808 triangles, spatial rank 3 and watertight geometry. The actual GLB has vertex colors, without embedded UV image textures. The archive contains only those three outputs: no GPU timing/memory or run configuration was supplied, so none is invented.

The genuine model was imported through the existing local API and rendered in Chrome. Its negative-Z up convention is handled by an explicit display-only up-axis selector; original meshes and downloads are not rotated or rewritten. Real-asset checks passed for upright viewing, orbit, reset, wireframe, both download links and GLB byte-identical download. Screenshots and the import report are saved in outputs/demo-verification/, separate from browser-test fixtures. The result is visibly a chair; this is not a guarantee of production-ready geometry or complete live sketch-to-3D inference.

Regression results: 107 Python tests passed in 4.434 seconds; 3 Playwright browser tests passed; npm --prefix .\frontend run build passed. These test times are not inference latency. The real-chair browser check reported zero page errors. Existing first-party Python, GPU scripts, notebooks, legacy attempt evidence and requirements were preserved byte-for-byte. No source folder was moved/deleted. No dependencies or Kaggle environment were reinstalled; no pretrained inference or model download ran locally. Only viewer orientation UI, an existing browser interaction test, current README/organization docs and real-asset validation metadata changed. The existing localhost:8000 /ui/, /health and application capabilities endpoints returned HTTP 200.
