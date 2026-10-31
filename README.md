# Sketch2Shape AI


Current Phase 3 preparation: [Kaggle TripoSR notebook](notebooks/kaggle_triposr_reconstruction.ipynb) and [Python 3.13 compatibility review](docs/triposr-kaggle-compatibility.md). Both remote installation and the 1.56 GiB checkpoint download require separate approval. No real model output is verified yet. The sections below record the original local-utility milestone; current evidence is in docs/verification.md.

A TechZephyr 4.0 project to turn a sketch into a textured 3D asset.

**Current milestone: local utilities and provider-independent orchestration, not a working image-to-3D application.** No pretrained reconstruction model has been run, no provider adapter is installed, and no generated 3D asset or end-to-end generation time exists yet. Remote generation is disabled by default.

Read [the hosted backend assessment](docs/backend-feasibility.md) before choosing a provider. The six-page `ML Hackathon.pdf` remains the specification.

## Implemented

- PNG/JPEG/WebP decoding, upload/pixel/dimension limits, EXIF orientation, alpha compositing, animation rejection, prompt validation.
- OpenCV luminance analysis, automatic dark-background inversion, Otsu foreground detection, connected-component crop estimation, aspect-preserving padding and Canny edge preview. Original RGB strokes inside the crop are preserved. This is CV preparation, not generative refinement or semantic segmentation.
- Async provider contract: submit once, poll normalized job status, download bounded output. Separate optional sketch-conditioned refinement interface; unsupported appearance prompts fail explicitly.
- Resumable polling with task IDs, a wait deadline, provider retry intervals, and explicit failed/cancelled/missing-output handling. No automatic provider fallback or job resubmission.
- Mesh reopening, geometry/face/finite-value checks, world transforms, spatial-rank rejection of flat planes, embedded texture/UV checks, SHA-256, bounds and watertightness reporting.
- Local FastAPI health/preprocessing routes and command-line preprocessing/mesh validation.
- Offline unit/integration tests. Procedural box fixtures are exclusively test data and do not demonstrate AI reconstruction.

## Windows setup

Verified development environment: Windows 11, Python 3.13.7, Intel i5-1135G7, Intel Iris Xe, approximately 7.7 GiB RAM; PyTorch is CPU-only. These local utilities do not require PyTorch, a GPU, API keys, or model downloads.

Run from the project root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Dependencies have exact direct version pins; a fresh virtual-environment installation has not yet been executed. The current test run used the already installed environment plus trimesh 5.2.0. See [verification](docs/verification.md). No large ML dependency is included.

## Local commands

Use your own sketch file; the paths below are examples, not supplied sample artifacts.

```powershell
.\.venv\Scripts\python.exe -B -m sketch2shape preprocess .\your-sketch.png --output-dir .\outputs\first-sketch
.\.venv\Scripts\python.exe -B -m sketch2shape validate-mesh .\your-model.glb --require-texture
.\.venv\Scripts\python.exe -m uvicorn sketch2shape.api:app --host 127.0.0.1 --port 8000
```

Preprocessing creates a **new** output directory containing `prepared.png`, `edges.png`, and `preprocessing.json`; it refuses an existing directory. The crop box is in the working image coordinate system (downscaled to at most 2048 pixels per side); `original_size` is the EXIF-oriented input size.

Open `http://127.0.0.1:8000/docs` to exercise `POST /preprocess` with multipart `image` and optional `prompt`. It returns metadata and base64 PNG previews, not a mesh. `GET /health` explicitly reports reconstruction unavailable. The API currently expects process environment variables; the CLI loads `.env` without overriding existing environment values.

GLB validation accepts embedded resources; external resource references are rejected. OBJ validation currently accepts geometry-only UTF-8 OBJ and rejects MTL sidecars. Use GLB to preserve textures. Validation does not repair or overwrite assets. It is a plausibility/integrity check, not proof of recognizable reconstruction or a formal glTF conformance certification. Non-watertight surfaces are reported rather than universally rejected.

## Architecture

```mermaid
flowchart LR
    A[Upload or drawing - UI pending] --> B[Input validation]
    B --> C[OpenCV preprocessing]
    C --> D[Optional image refinement - adapter pending]
    C --> E[ReconstructionProvider]
    D --> E
    E --> F[Provider adapter - pending]
    F --> G[Submit once and retain task ID]
    G --> H[Poll and download]
    H --> I[Mesh validation]
    I --> J[Save GLB and run manifest - pending]
    J --> K[Viewer and download - UI pending]
```

`providers.py` defines requests, capabilities, job states and artifact contracts. `pipeline.py` depends only on those contracts, so Meshy, Tripo, fal, Replicate or a Space adapter can be registered without changing preprocessing or mesh validation. The registry is intentionally empty: selecting a provider name cannot create an accidental external request.

Before adding an adapter, confirm its current schema, credentials, billing policy and model version. Keep authentication on the server; download artifacts promptly; do not log signed URLs. Bound network reads, respect rate limits, map API failures to safe errors, persist task IDs as soon as available, and reconcile ambiguous submission timeouts instead of retrying POST. Provider-specific costs and limits must not be assumed interchangeable.

No output provider has yet been used. Model/API disclosures in the assessment describe candidates, not implemented dependencies.

## Remaining milestone

Select/authorize a backend, configure credentials locally, implement its adapter, execute a real unseen-sketch test, reopen and visually inspect the textured output, and record actual input/intermediates/model/settings/task ID/times/mesh statistics. After that gate, build drawing/upload UI and viewer, compare multiple sketches, and prepare genuine submission samples.

Do not use unit-test geometry, cached public demo assets, or screenshots as reconstruction evidence.

## Limitations and troubleshooting

- Blank, nearly uniform, extremely sparse or background-filled inputs are rejected.
- Tight cropping can remove small disconnected marks; photographs with shadows/background clutter need additional preparation.
- Alpha handling composites onto white; it does not infer the object's foreground silhouette from line art.
- Preprocessing alone cannot infer material/color intent or hidden geometry.
- The model validator caps files at 100 MiB and faces at two million; a provider may need lower export settings.
- Settings do not verify available credit balances. Keep remote generation disabled until authorized.
- Timeouts stop waiting; they do not cancel remote jobs. Keep/resume the same task ID.
- The installed FastAPI/Starlette test client emits an HTTPX deprecation warning; the recorded tests pass. A future dependency refresh should resolve it together with a fresh-environment test.
