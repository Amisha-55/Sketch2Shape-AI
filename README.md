# Sketch2Shape AI

A hackathon studio for preparing a 2D sketch, running genuine pretrained AI stages on a free Kaggle GPU, and inspecting/exporting the resulting 3D asset locally.

**Current demo:** the genuine user-supplied chair GLB, OBJ, multiview image and original Kaggle ZIP are present in `examples/generated/instantmesh-chair/`. Both mesh formats passed local validation: **27,904 vertices, 55,808 triangles, watertight**, with vertex colors and no embedded UV image textures. The actual GLB was imported and rendered in Chrome; orbit/reset/wireframe and both downloads passed, and the downloaded GLB hash matches the original. The local FastAPI backend handles preprocessing, validated imports, serving and export. It now also supports opt-in HTTP GPU submission, polling and validated automatic viewer loading; no reachable GPU service or live website-to-GPU run has been verified. It does **not** run pretrained InstantMesh locally.

## Quick start: existing Windows 11 workspace

These commands use the actual entry points and the existing installed dependencies. Run in VS Code's PowerShell terminal:

```powershell
Set-Location 'C:\Users\tripa\Desktop\Sketch2Shape-AI'
npm --prefix .\frontend run build
python -B -m uvicorn sketch2shape.api:app --host 127.0.0.1 --port 8000
```

Keep that terminal open, then open **http://127.0.0.1:8000/ui/**. FastAPI serves the built frontend; a second frontend server is unnecessary for the demo. Stop a foreground server with Ctrl+C. If the URL already works, reuse the existing server rather than starting a second process on port 8000.

Backend entry point: `sketch2shape/api.py`, ASGI object `app`. Frontend entry points: `frontend/index.html` -> `frontend/src/main.tsx` -> `frontend/src/App.tsx`. `frontend/package.json` defines the actual npm commands; Vite builds to `frontend/dist/` with `/ui/` as its base URL.

## Place and display the real chair

Extract or copy your actual Kaggle outputs into:

```text
C:\Users\tripa\Desktop\Sketch2Shape-AI\examples\generated\instantmesh-chair\
    model.glb
    model.obj
    multiview.png
    <original Kaggle ZIP, run.json, logs and metrics if available>
```

This directory is for **externally generated Kaggle evidence**, not models produced by the local API. Preserve the original archive and filenames; do not replace them with test fixtures. `examples/inputs/` contains authored 2D input sketches, and `outputs/app-jobs/` contains local import/request copies. Those categories are deliberately separate.

Once the real file is present, optionally check its geometry:

```powershell
python -B -m sketch2shape validate-mesh .\examples\generated\instantmesh-chair\model.glb
```

The command reports geometry, bounds, faces, hash and watertightness. It does not certify recognizable shape, UV textures or AI provenance. Do not add `--require-texture` for a vertex-colored mesh unless embedded image textures are actually required.

In the application:

1. Under **IMPORT AS**, select **GPU result - provenance unverified** for the genuine Kaggle output. A previously computed result is not a newly generated response to a live sketch.
2. Click **Import GLB / OBJ +** and select the real `model.glb`. You can import without creating an unrelated sketch request first.
3. Wait for validation. In the viewer's up-axis selector choose **-Z-up** for this InstantMesh chair to display it upright. This is a display-only rotation; it does not change source files or downloads. Left-drag to rotate, scroll to zoom, right-drag to pan, and use **Reset view** or **Wireframe**. Other GLBs can use the standard Y-up default.
4. Use **GLB** or **OBJ** to download the app's validated export. Preserve your original Kaggle OBJ separately: the local OBJ export is a conversion without UV/MTL image textures.
5. Open the saved `multiview.png` separately to show Zero123++ evidence. The current import UI accepts model files, not Kaggle ZIP archives or multiview images as models.

The UI deliberately retains an unverified-provenance/input-match label after import. A user's report or a valid GLB alone cannot prove its inference history. Keep the corresponding Kaggle logs/manifests for the demo. No asset is silently loaded or substituted when the real model is missing.

## Implemented features

- React/TypeScript responsive studio with sketch upload and drawing canvas, brush, eraser, undo and clear.
- Optional prompt, including empty-prompt requests; the local application stores guidance and does not claim to have applied it.
- OpenCV sketch preparation: validation, aspect-preserving crop/padding and diagnostic edges.
- Before/after comparison of original/CV preparation and explicitly imported GPU refinement images.
- Manual GPU request ZIP export with input hashes and prompt.
- Genuine pretrained InstantMesh/Zero123++ Kaggle workflow with separate install, checkpoint-download and inference gates, plus saved multiviews, logs, timing and memory measurements.
- Separately gated ControlNet Scribble/SD1.5 stage, including empty-prompt guess mode. GPU refinement quality and complete sketch-to-refined-image-to-recognizable-mesh integration remain unverified unless backed by actual run evidence.
- Geometry-validated GLB/OBJ imports, interactive Three.js viewing and downloads.
- Existing TripoSR pipeline preserved as a fallback; its prior chair-sketch output was technically valid but visually poor.
- Offline Python/API tests and browser integration tests. Procedural validation fixtures are tests only, never submission assets.

## Architecture and GPU handoff

```mermaid
flowchart LR
    A[React upload/drawing + optional prompt] --> B[FastAPI + OpenCV preparation]
    B --> C[Download request ZIP]
    C --> D[User-approved Kaggle GPU session]
    D --> E[Optional genuine ControlNet refinement]
    E --> F[Human image/foreground review]
    F --> G[Zero123++ multiview generation]
    G --> H[InstantMesh reconstruction]
    H --> I[Kaggle evidence ZIP + model GLB/OBJ]
    I --> J[Local validated import]
    J --> K[Three.js viewer + downloads]
```

For the already generated chair, start at **Local validated import**. Do not rerun installations or GPU inference merely to display it. Future unseen-sketch generation still requires the actual GPU stages; the **Prepare manual GPU request** button prepares a handoff. **Generate 3D** uses the configured HTTP GPU service and reports an explicit error when it is unavailable.

Kaggle is the primary GPU platform. Its environment is isolated from Windows and from TripoSR. The official model implementations/checkpoints are pinned in `kaggle/instantmesh-manifest.json`. GPU memory is not pooled across two T4s. Installation, large downloads and inference require separate explicit approvals. No paid APIs or subscriptions are used.

- [InstantMesh workflow](docs/instantmesh-kaggle.md)
- [Successful runtime fix / smoke-only verification](docs/instantmesh-runtime-fix.md)
- [ControlNet and manual end-to-end handoff](docs/hackathon-demo.md)
- [Photo mask correction](docs/photo-mask-correction.md)

These documents retain historical failures and experiments. The supplied chair and its successful local viewer checks supersede older pending-inference notes. Its original ZIP contains the three output files only, so GPU inference timing, peak memory, exact run configuration and input correspondence are not inferred.

## Technologies

| Component | Technology |
|---|---|
| Browser UI | React, TypeScript, Vite |
| 3D viewer | Three.js, GLTFLoader, OrbitControls |
| Local API | Python, FastAPI, Uvicorn |
| Image preparation | OpenCV, Pillow, NumPy |
| Mesh validation/export | trimesh |
| GPU reconstruction | PyTorch, Zero123++, TencentARC InstantMesh |
| Optional GPU refinement | Stable Diffusion 1.5 + ControlNet Scribble |
| Verification | unittest, FastAPI TestClient, Playwright/Chrome |

## Project structure

```text
Sketch2Shape-AI/
|-- README.md                         # Current demo/startup guide
|-- requirements.txt                  # Local Python dependencies
|-- ML Hackathon.pdf                  # Original specification; preserved
|-- .env.example                      # Credential-free template
|-- sketch2shape/                      # FastAPI, CV, providers, validation, CLI
|-- frontend/
|   |-- src/                          # React UI, canvas, Three.js viewer
|   |-- tests/                        # Browser checks; fixtures are test-only
|   |-- package.json, package-lock.json
|   |-- dist/                         # Generated production UI (ignored)
|   `-- node_modules/                 # Local npm install (ignored)
|-- kaggle/                           # GPU setup/inference scripts and manifests
|-- notebooks/                        # Gated Kaggle workflows
|-- tools/                            # Local probes/input-authoring utilities
|-- tests/                            # Existing offline Python/API tests
|-- docs/                             # Audit, requirements and experiment records
|-- examples/
|   |-- inputs/                       # Authored 2D sketches, not AI outputs
|   |-- attempts/                     # Preserved earlier attempt evidence
|   `-- generated/instantmesh-chair/  # Copy the real Kaggle chair outputs here
`-- outputs/                          # Ignored runtime data, transfer bundles/logs
    |-- app-jobs/                     # Local user requests/imports
    `-- browser-test-jobs/            # Synthetic browser-test data only
```

No source folders were moved: imports, notebook bundles and existing results depend on their current paths. [Repository audit and documentation index](docs/project-audit.md) explains those boundaries. Never copy browser-test meshes into the genuine results directory.

## Prerequisites and dependencies

This existing workspace has Python **3.13.7**, Node.js **22.17.1**, npm **11.5.2**, installed backend packages and frontend dependencies. No root `.venv` exists in the audited workspace, so startup commands use the working `python` interpreter rather than a nonexistent activation path. The local application does not need a GPU or any model weights to display/import a downloaded model.

Check the selected tools if VS Code uses another terminal/interpreter:

```powershell
python --version
node --version
npm --version
python -c "import fastapi, uvicorn, cv2, trimesh; print('Local runtime imports OK')"
```

Use the existing environment when these checks pass. Only if dependencies are missing on another machine, install the local requirements and locked frontend packages deliberately:

```powershell
python -m pip install -r .\requirements.txt
npm --prefix .\frontend ci
```

Those installation commands are not needed for the audited existing workspace and were not run during this demo preparation. Never install `kaggle/*requirements.txt` into Windows. Existing numerical ML tests also use an already installed local PyTorch; it is not needed by the normal local viewer/API path. No secret needs to be copied into the frontend. `.env` stays Git-ignored; never paste or log its contents.

## Optional frontend development mode

Terminal 1, from project root:

```powershell
python -B -m uvicorn sketch2shape.api:app --host 127.0.0.1 --port 8000
```

Terminal 2, from project root:

```powershell
npm --prefix .\frontend run dev
```

Open http://127.0.0.1:5173/ui/ . Vite proxies `/api` to backend port 8000. For the hackathon, prefer the single-server built UI at port 8000.

## Tests and verification

From the project root:

```powershell
python -B -m unittest discover -s tests -q
npm --prefix .\frontend run build
npm --prefix .\frontend run test:e2e
```

The browser test configuration starts its own localhost backend on **8765**, uses installed Chrome on this Windows machine and stops the test server afterward. Port 8000 can remain in use. On another machine, set `BROWSER_EXECUTABLE` to an installed compatible browser if necessary. Test output is under `frontend/test-results/` and `outputs/browser-test-jobs/`, separate from genuine results. A passing browser fixture test verifies viewer behavior, not InstantMesh quality. See [verification history](docs/verification.md).

## Troubleshooting

- **`/ui/` returns 404:** build the frontend first, then restart the backend. Static UI mounting is decided when `sketch2shape.api` is imported. A Vite preview server alone does not provide the FastAPI API.
- **Port 8000 is in use:** open `/ui/` and `/health` to check the existing server. Reuse it or stop your own server with Ctrl+C; do not kill unrelated processes. Inspect listeners with `Get-NetTCPConnection -LocalPort 8000 -State Listen`.
- **Backend offline in the UI:** verify http://127.0.0.1:8000/health . In dev mode the backend must still run on 8000. Refresh after starting it.
- **Python module missing:** use the interpreter that passed the runtime import check. No `.venv` activation is required in this existing workspace.
- **No model displayed:** the UI starts empty. Select the actual extracted `model.glb`, not the ZIP, `multiview.png`, or a test fixture. Current files must be copied from the user's download if absent.
- **GLB rejected:** the validator requires nonempty, finite, non-planar geometry and self-contained resources, with a 100 MiB / two-million-face limit. Keep the error and original file; do not substitute another mesh to hide failure.
- **OBJ appearance differs:** use GLB for portable embedded appearance. The local OBJ export has no MTL/UV image texture sidecars.
- **WebGL unavailable:** enable browser graphics acceleration or try a compatible browser. Download links remain available even if rendering fails.
- **Generate fails with service not configured:** set the server-only GPU variables and establish a reachable authenticated worker, or use **Prepare manual GPU request** for the existing Kaggle ZIP/import workflow.
- **Sample/import disappears after refreshing:** the browser currently starts empty; saved local job files remain on disk. Reimport the original genuine model to display it again.

## Current limitations and demo honesty

- Genuine chair generation occurred externally on Kaggle, as reported by the user. Local geometry/import/render/export checks passed on the supplied files; GPU timing/memory and exact run provenance were not included in the archive. Surface artifacts can still be visible; this is a recognizable chair, not a guarantee of production-ready quality.
- A previous chair result does not establish a new unseen sketch's reconstruction quality or input correspondence.
- Full automatic sketch -> ControlNet -> InstantMesh integration has not been demonstrated locally. Human foreground/structure review and manual transfers remain explicit.
- Mesh validity and watertightness do not prove recognizable geometry, correct hidden surfaces or manufacturing readiness.
- The application is a local single-user demo, without public-service authentication, persistent browser session restoration or a permanent GPU endpoint.
- No paid service, Kaggle reinstall, new model download or mock substitute is needed to display the downloaded chair. Preserve model licenses, source notices and real run evidence with submission materials.

## Optional automatic GPU connection

See [automatic GPU setup and deployment](docs/automatic-gpu.md) for the repository audit, API contract, exact Windows and Kaggle commands, environment variables and security limits. Use `GPU_INFERENCE_URL` and `GPU_INFERENCE_API_KEY` in ignored `.env.gpu`, then start Uvicorn with `--env-file .env.gpu`. Keep keys server-side. No Supabase or paid service is introduced.

The frontend can poll real jobs and automatically display validated GLB/OBJ results. Manual handoff/import remains available. **Not yet end-to-end verified:** Kaggle inbound reachability is unresolved, and the supplied GPU wrapper requires reviewed foreground alpha; it does not claim verified canvas-sketch refinement or text conditioning. Solid Material is a display-only alternative to Original Appearance, with geometry and downloads unchanged.
