# Automatic GPU integration: deployment and honest limits

## Repository audit

FastAPI entry point is `sketch2shape.api:app`. Existing `/health`, `/preprocess`, and `/api/app/*` manual routes are preserved. `frontend/src/App.tsx` owns uploaded files, optional guidance and generation/import actions; `SketchCanvas.tsx` supplies canvas PNG blobs. `Viewer.tsx` uses GLTFLoader and OrbitControls and accepts the same local GLB URL for imported or HTTP-generated results. Manual OBJ import is converted to validated GLB by the existing provider. The viewer itself does not load OBJ directly.

Real inference code is local: `kaggle/instantmesh_final.py`, `instantmesh_worker_final.py`, `instantmesh_prepare.py`, `instantmesh_session.py`, `instantmesh_memory.py`, manifests and the self-contained final notebook. These remain unchanged. The source checkout, isolated GPU environment and 5.312 GiB pretrained weights are runtime resources, not included in the Windows Python environment. Original model assets, checkpoints, notebooks and preprocessing behavior are preserved.

Missing before this change: automatic generation API, authenticated HTTP transport, task/status management, frontend polling/autoload and a callable GPU wrapper. Still missing externally: a reachable authenticated GPU deployment, confirmed current free GPU allocation, reviewed foreground input for the first live test, and a verified sketch-refinement stage. No Supabase, tunnel, paid service, model download or inference is performed by this implementation.

## Local startup (Windows PowerShell)

From the project root, use existing dependencies:

```powershell
Copy-Item .\config\gpu.env.example .\.env.gpu
code .\.env.gpu
```

Edit the ignored `.env.gpu` locally. Do not paste credentials into chat, the browser, tracked files or frontend Vite variables. Use the reachable GPU service's HTTPS origin and a shared random API key of at least 32 characters. The two variables are `GPU_INFERENCE_URL` and `GPU_INFERENCE_API_KEY`. An empty configuration intentionally returns HTTP 503 instead of inventing a result. Skip Copy-Item if you already have this file; preserve existing values.

```powershell
npm --prefix .\frontend run build
python -B -m uvicorn sketch2shape.api:app --host 127.0.0.1 --port 8000 --env-file .env.gpu
```

Open http://127.0.0.1:8000/ui/. Restart an older running backend to load the new routes. Use one process, without multiple workers. Keep this development API on loopback: it has no public-user authentication, persistent queue or per-user access control. `.env.gpu` is already covered by `.env.*` in `.gitignore`; check with `git check-ignore .env.gpu`. No requirements were changed.

`Generate 3D` posts the original PNG/JPEG bytes (including alpha and photographic color) or canvas PNG plus optional prompt. It polls real stage/status values and automatically loads a completed, locally validated GLB; OBJ download appears only when supplied and validated. No guessed percentages are displayed. `Prepare manual GPU request` retains the old sketch-CV preparation/ZIP flow. Manual model import retains its explicit imported provenance label.

Solid Material in the viewer uses an opaque, double-sided MeshStandardMaterial with vertex colors disabled. Original Appearance preserves supplied materials/colors. Wireframe and axis controls work in both modes. These are display changes, not reconstruction or geometry repair; download bytes are unchanged.

## API and HTTP worker contract

- `POST /api/generate`: multipart `image` (PNG/JPEG, <=10 MiB, decoded pixel limits) and optional `prompt` (<=1000 characters). Returns HTTP 202 with unique `job_id`, `status=queued`. An unconfigured/inaccessible service never invokes a mock.
- `GET /api/generate/{id}/status`: queued/processing/completed/failed, preprocessing/multiview/reconstruction/export, safe error, local `model_url`/optional `obj_url`, input SHA-256 and pending human review. URLs stay null until every supplied artifact is hash-checked and validated.
- `GET /api/generate/{id}/files/model.glb` or `model.obj`: completed results only. No path traversal or external resources.

Server-side `GPUInferenceClient` uses Authorization Bearer on fixed same-origin endpoints: `POST /jobs`, `GET /jobs/{remote_id}`, `GET /jobs/{remote_id}/files/model.glb` (optional OBJ). The remote ID is 32 hex characters. Remote status must include input SHA-256 and output hashes in `artifacts={"glb":"<sha256>","obj":"<sha256>"}` on completion. Arbitrary output URLs and redirects are never followed; TLS is required except on loopback. Errors never forward response bodies or keys. Hash checks bind transfers to the submitted bytes; they are not independent proof of inference provenance from an untrusted service.

The task registry is intentionally single-process and in memory. Tasks run with asyncio.create_task, not FastAPI BackgroundTasks. One local submission at a time, at most four pending jobs, 30-minute timeout. Restarting loses job state, though input/result files remain in ignored `outputs/app-jobs/generation/<uuid>/`. This is not a durable production queue. Timeout/disconnect/shutdown does not guarantee remote subprocess cancellation: inspect GPU logs/processes before retrying. No automatic retry or model downgrade is performed.

## Deploying the real worker (separate explicit GPU approval)

`kaggle/instantmesh_http_worker.py` wraps the existing final controller; it never installs dependencies or downloads weights. It is separate from the final notebook, so uploading a notebook alone does not deploy this service.

1. In Kaggle, complete final-notebook environment verification and weight verification using their separate approval gates. Do not enable notebook multiview/reconstruction flags merely to start a service. Upload the new HTTP wrapper as a code dataset; it uses the final helper directory printed by section 2.
2. Check whether Kaggle's BASE notebook Python already provides `fastapi`, `uvicorn`, `multipart`, Pillow, numpy and cv2. The HTTP wrapper uses base Python for HTTP/CPU preparation and launches the existing private GPU Python through the controller. Do not install HTTP packages into the stable InstantMesh environment. If base dependencies are missing, stop and request approval for a separate HTTP environment; no install is performed here.
3. Create a strong random shared key locally, store it in the ignored Windows environment file and Kaggle Secrets under `GPU_INFERENCE_API_KEY`, and enable access for the notebook. Do not print it or put it in cell source/output. The key is an application credential, not a Kaggle account token.
4. In a separate Kaggle cell, set the paths and run the following **only when ready to approve GPU jobs**. Starting the listener does not run inference, but authenticated POST requests will. This test listener binds loopback only and does not make Kaggle reachable from Windows.

```python
import importlib.util, os, subprocess, sys
from pathlib import Path
from kaggle_secrets import UserSecretsClient
for module in ("fastapi", "uvicorn", "multipart", "PIL", "numpy", "cv2"):
    assert importlib.util.find_spec(module), f"Missing base HTTP/CPU dependency: {module}"
HELPERS = Path("/kaggle/working/sketch2shape-instantmesh/final-notebook/REPLACE_WITH_PRINTED_HASH")
WORKER = Path("/kaggle/input/YOUR_CODE_DATASET/instantmesh_http_worker.py")
assert (HELPERS / "instantmesh_final.py").is_file() and WORKER.is_file()
env = os.environ.copy()
env["INSTANTMESH_HELPER_DIR"] = str(HELPERS)
env["GPU_INFERENCE_API_KEY"] = UserSecretsClient().get_secret("GPU_INFERENCE_API_KEY")
env["GPU_WORKER_ENABLE_INFERENCE"] = "1"  # Explicit approval for authenticated GPU jobs.
# Module import path points to the uploaded wrapper; no private ML environment changes.
process = subprocess.Popen([sys.executable, "-m", "uvicorn", "instantmesh_http_worker:app",
    "--app-dir", str(WORKER.parent), "--host", "127.0.0.1", "--port", "8080"], env=env)
print("Local-only worker PID:", process.pid)
```

Probe from the SAME Kaggle notebook without displaying credentials:

```python
import json, urllib.request
request = urllib.request.Request("http://127.0.0.1:8080/health",
    headers={"Authorization": "Bearer " + env["GPU_INFERENCE_API_KEY"]})
with urllib.request.urlopen(request, timeout=15) as response:
    print(json.load(response))
```

5. **Reachability blocker:** Windows cannot reach Kaggle's 127.0.0.1; starting Uvicorn does not create an inbound public route. No reliable public endpoint or free authenticated relay has been established. Do not set GPU_INFERENCE_URL to Kaggle loopback on Windows. No tunnel is silently provisioned. A separately approved, reachable HTTPS endpoint/reverse proxy on a free GPU host is required to connect this HTTP design. Do not purchase hosting; if none is available under the zero budget, retain manual Kaggle request/import and report automation blocked. This code does not resolve Kaggle networking restrictions.
6. On a reachable host, protect the listener with HTTPS, preserve Bearer headers and use the same key. The supplied wrapper is intentionally Kaggle-specific; another host needs the existing controller's Kaggle path/platform assumptions deliberately adapted and GPU-tested. Do not claim generic-host portability. Verify authenticated `/health` and unauthorized rejection from Windows before submitting any GPU job. No browser ever contacts the worker directly.

## Foreground and sketch limitations

The supplied wrapper accepts only an already isolated PNG with meaningful transparency, processes it with the existing final preparation workflow, and rejects automatic segmentation. It preserves original raw bytes and uses the verified Zero123++ FP16 loop and reconstruction/export configuration in separate subprocesses. Each GPU run gets a new UUID directory, logs, multiviews, metrics and genuine validated GLB/OBJ. All stages remain real; failures stay failed.

Opaque JPEGs and ordinary white-background canvas sketches intentionally fail the wrapper's foreground gate. They require a reviewed mask/isolated object image; the minimal automatic API does not yet provide a mask upload/review workflow. Alpha on a sparse line drawing is not proof of a suitable solid object; successful chair-photo inference does not establish sketch quality. ControlNet refinement, text guidance and automatic foreground quality remain unverified and are not implemented here. The current worker records `prompt_applied=false`; it never claims text conditioning. For a first live transport/GPU test use a reviewed isolated object photograph with alpha, not the rejected sparse chair sketch.

Therefore the requested sketch-to-recognizable-3D end-to-end objective is **not yet demonstrated**. Completion requires website submission of a new input -> real reachable GPU run -> automatic GLB loading, with logs and visual review. Offline/mocked tests establish transport/UI behavior only.

## Verification

```powershell
python -B -m unittest discover -s tests -v
npm --prefix .\frontend run build
npm --prefix .\frontend run test:e2e
```

Mock GPU clients and procedural meshes are used only inside tests. Browser tests cover both existing manual import/handoff and mocked automatic polling/GLB loading/failure; none proves GPU inference. No existing example mesh is returned for a new input.

Local results for this change: **127 Python tests passed**, **5 Playwright browser tests passed**, and **TypeScript/Vite production build passed**. New Python sources parse with Python 3.10 syntax. Protected InstantMesh scripts, notebooks and genuine chair assets were hash-checked unchanged. Automatic browser generation tests use mocked HTTP and explicitly labeled test-only mesh fixtures; no live GPU inference or model download occurred.
