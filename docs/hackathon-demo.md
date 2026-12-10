# Sketch2Shape hackathon demo: what actually works

Runtime update: the user now reports the real imports/CUDA rasterizer smoke passes with system CUDA paths and source cwd. Refresh the stale status using the [smoke-only fix and Gate 2 instructions](instantmesh-runtime-fix.md); no reinstall is needed. Earlier failed-smoke statements below are historical. Pretrained InstantMesh inference remains unverified.

## Current state

Local React + TypeScript studio and FastAPI manual-GPU workflow are implemented. Genuine InstantMesh output and the complete sketch-to-refinement-to-mesh pipeline remain GPU-dependent and unverified. The user reports InstantMesh environment installation/pip check passed, but Gate 1 failed in the smoke test. Wait for its precise traceback; do not reinstall packages, switch platforms, or modify Kaggle dependencies speculatively. Kaggle remains primary.

No genuine GLB/OBJ/ZIP was found in the existing project at the start of this increment. Production UI starts empty. The browser tests use an explicitly labeled synthetic validator fixture only, not an application sample or model-generation evidence. Do not use that fixture as the hackathon AI result.

## Run the application now

The existing Windows Python environment already passed the utility/API tests. No Python environment change is part of this increment. From the project root:

```powershell
cd frontend
npm ci
npm run build
cd ..
python -B -m uvicorn sketch2shape.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ui/ . The backend serves the built React app, so no CORS workarounds or permanent GPU server is needed. Node 22.17.1 is verified locally; Vite requires Node >=22.12 or compatible 20.19+. npm dependencies are project-local. For UI editing, run npm run dev in frontend and open its /ui/ URL; its /api proxy points to backend port 8000. Keep this single-user application on loopback; it has no public-service authentication layer.

Workflow:
1. Upload PNG/JPEG/WebP or draw with brush/eraser, undo and clear. An empty/invalid sketch is rejected by the existing backend validation. Optional prompt may be blank.
2. Click Generate - prepare GPU request. This performs real local CV preparation and creates a durable UUID job under outputs/app-jobs. It does NOT submit GPU inference. Prompt is saved, not silently applied.
3. Download the request ZIP. It contains original/prepared/edge images, original bytes, hashes, job ID and prompt. Upload it to your approved Kaggle session as an input.
4. Run the real GPU stages below. They are separate manual actions and can fail. Keep their logs/manifests/output ZIPs.
5. Import the actual refined image using Import GPU refinement image, if available. The comparison shows its original RGB colors and labels its provenance unverified. CV images are never labeled ControlNet output.
6. Import a genuine GLB/OBJ using GPU result, or select precomputed sample/test asset for the earlier TripoSR output. Import validates geometry and creates both downloadable formats. It does not authenticate AI provenance or prove input correspondence. The viewer supports orbit/pan/zoom, reset and wireframe. A second import cannot overwrite the first result.
7. Review every side yourself. Both technical mesh validation and human recognizability matter. GLB retains embedded appearance supported by its source; OBJ conversion is geometry/vertex-color export without UV/MTL image textures.

There is deliberately no fake generation progress or automatic sample substitution. Browser status is preprocessing, awaiting manual GPU, or imported geometry; imported meshes never count as newly generated from the current sketch. There is no permanent Kaggle API. Local JSON/files survive a backend restart; keep downloads yourself. Browser page refresh currently returns to the empty state (you can reimport saved models).

## InstantMesh: next GPU action

Retrieve the last 100 lines of /kaggle/working/sketch2shape-instantmesh/logs/smoke.log and share the exact error. setup-status.json currently says failed, base_modified false. nvdiffrast install and pip check reportedly passed. Diagnose that exact smoke failure before proposing a minimal fix. Do not rerun the whole environment installation by default.

Once Gate 1 actually passes, ask/obtain separate Gate 2 approval for the existing 5.312 GiB manifest, verify downloads, inspect a clean photo/mask preview, then separately approve real GPU inference. Use the original chair photograph plus a corrected mask or genuine transparent PNG. The rejected GrabCut floor mask is not acceptable. Follow docs/instantmesh-kaggle.md and download its evidence ZIP before ending the session. No change to TripoSR, InstantMesh checkpoint selection, or base Kaggle environment is introduced by the app.

## ControlNet: genuine implementation, GPU execution pending

notebooks/kaggle_controlnet_refinement.ipynb and kaggle/controlnet_stage.py reuse the private InstantMesh Python 3.10/torch 2.1/cu121/diffusers 0.20.2 environment. They install NOTHING. They refuse to run until InstantMesh setup-status.json passes. Preserve and debug the existing smoke failure first.

Separate flags gate downloads and inference, both default False. Download payload is exactly 3464817271 bytes (~3.227 GiB), plus 2 GiB required free disk headroom, with pinned source revisions, byte counts and SHA256 values in kaggle/controlnet-manifest.json. It includes SD1.5 fp16 UNet/text encoder/VAE/safety checker, tokenizer/configs, and ControlNet v1.1 Scribble fp16. Model weights have CreativeML OpenRAIL-M terms; retain their notices and upstream references. The implementation is not a claim that these models have run successfully in our environment.

[SD1.5 model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), [Scribble model card](https://huggingface.co/lllyasviel/control_v11p_sd15_scribble), [ControlNet guess mode](https://huggingface.co/docs/diffusers/using-diffusers/controlnet#guess-mode).

Import this separate notebook into the same GPU workspace after resolving Gate 1. Bootstrap adds only its stage script/manifest. Set its download flag True only after separate approval. Upload the app request ZIP, select REQUEST_ZIP, then approve refinement separately. It checks request image hash and every weight hash. An empty prompt remains empty and enables guess mode; no hidden captioner/object label is injected. Conditioning is inverted original prepared strokes, not Canny double-edges. Actual image generation uses pretrained ControlNet and Stable Diffusion, 512px, batch one, 25 steps, seed 0, guidance 4, control scale 1, fp16, one T4 with >=9 GiB free. It keeps the safety checker. CPU source/gate tests are not GPU compatibility or quality proof.

The GPU stage saves the prepared sketch, exact conditioning image, genuine generated refined.png, prompt/seed/model hashes, wall time including load and allocated/reserved CUDA peak memory. It fails on withheld images, hash errors or GPU errors; it never substitutes a filter or stock image. Download its evidence ZIP. Inspect structural geometry: legs, gaps, seat/back orientation and silhouette. A prettier image does not prove improved 3D reconstruction. Fix/isolate its foreground and feed it to the existing InstantMesh photo preparation/inference gates. This human handoff is not yet an automatic end-to-end pipeline.

## Actual evidence comparison

| Criterion | TripoSR | InstantMesh |
|---|---|---|
| Genuine pretrained execution | User reports completed on sparse chair sketch | Not yet run |
| Recognizable chair | Failed: thick slab with embossed lines | Unknown |
| Depth/hidden geometry | Thick geometry, failed visual form | Unknown |
| Mesh integrity | User reports valid/watertight, ~15000 vertices | Unknown |
| Appearance | Existing implementation exports vertex colors, not UV images | Intended vertex-color OBJ/GLB; unverified |
| Inference time / peak memory | Actual run files not present locally; not invented | Not measured |
| Setup | Working prior Kaggle environment with CPU isosurface helper | Private old stack installed; smoke failed, exact error pending |
| Reproducibility | Pinned source/checkpoint and run manifests | Pinned source/checkpoints and planned stage evidence; execution pending |

The inputs are not yet matched, so no fair same-input superiority claim is possible. InstantMesh remains the primary candidate, not the proven winner. TripoSR stays available as the working compute fallback, with its quality failure disclosed.

## Architecture

```mermaid
flowchart LR
    A[React upload or canvas + optional prompt] --> B[FastAPI validation + OpenCV]
    B --> C[Manual GPU request ZIP]
    C --> D[User-approved Kaggle ControlNet]
    D --> E[Human image and foreground review]
    E --> F[User-approved Kaggle InstantMesh]
    F --> G[Evidence ZIP + real GLB/OBJ]
    G --> H[Local validated import]
    H --> I[Three.js viewer + downloads]
```

## Verification and honest demo procedure

Run python -B -m unittest discover -s tests -q from root; npm run build and npm run test:e2e from frontend. Browser checks use installed Chrome on this Windows machine; elsewhere supply BROWSER_EXECUTABLE or install Playwright Chromium explicitly. Browser testing starts a temporary localhost backend on 8765, stores only fixture data in outputs/browser-test-jobs and stops it afterward. Production job data uses outputs/app-jobs.

Demonstrate live drawing/upload, prompt-optional preparation, original/CV comparison and request export first. Then explicitly identify the GPU handoff. If a real asset is available, import it with the appropriate sample/GPU label, inspect orbit/wireframe and download both formats. Show its genuine run evidence; disclose failed quality and missing stages. Never narrate a precomputed import as live unseen-sketch inference. Full sketch-to-refinement-to-recognizable-mesh success remains unverified until actual GPU runs and human review pass.
