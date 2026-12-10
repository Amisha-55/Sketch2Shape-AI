# Sketch2Shape InstantMesh Final notebook

Notebook: notebooks/Sketch2Shape_InstantMesh_Final.ipynb. This is separate from the original Kaggle notebook and does not edit the original local worker, frontend, chair assets or reference run. Reference success ID supplied by the user: f329bf25d9ca470eab60ff35fd64399b.

## Audit and exactness

Available: original session/worker/preparation scripts, pinned source/model manifests, declared environment requirements, numerical chunking helper, shared CV/mesh utilities and the real chair GLB/OBJ/multiview. Missing: the successful run's exact package freeze/conda lock and complete runtime-source snapshot (the downloaded chair ZIP contained three outputs, not those records). Do not call the old candidate requirements an exact recovered lockfile. The notebook verifies the actual runtime and saves its current versions and pip freeze with each new run; it does not upgrade packages just because they differ from a historical candidate pin.

The original local worker does not contain the user-reported fix. A separate kaggle/instantmesh_worker_final.py copy applies the exact working sequence: load local Zero123++ with replacement UNet and fp16 dtype; rebuild the trailing Euler scheduler; convert every torch.nn.Module in pipeline.components to float16; pipeline.to("cuda"); enable VAE slicing. The notebook embeds that copy as its private instantmesh_worker.py. Original worker file remains untouched.

The existing system-CUDA/source-cwd session helper is embedded unchanged: PYTHONPATH=source; CUDA_HOME=/usr/local/cuda; CUDACXX=/usr/local/cuda/bin/nvcc; CUDA target include paths; private GCC/Python; source-directory working directory; offline workers; rasterizer smoke; exact pretrained file checks. The official large reconstruction model, six-view camera/layout, seed 42, 75 diffusion steps, float32 reconstruction, grid 128 and memory chunking are preserved. No alternative model, grid reduction or procedural output is substituted.

## What to upload/attach

Required:
1. Import **only Sketch2Shape_InstantMesh_Final.ipynb** as a new Kaggle notebook. All helper source is embedded and hash checked; no separate code ZIP is required.
2. Attach the actual input image dataset. The default points to the previously used chair JPEG dataset path. Change INPUT_IMAGE to an actual attached object image. Prefer a genuinely isolated RGBA PNG for a new mug/vase/fruit/car; the same pipeline is used without object-specific retraining.
3. If a photo needs manual foreground correction, attach its binary mask and set optional FOREGROUND_MASK. The notebook rejects automatic GrabCut proposals; provide reviewed transparency or a corrected binary mask. The old contaminated chair-floor mask is not implicitly accepted.

Optional for a fresh session: attach a private, verified checkpoint dataset and set WEIGHT_DATASET_ROOT to its weights folder. Expected layout:

```text
weights/
  instantmesh/diffusion_pytorch_model.bin
  instantmesh/instant_mesh_large.ckpt
  zero123plus/model_index.json
  zero123plus/unet/config.json
  zero123plus/text_encoder/...
  zero123plus/vision_encoder/...
  zero123plus/vae/...
  zero123plus/tokenizer/...
  zero123plus/scheduler/...
  zero123plus/feature_extractor_clip/...
  zero123plus/feature_extractor_vae/...
  dino/config.json
  dino/preprocessor_config.json
  dino/pytorch_model.bin
```

Every exact file/hash/size is in the embedded instantmesh-manifest.json. Correct dataset files are linked into runtime weights rather than duplicated. Existing correct runtime weights take precedence. A mismatching existing/dataset artifact stops; it is never silently overwritten. With no reusable weights, a separately approved full download is 5704110689 bytes (5.312 GiB), or only the missing subset. It requires missing bytes plus 3 GiB free disk. There are no paid APIs or tokens.

**The chair output ZIP is not a checkpoint dataset.** It contains model.glb/model.obj/multiview.png and cannot replace Zero123++/InstantMesh/DINO pretrained weights. Never upload .env, credentials, Windows node_modules or the Windows Python environment.

## Cells to run, in order

The numbered headings are the workflow sections; table indices are zero-based notebook cell indices for clarity.

| Section | Code cell | Action |
|---|---:|---|
| 1. Select input | 2 | Change INPUT_IMAGE; optional mask/dataset config is normally left None. |
| 2. Helpers | 4 | Run once. Writes only versioned helpers; no installations/downloads/inference. |
| 3. Environment | 6 | Set VERIFY_ENVIRONMENT=True. Existing private Python gets smoke/version capture only. Leave APPROVE_INSTALL=False for a working runtime. |
| 4. Weights | 8 | Set CHECK_WEIGHTS=True. Leave APPROVE_DOWNLOAD=False when weights exist or a dataset supplies them. Hash-matching files skip network downloads. |
| 5. Foreground | 10 | Set PREPARE_INPUT=True; inspect original, mask/checkerboard and exact white-background model input. |
| 6. Multiview | 12 | After accepting foreground, set INPUT_VISUALLY_APPROVED=True and RUN_MULTIVIEW=True. Creates a new UUID run and runs only Zero123++. |
| 7. Reconstruction | 14 | Review generated views, then set MULTIVIEW_VISUALLY_APPROVED=True and RUN_RECONSTRUCTION=True. Separate process runs real InstantMesh. |
| 8. Inspect | 16 | Set SHOW_RESULTS=True; inspect reports/images and actual GLB/OBJ links. Multi-angle visual review remains required. |
| 9. ZIP | 18 | Set EXPORT_RESULTS=True and download the linked ZIP before stopping Kaggle. |

All switches ship False and all output cells are empty. Opening the notebook never starts inference. Do not use Run All after enabling expensive flags. Reset flags False after use. The component conversion fix is covered by offline structural checks, not a claim this final notebook ran a GPU locally.

For a new object change INPUT_IMAGE and repeat preparation plus both human/GPU stages. The helper checks that the selected input and prepared bytes still match the reviewed preview. It creates a fresh UUID output every time multiview generation is approved; it cannot write to the reference run or overwrite existing model/candidate files. Failed runs retain logs and can be exported: if a failed call prevented RUN_DIR assignment, set RUN_DIR to the printed failed-run path before exporting. ZIP names are unique too.

## Foreground/reference reuse

If /kaggle/working/sketch2shape-instantmesh/runs/f329bf25d9ca470eab60ff35fd64399b/input/input.json and its prepared image still exist, the old preparation is reused only when the selected raw/prepared image hash matches its recorded hash AND the saved prepared bytes match their hash. Otherwise the current selected image is processed. No chair output is ever substituted for another object.

For a new RGB image, provided transparency or a supplied binary mask is used first; otherwise any OpenCV GrabCut proposal is rejected by the notebook before GPU selection. Provide a corrected mask/alpha and review it carefully: legs, handles, white objects, gaps and floor can be wrong. Reject bad masks, provide a corrected mask/alpha and rerun preparation. Prepared.png is white RGB at 512px with 0.85 foreground ratio. This is photograph/object preparation, not ControlNet sketch refinement. The notebook supports changing one image path for suitable clean inputs; it cannot guarantee segmentation or recognizable reconstructions for arbitrary backgrounds/classes.

## Existing versus fresh Kaggle runtime

Runtime root remains /kaggle/working/sketch2shape-instantmesh. Versioned helpers are under final-notebook/<source-hash>/; existing root scripts and old outputs are not overwritten. An existing private interpreter is verified, never automatically reinstalled. A broken existing environment stops for diagnosis. Do not rerun installation merely to refresh an old marker.

A new notebook can have a different runtime; do not assume it shares the old notebook's /kaggle/working files. Keep the original notebook unchanged. In a fresh runtime, cell 6 stops without installing unless APPROVE_INSTALL=True after explicit approval. Fresh setup preserves the existing recipe, but the absent successful-run freeze means this is not guaranteed byte-identical to the earlier session. Check the new observed versions/smoke logs before approving weights/inference. Installation can require several GiB and the existing >=18 GiB free disk / >=10 GiB available RAM preflight. One T4 needs >=12 GiB free for inference; two T4s do not pool memory.

Attached Kaggle datasets appear under /kaggle/input and are used read-only. /kaggle/working is runtime storage: environments, caches, previews and runs must not be assumed to survive stopping or replacing a session. Download the run ZIP before stopping; preserve inputs/checkpoints as Kaggle datasets if desired. Dataset publication/uploads remain manual, never automatic. The exact save/persistence options depend on the Kaggle session; check its UI rather than relying on a Python path as proof of persistence. [Kaggle dataset tooling](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md).

## Outputs and verification

Each run saves input/preparation evidence, real multiview.png plus six views, run.json, stage logs and metrics, effective reconstruction config, mesh-report.json and validated model.glb/model.obj on success. It also records the currently observed runtime versions/freeze, pinned model manifest and final-worker hash. Stage timing includes loading; unavailable historical timings are not invented. Model validation does not establish recognizable shape. Use the working local studio and -Z-up for the known chair when visually inspecting it.

The final notebook/controller/worker-copy have local JSON/structure/Python syntax/source-bundle checks and nine lightweight regression tests for default-off behavior, exact fp16 ordering, environment reuse, missing-environment refusal, weight reuse without network, GPU approvals/reference preservation, unique scoped ZIPs and stale-selection clearing. The full local suite passed: **116 tests**. These are CPU/mocked tests only. No dependencies, checkpoint payloads, Kaggle session changes or actual GPU inference were performed locally by this consolidation. nbformat was not installed; no schema-validation package was installed merely for this task.

A failed new preparation/multiview attempt clears the previous preview/run selection so an older model cannot be mistaken for its result. Original notebook, inference scripts, frontend and chair asset hashes were checked unchanged.

## Recovery from the original 49-cell notebook

The original `instamesh.ipynb` was inspected read-only. Its cell 42 records inference exit code 0 for run `f329bf25d9ca470eab60ff35fd64399b`; this is historical evidence, NOT a test of this consolidated notebook on a fresh GPU.

Recovered and matched: bootstrap source/model manifests, requirements, `instantmesh_memory.py`, preparation script and shared CV/mesh utilities. The original session bootstrap predates the successful CUDA fix: the embedded final session preserves source-only PYTHONPATH, source cwd, system CUDA/nvcc and target include paths (successful original cell 15). The final worker matches the essential backup byte-for-byte and preserves the final component-by-component FP16 correction (original cells 40-42).

Installation log confirms torch 2.1.0+cu121, torchvision 0.16.0+cu121, nvdiffrast 0.3.1 and every declared requirements pin. Intermediate numpy 2.2.6/Pillow 12.3.0 were subsequently replaced by numpy 1.26.4/Pillow 10.4.0; do not copy the intermediate versions. Private Python recipe is 3.10.14, GCC major 12, CUDA compiler packages 12.1.105; the successful smoke used system /usr/local/cuda. Exact compiler builds/system CUDA version and complete final pip/Conda lock are not recoverable from the saved notebook. A fresh smoke and actual version capture remain mandatory.

Foreground limitation after reset: the old run's prepared image and corrected chair mask are NOT in the two-script backup or three-file chair output ZIP. Original cells 32-34 constructed a GrabCut proposal, removed low-saturation bright pixels in the lower 35% and eroded once before human review. That chair-specific heuristic is not silently reapplied. Attach the reviewed chair mask/isolated RGBA, or prepare and visually approve a new corrected mask. Opaque JPEG alone intentionally cannot pass preparation.

Fresh session order: sections 1-2; section 3 with both flags True; section 4 with CHECK_WEIGHTS=True and APPROVE_DOWNLOAD=True unless a verified model dataset supplies all files; section 5 with PREPARE_INPUT=True; inspect every leg/opening; section 6 with both flags True; review views; section 7 with both flags True; sections 8-9 to inspect and download ZIP. Keep each gate separate and stop on errors. No paid services, tokens or pooled T4 memory are used. Full weights: 5,704,110,689 bytes, SHA-256/length checked. Download the exported ZIP before ending the runtime.

Original notebook SHA-256: `b24be56292aabc539eee903493b44cabf9ca7ed623207f06335c689feb623ef4`. The original in Downloads was not edited. Its embedded recipe is recovered, not the reset runtime filesystem. The final notebook contains all source helpers, so upload only that notebook plus your real input image and reviewed mask (or isolated RGBA). Internet is needed for approved fresh installation and downloads.
