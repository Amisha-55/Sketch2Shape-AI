# Repository organization and demo audit

Audited 2026-11-01 (Asia/Calcutta). Scope included root configuration, all first-party Python/frontend source and tests, notebook bundles, documentation, input/attempt assets and ignored output locations. Dependency/vendor directories were inventoried as generated content, not reorganized. Secret file contents were not inspected.

## Findings and decisions

- Source is already organized by execution boundary: sketch2shape/ for local Python/API, frontend/ for React, kaggle/ and notebooks/ for GPU work. Keep those paths; moving them would break source bundles/imports for no demo benefit.
- Local entry point is python -B -m uvicorn sketch2shape.api:app. Built frontend is mounted at /ui/ only if frontend/dist exists on startup. frontend/src/main.tsx renders App; package.json defines build/dev/test:e2e. Vite base is /ui/ and its dev /api proxy points to localhost:8000.
- Python 3.13.7, Node 22.17.1 and npm 11.5.2 are present. Existing frontend dependencies/dist exist; root .venv does not. Keep startup on the existing tested python rather than documenting a nonexistent virtual environment.
- A current localhost:8000 server responds with manual_gpu_handoff. It does not perform pretrained inference. Existing /health and /preprocess APIs are preserved.
- The exhaustive workspace asset search, including ignored outputs, found only explicitly synthetic browser fixtures under frontend/test-results and outputs/browser-test-jobs. No genuine chair GLB/OBJ/multiview or downloaded ZIP was present at the start of the audit. These fixtures must not become demo AI outputs.
- New canonical location for the user's genuine externally generated evidence: examples/generated/instantmesh-chair/. Keep the original ZIP, model.glb, model.obj, multiview.png and any available logs/manifests together. No placeholder model is created.
- Authored 2D inputs stay in examples/inputs. Failed earlier service evidence stays in examples/attempts. Local runtime copies stay in ignored outputs/app-jobs; browser fixtures stay in their separate test locations.
- No source, notebook, experimental result or secret was deleted/moved. No dependency installation, model download or Kaggle environment change is part of this organization increment.

## Documentation map

| Document | Purpose |
|---|---|
| ../README.md | Current startup, demo workflow, architecture, limits and troubleshooting |
| verification.md | Append-only execution/test history; older milestones are historical |
| requirements-checklist.md | PDF requirement traceability |
| instantmesh-kaggle.md | Gated Zero123++/InstantMesh setup and inference |
| instantmesh-runtime-fix.md | Successful runtime settings and smoke-only status refresh |
| hackathon-demo.md | Manual GPU handoff and optional gated ControlNet stage |
| photo-mask-correction.md | Human-corrected photo masks / alpha preparation |
| triposr-photo-diagnostic.md | Preserved photo diagnostic and transfer instructions |
| triposr-kaggle-compatibility.md | Preserved Python 3.13 TripoSR compatibility assessment |
| kaggle-venv-recovery.md | Previous ensurepip/bootstrap issue |
| backend-feasibility.md, free-inference-access.md | Historical hosted-service feasibility and free-access evidence |

The user now reports genuine Zero123++/InstantMesh chair generation succeeded in Kaggle. Older pending-inference notes remain useful history; do not treat them as the current report or infer unprovided timings/geometry statistics. Local chair import/render verification must wait for the actual asset. The production viewer stays empty until import.

## Genuine chair received during the audit

The user copied model.glb, model.obj, multiview.png and sketch2shape-chair-final.zip into the canonical folder during this audit. The archive contains those three outputs only; no run logs/metrics were supplied. Both formats pass the existing validator with 27904 vertices, 55808 triangles and watertight rank-3 geometry. The actual chair was imported through the existing local API and rendered/interacted with in headless Chrome. GLB download hash matches the supplied original. Negative-Z-up display makes this particular export upright; only viewer group rotation changes, never source or exported bytes. A small explicit up-axis selector was the only required application adjustment. Source code organization/import paths and model pipelines are unchanged. validation.json and outputs/demo-verification/ retain measured evidence; no missing GPU measurements were invented.

## Files changed in this audit

- README.md: replaced obsolete milestone text with actual Windows startup/demo instructions and limitations.
- docs/project-audit.md and docs/verification.md: organization decisions, evidence and actual checks.
- examples/README.md and examples/inputs/README.md: separate authored inputs, historical attempts and genuine generated output.
- examples/generated/instantmesh-chair/README.md and validation.json: real output handling and measured hashes/geometry.
- frontend/src/Viewer.tsx and frontend/src/style.css: display-only Y/Z/negative-Z up-axis selection for imported models.
- frontend/tests/studio.spec.ts: exercise the orientation selection in the existing browser test.
- outputs/demo-verification/: real-chair screenshots/import report (local runtime evidence, ignored by Git).

The four user-supplied originals are unchanged. No source/API path or notebook bundle changed, no legacy experiment was removed, and no dependencies were installed. Final regression: 107 Python tests, production frontend build and 3 browser tests passed.
