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
