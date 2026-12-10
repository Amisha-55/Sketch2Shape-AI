# TripoSR on Kaggle Python 3.13 / PyTorch 2.11 / CUDA 12.8

Assessment date: 2026-10-31. The hardware below was reported by the user after running our preflight: Linux, Python 3.13.15, PyTorch 2.11.0+cu128, two T4 GPUs with approximately 14.46 GiB free each, and approximately 19.5 GiB working disk free. We have not executed the new setup or pretrained reconstruction in that Kaggle session.

## Decision

Keep Kaggle's Python/PyTorch/CUDA environment. Create a Kaggle-only virtual environment inheriting its installed GPU PyTorch, constrain torch to 2.11.0+cu128, and use modern candidate Python dependencies. Replace only the isosurface extraction backend with CPU scikit-image through a reviewed contextual patch. Neural reconstruction and vertex colors still come from actual pretrained TripoSR. No extrusion, template mesh or procedural model substitutes for the model.

The original Windows dependency file/environment and all existing implementation remain unchanged.

## Compatibility review

| Component | Finding | Notebook treatment |
|---|---|---|
| T4 / CUDA 12.8 | User verified CUDA operation and ample memory on each device. GPU memory is not pooled. | Use cuda:0 only, float32; no bfloat16, xformers or custom FlashAttention installation. |
| Native torchmcubes | Current metadata lists Python 3.13. Its CMake build needs a working CUDA compiler/toolkit, compatible host compiler, PyTorch headers and correct GPU architecture. torch.version.cuda does not prove nvcc is installed. | Do not build it on the critical path. CPU extraction avoids this ABI/toolchain risk. Native building remains unverified. |
| Upstream Pillow 10.1.0 / tokenizers 0.14.x | Official PyPI files inspected: no cp313/abi3 Linux x86-64 wheel for Pillow 10.1.0 or tokenizers 0.14.1. Transformers 4.35.0 requires tokenizers >=0.14,<0.15. | Avoid blindly installing upstream requirements.txt. |
| Candidate binary packages | Official release metadata shows cp313 or compatible abi3 Linux wheels for NumPy 2.3.4, SciPy 1.16.3, Pillow 12.2.0, scikit-image 0.26.0, tokenizers 0.22.2. Transformers 4.57.6 has a pure-Python wheel. | Exact candidate direct pins are in kaggle/triposr-requirements.txt. Wheel availability is not proof of complete runtime compatibility. |
| OmegaConf 2.3.0 | Pure Python; its antlr4-python3-runtime 4.9.3 dependency has no published wheel. | Explicit small pure-Python build using pinned setuptools/wheel. Validate interpolation/imports before downloading the checkpoint. No CUDA compilation. |
| Transformers / optional inherited libraries | Modern ViT API must load the old checkpoint strictly; inherited torchvision/audio packages might cause import errors. | Run a tiny randomly initialized ViT and TripoSR import checks first. Stop on any failure; do not download weights or silently downgrade PyTorch. |
| rembg | Upstream utilities import it even for workflows that do not call background removal. It can add ONNX/model downloads and can remove line-art strokes. | Contextual patch makes the import lazy. Direct CV-prepared sketches do not invoke it. This is not semantic segmentation. |
| Texture baking | Requires xatlas/OpenGL and deliberate texture embedding. | First GLB preserves model-predicted vertex colors. UV image textures are deferred and not claimed. |
| PyTorch checkpoint loading | New torch versions default to weights-only loading. | Explicit weights_only=True; verify exact checkpoint SHA-256; strict state-dict loading; never fall back to unsafe pickle loading. |

Primary sources: [TripoSR source](https://github.com/VAST-AI-Research/TripoSR), [upstream requirements](https://github.com/VAST-AI-Research/TripoSR/blob/main/requirements.txt), [torchmcubes build metadata](https://github.com/tatsy/torchmcubes/blob/master/pyproject.toml), [torchmcubes CMake](https://github.com/tatsy/torchmcubes/blob/master/CMakeLists.txt), [PyTorch extension requirements](https://docs.pytorch.org/docs/stable/cpp_extension.html), [scikit-image extraction](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes), [Transformers candidate](https://pypi.org/project/transformers/4.57.6/), and the official PyPI release JSON endpoints for each pinned dependency.

## Reproducibility and source changes

Pinned TripoSR code: 107cefdc244c39106fa830359024f6a2f1c78871.
Pinned model: stabilityai/TripoSR revision 5b521936b01fbe1890f6f9baed0254ab6351c04a.
Pinned DINO config: facebook/dino-vitb16 revision f205d5d8e640a89a2b8ef0369670dfc37cc07fc2.

The notebook contains the project preprocessing/mesh validator, numerical helper, scripts, dependency pins and contextual compatibility patch. It is self-contained; do not upload .env or credentials. Git apply --check validates upstream context; before/after SHA-256 checks prove the intended files were patched. Model configuration uses a pinned local DINO config; no separate DINO weights download occurs.

Only small source files under tsr plus LICENSE/README are downloaded, not the repository's demo assets. Source/weights retain upstream MIT attribution. The scikit-image library and other packages retain their own licenses. Our extraction helper is disclosed as our implementation; its ellipsoid tests are numerical fixtures, never submission assets.

## Approval gates and download scope

1. **Setup gate (default false):** Kaggle-only virtual environment, pinned Python packages and transitive dependencies from public PyPI, a small pure-Python antlr build, and pinned upstream source. It retains the existing torch/CUDA build. Package download size depends on what Kaggle already provides; pip-resolution.json records resolved artifacts. No checkpoint is downloaded here.
2. **Checkpoint gate (default false):** only after all setup smoke checks pass, download model.ckpt: **1,677,246,742 bytes (~1.56 GiB)**, config.yaml: 987 bytes, DINO config.json: 454 bytes. Checkpoint SHA-256: 429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee.
3. **Inference control (default false):** user chooses a new image path under /kaggle/input or /kaggle/working/inputs. Reconstruction runs offline against local weights. No paid inference endpoints, billing setup, saved tokens or cloud service subscriptions are used.

Do not turn these flags on until the corresponding approval has been given. No checkpoint or substantial package installation has been performed by Codex during notebook preparation.

## Execution and evidence

Import notebooks/kaggle_triposr_reconstruction.ipynb into the free Kaggle GPU session with Internet enabled. Bootstrap writes only the notebook's source bundle under /kaggle/working/sketch2shape-triposr. Approve/run setup; inspect setup-status.json and installed-packages.json. A failed import/CUDA smoke check is a blocker, not successful reconstruction.

After separate checkpoint approval, download/verify weights. Select a fresh sketch and run inference. Outputs use a new UUID directory. The model file is promoted from candidate.glb to model.glb only after reopening, depth/non-empty checks, and vertex-color preservation checks pass.

run.json records input hashes, revisions, seed, environment, peak CUDA memory, and separate preprocessing, model-loading, neural inference, density-query/extraction/color, export/validation and total times. Installation/download times are not presented as inference latency. mesh-report.json records integrity statistics; human multi-angle fidelity inspection is still required.

## Actual verification and limitations

Local numerical tests verify off-center anisotropic density extraction, xyz orientation, outward face winding, finite geometry and failure on absent surfaces. These tests use CPU PyTorch already installed on Windows and do not execute reconstruction or install packages. Contextual patch application and Python/notebook syntax checks are performed before delivery.

The full Kaggle dependency installation, transformer/checkpoint compatibility, first model output, direct-line-art fidelity and GPU timing remain unverified until the notebook is run. A package wheel existing is not a runtime success. The notebook refuses to run setup or inference on Windows.

## Venv bootstrap follow-up

Gate 1 failed at ensurepip before dependency installation. The underlying stderr was not shown, so its root cause is unverified. The revised notebook captures it in venv-diagnostics.json and provides default-off, project-only host-pip recovery after review. See [retry instructions](kaggle-venv-recovery.md). The checkpoint and inference gates remain closed.
