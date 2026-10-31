# Free inference access checkpoint ? 2026-10-31

## Actual read-only Hugging Face results

- Replacement token authenticated successfully: HTTP 200 from the official whoami endpoint.
- Account metadata reported a personal user, isPro=false and zero organization memberships.
- ZeroGPU quota endpoint returned HTTP 403. The current token cannot establish remaining quota; this is not evidence of exhausted quota.
- No authenticated inference, billing changes, model download or paid request was performed.
- The user chose to continue with Kaggle without changing the token.
- Official TRELLIS.2 Space still reports RUNNING at revision ebf60b20fc5a4607f90a1c11c0aab0ceeda5429d; availability metadata does not establish quota or output quality.

The [official Hub guide](https://huggingface.co/docs/huggingface_hub/main/guides/manage-spaces) documents that fine-grained quota queries require the read-only Billing > Read billing usage and payment method status permission. The [ZeroGPU policy](https://huggingface.co/docs/hub/spaces-zerogpu) distinguishes Free-account quota from paid-tier overflow. No authenticated reconstruction was attempted while quota remained unverifiable.

## Kaggle feasibility

[NVIDIA's Kaggle guide](https://docs.nvidia.com/datascience/deployment/latest/platforms/kaggle/) describes selecting an available T4 x2 or P100 accelerator. Actual account eligibility, weekly quota and live allocation cannot be inspected from this workspace: no Kaggle credentials or account connection are configured. Hardware availability must be checked in the user's Kaggle notebook.

TripoSR's [official repository](https://github.com/VAST-AI-Research/TripoSR) documents about 6 GB VRAM for one image, so a suitably allocated GPU is a plausible candidate. Our hardware probe conservatively asks for at least 8 GiB total / 7 GiB free on ONE device and 8 GiB free working disk. These are planning margins, not measured TripoSR requirements. Two GPUs' memory is not automatically pooled.

Public model metadata verified that stabilityai/TripoSR is ungated, revision 5b521936b01fbe1890f6f9baed0254ab6351c04a. Its checkpoint is 1,677,246,742 bytes (~1.56 GiB); config.yaml is 987 bytes. Only metadata was retrieved. Upstream source revision inspected: 107cefdc244c39106fa830359024f6a2f1c78871. Code/weights are MIT according to the upstream model card/repository; retain notices and disclose use.

## Setup risks and output plan

- Old upstream dependency pins need checking against Kaggle's actual Python/PyTorch/CUDA environment. The first plan targets Python 3.10-3.12; other versions require review.
- torchmcubes is a compiled CUDA extension. Compatibility must be tested remotely before claiming successful setup.
- Initial geometry can use upstream GLB export with model-produced vertex colors.
- Texture baking needs xatlas and a headless OpenGL context. Upstream baking exports atlas geometry and texture separately; do not assume selecting a .glb suffix embeds texture.png. A deliberate TextureVisuals/material assembly and GLB reopening check are needed.
- Direct line-art fidelity is unknown. No filter is claimed to replace sketch-conditioned image generation.
- Model downloads and substantial remote dependency installation still require approval. No installation/inference cell is included in the preflight notebook.
- No Kaggle GPU has been allocated and no real GLB has been produced.

## Next concrete action

Open notebooks/kaggle_hardware_check.ipynb in Kaggle, select a FREE GPU accelerator, confirm available quota and enable Internet for the later setup stage. Run only the hardware cell and return kaggle-preflight.json (it contains hardware information, not credentials). The hardware probe itself performs no network access, installation or inference.

After hardware review, authorize the remote checkpoint/dependency downloads. Then run a newly supplied sketch, preserve all inputs/intermediates, measure actual runtime, download the real asset and run the existing trimesh validator. Existing source/tests/PDF traceability remain intact.
