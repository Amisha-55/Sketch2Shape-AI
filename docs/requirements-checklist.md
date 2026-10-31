# Requirements traceability

Authority: all six pages of `ML Hackathon.pdf`, reread 2026-10-31. Budget constraint: user requires strictly INR 0. Status is based on executed verification, not code presence. Updated during development.

| PDF reference | Requirement / constraint | Component | Verification | Status |
|---|---|---|---|---|
| p1 challenge; p2 A; p4 constraints | Accept a single-view sketch via drawing OR image upload | preprocessing.py, api.py | 27-test baseline includes image upload route | partial: local utility works, complete generation absent |
| p2 A | Drawing tools: brush, eraser, reset | UI pending | Browser test pending | not started; p4 permits upload alone, user explicitly requires both |
| p2 A | Common image upload formats | preprocessing.py, api.py | PNG upload, invalid/animated/size tests pass; JPEG/WebP need explicit tests | partial |
| p2 A | Appropriate image preparation | preprocessing.py | Alpha, orientation/size handling, threshold/crop/edges tests | complete for tested utility behavior |
| p1; p2 A/B | Optional text guidance; generation without text | providers.py, pipeline.py | Optional prompt utility and capability guard tested; real generation absent | partial |
| p2 A | Clear accessible input-to-result interface; chatbot unnecessary | API/CLI; UI pending | API utilities tested; full workflow pending | partial |
| p2 B; p3 continuation | Interpret sketch and preserve structural cues; visual representation must remain related to sketch | preprocessing.py; free adapter pending | Input edges tested; actual fidelity inspection pending | partial |
| p2 B | Use prompt for appearance when available | refinement pending | No supported generative prompt route yet | blocked |
| p2 B; p4 pipeline | Refine image / foreground preparation where needed | OpenCV; learned refiner pending | No ControlNet equivalence claimed; direct inference test pending | partial; methods are flexible |
| p3 C | Genuine reconstruction component | free hosted provider pending | Real model call and exported mesh required | blocked |
| p3 C | Recognizable geometry and structure | generated output pending | Side-by-side input and multi-angle model inspection | blocked |
| p3 C/D | Meaningful depth/volume; no screenshot or flat plane substitute | mesh_validation.py | Rotated-plane and non-empty/non-finite checks pass; real output absent | partial |
| p3 C | Coherent surfaces and plausible proportions | output review pending | Human visual assessment, not just mesh statistics | blocked |
| p3 C | Materials/textures where supported | mesh_validation.py | Embedded-texture fixture validation passes; real texture quality absent | partial |
| p3 C | Asset usable in compatible 3D software | GLB validation | Test fixture reopening passes; real generated asset absent | partial |
| p3 D; p4 | At least one valid GLB OR OBJ | validator/CLI | Synthetic serialization tests only; submission requires real generation | blocked |
| p3 D | Basic mesh checks: opening, non-empty geometry, texture preservation | mesh_validation.py | Offline tests pass; service output pending | partial |
| p3 D | Interactive preview encouraged, not mandatory | UI pending | Rotate/zoom/pan browser check pending | not started; user explicitly requires it |
| p4 | 24-hour scope; working pipeline over optional polish | delivery order | Inference prioritized before major frontend | complete as current workflow constraint |
| p4 | Models/libraries allowed subject to licenses and event rules | backend-feasibility.md; zero-cost update pending | Official licensing review; no model run yet | partial |
| p4 | Disclose models, APIs, third-party components | requirements.txt; docs | Existing candidate assessment; actual run manifest pending | partial |
| p4 | Clear reproducible setup and execution | README.md; requirements.txt | Tests pass in installed environment; fresh venv not tested | partial |
| p4 | Manufacturing, engineering precision, production animation topology outside mandatory scope | README limitations | No such claims made | complete as scope constraint |
| p5 judging | Support fresh judge-provided input, not only canned outputs | generic input/pipeline | Offline arbitrary upload works; real unseen inference pending | blocked |
| p5 judging | Final file opens, has geometry and usable export | mesh_validation.py | Real artifact required | blocked |
| p5 judging | Quality compared with sketch and optional prompt | evaluation pending | Multiple real outputs and observed failure cases | blocked |
| p5 judging | Hardware assumptions/limitations reported | README.md | CPU-only Windows, Intel Iris Xe, approx 8GB documented | complete |
| p5 submission | Working end-to-end prototype; web/desktop/CLI permitted | project | Real reconstruction and full demo pending | blocked |
| p5 submission | Source for preprocessing, model integration and export | sketch2shape/ | Existing utilities tested; provider/export integration pending | partial |
| p5 submission | README: objective, architecture, dependencies, installation, execution, model choice, I/O | README.md | Documents utility milestone honestly; final run docs pending | partial |
| p5 submission | Report measured generation time, hardware/resources and limitations | run evidence pending | Offline test duration is not generation time | blocked |
| p5 submission | At least one real generated asset and example input/output | examples pending | No reconstruction asset exists | blocked |
| p5 submission | Document weights/services/configuration to reproduce | docs and .env.example | Free hosted configuration pending; no weights downloaded | partial |
| p5 submission | Demonstrate live pipeline and explain decisions | demo script pending | Fresh-sketch run required | blocked |
| p5 | Public website/deployment not required | local application | No publishing planned | complete as scope constraint |
| p6 rubric | Technical 25; quality 25; pipeline 20; reproducibility 15; documentation 15 | assessment priorities | No invented scores; real mesh remains priority | complete as recorded judging criteria |

## Suggested and optional choices

p4's ControlNet/Stable Diffusion, InstantMesh/Unique3D, rembg, PyTorch and Gradio/Streamlit are examples, not mandatory packages. A learned refinement stage may be optional if a verified alternative preserves the sketch. The user's current instruction explicitly requires drawing, upload, optional prompt, interactive viewer and a documented refinement alternative, even where the PDF permits a simpler implementation.

## Submission gate

Do not mark reconstruction, GLB export, fidelity, real generation timing or full demonstration complete until a newly supplied sketch has produced a downloaded mesh, the validator has accepted it, and a human has inspected its form/materials. Test fixtures and public demo outputs do not satisfy this gate.

## Current milestone ? 2026-10-31

The free Space adapter now exists in hf_provider.py/free_run.py and is verified by offline adapter tests. Anonymous TRELLIS.2 inference failed at the GPU-quota gate; the recorded attempt produced no mesh. Authenticated account verification succeeded, but quota inspection returned HTTP 403, so no authenticated inference was submitted.

The [current free-access report](free-inference-access.md) supersedes earlier candidate recommendations for this INR 0 project. Kaggle hardware-preflight code/notebook and six planning tests are added; 41 local tests pass. A real Kaggle allocation, model installation, newly supplied sketch reconstruction, output validation and visual review remain blocked or unverified. No reconstruction/export/submission requirement is promoted to complete.

## TripoSR preparation checkpoint

The user has allocated free Kaggle T4 x2 hardware. Python 3.13 compatibility has been reviewed and an approval-gated setup/inference notebook prepared; numerical helper tests pass. Pretrained inference, actual GLB delivery, visual fidelity, runtime measurements and the full demo remain unverified. See triposr-kaggle-compatibility.md. No submission requirement is marked complete solely from this preparation.
