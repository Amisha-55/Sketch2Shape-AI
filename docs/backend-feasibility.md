# Hosted reconstruction feasibility assessment

Assessed 2026-10-31, Asia/Calcutta. Official vendor documentation, model repositories and live public metadata only. **No inference request was submitted; none of the listed generation times or quality claims are our measurements.** Website balances are never treated as API balances.

## Recommendation

**Primary: fal-hosted TRELLIS (`fal-ai/trellis`) after approval of a small capped spend.** It documents textured GLB, a queue API, $0.02 per generation and no subscription. This is the lowest published fixed per-generation price among the verified options here, with relatively simple integration and MIT upstream code. It still needs an API account, actual available credits, and a rough-sketch quality test. Minimum account top-up requirements were not verified.

**Fallback: Tripo H3.1 API, using trial credits only if the account actually receives them and submission rights are acceptable.** Its API pricing documentation advertises 300 credits over two weeks, but newer pricing pages omit that offer. Confirm the developer-console balance/expiry before any generation; do not assume the promotion is universally available. Free-use ownership and distribution implications need resolving before using outputs in the submission.

For a strictly zero-spend exploratory test, Microsoft's live TRELLIS.2 Space is promising. It is not a reliable sole judging backend: small shared quotas, multiple GPU stages and session state are material risks. Replicate TRELLIS is an additional inexpensive paid alternative with version-pinned reproducibility.

These recommendations weigh financial and setup risk; there is no measured quality winner yet. No backend bypasses the Phase 1 real-mesh gate.

## Access, billing and 24-hour practicality

| Option | Programmatic access | API-specific free/paid status | Hackathon assessment |
|---|---|---|---|
| Meshy direct | Authenticated REST task API | Paid Pro-or-higher API access; Free website credits do not unlock API access. Standard textured generation commonly costs 30 credits; cheaper model tiers exist. | Technically practical, but subscription/account cost is unnecessary before cheaper routes are tested. |
| Tripo direct H3.1 | Authenticated REST v3 upload, generation and task-query APIs | API docs advertise 300 trial credits over two weeks. New pricing: $0.01/credit, 30 credits for standard textured image-to-3D. Studio and API billing are separate. Actual trial eligibility unverified. | Good candidate for a free first test if the developer balance is granted. Version changes and rights need attention. |
| fal TRELLIS / TRELLIS.2 | Authenticated queue/REST and Python client | TRELLIS $0.02/generation; TRELLIS.2 $0.25/$0.30/$0.35 at 512/1024/1536 settings. Do not confuse TRELLIS.2's $0.05 billing unit with whole-request price. No guaranteed universal free API grant established. | Low setup burden; strongest low-cost paid path. A key and spend approval are still needed. |
| Replicate firtoz/TRELLIS | Authenticated prediction API, model-version selection | Approximately $0.045/run, input-dependent. Selected models have limited free trials, but no usable free API allowance for this deployment was established. Treat as paid. | Practical and inexpensive; community deployment adds maintenance risk. |
| Replicate Tencent Hunyuan3D-2 | Authenticated prediction API | Approximately $0.12/run, input-dependent. No verified free API grant for this model. | Practical compute hosting; more restrictive upstream license and exact deployment texture behavior need checking. |
| Hugging Face Microsoft TRELLIS.2 / Tencent Hunyuan3D-2 Spaces | Live Gradio schemas expose generation/export endpoints | Shared ZeroGPU quota applies to API calls too: documented 2 min unauthenticated, 5 min free account/day. PRO can consume prepaid credits after quota; no automatic paid use is authorized here. | Both running at read-only inspection, but quota/queue limits and no completion guarantee make them experimental fallbacks. |

Billing/access sources: [Meshy API](https://www.meshy.ai/api), [Tripo API trial pricing](https://docs.tripo3d.ai/get-started/pricing.html), [current Tripo API pricing](https://developers.tripo3d.ai/en/pricing), [Tripo separate billing FAQ](https://docs.tripo3d.ai/other/support-faq.html), [fal TRELLIS](https://fal.ai/models/fal-ai/trellis), [fal TRELLIS.2](https://fal.ai/models/fal-ai/trellis-2), [Replicate TRELLIS](https://replicate.com/firtoz/trellis), [Replicate Hunyuan](https://replicate.com/tencent/hunyuan3d-2), [Replicate billing](https://replicate.com/docs/topics/billing), [ZeroGPU quotas](https://huggingface.co/docs/hub/spaces-zerogpu), [API quota accounting](https://huggingface.co/docs/huggingface_hub/main/guides/manage-spaces).

## Sketch support and portable textured output

| Option | Rough line art | Textured output |
|---|---|---|
| Meshy | Official product docs explicitly include sketches. This is not an API-specific guarantee for arbitrary scribbles. Try conservative preprocessing first; refinement is conditional on actual fidelity. | API supports textures/PBR and GLB/OBJ export. Texture prompt can guide appearance. |
| Tripo | Official sketch page explicitly claims rough pencil sketches and digital line art. API docs accept images and offer autofix; exact rough-sketch quality remains untested. | Default GLB plus optional texture/PBR. OBJ available through conversion, which costs additional credits. |
| fal TRELLIS / .2 | Image input is documented; no explicit rough-line-art reliability guarantee found. A sketch-conditioned refinement stage may be necessary, especially for appearance/material control. | TRELLIS documentation states textured GLB. TRELLIS.2 returns `model_glb` explicitly. Do not trust the TRELLIS schema's generic PNG example as a format guarantee: inspect the actual downloaded bytes. |
| Replicate TRELLIS | Deployment accepts images; rough sketch fidelity is not established. Refinement may be needed. | Deployment documents GLB with textures. No OBJ requirement because GLB is sufficient. |
| Replicate Hunyuan3D-2 | Image-conditioned model; rough sketch behavior not established. | Upstream supports textured meshes; the hosted deployment title/README alone does not prove its default response contains textures. Keep this option conditional until its exact version/schema and output pass validation. |
| HF TRELLIS.2 | No specific line-art guarantee found. Its automatic background removal can discard open line art; inspect the intermediate. | GLB extraction is a separate session-linked GPU stage after geometry/texture generation. Preserve session state. |
| HF Hunyuan3D-2 | No specific line-art guarantee found. | Live schema exposes `/generation_all` and `/on_export_click` with GLB default. Export texture defaults false: explicitly enable it and validate the downloaded asset. |

Sources: [Meshy sketch input](https://docs.meshy.ai/en/webapp/image-to-3d), [Meshy API](https://docs.meshy.ai/en/api/image-to-3d), [Tripo rough sketches](https://www.tripo3d.ai/features/image-to-3d-model/from-sketch), [Tripo image API](https://developers.tripo3d.ai/en/docs/generation-image-to-model/standard), [Tripo conversion](https://developers.tripo3d.ai/en/docs/models-convert), [fal TRELLIS API](https://fal.ai/models/fal-ai/trellis/api), [fal TRELLIS.2 API](https://fal.ai/models/fal-ai/trellis-2/api), [TRELLIS.2 Space source](https://huggingface.co/spaces/microsoft/TRELLIS.2/blob/main/app.py), [Hunyuan repository](https://github.com/Tencent-Hunyuan/Hunyuan3D-2). The live schema URLs and probe results are in [verification.md](verification.md).

No image-only reconstruction API should silently ignore an appearance prompt. Our interface has an explicit prompt capability and separate image-refinement stage. Free OpenCV preparation supplies structure but does not generate missing surface appearance. Any hosted refinement has its own billing/license/access requirements.

## Latency and rate limits

| Option | Documented latency, not measured by us | Documented limits |
|---|---|---|
| Meshy | September 2026 API medians: Meshy 7.1 approximately 75 s mesh-only, 2 min with 2K textures. PBR adds 30-60 s; queues vary. | Pro: 20 requests/s, 10 concurrent tasks. Polling counts. Honor Retry-After; otherwise 5 s polling. |
| Tripo H3.1 | Approximately 40 s untextured / 120 s textured on its developer model page; no completion SLA established. | Current v3 defaults: 10 H-series tasks, 5 P-series tasks, 1 image-generation task. Endpoint-specific request limits are returned in headers; no universal numeric RPS is given on that page. |
| fal TRELLIS / .2 | No exact hosted completion guarantee found. TRELLIS.2 upstream H100 benchmarks are 3/17/60 s at 512/1024/1536, excluding hosted queue/session/export overhead; do not present these as fal timings. | New accounts: 2 concurrent requests, queued beyond that; increases with purchased credit. |
| Replicate TRELLIS | Typical 32 s on A100 80GB, according to the deployment page; cold starts/queues add variability. | General API: create 600/min, other calls 3000/min. Granted-credit accounts without payment method: 1/s and max 6/min. |
| Replicate Hunyuan3D-2 | Typical 125 s on L40S, input-dependent. | Same platform API limits, with account/credit throttling. |
| HF Spaces | No hosted latency or queue SLA established. TRELLIS.2 source allocates up to 120 s to generation and another 120 s to extraction; these are allocation declarations, not measured runtime. | Shared daily GPU quotas and queue priority. Multiple GPU stages/background removal can exhaust a free account's quota. Schema access does not reserve compute. |

Sources: [Meshy lifecycle/timings](https://docs.meshy.ai/en/api/task-lifecycle), [Meshy limits](https://docs.meshy.ai/en/api/rate-limits), [Tripo H3.1](https://developers.tripo3d.ai/en/models/v3-1), [Tripo v3 limits](https://developers.tripo3d.ai/en/docs/rate-limits), [fal limits](https://docs.fal.ai/model-apis/faq), [Replicate limits](https://replicate.com/docs/topics/predictions/rate-limits), [TRELLIS.2 benchmark](https://github.com/microsoft/TRELLIS.2), and the model/Space sources above.

## Licensing, attribution and reproducibility

- **Meshy:** proprietary hosted model. Paid-plan output ownership is described in its terms; free website output requires CC BY 4.0 attribution and is not evidence of free API access. Disclose Meshy/model version, store inputs/settings/results locally, and preserve generated metadata. Non-Enterprise API assets are deleted after three days under current terms. [Terms](https://www.meshy.ai/terms-of-use)
- **Tripo:** proprietary model. Free-user terms reserve input/output rights to Tripo; paid-user terms differ. Help/marketing summaries are inconsistent about free commercial rights, so do not assert unrestricted submission or redistribution rights for trial output. Developer terms also restrict making the foundation-model service available to third parties without authorization; confirm permitted hackathon demonstration/use before relying on it for judges. Disclose exact model/texture versions. [Developer terms](https://developers.tripo3d.ai/en/terms), [rights guide](https://www.tripo3d.ai/help/privacy-policy/how-to-use-tripo-models-commercially)
- **TRELLIS / TRELLIS.2:** upstream code is MIT; TRELLIS.2 model card also marks weights MIT. Retain applicable Microsoft copyright/license notices when redistributing covered code/weights, credit the model and hosting provider in the submission, and distinguish model licenses from provider terms and input/output rights. fal marks these endpoints for commercial use. Replicate's firtoz deployment is community-maintained, not Microsoft's official deployment. [TRELLIS license](https://github.com/microsoft/TRELLIS/blob/main/LICENSE), [TRELLIS.2 license](https://github.com/microsoft/TRELLIS.2/blob/main/LICENSE), [weight card](https://huggingface.co/microsoft/TRELLIS.2-4B)
- **Hunyuan3D-2:** source-available Tencent Community License, not a generic MIT/Apache grant. It excludes the EU, UK and South Korea, restricts use of outputs to improve other AI models, and has distribution/notice conditions. India is not among the excluded territories, but that does not make worldwide submission distribution unrestricted. Use the exact version's license rather than assuming all Hunyuan releases share terms. [License](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE)
- **Hosted demos:** public source access helps inspection but does not promise stable deployment. TRELLIS.2's Space also calls BRIA background removal; inspect that dependency's terms or avoid its preprocessing endpoint when supplying a suitable prepared image. Record Space revision and all stages used. A pinned model version/seed improves reproducibility but cannot guarantee identical hosted results or perpetual access.
- **All providers:** record original/prepared/refined image hashes, prompt, parameters, seed when supported, task ID, model/version, timestamps, reported credits, downloaded artifact hash, mesh report and rendered inspection. Account credentials remain outside Git. A demonstration must include fresh generation, not only stored results.

## Completed without inference or paid access

Provider-independent input/CV preparation, prompt validation, settings, async contracts, registry, local utility API/CLI, resumable polling and mesh validation are implemented. All 27 offline tests passed. No network adapter or real output is bundled. The registry fails explicitly until an adapter is installed.

Still required: a chosen/authorized service, usable API credentials/quota, provider adapter implementation, an actual sketch-to-textured-mesh run, fidelity inspection and real timing/sample artifacts. Full UI work remains behind that gate. No funds were spent on inference, no credits purchased, and no model weights downloaded.
