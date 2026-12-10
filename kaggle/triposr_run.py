"""Offline Kaggle inference after separate setup/download approval gates."""
import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

from triposr_session import ROOT, CHECKPOINT_SHA, ensure_kaggle


def smoke():
    import numpy as np
    import torch
    import trimesh
    from omegaconf import OmegaConf
    from transformers import ViTConfig, ViTModel
    from tsr.system import TSR
    from sketch2shape.triposr_isosurface import MarchingCubeHelper
    if str(torch.__version__) != "2.11.0+cu128":
        raise RuntimeError("Setup replaced or failed to preserve Kaggle PyTorch.")
    tiny = ViTModel(ViTConfig(
        image_size=32, patch_size=16, hidden_size=32,
        num_hidden_layers=1, num_attention_heads=4, intermediate_size=64,
    )).eval()
    with torch.inference_mode():
        assert tiny(torch.zeros(1, 3, 32, 32)).last_hidden_state.shape == (1, 5, 32)
    assert OmegaConf.to_container(OmegaConf.create({"x": 3, "y": "${x}"}), resolve=True)["y"] == 3
    helper = MarchingCubeHelper(32)
    points = helper.grid_vertices
    density = 1 - (((points - torch.tensor([0.3, 0.5, 0.7])) /
                    torch.tensor([0.12, 0.2, 0.16])) ** 2).sum(-1)
    vertices, faces = helper(-density)
    test_mesh = trimesh.Trimesh(vertices.numpy(), faces.numpy(), process=False)
    assert test_mesh.volume > 0
    assert np.allclose(test_mesh.bounds.mean(0), [0.3, 0.5, 0.7], atol=0.02)
    assert "torchmcubes" not in sys.modules and "rembg" not in sys.modules
    with torch.inference_mode():
        probe = torch.ones(4, device="cuda:0") + 1
        assert probe.sum().item() == 8
    print("Import, tiny ViT, OmegaConf, CPU isosurface and CUDA arithmetic checks passed.")
    print("No pretrained reconstruction was run; synthetic density is smoke-test data only.")


def generate(input_path, resolution, seed, input_mode="sketch", *, foreground_mask=None):
    if foreground_mask is not None and input_mode != "photo":
        raise ValueError("--foreground-mask requires --input-mode photo.")
    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    from omegaconf import OmegaConf
    from tsr.system import TSR
    from sketch2shape.preprocessing import MAX_UPLOAD_BYTES
    from sketch2shape.triposr_inputs import save_prepared_input
    from sketch2shape.mesh_validation import validate_mesh_bytes
    from triposr_session import SOURCE_REV, MODEL_REV, DINO_REV
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("Seed must be an integer in [0, 2^31-1].")
    if resolution not in (128, 192, 256):
        raise ValueError("Choose extraction resolution 128, 192 or 256.")
    input_path = input_path.resolve()
    if not (input_path.is_relative_to("/kaggle/input") or
            input_path.is_relative_to("/kaggle/working/inputs")):
        raise ValueError("Select your sketch under /kaggle/input or /kaggle/working/inputs.")
    if input_path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError("Sketch exceeds the 10 MiB input limit.")
    checkpoint = ROOT / "model/model.ckpt"
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA:
            raise RuntimeError("Checkpoint hash mismatch; inference refused.")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info(0)[0] < 7 * 1024**3:
        raise RuntimeError("Need at least 7 GiB free on cuda:0.")
    torch.manual_seed(seed)
    np.random.seed(seed)
    output = ROOT / "runs" / uuid4().hex
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "started", "started_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": SOURCE_REV, "model_revision": MODEL_REV,
        "dino_config_revision": DINO_REV, "checkpoint_sha256": CHECKPOINT_SHA,
        "seed": seed, "resolution": resolution, "device": "cuda:0",
        "precision": "float32", "torch_version": str(torch.__version__),
        "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "isosurface_backend": "CPU scikit-image, predicted TripoSR density",
        "appearance": "model-predicted vertex colors; no UV texture baking",
        "input_mode": input_mode,
        "refinement": "none; direct CV-prepared sketch; fidelity unverified" if input_mode == "sketch" else "none; photograph with non-learned foreground preparation; fidelity unverified",
        "budget_inr": 0, "paid_apis_used": False, "timings_seconds": {},
    }
    started = time.perf_counter()
    def save():
        (output / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save()
    try:
        data = input_path.read_bytes()
        mask_data = None
        if foreground_mask is not None:
            mask_path = foreground_mask.resolve()
            if not (mask_path.is_relative_to("/kaggle/input") or mask_path.is_relative_to("/kaggle/working/inputs")):
                raise ValueError("Select a foreground mask under /kaggle/input or /kaggle/working/inputs.")
            if mask_path.stat().st_size > MAX_UPLOAD_BYTES:
                raise ValueError("Foreground mask exceeds 10 MiB.")
            mask_data = mask_path.read_bytes()
        prepared = save_prepared_input(data, input_mode, output, foreground_mask_data=mask_data)
        manifest["input_sha256"] = prepared.input_sha256
        manifest["prepared_sha256"] = prepared.prepared_sha256
        manifest["preprocessing"] = prepared.details
        manifest["timings_seconds"]["preprocessing"] = time.perf_counter() - started
        config = OmegaConf.load(ROOT / "model/config.yaml")
        OmegaConf.resolve(config)
        load_started = time.perf_counter()
        model = TSR(config)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model.renderer.set_chunk_size(4096)
        model.eval().to("cuda:0")
        torch.cuda.synchronize()
        manifest["timings_seconds"]["model_loading"] = time.perf_counter() - load_started
        image = Image.open(BytesIO(prepared.png)).convert("RGB")
        torch.cuda.reset_peak_memory_stats(0)
        inference_started = time.perf_counter()
        with torch.inference_mode():
            codes = model([image], device="cuda:0")
        torch.cuda.synchronize()
        manifest["timings_seconds"]["neural_inference"] = time.perf_counter() - inference_started
        extraction_started = time.perf_counter()
        with torch.inference_mode():
            mesh = model.extract_mesh(codes, has_vertex_color=True, resolution=resolution)[0]
        torch.cuda.synchronize()
        manifest["timings_seconds"]["density_query_extraction_color"] = time.perf_counter() - extraction_started
        export_started = time.perf_counter()
        model_bytes = mesh.export(file_type="glb")
        candidate = output / "candidate.glb"
        candidate.write_bytes(model_bytes)
        report = validate_mesh_bytes(model_bytes, "glb", require_texture=False)
        reopened = trimesh.load_scene(BytesIO(model_bytes), file_type="glb", process=False)
        color_meshes = sum(
            getattr(geometry.visual, "kind", None) == "vertex"
            and len(geometry.visual.vertex_colors) == len(geometry.vertices)
            for geometry in reopened.geometry.values() if isinstance(geometry, trimesh.Trimesh)
        )
        if color_meshes == 0:
            raise RuntimeError("Model-derived vertex colors did not survive GLB export.")
        candidate.rename(output / "model.glb")
        (output / "mesh-report.json").write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        manifest["timings_seconds"]["export_and_validation"] = time.perf_counter() - export_started
        manifest["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(0)
        manifest["mesh_report"] = report.to_dict()
        manifest["vertex_colored_meshes"] = color_meshes
        manifest["status"] = "validated"
        manifest["visual_review"] = "pending; inspect sketch fidelity and hidden geometry"
        print("Validated genuine model output:", output / "model.glb")
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error_type"] = type(exc).__name__
        print("Reconstruction failed; no successful asset claimed. Error type:", type(exc).__name__)
        raise
    finally:
        manifest["timings_seconds"]["total_excluding_checkpoint_download"] = time.perf_counter() - started
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        print("Evidence:", output / "run.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--resolution", type=int, default=192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input-mode", choices=("sketch", "photo"), default="sketch")
    parser.add_argument("--foreground-mask", type=Path, help="Photo-only binary PNG: white keeps chair, black removes background.")
    args = parser.parse_args()
    ensure_kaggle()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.smoke:
        smoke()
    elif args.input is None:
        parser.error("Specify --input with a fresh sketch path.")
    else:
        generate(args.input, args.resolution, args.seed, args.input_mode, foreground_mask=args.foreground_mask)
