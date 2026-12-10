"""Real pinned Zero123++ / InstantMesh-large worker. Never auto-downloads weights."""
import argparse
import json
import os
from pathlib import Path
import time
import types

from instantmesh_session import ROOT, manifest


def smoke():
    import trimesh
    assert callable(trimesh.load_scene), "Mesh validator API unavailable"
    import torch
    import torchvision
    import nvdiffrast.torch as dr
    from src.models.lrm_mesh import InstantMesh
    from zero123plus.pipeline import Zero123PlusPipeline
    if str(torch.__version__) != "2.1.0+cu121" or torch.version.cuda != "12.1":
        raise RuntimeError("Unexpected private GPU stack.")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError("Expected a T4 CUDA device.")
    context = dr.RasterizeCudaContext(device="cuda")  # Compiles actual extension now, before model approval.
    pos = torch.tensor([[[-0.5,-0.5,0,1],[0.5,-0.5,0,1],[0,0.5,0,1]]], device="cuda", dtype=torch.float32)
    tri = torch.tensor([[0,1,2]], device="cuda", dtype=torch.int32)
    rast, _ = dr.rasterize(context, pos, tri, resolution=[16, 16])
    if not torch.any(rast[...,3] > 0): raise RuntimeError("Rasterizer smoke failed.")
    print("Python/torch/torchvision/Zero123/InstantMesh imports and actual CUDA rasterization passed; no pretrained inference.")


def multiview(output):
    import torch
    from diffusers import UNet2DConditionModel, EulerAncestralDiscreteScheduler
    from zero123plus.pipeline import Zero123PlusPipeline
    from PIL import Image
    weights = ROOT / "weights"; base = weights / "zero123plus"
    unet = UNet2DConditionModel.from_config(base / "unet/config.json")
    unet.load_state_dict(torch.load(weights / "instantmesh/diffusion_pytorch_model.bin",
                                    map_location="cpu", weights_only=True), strict=True)
    pipeline = Zero123PlusPipeline.from_pretrained(str(base), unet=unet,
                 torch_dtype=torch.float16, local_files_only=True)
    pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(pipeline.scheduler.config, timestep_spacing="trailing")
    for component in pipeline.components.values():
        if isinstance(component, torch.nn.Module):
            component.to(dtype=torch.float16)
    pipeline = pipeline.to("cuda")
    pipeline.enable_vae_slicing()
    torch.manual_seed(42)
    with torch.inference_mode():
        result = pipeline(Image.open(output / "input/prepared.png").convert("RGB"), num_inference_steps=75).images[0]
    if result.size != (640, 960): raise RuntimeError("Unexpected Zero123++ six-view layout.")
    result.save(output / "multiview.png")
    for row in range(3):
        for col in range(2): result.crop((col*320,row*320,(col+1)*320,(row+1)*320)).save(output / f"view-{row*2+col}.png")


def reconstruct(output):
    import numpy as np
    import torch
    from PIL import Image
    from omegaconf import OmegaConf
    from torchvision.transforms import v2
    from src.utils.train_util import instantiate_from_config
    from src.utils.camera_util import get_zero123plus_input_cameras
    from src.utils.mesh_util import save_obj, save_glb
    from instantmesh_memory import geometry_in_chunks
    from sketch2shape.mesh_validation import validate_mesh_file
    config = OmegaConf.load(ROOT / "source/configs/instant-mesh-large.yaml")
    config.model_config.params.encoder_model_name = str(ROOT / "weights/dino")
    model = instantiate_from_config(config.model_config)
    state = torch.load(ROOT / "weights/instantmesh/instant_mesh_large.ckpt", map_location="cpu", weights_only=True)["state_dict"]
    state = {k[14:]: v for k,v in state.items() if k.startswith("lrm_generator.")}
    model.load_state_dict(state, strict=True); del state
    model = model.eval().to("cuda")
    model.init_flexicubes_geometry("cuda", fovy=30.0)
    def chunked(self, planes, coordinates, indices):
        sdf, deformation, weight = geometry_in_chunks(self, planes, coordinates, indices)
        interior = sdf.reshape(1, 129, 129, 129)[:,1:-1,1:-1,1:-1]
        if not torch.isfinite(sdf).all() or not ((interior > 0).any() and (interior < 0).any()):
            raise RuntimeError("Predicted SDF has no interior crossing; refuse upstream forced empty-shape correction.")
        return sdf, deformation, weight
    model.synthesizer.get_geometry_prediction = types.MethodType(chunked, model.synthesizer)
    array = np.asarray(Image.open(output / "multiview.png").convert("RGB"), dtype=np.float32) / 255
    images = torch.from_numpy(array).permute(2,0,1).reshape(3,3,320,2,320).permute(1,3,0,2,4).reshape(6,3,320,320)
    images = images.unsqueeze(0).to("cuda")
    images = v2.functional.resize(images, 320, interpolation=3, antialias=True).clamp(0,1)
    cameras = get_zero123plus_input_cameras(batch_size=1, radius=4.0).to("cuda")
    (output / "effective-config.json").write_text(json.dumps(OmegaConf.to_container(config, resolve=True), indent=2))
    with torch.inference_mode():
        planes = model.forward_planes(images, cameras)
        vertices, faces, colors = model.extract_mesh(planes, use_texture_map=False, **config.infer_config)
    save_obj(vertices, faces, colors, str(output / "candidate.obj"))
    save_glb(vertices, faces, colors, str(output / "candidate.glb"))
    report = validate_mesh_file(output / "candidate.glb", require_texture=False)
    validate_mesh_file(output / "candidate.obj", require_texture=False)
    (output / "mesh-report.json").write_text(json.dumps(report.to_dict(), indent=2))
    (output / "candidate.glb").rename(output / "model.glb")
    (output / "candidate.obj").rename(output / "model.obj")
    print("Genuine model geometry validated; human chair recognition review remains required.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=["smoke","multiview","reconstruct"])
    parser.add_argument("--run", type=Path); parser.add_argument("--approve-gpu", action="store_true")
    args = parser.parse_args()
    if args.stage == "smoke": smoke()
    else:
        if not args.approve_gpu: raise RuntimeError("Explicit GPU inference approval required.")
        if not args.run.resolve().is_relative_to(ROOT / "runs"): raise RuntimeError("Invalid run directory.")
        import torch
        torch.manual_seed(42)
        if torch.cuda.mem_get_info(0)[0] < 12 * 1024**3: raise RuntimeError("Need >=12 GiB free on GPU 0.")
        torch.cuda.reset_peak_memory_stats(); started = time.perf_counter()
        record = {"stage": args.stage, "status": "started"}
        try:
            if args.stage == "multiview": multiview(args.run)
            else: reconstruct(args.run)
            torch.cuda.synchronize(); record["status"] = "completed"
        except Exception as exc:
            record.update(status="failed", error_type=type(exc).__name__); raise
        finally:
            record.update(seconds=time.perf_counter()-started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(), gpu=torch.cuda.get_device_name(0))
            (args.run / (args.stage+"-metrics.json")).write_text(json.dumps(record, indent=2))
