"""Gated genuine SD1.5 + ControlNet Scribble, reusing the private InstantMesh env."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from uuid import uuid4
import zipfile
from instantmesh_session import ROOT, ensure_kaggle, fetch, child_env, sha_file

HERE=Path(__file__).resolve().parent


def download(approved):
    if not approved: raise RuntimeError("ControlNet weight download requires separate approval.")
    ensure_kaggle()
    if json.loads((ROOT/"setup-status.json").read_text())["status"]!="imports_cuda_rasterizer_passed":
        raise RuntimeError("Resolve the existing Gate 1 smoke failure first; do not reinstall automatically.")
    import shutil
    manifest=json.loads((HERE/"controlnet-manifest.json").read_text())
    if shutil.disk_usage(ROOT).free < manifest["total_bytes"]+2*1024**3:
        raise RuntimeError("Insufficient disk for ControlNet plus 2 GiB headroom.")
    for item in manifest["files"]:
        print("Download/verify",item["group"],item["path"],item["bytes"],flush=True)
        fetch(f"https://huggingface.co/{item['repo']}/resolve/{item['revision']}/{item['path']}",
              ROOT/"controlnet-weights"/item["group"]/item["path"],item["bytes"],item["sha256"])
    (ROOT/"controlnet-download.json").write_text(json.dumps({"status":"verified","manifest":manifest},indent=2))


def refine(approved, request_zip):
    if not approved: raise RuntimeError("ControlNet GPU inference requires separate approval.")
    ensure_kaggle()
    if json.loads((ROOT/"setup-status.json").read_text())["status"]!="imports_cuda_rasterizer_passed":
        raise RuntimeError("Resolve Gate 1 first.")
    if json.loads((ROOT/"controlnet-download.json").read_text())["status"]!="verified":
        raise RuntimeError("Download/verify ControlNet files first.")
    import os
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    # No extraction: bounded reads of explicitly named request members only.
    with zipfile.ZipFile(request_zip) as archive:
        if archive.getinfo("request.json").file_size>65536 or archive.getinfo("prepared.png").file_size>10*1024**2:
            raise ValueError("Request payload is too large.")
        request=json.loads(archive.read("request.json"));data=archive.read("prepared.png")
    if hashlib.sha256(data).hexdigest()!=request["prepared_sha256"]:raise ValueError("Request image hash mismatch.")
    prompt=request.get("prompt","")
    if not isinstance(prompt,str) or len(prompt)>1000:raise ValueError("Invalid prompt.")
    manifest=json.loads((HERE/"controlnet-manifest.json").read_text())
    for item in manifest["files"]:
        path=ROOT/"controlnet-weights"/item["group"]/item["path"]
        if path.stat().st_size!=item["bytes"] or sha_file(path)!=item["sha256"]:raise ValueError("Model integrity failure.")
    import torch
    from PIL import Image,ImageOps
    from diffusers import ControlNetModel,StableDiffusionControlNetPipeline,UniPCMultistepScheduler
    if str(torch.__version__)!="2.1.0+cu121":raise RuntimeError("Use only the existing private InstantMesh environment.")
    if torch.cuda.mem_get_info(0)[0]<9*1024**3:raise RuntimeError("Require >=9 GiB free on one T4.")
    out=ROOT/"refinements"/uuid4().hex;out.mkdir(parents=True)
    record={"status":"started","request_id":request["id"],"prepared_sha256":request["prepared_sha256"],
            "model":"SD1.5 + ControlNet v1.1 Scribble","prompt":prompt,"guess_mode":not bool(prompt.strip()),
            "seed":0,"steps":25,"guidance_scale":4.0,"controlnet_conditioning_scale":1.0,
            "budget_inr":0,"paid_apis_used":False,"visual_review":"pending","weights":manifest}
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    try:
        image=Image.open(BytesIO(data)).convert("RGB")
        if image.size!=(512,512):raise ValueError("Use the application's 512px prepared request image.")
        control=ImageOps.invert(image.convert("L")).convert("RGB")
        image.save(out/"prepared-sketch.png");control.save(out/"conditioning.png")
        controlnet=ControlNetModel.from_pretrained(str(ROOT/"controlnet-weights/scribble"),variant="fp16",torch_dtype=torch.float16,local_files_only=True,use_safetensors=True)
        pipe=StableDiffusionControlNetPipeline.from_pretrained(str(ROOT/"controlnet-weights/sd15"),controlnet=controlnet,
              variant="fp16",torch_dtype=torch.float16,local_files_only=True,use_safetensors=True)
        pipe.scheduler=UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        pipe=pipe.to("cuda");pipe.enable_vae_slicing()
        with torch.inference_mode():
            result=pipe(prompt=prompt,image=control,guess_mode=record["guess_mode"],
                num_inference_steps=25,guidance_scale=4.0,controlnet_conditioning_scale=1.0,
                generator=torch.Generator(device="cuda").manual_seed(0))
        if result.nsfw_content_detected and any(result.nsfw_content_detected):raise RuntimeError("Safety checker withheld the image.")
        result.images[0].save(out/"refined.png");torch.cuda.synchronize();record["status"]="generated"
    except Exception as exc:record.update(status="failed",error_type=type(exc).__name__);raise
    finally:
        record.update(seconds_including_load=time.perf_counter()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        (out/"run.json").write_text(json.dumps(record,indent=2))
        print("ControlNet evidence:",out)
    print("Review geometry and foreground before using this image for InstantMesh; no 3D inference was run.")
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["download","refine"])
    parser.add_argument("--approve-download",action="store_true");parser.add_argument("--approve-inference",action="store_true")
    parser.add_argument("--request",type=Path);args=parser.parse_args()
    if args.stage=="download":download(args.approve_download)
    else:refine(args.approve_inference,args.request)
