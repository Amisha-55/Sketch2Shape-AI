"""Reusable final-notebook controller; original runtime/models/runs stay intact."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4
import zipfile

HERE=Path(__file__).resolve().parent
_spec=importlib.util.spec_from_file_location("s2s_final_runtime_session",HERE/"instantmesh_session.py")
im=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(im)
ROOT=im.ROOT
REFERENCE_RUN="f329bf25d9ca470eab60ff35fd64399b"
WORKER=HERE/("instantmesh_worker_final.py" if (HERE/"instantmesh_worker_final.py").exists() else "instantmesh_worker.py")


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+"\n")


def environment(approve_install=False):
    im.ensure_kaggle()
    if im.PYTHON.is_file():
        print("Reusing existing environment; smoke verification only. No pip/conda installation.")
        im.verify()
    elif approve_install:
        im.setup(True)
    else:
        raise RuntimeError("Private Python missing. Approve fresh-session installation explicitly; no installation attempted.")
    code="import json,sys,importlib.metadata as m; print(json.dumps({'python':sys.version,'packages':{n:m.version(n) for n in ['torch','torchvision','diffusers','transformers','accelerate','numpy','trimesh','nvdiffrast']}}))"
    result=subprocess.run([str(im.PYTHON),"-c",code],cwd=ROOT/"source",env=im.child_env(True),capture_output=True,text=True,check=True)
    versions=json.loads(result.stdout)
    freeze=subprocess.run([str(im.PYTHON),"-m","pip","freeze","--all"],cwd=ROOT/"source",env=im.child_env(True),capture_output=True,text=True,check=True)
    runtime=im.child_env(True)
    versions.update(reference_run_user_reported=REFERENCE_RUN,
                    reference_run_exact_lock_supplied=False,
                    historical_package_record_present=(ROOT/"installed-packages.txt").is_file(),
                    runtime_paths={k:runtime[k] for k in ("PYTHONPATH","CUDA_HOME","CUDACXX","CPATH","CPLUS_INCLUDE_PATH")},
                    working_directory=str(ROOT/"source"),
                    runtime_note="Observed now; not a recovered historical lockfile. No packages upgraded automatically.")
    write(HERE/"runtime-versions.json",versions)
    (HERE/"runtime-pip-freeze.txt").write_text(im.redact(freeze.stdout))
    print(json.dumps(versions,indent=2));return versions


def weights(approve_download=False,dataset_root=None):
    im.ensure_kaggle()
    if json.loads((ROOT/"setup-status.json").read_text())["status"]!="imports_cuda_rasterizer_passed":
        raise RuntimeError("Verify the installed environment first.")
    items=im.manifest()["models"];missing=[];links=[];reused=0
    dataset=Path(dataset_root).resolve() if dataset_root is not None else None
    if dataset is not None and not dataset.is_relative_to(Path("/kaggle/input")):
        raise ValueError("Persistent model dataset must be under /kaggle/input.")
    for item in items:
        target=ROOT/"weights"/item["group"]/item["path"]
        if target.is_file():
            if target.stat().st_size!=item["bytes"] or im.sha_file(target)!=item["sha256"]:
                raise RuntimeError("Existing weight does not match pinned manifest; refusing overwrite: "+str(target))
            reused+=1;continue
        if target.is_symlink():raise RuntimeError("Broken weight symlink: "+str(target))
        candidate=dataset/item["group"]/item["path"] if dataset is not None else None
        if candidate is not None and candidate.is_file():
            if not candidate.resolve().is_relative_to(Path("/kaggle/input")):
                raise RuntimeError("Dataset link escaped /kaggle/input.")
            if candidate.stat().st_size!=item["bytes"] or im.sha_file(candidate)!=item["sha256"]:
                raise RuntimeError("Dataset weight hash/length mismatch: "+str(candidate))
            links.append((target,candidate))
        else:missing.append(item)
    needed=sum(item["bytes"] for item in missing)
    if missing and not approve_download:
        raise RuntimeError(f"{len(missing)} weight/config files missing ({needed} bytes). Attach a verified dataset or approve downloads. No download attempted.")
    if shutil.disk_usage(ROOT).free<needed+3*im.GIB:raise RuntimeError("Need missing-download bytes plus 3 GiB disk headroom.")
    for target,candidate in links:
        target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(candidate)
    for item in missing:
        im.fetch(f"https://huggingface.co/{item['repo']}/resolve/{item['revision']}/{item['path']}",
                 ROOT/"weights"/item["group"]/item["path"],item["bytes"],item["sha256"])
    record={"status":"verified","files":len(items),"reused_runtime_files":reused,
            "dataset_links":len(links),"downloaded_bytes":needed,
            "manifest_sha256":im.sha_file(HERE/"instantmesh-manifest.json")}
    write(HERE/"weights-status.json",record);print(json.dumps(record,indent=2));return record


def _ready():
    if not (HERE/"runtime-versions.json").is_file():raise RuntimeError("Run environment verification in this final notebook first.")
    status=json.loads((HERE/"weights-status.json").read_text())
    if status["status"]!="verified" or status["manifest_sha256"]!=im.sha_file(HERE/"instantmesh-manifest.json"):
        raise RuntimeError("Verify pinned weights first.")


def prepare(input_image,mask=None):
    im.ensure_kaggle()
    if not im.PYTHON.is_file():raise RuntimeError("Verify/create the private environment first.")
    image=Path(input_image)
    if not image.is_file():raise FileNotFoundError("Set INPUT_IMAGE to the actual attached image: "+str(image))
    output=ROOT/"previews"/uuid4().hex;output.mkdir(parents=True,exist_ok=False)
    command=[im.PYTHON,HERE/"instantmesh_final.py","_prepare","--input",image,"--output",output]
    if mask is not None:command += ["--mask",Path(mask)]
    im.run(command,str(output.relative_to(ROOT)/"prepare.log"),offline=True)
    return output


def prepare_cpu(input_image,output,mask=None):
    from PIL import Image
    from sketch2shape.preprocessing import decode_image
    from sketch2shape.triposr_inputs import save_prepared_input
    from instantmesh_prepare import white_input
    image=Path(input_image).resolve();output=Path(output).resolve()
    if not image.is_relative_to(Path("/kaggle/input")) and not image.is_relative_to(Path("/kaggle/working")):
        raise ValueError("Select a Kaggle image.")
    if output.parent!=ROOT/"previews":raise ValueError("Invalid preview directory.")
    if image.stat().st_size>10*1024**2:raise ValueError("Input exceeds 10 MiB.")
    data=image.read_bytes();decode_image(data);digest=hashlib.sha256(data).hexdigest()
    reference=ROOT/"runs"/REFERENCE_RUN/"input"
    reference_metadata=reference/"input.json"
    reused=False
    if mask is None and reference_metadata.is_file() and (reference/"prepared.png").is_file():
        old=json.loads(reference_metadata.read_text())
        if digest in (old.get("photo_sha256"),old.get("prepared_sha256")) and im.sha_file(reference/"prepared.png")==old.get("prepared_sha256"):
            shutil.copyfile(reference/"prepared.png",output/"prepared.png")
            record={"photo_sha256":digest,"foreground_method":"hash_matched_reference_input",
                    "reference_run":REFERENCE_RUN,"reference_input_metadata":old}
            reused=True
    if not reused:
        mask_data=None
        if mask is not None:
            path=Path(mask).resolve()
            if not path.is_relative_to(Path("/kaggle/input")) and not path.is_relative_to(Path("/kaggle/working")):
                raise ValueError("Select a Kaggle mask.")
            if path.stat().st_size>10*1024**2:raise ValueError("Mask exceeds 10 MiB.")
            mask_data=path.read_bytes()
        foreground=output/"foreground";foreground.mkdir()
        result=save_prepared_input(data,"photo",foreground,foreground_mask_data=mask_data)
        isolated=Image.open(foreground/"foreground-rgba.png").convert("RGBA")
        white_input(isolated).save(output/"prepared.png")
        record={"photo_sha256":digest,"foreground_method":result.details["method"],"foreground":result.details}
    decode_image(data).save(output/"original.png")
    record.update(prepared_sha256=im.sha_file(output/"prepared.png"),background_rgb=[255,255,255],foreground_ratio=0.85,
                  input_path=str(image),review="pending",note="GrabCut is only a preview proposal; reject retained floor, lost parts or filled gaps.")
    write(output/"input.json",record);print("Prepared preview:",output)


def multiview(preview,input_image,approved=False):
    if not approved:raise RuntimeError("Explicit multiview inference approval required.")
    im.ensure_kaggle();_ready();im.check_gpu_disk(3*im.GIB)
    preview=Path(preview).resolve()
    if preview.parent!=ROOT/"previews":raise ValueError("Invalid preview.")
    record=json.loads((preview/"input.json").read_text())
    if im.sha_file(preview/"prepared.png")!=record["prepared_sha256"] or im.sha_file(input_image)!=record["photo_sha256"]:
        raise RuntimeError("Input changed since preview; prepare and review again.")
    output=ROOT/"runs"/uuid4().hex;output.mkdir(parents=True,exist_ok=False)
    shutil.copytree(preview,output/"input")
    for name in ("runtime-versions.json","runtime-pip-freeze.txt","instantmesh-manifest.json"):
        shutil.copyfile(HERE/name,output/name)
    state={"status":"started","stage":"multiview","reference_run_user_reported":REFERENCE_RUN,
           "worker_sha256":im.sha_file(WORKER),"source_revision":im.manifest()["source_revision"],
           "pipeline":"Zero123++ v1.2 + InstantMesh large","seed":42,"diffusion_steps":75,"views":6,"grid_res":128,
           "input":record,"budget_inr":0,"paid_apis_used":False,"visual_review":"pending"}
    write(output/"run.json",state)
    try:stage(output,"multiview")
    finally:print("New run directory:",output)
    return output


def stage(output,name):
    output=Path(output).resolve()
    if output.parent!=ROOT/"runs" or output.name==REFERENCE_RUN:raise ValueError("Only new final-notebook runs may be written.")
    state=json.loads((output/"run.json").read_text());started=time.perf_counter()
    state.update(stage=name,status="started");write(output/"run.json",state)
    try:
        im.run([im.PYTHON,WORKER,name,"--run",output,"--approve-gpu"],str(output.relative_to(ROOT)/(name+".log")),offline=True)
        state["status"]="multiview_complete" if name=="multiview" else "validated"
    except Exception as exc:state.update(status="failed",error=im.redact(str(exc)));raise
    finally:
        state.setdefault("stage_seconds_including_load",{})[name]=time.perf_counter()-started
        write(output/"run.json",state)


def reconstruct(output,approved=False):
    if not approved:raise RuntimeError("Explicit reconstruction approval required.")
    im.ensure_kaggle();_ready();im.check_gpu_disk(3*im.GIB)
    output=Path(output).resolve()
    if output.parent!=ROOT/"runs" or output.name==REFERENCE_RUN:raise ValueError("Preserve prior/reference runs.")
    if json.loads((output/"run.json").read_text())["status"]!="multiview_complete":raise RuntimeError("Generate/review multiviews first.")
    if any((output/name).exists() for name in ("model.glb","model.obj","candidate.glb","candidate.obj")):
        raise RuntimeError("Existing model/candidate found; create a new run instead of overwriting it.")
    stage(output,"reconstruct")


def export(output):
    im.ensure_kaggle();output=Path(output).resolve()
    if output.parent!=ROOT/"runs":raise ValueError("Select a run under the experiment root.")
    files=[p for p in output.rglob("*") if p.is_file() and not p.is_symlink()]
    if shutil.disk_usage(ROOT).free<sum(p.stat().st_size for p in files)+256*1024**2:raise RuntimeError("Insufficient ZIP headroom.")
    directory=ROOT/"exports";directory.mkdir(exist_ok=True)
    zip_path=directory/(output.name+"-"+uuid4().hex[:8]+".zip")
    with zipfile.ZipFile(zip_path,"x",zipfile.ZIP_DEFLATED) as archive:
        for file in files:archive.write(file,file.relative_to(output))
    return zip_path


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["_prepare"])
    parser.add_argument("--input",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mask",type=Path);args=parser.parse_args();prepare_cpu(args.input,args.output,args.mask)
