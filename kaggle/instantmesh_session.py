"""Independent, approval-gated Kaggle InstantMesh experiment. Stdlib orchestrator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from uuid import uuid4
import zipfile

ROOT = Path("/kaggle/working/sketch2shape-instantmesh")
HERE = Path(__file__).resolve().parent
ENV = ROOT / "env"
PYTHON = ENV / "bin/python"
GIB = 1024**3


def ensure_kaggle():
    if platform.system() != "Linux" or not Path("/kaggle/working").is_dir():
        raise RuntimeError("Kaggle Linux only; no Windows/base environment installation.")
    if ROOT.resolve() != Path("/kaggle/working/sketch2shape-instantmesh"):
        raise RuntimeError("Unexpected experiment root.")


def manifest():
    return json.loads((HERE / "instantmesh-manifest.json").read_text())


def save(name, data):
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def redact(value):
    value = re.sub(r"hf_[A-Za-z0-9]+", "[REDACTED]", value)
    return re.sub(r"(https?://)[^\s/@]+:[^\s/@]+@", r"\1[REDACTED]@", value)


def child_env(offline=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("HF_", "HUGGING", "KAGGLE_", "PIP_", "PYTHON", "CONDA", "MAMBA"))}
    env.update({
        "PATH": str(ENV / "bin") + os.pathsep + env.get("PATH", ""),
        "PYTHONPATH": str(ROOT / "source"),
        "CUDA_HOME": "/usr/local/cuda", "CUDACXX": "/usr/local/cuda/bin/nvcc",
        "CC": str(ENV / "bin/x86_64-conda-linux-gnu-gcc"),
        "CXX": str(ENV / "bin/x86_64-conda-linux-gnu-g++"),
        "LD_LIBRARY_PATH": str(ENV / "lib") + ":/usr/local/nvidia/lib64:" + env.get("LD_LIBRARY_PATH", ""),
        "MAMBA_ROOT_PREFIX": str(ROOT / "mamba"), "PIP_CONFIG_FILE": os.devnull,
        "HF_HOME": str(ROOT / "hf-cache"), "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
        "TORCH_EXTENSIONS_DIR": str(ROOT / "extensions"), "TORCH_CUDA_ARCH_LIST": "7.5",
        "MAX_JOBS": "2", "CUDA_VISIBLE_DEVICES": "0", "USE_TF": "0", "USE_FLAX": "0",
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
    })
    if offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DIFFUSERS_OFFLINE="1")
    include = "/usr/local/cuda/targets/x86_64-linux/include"
    for key in ("CPATH", "CPLUS_INCLUDE_PATH"):
        env[key] = os.pathsep.join(dict.fromkeys([include, *filter(None, env.get(key, "").split(os.pathsep))]))
    return env


def run(command, log, *, offline=False):
    path = ROOT / log; path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write("COMMAND " + json.dumps([str(x) for x in command]) + "\n")
        process = subprocess.Popen([str(x) for x in command], cwd=(ROOT / "source" if (ROOT / "source").is_dir() else ROOT), env=child_env(offline),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            line = redact(line); print(line, end="", flush=True); stream.write(line); stream.flush()
        result = process.wait()
    if result:
        raise RuntimeError(f"Command failed (exit {result}); inspect {path}.")


def fetch(url, target, size, sha256):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.stat().st_size == size and sha_file(target) == sha256:
            return
        raise RuntimeError(f"Existing file does not match pinned artifact: {target.name}")
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256(); count = 0
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=120) as response, partial.open("wb") as stream:
        while chunk := response.read(1024 * 1024):
            count += len(chunk)
            if count > size: raise RuntimeError("Download exceeded pinned size.")
            digest.update(chunk); stream.write(chunk)
    if count != size or digest.hexdigest() != sha256:
        raise RuntimeError("Download length/SHA256 mismatch; no verified artifact promoted.")
    partial.replace(target)


def check_gpu_disk(free_disk):
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    devices = []
    for line in result.stdout.strip().splitlines():
        name, total, free = (part.strip() for part in line.split(","))
        devices.append({"name": name, "total_mib": int(total), "free_mib": int(free)})
    if not devices or "T4" not in devices[0]["name"] or devices[0]["free_mib"] < 12 * 1024:
        raise RuntimeError("Require a free T4 with >=12 GiB on physical GPU 0; memory is not pooled.")
    if shutil.disk_usage(ROOT).free < free_disk:
        raise RuntimeError(f"Insufficient disk: need {free_disk/GIB:.2f} GiB free for this gate.")
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
    if available < 10 * GIB: raise RuntimeError("Need >=10 GiB available host RAM.")
    return devices


def preflight():
    ensure_kaggle(); ROOT.mkdir(parents=True, exist_ok=True)
    report = {"platform": platform.platform(), "base_python": sys.version,
              "free_disk_bytes": shutil.disk_usage(ROOT).free,
              "model_download_bytes": sum(x["bytes"] for x in manifest()["models"]),
              "setup_min_free_bytes": 18 * GIB, "gpu_memory_pooled": False,
              "paid_services": False, "status": "not_checked"}
    try:
        report["gpus"] = check_gpu_disk(18 * GIB); report["status"] = "preflight_passed"
    except Exception as exc:
        report["status"] = "blocked"; report["error"] = str(exc)
    save("preflight.json", report); print(json.dumps(report, indent=2))
    return report


def setup(approved):
    if not approved: raise RuntimeError("Gate 1 installation is not approved.")
    ensure_kaggle(); ROOT.mkdir(parents=True, exist_ok=True); check_gpu_disk(18 * GIB)
    save("setup-status.json", {"status": "started", "base_modified": False})
    data = manifest()
    try:
        binary = ROOT / "bin/micromamba"
        if not binary.exists():
            item = data["micromamba"]; archive = ROOT / "micromamba.tar.bz2"
            fetch(item["url"], archive, item["bytes"], item["sha256"])
            with tarfile.open(archive) as tar:
                member = tar.getmember("bin/micromamba")
                binary.parent.mkdir(exist_ok=True)
                binary.write_bytes(tar.extractfile(member).read()); binary.chmod(0o755)
        specs = ["python=3.10.14", "pip=23.3.2", "ninja=1.11", "gxx_linux-64=12",
                 "cuda-nvcc=12.1.105", "cuda-cudart-dev=12.1.105", "libgl-devel", "libegl-devel"]
        operation = "install" if (ENV / "conda-meta/history").exists() else "create"
        command = [binary, operation, "-y", "-p", ENV, "--override-channels", "-c",
                   "conda-forge", "-c", "nvidia/label/cuda-12.1.1", *specs]
        run([*command, "--dry-run", "--json"], "logs/conda-plan.log")
        run(command, "logs/setup.log")
        run([PYTHON, "-m", "pip", "install", "--no-cache-dir", "torch==2.1.0+cu121",
             "torchvision==0.16.0+cu121", "--index-url", "https://download.pytorch.org/whl/cu121"], "logs/setup.log")
        run([PYTHON, "-m", "pip", "install", "--no-cache-dir", "-r", HERE / "instantmesh-requirements.txt"], "logs/setup.log")
        for item in data["sources"]:
            fetch(f"https://raw.githubusercontent.com/TencentARC/InstantMesh/{data['source_revision']}/{item['path']}",
                  ROOT / "source" / item["path"], item["bytes"], item["sha256"])
        native = ROOT / "nvdiffrast"
        if not native.exists(): run(["git", "init", native], "logs/setup.log")
        run(["git", "-C", native, "fetch", "--depth", "1", "https://github.com/NVlabs/nvdiffrast.git",
             data["nvdiffrast_revision"]], "logs/setup.log")
        run(["git", "-C", native, "checkout", "--detach", data["nvdiffrast_revision"]], "logs/setup.log")
        run([PYTHON, "-m", "pip", "install", "--no-cache-dir", "--no-build-isolation", "--no-deps", native], "logs/setup.log")
        run([PYTHON, "-m", "pip", "check"], "logs/setup.log")
        resolved = subprocess.run([PYTHON, '-m', 'pip', 'freeze'], env=child_env(), capture_output=True, text=True, check=True)
        (ROOT / "installed-packages.txt").write_text(redact(resolved.stdout))
        resolved = subprocess.run([binary, 'list', '-p', ENV, '--explicit'], env=child_env(), capture_output=True, text=True, check=True)
        (ROOT / "conda-explicit.txt").write_text(redact(resolved.stdout))
        verify()
    except Exception as exc:
        save("setup-status.json", {"status": "failed", "error": redact(str(exc)), "base_modified": False})
        raise


def verify():
    """Refresh Gate 1 using only installed imports and the CUDA rasterizer smoke."""
    ensure_kaggle()
    if not PYTHON.is_file() or not (ROOT / "source").is_dir():
        raise RuntimeError("Existing environment/source required; verification never installs dependencies.")
    previous = ROOT / "setup-status.json"
    if previous.exists():
        history = ROOT / "setup-history" / (uuid4().hex + ".json")
        history.parent.mkdir(parents=True, exist_ok=True)
        history.write_bytes(previous.read_bytes())
    save("setup-status.json", {"status": "checking_installed_runtime", "base_modified": False})
    try:
        run([PYTHON, HERE / "instantmesh_worker.py", "smoke"], "logs/smoke.log", offline=True)
        env = child_env(offline=True)
        save("setup-status.json", {
            "status": "imports_cuda_rasterizer_passed", "base_modified": False,
            "source_revision": manifest()["source_revision"],
            "verification": "smoke_only_no_install_no_pretrained_inference",
            "runtime": {key: env[key] for key in ("PYTHONPATH", "CUDA_HOME", "CUDACXX")},
            "working_directory": str(ROOT / "source"),
        })
    except Exception as exc:
        save("setup-status.json", {"status": "failed", "error": redact(str(exc)),
                                   "verification": "smoke_only", "base_modified": False})
        raise


def download(approved):
    if not approved: raise RuntimeError("Gate 2 model downloads are not approved.")
    ensure_kaggle()
    if json.loads((ROOT / "setup-status.json").read_text())["status"] != "imports_cuda_rasterizer_passed":
        raise RuntimeError("Gate 1 must pass first.")
    items = manifest()["models"]; check_gpu_disk(sum(x["bytes"] for x in items) + 3 * GIB)
    save("download-status.json", {"status": "started"})
    for item in items:
        print("Downloading/verifying", item["group"], item["path"], item["bytes"], flush=True)
        fetch(f"https://huggingface.co/{item['repo']}/resolve/{item['revision']}/{item['path']}",
              ROOT / "weights" / item["group"] / item["path"], item["bytes"], item["sha256"])
    save("download-status.json", {"status": "verified", "bytes": sum(x["bytes"] for x in items),
                                  "files": items, "no_inference": True})


def infer(approved, preview):
    if not approved: raise RuntimeError("Gate 3 GPU inference is not approved.")
    ensure_kaggle(); check_gpu_disk(3 * GIB)
    if json.loads((ROOT / "setup-status.json").read_text())["status"] != "imports_cuda_rasterizer_passed":
        raise RuntimeError("Gate 1 is not ready.")
    if json.loads((ROOT / "download-status.json").read_text())["status"] != "verified":
        raise RuntimeError("Gate 2 is not ready.")
    preview = Path(preview).resolve()
    if not preview.is_relative_to(ROOT / "previews"): raise RuntimeError("Select an experiment preview.")
    evidence = json.loads((preview / "input.json").read_text())
    if hashlib.sha256((preview / "prepared.png").read_bytes()).hexdigest() != evidence["prepared_sha256"]:
        raise RuntimeError("Preview input changed; regenerate and review it.")
    # Verify all pretrained artifacts before starting either GPU process.
    for item in manifest()["models"]:
        path = ROOT / "weights" / item["group"] / item["path"]
        digest = sha_file(path)
        if path.stat().st_size != item["bytes"] or digest != item["sha256"]:
            raise RuntimeError("Pretrained file integrity failure.")
    output = ROOT / "runs" / uuid4().hex; output.mkdir(parents=True)
    shutil.copytree(preview, output / "input")
    record = {"status": "started", "pipeline": "Zero123++ v1.2 + InstantMesh large FlexiCubes",
              "source_revision": manifest()["source_revision"], "seed": 42, "diffusion_steps": 75,
              "views": 6, "grid_res": 128, "precision": {"multiview": "float16", "reconstruction": "float32"},
              "paid_apis_used": False, "budget_inr": 0, "visual_review": "pending", "input": evidence}
    (output / "run.json").write_text(json.dumps(record, indent=2))
    started = time.perf_counter()
    try:
        for stage in ("multiview", "reconstruct"):
            record["stage"] = stage
            run([PYTHON, HERE / "instantmesh_worker.py", stage, "--run", output, "--approve-gpu"],
                str(output.relative_to(ROOT) / (stage + ".log")), offline=True)
        record["status"] = "validated"
    except Exception as exc:
        record.update(status="failed", error=redact(str(exc))); raise
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started
        (output / "run.json").write_text(json.dumps(record, indent=2))
        print("Evidence directory:", output, flush=True)


def archive():
    ensure_kaggle()
    output = ROOT / ("instantmesh-evidence-" + uuid4().hex[:8] + ".zip")
    selected = [ROOT / name for name in ("runs", "previews", "logs")]
    files = [p for directory in selected if directory.exists() for p in directory.rglob("*") if p.is_file()]
    files += [p for p in ROOT.iterdir() if p.is_file() and p.suffix in (".json", ".txt", ".py")]
    license_file = ROOT / "source/LICENSE"
    if license_file.exists(): files.append(license_file)
    required = sum(p.stat().st_size for p in files)
    if shutil.disk_usage(ROOT).free < required + 256 * 1024**2:
        raise RuntimeError("Insufficient ZIP headroom; download individual run files before stopping.")
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zip:
        for file in files: zip.write(file, file.relative_to(ROOT))
    print("Evidence ZIP (excludes weights/env/caches):", output)
    return output


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024): digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["preflight", "setup", "verify", "download", "infer", "archive"])
    parser.add_argument("--approve-install", action="store_true")
    parser.add_argument("--approve-download", action="store_true")
    parser.add_argument("--approve-inference", action="store_true")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    if args.stage == "preflight": preflight()
    elif args.stage == "setup": setup(args.approve_install)
    elif args.stage == "verify": verify()
    elif args.stage == "download": download(args.approve_download)
    elif args.stage == "infer": infer(args.approve_inference, args.preview)
    else: archive()
