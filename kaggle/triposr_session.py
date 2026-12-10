"""Kaggle-only setup/download gates; no paid APIs and no Windows installation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import urllib.request
import venv

ROOT = Path("/kaggle/working/sketch2shape-triposr")
SOURCE_REV = "107cefdc244c39106fa830359024f6a2f1c78871"
MODEL_REV = "5b521936b01fbe1890f6f9baed0254ab6351c04a"
DINO_REV = "f205d5d8e640a89a2b8ef0369670dfc37cc07fc2"
CHECKPOINT_SIZE = 1677246742
CHECKPOINT_SHA = "429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee"


def ensure_kaggle():
    if platform.system() != "Linux" or not Path("/kaggle/working").is_dir():
        raise RuntimeError("This script only runs in Kaggle Linux; the Windows environment is untouched.")
    if ROOT.resolve() != Path("/kaggle/working/sketch2shape-triposr"):
        raise RuntimeError("Unexpected workspace path.")


def child_env():
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("PIP_", "HF_", "HUGGING", "KAGGLE_"))}
    env.update({
        "PIP_CONFIG_FILE": os.devnull, "PIP_INDEX_URL": "https://pypi.org/simple",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "GRADIO_ANALYTICS_ENABLED": "False", "USE_TORCH": "1", "USE_TF": "0", "USE_FLAX": "0",
        "PYTHONPATH": str(ROOT) + os.pathsep + str(ROOT / "TripoSR"),
        "S2S_DINO_CONFIG": str(ROOT / "model" / "dino-config.json"),
    })
    return env


def fetch(url, path, max_bytes, expected_sha=None, expected_size=None):
    """Public file GET only; never sends a token or invokes inference."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and expected_sha:
        digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        if digest == expected_sha and (expected_size is None or path.stat().st_size == expected_size):
            return
        raise RuntimeError("Existing artifact failed its expected hash; refusing overwrite.")
    part = path.with_suffix(path.suffix + ".part")
    digest = hashlib.sha256()
    size = 0
    request = urllib.request.Request(url, headers={"User-Agent": "Sketch2Shape-free-download/1"})
    # Disable inherited proxy credentials; only public GitHub/HF files are used.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=120) as response, part.open("wb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise RuntimeError("Public download exceeded its size bound.")
            digest.update(chunk)
            output.write(chunk)
    if expected_size is not None and size != expected_size:
        raise RuntimeError("Downloaded file has unexpected length.")
    if expected_sha and digest.hexdigest() != expected_sha:
        raise RuntimeError("Downloaded file failed SHA-256 verification.")
    part.replace(path)


def save_report(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def setup(approved, *, host_pip_bootstrap=False):
    ensure_kaggle()
    if not approved:
        raise RuntimeError("Installation is not approved. Review package/source sizes and explicitly approve first.")
    import torch
    if sys.version_info[:2] != (3, 13) or str(torch.__version__) != "2.11.0+cu128" or torch.version.cuda != "12.8":
        raise RuntimeError("Runtime changed from reviewed Python 3.13 / torch 2.11.0+cu128 / CUDA 12.8.")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info(0)[0] < 7 * 1024**3:
        raise RuntimeError("Need a working CUDA GPU with at least 7 GiB free.")
    if shutil.disk_usage(ROOT.parent).free < 8 * 1024**3:
        raise RuntimeError("Need at least 8 GiB free working disk.")
    env = child_env()
    from venv_bootstrap import prepare_environment, redact
    save_report("setup-status.json", {"status": "venv_setup_started", "checkpoint_downloaded": False})
    try:
        python = prepare_environment(ROOT, env, allow_host_pip=host_pip_bootstrap)
    except Exception:
        save_report("setup-status.json", {
            "status": "venv_setup_failed", "diagnostics": "venv-diagnostics.json",
            "checkpoint_downloaded": False,
        })
        raise
    inherited = subprocess.run([str(python), '-I', '-c', "import json,torch; print(json.dumps({'version':str(torch.__version__),'cuda':torch.version.cuda,'module_file':torch.__file__,'available':torch.cuda.is_available()}))"], env=env, capture_output=True, text=True, check=False, timeout=60)
    if inherited.returncode:
        save_report("setup-status.json", {
            "status": "inherited_torch_check_failed", "checkpoint_downloaded": False,
            "stdout": redact(inherited.stdout), "stderr": redact(inherited.stderr),
        })
        print("Inherited PyTorch check stdout:\n" + redact(inherited.stdout))
        print("Inherited PyTorch check stderr:\n" + redact(inherited.stderr))
        raise RuntimeError("Inherited PyTorch verification failed; inspect setup-status.json.")
    inherited_data = json.loads(inherited.stdout)
    if (
        inherited_data["version"] != str(torch.__version__)
        or inherited_data["cuda"] != torch.version.cuda
        or not inherited_data["available"]
        or Path(inherited_data["module_file"]).resolve() != Path(torch.__file__).resolve()
    ):
        save_report("setup-status.json", {"status": "inherited_torch_check_failed", "checkpoint_downloaded": False})
        raise RuntimeError("Target venv does not inherit the unchanged Kaggle PyTorch/CUDA stack.")
    constraints = ROOT / "constraints.txt"
    constraints.write_text("torch==2.11.0+cu128\n", encoding="utf-8")
    base = [str(python), "-m", "pip", "install", "--no-cache-dir", "--index-url", "https://pypi.org/simple"]
    subprocess.run(base + ["--only-binary=:all:", "setuptools==80.9.0", "wheel==0.45.1"], env=env, check=True)
    # antlr 4.9.3 is pure Python but has no published wheel. Build it without CUDA.
    subprocess.run(base + ["--no-deps", "--no-build-isolation", "antlr4-python3-runtime==4.9.3"],
                   env=env, check=True)
    subprocess.run(base + ["--only-binary=:all:", "--constraint", str(constraints),
                          "--report", str(ROOT / "pip-resolution.json"),
                          "-r", str(ROOT / "triposr-requirements.txt")], env=env, check=True)
    packages = subprocess.run([str(python), "-m", "pip", "list", "--format=json"],
                              env=env, capture_output=True, text=True, check=True)
    save_report("installed-packages.json", json.loads(packages.stdout))
    tree_file = ROOT / "upstream-tree.json"
    fetch("https://api.github.com/repos/VAST-AI-Research/TripoSR/git/trees/" + SOURCE_REV + "?recursive=1",
          tree_file, 2 * 1024**2)
    tree = json.loads(tree_file.read_text(encoding="utf-8"))
    if tree.get("truncated"):
        raise RuntimeError("Upstream tree listing was truncated.")
    source_root = ROOT / "TripoSR"
    if source_root.exists():
        raise RuntimeError("Upstream source directory already exists; use a fresh Kaggle working directory to retry setup.")
    source_root.mkdir()
    paths = [entry["path"] for entry in tree["tree"] if entry["type"] == "blob" and
             ((entry["path"].startswith("tsr/") and entry["path"].endswith(".py")) or
              entry["path"] in {"LICENSE", "README.md"})]
    for name in paths:
        target = (source_root / name).resolve()
        if not target.is_relative_to(source_root.resolve()):
            raise RuntimeError("Unsafe upstream path.")
        fetch("https://raw.githubusercontent.com/VAST-AI-Research/TripoSR/" + SOURCE_REV + "/" + name,
              target, 2 * 1024**2)
    hashes = json.loads((ROOT / "compat-source-hashes.json").read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        actual = hashlib.sha256((source_root / name).read_bytes()).hexdigest()
        if actual != expected["before"]:
            raise RuntimeError("Pinned upstream source differs from reviewed patch context.")
    patch = ROOT / "triposr-compat.patch"
    subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'core.eol=lf', 'apply', '--check', '--whitespace=error', str(patch)], cwd=source_root, check=True)
    subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'core.eol=lf', 'apply', '--whitespace=error', str(patch)], cwd=source_root, check=True)
    for name, expected in hashes.items():
        if hashlib.sha256((source_root / name).read_bytes()).hexdigest() != expected["after"]:
            raise RuntimeError("Contextual compatibility patch did not produce expected content.")
    subprocess.run([str(python), str(ROOT / "triposr_run.py"), "--smoke"], cwd=ROOT, env=env, check=True)
    save_report("setup-status.json", {
        "status": "imports_and_smoke_passed", "source_revision": SOURCE_REV,
        "torch_preserved": "2.11.0+cu128", "checkpoint_downloaded": False,
        "note": "Smoke checks are not reconstruction evidence.",
    })


def download(approved):
    ensure_kaggle()
    if not approved:
        raise RuntimeError("Checkpoint download is not approved; expected 1.56 GiB plus two small configs.")
    status = json.loads((ROOT / "setup-status.json").read_text(encoding="utf-8"))
    if status.get("status") != "imports_and_smoke_passed":
        raise RuntimeError("Run and pass setup/import checks before downloading weights.")
    if shutil.disk_usage(ROOT).free < 4 * 1024**3:
        raise RuntimeError("Insufficient disk headroom before checkpoint download.")
    model = ROOT / "model"
    base = "https://huggingface.co/stabilityai/TripoSR/resolve/" + MODEL_REV + "/"
    fetch(base + "config.yaml", model / "config.yaml", 64 * 1024, expected_size=987)
    fetch("https://huggingface.co/facebook/dino-vitb16/resolve/" + DINO_REV + "/config.json",
          model / "dino-config.json", 64 * 1024, expected_size=454)
    fetch(base + "model.ckpt", model / "model.ckpt", CHECKPOINT_SIZE,
          expected_sha=CHECKPOINT_SHA, expected_size=CHECKPOINT_SIZE)
    save_report("download-status.json", {
        "checkpoint_sha256": CHECKPOINT_SHA, "checkpoint_bytes": CHECKPOINT_SIZE,
        "model_revision": MODEL_REV, "dino_config_revision": DINO_REV,
        "additional_dino_weights_downloaded": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["setup", "download"])
    parser.add_argument("--approve-install", action="store_true")
    parser.add_argument("--approve-download", action="store_true")
    parser.add_argument("--bootstrap-with-host-pip", action="store_true", help="Enable project-only pip recovery after reviewing ensurepip diagnostics.")
    args = parser.parse_args()
    if args.stage == "setup":
        setup(args.approve_install, host_pip_bootstrap=args.bootstrap_with_host_pip)
    else:
        download(args.approve_download)
