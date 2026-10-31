"""Hardware-only Kaggle feasibility probe. No network, installs, weights, or inference."""
import json
import math
import platform
from pathlib import Path
import shutil
import sys

GIB = 1024**3


def evaluate_report(report: dict) -> list[str]:
    """Conservative planning gates; passing does not prove reconstruction works."""
    reasons = []
    if not report.get("kaggle_working_directory"):
        reasons.append("Run this probe inside a Kaggle notebook.")
    if report.get("system") != "Linux":
        reasons.append("The proposed remote setup targets Linux.")
    version = report.get("python_version", [])
    if not isinstance(version, list) or len(version) < 2 or version[0] != 3 or not 10 <= version[1] <= 12:
        reasons.append("Python version needs dependency review; the initial plan targets Python 3.10-3.12.")
    if not report.get("cuda_available") or not report.get("torch_cuda_version"):
        reasons.append("No usable CUDA-enabled PyTorch runtime was reported.")
    gpus = report.get("gpus", [])
    def enough(gpu):
        total = gpu.get("total_bytes")
        free = gpu.get("free_bytes")
        return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                   for v in (total, free)) and total >= 8 * GIB and free >= 7 * GIB
    if not isinstance(gpus, list) or not any(isinstance(gpu, dict) and enough(gpu) for gpu in gpus):
        reasons.append("Need one GPU with at least 8 GiB total and 7 GiB free; separate GPUs are not pooled.")
    disk = report.get("working_disk_free_bytes", 0)
    if not isinstance(disk, (int, float)) or not math.isfinite(disk) or disk < 8 * GIB:
        reasons.append("Keep at least 8 GiB working disk free for weights, build files and outputs.")
    return reasons


def collect_report() -> dict:
    working = Path("/kaggle/working")
    report = {
        "probe": "hardware-only; no model downloaded or executed",
        "system": platform.system(),
        "python_version": list(sys.version_info[:3]),
        "kaggle_working_directory": working.is_dir(),
        "cuda_available": False, "torch_cuda_version": None, "gpus": [],
        "working_disk_free_bytes": shutil.disk_usage(working).free if working.is_dir() else 0,
    }
    # Never probe or execute CUDA locally on the development laptop.
    if working.is_dir() and platform.system() == "Linux":
        try:
            import torch
            report["torch_version"] = str(torch.__version__)
            report["torch_cuda_version"] = torch.version.cuda
            report["cuda_available"] = bool(torch.cuda.is_available())
            if report["cuda_available"]:
                for index in range(torch.cuda.device_count()):
                    properties = torch.cuda.get_device_properties(index)
                    free_bytes, total_bytes = torch.cuda.mem_get_info(index)
                    report["gpus"].append({
                        "index": index, "name": properties.name,
                        "total_bytes": int(total_bytes), "free_bytes": int(free_bytes),
                    })
        except Exception as exc:
            report["probe_error_type"] = type(exc).__name__
    report["blockers"] = evaluate_report(report)
    report["status"] = "hardware_candidate_only" if not report["blockers"] else "needs_review"
    report["billing_configuration_checked"] = False
    report["internet_setting_checked"] = False
    report["model_execution_verified"] = False
    return report


if __name__ == "__main__":
    report = collect_report()
    print(json.dumps(report, indent=2))
    if report["kaggle_working_directory"]:
        Path("/kaggle/working/kaggle-preflight.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
