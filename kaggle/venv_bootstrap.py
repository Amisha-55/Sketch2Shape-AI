"""Capture venv bootstrap failures and optionally repair only the Kaggle venv."""
import json
from pathlib import Path
import re
import subprocess
import sys
import venv

PINNED_PIP = "26.2.2"


class EnsurepipFailure(RuntimeError):
    pass


def redact(text):
    text = text or ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    text = re.sub(r"hf_[A-Za-z0-9]+", "[HF_TOKEN REDACTED]", text)
    text = re.sub(r"(?i)(https?://)[^\s/@]+:[^\s/@]+@", r"\1[REDACTED]@", text)
    text = re.sub(r"(?i)(authorization:\s*bearer\s+)\S+", r"\1[REDACTED]", text)
    return text[:65536]


def write_report(path, report):
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


class RecordingEnvBuilder(venv.EnvBuilder):
    def __init__(self, *, env, report, report_path):
        super().__init__(with_pip=True, system_site_packages=True, clear=False)
        self.safe_env = env
        self.report = report
        self.report_path = report_path

    def _setup_pip(self, context):
        command = [context.env_exec_cmd, "-m", "ensurepip", "--upgrade", "--default-pip"]
        env = dict(self.safe_env)
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        env["VIRTUAL_ENV"] = context.env_dir
        try:
            result = subprocess.run(
                command, cwd=context.env_dir, env=env,
                capture_output=True, text=True, timeout=180,
            )
            outcome = {
                "returncode": result.returncode,
                "stdout": redact(result.stdout), "stderr": redact(result.stderr),
            }
        except subprocess.TimeoutExpired as exc:
            outcome = {"returncode": None, "stdout": redact(exc.stdout),
                       "stderr": redact(exc.stderr), "error": "ensurepip timed out"}
        self.report["ensurepip"] = outcome
        self.report["status"] = "ensurepip_succeeded" if outcome["returncode"] == 0 else "ensurepip_failed"
        write_report(self.report_path, self.report)
        if outcome["returncode"] != 0:
            # Only sanitized output is written or displayed; never dump environment.
            print("ensurepip stdout:\n" + (outcome["stdout"] or "(empty)"))
            print("ensurepip stderr:\n" + (outcome["stderr"] or "(empty)"))
            raise EnsurepipFailure(
                "ensurepip failed. Review venv-diagnostics.json before enabling host-pip recovery."
            )


def inspect_environment(python, expected_dir, env, *, require_local_pip):
    code = (
        "import json,sys,sysconfig; "
        "d={'prefix':sys.prefix,'base_prefix':sys.base_prefix,"
        "'purelib':sysconfig.get_path('purelib')}; "
    )
    if require_local_pip:
        code += "import pip; d.update(pip_file=pip.__file__,pip_version=pip.__version__); "
    code += "print(json.dumps(d))"
    result = subprocess.run(
        [str(python), "-I", "-c", code], env=env,
        capture_output=True, text=True, check=True, timeout=30,
    )
    data = json.loads(result.stdout)
    expected = expected_dir.resolve()
    if Path(data["prefix"]).resolve() != expected:
        raise RuntimeError("Refusing installation: Python prefix is outside the project venv.")
    if not Path(data["purelib"]).resolve().is_relative_to(expected):
        raise RuntimeError("Refusing installation: site-packages is outside the project venv.")
    if Path(data["base_prefix"]).resolve() == expected:
        raise RuntimeError("Refusing installation: interpreter is not a virtual environment.")
    if require_local_pip and not Path(data["pip_file"]).resolve().is_relative_to(expected):
        raise RuntimeError("Refusing installation: pip is inherited globally, not installed in the project venv.")
    return data


def prepare_environment(root, env, *, allow_host_pip=False):
    """Retry partial environments without deleting files or modifying base Python."""
    root = root.resolve()
    directory = root / ".venv"
    if directory.resolve().parent != root:
        raise RuntimeError("Refusing an environment directory outside the project workspace.")
    python = directory / "bin/python"
    report_path = root / "venv-diagnostics.json"
    report = {
        "status": "creating", "method": "standard_ensurepip",
        "environment_existed": directory.exists(),
        "include_system_site_packages_requested": True,
        "host_pip_recovery_requested": bool(allow_host_pip),
        "base_environment_modified": False,
    }
    write_report(report_path, report)
    try:
        # Always configure/check it: an existing executable does not prove the
        # previous ensurepip completed or restored system-site-packages.
        RecordingEnvBuilder(env=env, report=report, report_path=report_path).create(directory)
    except EnsurepipFailure:
        if not allow_host_pip:
            raise
        outcome = report["ensurepip"]
        text = (outcome["stdout"] + "\n" + outcome["stderr"]).lower()
        if outcome["returncode"] is None or not text.strip():
            raise RuntimeError("No actionable ensurepip diagnostics captured; review required before recovery.")
        if any(term in text for term in ("no space left", "permission denied", "read-only file system")):
            raise RuntimeError("Filesystem error detected; host-pip recovery is not appropriate.")
        version = subprocess.run(
            [sys.executable, "-m", "pip", "--version"], env=env,
            capture_output=True, text=True, check=True, timeout=30,
        )
        match = re.match(r"pip (\d+)\.(\d+)", version.stdout)
        if not match or tuple(map(int, match.groups())) < (22, 3):
            raise RuntimeError("Base pip >=22.3 is required for documented --python targeting; base pip was not upgraded.")
        # No clear=True, deletion, apt, get-pip.py, torch or CUDA installation.
        venv.EnvBuilder(with_pip=False, system_site_packages=True, clear=False).create(directory)
        inspect_environment(python, directory, env, require_local_pip=False)
        command = [
            sys.executable, "-m", "pip", "--python", str(python), "install",
            "--ignore-installed", "--no-deps", "--only-binary=:all:",
            "--no-cache-dir", "--index-url", "https://pypi.org/simple",
            "pip==" + PINNED_PIP,
        ]
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180)
        report["host_pip_bootstrap"] = {
            "returncode": result.returncode, "stdout": redact(result.stdout), "stderr": redact(result.stderr),
        }
        report["method"] = "base_pip_targets_project_venv"
        if result.returncode:
            report["status"] = "host_pip_bootstrap_failed"
            write_report(report_path, report)
            raise RuntimeError("Project-only pip bootstrap failed; inspect venv-diagnostics.json.")
    data = inspect_environment(python, directory, env, require_local_pip=True)
    report["interpreter"] = data
    report["status"] = "venv_ready"
    write_report(report_path, report)
    return python
