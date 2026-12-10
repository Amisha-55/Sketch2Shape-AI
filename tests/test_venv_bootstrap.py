"""Offline venv failure/recovery tests. No pip installs or environment creation."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / "kaggle/venv_bootstrap.py"
SPEC = importlib.util.spec_from_file_location("s2s_venv_bootstrap_test", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def failing_builder(stderr="No module named ensurepip"):
    class FailingBuilder:
        def __init__(self, **kwargs):
            self.report = kwargs["report"]
        def create(self, directory):
            self.report["ensurepip"] = {"returncode": 1, "stdout": "", "stderr": stderr}
            self.report["status"] = "ensurepip_failed"
            raise MODULE.EnsurepipFailure("test-only ensurepip failure")
    return FailingBuilder


class VenvRecoveryTests(unittest.TestCase):
    def test_capture_underlying_error_and_redact_secret(self):
        secret = "hf_" + "a" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = {}
            builder = MODULE.RecordingEnvBuilder(
                env={"PYTHONPATH": "must-be-removed", "PYTHONHOME": "must-be-removed"},
                report=report, report_path=root / "venv-diagnostics.json")
            context = SimpleNamespace(env_exec_cmd=str(root/"bin/python"), env_dir=str(root))
            result = subprocess.CompletedProcess([], 1, stdout="", stderr="ensurepip failed: "+secret)
            captured = io.StringIO()
            with patch.object(MODULE.subprocess, "run", return_value=result) as run, contextlib.redirect_stdout(captured):
                with self.assertRaises(MODULE.EnsurepipFailure):
                    builder._setup_pip(context)
            saved = (root/"venv-diagnostics.json").read_text()
            self.assertNotIn(secret, saved+captured.getvalue())
            self.assertIn("[HF_TOKEN REDACTED]", saved)
            self.assertEqual(report["ensurepip"]["returncode"], 1)
            self.assertNotIn("PYTHONPATH", run.call_args.kwargs["env"])
            self.assertNotIn("PYTHONHOME", run.call_args.kwargs["env"])

    def test_default_retry_stops_before_any_fallback_install(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(MODULE, "RecordingEnvBuilder", failing_builder()), \
                patch.object(MODULE.venv, "EnvBuilder") as builder, \
                patch.object(MODULE.subprocess, "run") as run:
            with self.assertRaises(MODULE.EnsurepipFailure):
                MODULE.prepare_environment(Path(directory), {})
            builder.assert_not_called()
            run.assert_not_called()

    def test_explicit_recovery_targets_only_venv_and_repairs_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root/".venv"
            # Simulate the partial directory left behind by failed ensurepip.
            (target/"bin").mkdir(parents=True)
            (target/"bin/python").write_text("partial fixture, not executable")
            version = subprocess.CompletedProcess([], 0, stdout="pip 26.2.2 from base", stderr="")
            installed = subprocess.CompletedProcess([], 0, stdout="installed pip in target", stderr="")
            with patch.object(MODULE, "RecordingEnvBuilder", failing_builder()), \
                    patch.object(MODULE.venv, "EnvBuilder") as builder, \
                    patch.object(MODULE, "inspect_environment", return_value={"pip_version": "26.2.2"}) as inspect, \
                    patch.object(MODULE.subprocess, "run", side_effect=[version, installed]) as run:
                python = MODULE.prepare_environment(root, {}, allow_host_pip=True)
            builder.assert_called_once_with(with_pip=False, system_site_packages=True, clear=False)
            self.assertEqual(python, target/"bin/python")
            command = run.call_args_list[1].args[0]
            self.assertEqual(command[:5], [sys.executable, "-m", "pip", "--python", str(python)])
            self.assertIn("pip==26.2.2", command)
            self.assertIn("--ignore-installed", command)
            self.assertIn("--no-deps", command)
            self.assertEqual(inspect.call_args_list[0].kwargs["require_local_pip"], False)
            self.assertEqual(inspect.call_args_list[1].kwargs["require_local_pip"], True)
            report=json.loads((root/"venv-diagnostics.json").read_text())
            self.assertEqual(report["status"], "venv_ready")
            self.assertFalse(report["base_environment_modified"])

    def test_filesystem_failures_are_not_treated_as_bootstrap_failures(self):
        for error in ("No space left on device", "Permission denied", "Read-only file system"):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as directory, \
                    patch.object(MODULE, "RecordingEnvBuilder", failing_builder(error)), \
                    patch.object(MODULE.subprocess, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "Filesystem"):
                    MODULE.prepare_environment(Path(directory), {}, allow_host_pip=True)
                run.assert_not_called()

    def test_missing_diagnostics_do_not_allow_recovery(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(MODULE, "RecordingEnvBuilder", failing_builder("")), \
                patch.object(MODULE.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "diagnostics"):
                MODULE.prepare_environment(Path(directory), {}, allow_host_pip=True)
            run.assert_not_called()

    def test_old_base_pip_is_not_upgraded(self):
        version = subprocess.CompletedProcess([], 0, stdout="pip 22.2 from base", stderr="")
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(MODULE, "RecordingEnvBuilder", failing_builder()), \
                patch.object(MODULE.subprocess, "run", return_value=version) as run:
            with self.assertRaisesRegex(RuntimeError, "not upgraded"):
                MODULE.prepare_environment(Path(directory), {}, allow_host_pip=True)
            self.assertEqual(run.call_count, 1)

    def test_standard_success_never_uses_recovery(self):
        class SuccessBuilder:
            def __init__(self, **kwargs):
                self.report=kwargs["report"]
            def create(self, path):
                self.report["ensurepip"]={"returncode":0,"stdout":"","stderr":""}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(MODULE, "RecordingEnvBuilder", SuccessBuilder), \
                patch.object(MODULE, "inspect_environment", return_value={"pip_version":"25.3"}), \
                patch.object(MODULE.subprocess, "run") as run:
            MODULE.prepare_environment(Path(directory), {})
            run.assert_not_called()

    def test_reject_base_prefix_and_global_pip_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); target=root/".venv"
            good={"prefix":str(target),"base_prefix":sys.base_prefix,"purelib":str(target/"site-packages"),
                  "pip_file":str(target/"site-packages/pip/__init__.py"),"pip_version":"26.2.2"}
            for updates in ({"prefix":sys.base_prefix},{"purelib":sys.base_prefix},{"pip_file":str(root/"global-pip.py")}):
                data=dict(good,**updates)
                result=subprocess.CompletedProcess([],0,stdout=json.dumps(data),stderr="")
                with self.subTest(updates=updates), patch.object(MODULE.subprocess,"run",return_value=result):
                    with self.assertRaises(RuntimeError):
                        MODULE.inspect_environment(target/"bin/python",target,{},require_local_pip=True)



class DiagnosticGateTests(unittest.TestCase):
    def test_ensurepip_timeout_is_captured(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); report={}
            builder=MODULE.RecordingEnvBuilder(env={},report=report,report_path=root/"venv-diagnostics.json")
            context=SimpleNamespace(env_exec_cmd=str(root/"bin/python"),env_dir=str(root))
            timeout=subprocess.TimeoutExpired(["python","-m","ensurepip"],180,output=b"partial output",stderr=b"timeout detail")
            with patch.object(MODULE.subprocess,"run",side_effect=timeout), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(MODULE.EnsurepipFailure):
                    builder._setup_pip(context)
            self.assertIsNone(report["ensurepip"]["returncode"])
            self.assertIn("timeout detail",report["ensurepip"]["stderr"])

    def test_recovery_and_original_notebook_gates_default_off(self):
        import ast
        root=Path(__file__).resolve().parents[1]
        notebook=json.loads((root/"notebooks/kaggle_triposr_reconstruction.ipynb").read_text(encoding="utf-8"))
        flags={}
        for cell in notebook["cells"]:
            if cell["cell_type"]!="code":continue
            for node in ast.walk(ast.parse("".join(cell["source"]))):
                if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant):
                    for target in node.targets:
                        if isinstance(target,ast.Name):flags[target.id]=node.value.value
        for name in ("APPROVE_INSTALL","USE_HOST_PIP_BOOTSTRAP","APPROVE_CHECKPOINT_DOWNLOAD","RUN_INFERENCE"):
            self.assertIs(flags[name],False)


if __name__ == "__main__":
    unittest.main()
