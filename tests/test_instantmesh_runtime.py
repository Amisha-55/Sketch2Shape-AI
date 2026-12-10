"""Offline regression tests for the user-verified Kaggle runtime fix."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("runtime_session",ROOT/"kaggle/instantmesh_session.py")
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)


class RuntimeFixTests(unittest.TestCase):
    def test_runtime_paths_and_existing_includes_preserved(self):
        include="/usr/local/cuda/targets/x86_64-linux/include"
        with patch.dict(M.os.environ,{"CPATH":"/existing/include"+M.os.pathsep+include,"CPLUS_INCLUDE_PATH":"/other/include","HF_TOKEN":"synthetic-only"}):
            env=M.child_env(True)
        self.assertEqual(env["PYTHONPATH"],str(M.ROOT/"source"))
        self.assertEqual(env["CUDA_HOME"],"/usr/local/cuda")
        self.assertEqual(env["CUDACXX"],"/usr/local/cuda/bin/nvcc")
        self.assertEqual(env["CPATH"].split(M.os.pathsep),[include,"/existing/include"])
        self.assertIn("/other/include",env["CPLUS_INCLUDE_PATH"])
        self.assertNotIn("HF_TOKEN",env)

    def test_workers_run_from_source_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/"source").mkdir()
            process=SimpleNamespace(stdout=[],wait=lambda:0)
            with patch.object(M,"ROOT",root),patch.object(M.subprocess,"Popen",return_value=process) as popen:
                M.run(["python","worker.py","smoke"],"logs/smoke.log",offline=True)
            self.assertEqual(popen.call_args.kwargs["cwd"],root/"source")
            self.assertEqual(popen.call_args.kwargs["env"]["CUDA_HOME"],"/usr/local/cuda")

    def test_smoke_only_refresh_unlocks_gate_two_without_install(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/"source").mkdir();python=root/"env/bin/python";python.parent.mkdir(parents=True);python.touch()
            (root/"setup-status.json").write_text(json.dumps({"status":"failed","error":"old fixture failure"}))
            with patch.object(M,"ROOT",root),patch.object(M,"PYTHON",python),patch.object(M,"ensure_kaggle"), \
                 patch.object(M,"run") as run,patch.object(M,"fetch") as fetch:
                M.verify()
                run.assert_called_once();self.assertEqual(run.call_args.args[0][-1],"smoke")
                self.assertTrue(run.call_args.kwargs["offline"]);fetch.assert_not_called()
                self.assertEqual(json.loads((root/"setup-status.json").read_text())["status"],"imports_cuda_rasterizer_passed")
                history=list((root/"setup-history").glob("*.json"));self.assertEqual(len(history),1)
                self.assertEqual(json.loads(history[0].read_text())["status"],"failed")
                with patch.object(M,"check_gpu_disk"):
                    M.download(True)
                self.assertGreater(fetch.call_count,0)
                self.assertEqual(json.loads((root/"download-status.json").read_text())["status"],"verified")

    def test_failed_reverification_does_not_leave_success_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/"source").mkdir();python=root/"python";python.touch()
            (root/"setup-status.json").write_text('{"status":"imports_cuda_rasterizer_passed"}')
            with patch.object(M,"ROOT",root),patch.object(M,"PYTHON",python),patch.object(M,"ensure_kaggle"), \
                 patch.object(M,"run",side_effect=RuntimeError("smoke failed")),patch.object(M,"fetch") as fetch:
                with self.assertRaisesRegex(RuntimeError,"smoke failed"):M.verify()
                self.assertEqual(json.loads((root/"setup-status.json").read_text())["status"],"failed")
                with self.assertRaisesRegex(RuntimeError,"Gate 1"):M.download(True)
                fetch.assert_not_called()

    def test_verification_never_creates_missing_environment(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(M,"ROOT",Path(directory)), \
             patch.object(M,"PYTHON",Path(directory)/"missing-python"),patch.object(M,"ensure_kaggle"),patch.object(M,"run") as run:
            with self.assertRaisesRegex(RuntimeError,"never installs"):M.verify()
            run.assert_not_called()


if __name__=="__main__":unittest.main()
