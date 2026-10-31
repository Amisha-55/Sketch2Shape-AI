"""Numerical extraction tests, not generated-asset or pretrained-model evidence."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
import trimesh

from sketch2shape.triposr_isosurface import MarchingCubeHelper


class DensityExtractionTests(unittest.TestCase):
    def test_off_center_ellipsoid_preserves_axes_and_orientation(self):
        helper = MarchingCubeHelper(48)
        center = torch.tensor([0.25, 0.5, 0.72])
        radii = torch.tensor([0.10, 0.20, 0.14])
        density = 1 - (((helper.grid_vertices - center) / radii) ** 2).sum(-1)
        vertices, faces = helper(-density)
        mesh = trimesh.Trimesh(vertices.numpy(), faces.numpy(), process=False)
        np.testing.assert_allclose(mesh.bounds.mean(0), center.numpy(), atol=0.006)
        np.testing.assert_allclose(mesh.extents, 2 * radii.numpy(), atol=0.009)
        self.assertGreater(mesh.volume, 0)
        self.assertTrue(mesh.is_watertight)
        self.assertEqual(faces.dtype, torch.int64)

    def test_no_surface_and_nonfinite_fields_fail(self):
        helper = MarchingCubeHelper(8)
        for values in (torch.ones(512), torch.full((512,), float("nan"))):
            with self.assertRaises(ValueError):
                helper(values)

    def test_resolution_and_shape_validation(self):
        for resolution in (0, 1, 2.5, True):
            with self.assertRaises(ValueError):
                MarchingCubeHelper(resolution)
        with self.assertRaises(RuntimeError):
            MarchingCubeHelper(8)(torch.zeros(7))

    def test_grid_is_cached_and_matches_ij_coordinates(self):
        helper = MarchingCubeHelper(4)
        self.assertIs(helper.grid_vertices, helper.grid_vertices)
        np.testing.assert_allclose(helper.grid_vertices[1].numpy(), [0, 0, 1/3])


class KaggleApprovalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "kaggle/triposr_session.py"
        spec = importlib.util.spec_from_file_location("triposr_session_test", path)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_installation_requires_approval_before_subprocess(self):
        with patch.object(self.module, "ensure_kaggle"), patch.object(self.module.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "not approved"):
                self.module.setup(False)
            run.assert_not_called()

    def test_checkpoint_requires_separate_approval(self):
        with patch.object(self.module, "ensure_kaggle"), patch.object(self.module, "fetch") as fetch:
            with self.assertRaisesRegex(RuntimeError, "not approved"):
                self.module.download(False)
            fetch.assert_not_called()

    def test_windows_environment_is_refused(self):
        with patch.object(self.module.platform, "system", return_value="Windows"):
            with self.assertRaisesRegex(RuntimeError, "Windows"):
                self.module.ensure_kaggle()

    def test_child_environment_does_not_forward_credentials(self):
        with patch.dict(self.module.os.environ, {
            "HF_TOKEN": "synthetic-test-secret", "KAGGLE_API_TOKEN": "synthetic-test-secret",
            "PIP_EXTRA_INDEX_URL": "synthetic-test-secret",
        }):
            env = self.module.child_env()
        self.assertNotIn("HF_TOKEN", env)
        self.assertNotIn("KAGGLE_API_TOKEN", env)
        self.assertNotIn("PIP_EXTRA_INDEX_URL", env)
        self.assertEqual(env["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")




class NotebookGateTests(unittest.TestCase):
    def test_all_default_execution_gates_skip_subprocess(self):
        import contextlib
        import io
        import json
        import sys
        import tempfile
        from types import SimpleNamespace
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / "notebooks/kaggle_triposr_reconstruction.ipynb").read_text(encoding="utf-8"))
        code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        for source in code:
            compile(source, "notebook-cell", "exec")
        with tempfile.TemporaryDirectory() as directory:
            namespace = {"ROOT": Path(directory), "Path": Path, "sys": sys}
            with patch.dict(sys.modules, {"triposr_session": SimpleNamespace(child_env=lambda: {})}), patch("subprocess.run") as run, contextlib.redirect_stdout(io.StringIO()):
                # Bootstrap is deliberately excluded: it refuses Windows.
                for source in code[1:4]:
                    exec(compile(source, "approval-gate-cell", "exec"), namespace)
                run.assert_not_called()
            self.assertFalse(namespace["APPROVE_INSTALL"])
            self.assertFalse(namespace["APPROVE_CHECKPOINT_DOWNLOAD"])
            self.assertFalse(namespace["RUN_INFERENCE"])

    def test_notebook_contains_no_precomputed_model_result(self):
        import json
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / "notebooks/kaggle_triposr_reconstruction.ipynb").read_text(encoding="utf-8"))
        self.assertTrue(all(not cell.get("outputs") for cell in notebook["cells"]))


if __name__ == "__main__":
    unittest.main()
