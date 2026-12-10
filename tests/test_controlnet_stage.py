"""Offline approval/manifest checks, not ControlNet execution evidence."""
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/"kaggle"/(name+".py"))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class ControlNetStageTests(unittest.TestCase):
    def test_separate_gates_block_before_network_or_gpu(self):
        session=load("instantmesh_session")
        with patch.dict(sys.modules,{"instantmesh_session":session}):stage=load("controlnet_stage")
        with patch.object(stage,"ensure_kaggle") as ensure,patch.object(stage,"fetch") as fetch:
            with self.assertRaisesRegex(RuntimeError,"separate approval"):stage.download(False)
            with self.assertRaisesRegex(RuntimeError,"separate approval"):stage.refine(False,None)
            ensure.assert_not_called();fetch.assert_not_called()

    def test_manifest_pins_consent_size_and_safety_checker(self):
        manifest=json.loads((ROOT/"kaggle/controlnet-manifest.json").read_text())
        self.assertEqual(manifest["total_bytes"],3464817271)
        self.assertEqual(sum(f["bytes"] for f in manifest["files"]),manifest["total_bytes"])
        self.assertTrue(all(len(f["sha256"])==64 and len(f["revision"])==40 for f in manifest["files"]))
        self.assertTrue(any(f["path"]=="safety_checker/model.fp16.safetensors" for f in manifest["files"]))
        self.assertTrue(any(f["group"]=="scribble" and f["path"].endswith("fp16.safetensors") for f in manifest["files"]))

    def test_notebook_bundle_and_all_default_gates(self):
        notebook=json.loads((ROOT/"notebooks/kaggle_controlnet_refinement.ipynb").read_text())
        for cell in notebook["cells"]:
            self.assertFalse(cell.get("outputs"))
            if cell["cell_type"]=="code":compile("".join(cell["source"]),"cell","exec")
        tree=ast.parse("".join(notebook["cells"][1]["source"]))
        bundle=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="BUNDLE" for t in n.targets))
        for name,value in bundle.items():self.assertEqual(value,(ROOT/"kaggle"/name).read_text())
        namespace={"Path":Path}
        with patch("subprocess.run") as run,contextlib.redirect_stdout(io.StringIO()):
            for index in (3,5,7):exec("".join(notebook["cells"][index]["source"]),namespace)
            run.assert_not_called()
        for name in ("APPROVE_CONTROLNET_DOWNLOAD","APPROVE_CONTROLNET_INFERENCE","CREATE_REFINEMENT_ZIP"):
            self.assertIs(namespace[name],False)


if __name__=="__main__":unittest.main()
