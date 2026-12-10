"""Final-notebook offline tests. No GPU inference or model downloads."""
import ast
import base64
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch
import zipfile
import zlib

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("s2s_final_test",ROOT/"kaggle/instantmesh_final.py")
F=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(F)


def payload():
    nb=json.loads((ROOT/"notebooks/Sketch2Shape_InstantMesh_Final.ipynb").read_text())
    tree=ast.parse("".join(nb["cells"][4]["source"]))
    encoded=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=="_PAYLOAD" for x in n.targets))
    raw=zlib.decompress(base64.b64decode(encoded))
    return nb,raw,json.loads(raw)


class FinalNotebookTests(unittest.TestCase):
    def test_bundle_hash_sources_and_syntax(self):
        nb,raw,files=payload()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),nb["metadata"]["sketch2shape"]["bundle_sha256"])
        for name,text in files.items():
            if name=="sketch2shape/__init__.py":continue
            source=ROOT/"kaggle/instantmesh_worker_final.py" if name=="instantmesh_worker.py" else ROOT/name if name.startswith("sketch2shape/") else ROOT/"kaggle"/name
            self.assertEqual(text,source.read_text(),name)
            if name.endswith(".py"):ast.parse(text,feature_version=(3,10))
        for cell in nb["cells"]:
            self.assertFalse(cell.get("outputs"))
            if cell["cell_type"]=="code":compile("".join(cell["source"]),"cell","exec")

    def test_default_flags_do_not_call_install_download_or_inference(self):
        nb,_,_=payload();fake=Mock();namespace={"Path":Path,"F":fake}
        with contextlib.redirect_stdout(io.StringIO()):
            exec("".join(nb["cells"][2]["source"]),namespace)
            for index in (6,8,10,12,14,16,18):exec("".join(nb["cells"][index]["source"]),namespace)
        self.assertEqual(fake.mock_calls,[])
        for flag in ("VERIFY_ENVIRONMENT","APPROVE_INSTALL","CHECK_WEIGHTS","APPROVE_DOWNLOAD","PREPARE_INPUT","INPUT_VISUALLY_APPROVED","RUN_MULTIVIEW","MULTIVIEW_VISUALLY_APPROVED","RUN_RECONSTRUCTION","SHOW_RESULTS","EXPORT_RESULTS"):
            self.assertIs(namespace[flag],False)

    def test_exact_reported_fp16_component_loop_precedes_cuda(self):
        tree=ast.parse((ROOT/"kaggle/instantmesh_worker_final.py").read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="multiview")
        loop=next(n for n in function.body if isinstance(n,ast.For))
        self.assertEqual(ast.unparse(loop.iter),"pipeline.components.values()")
        self.assertEqual(ast.unparse(loop.body[0].test),"isinstance(component, torch.nn.Module)")
        self.assertEqual(ast.unparse(loop.body[0].body[0]),"component.to(dtype=torch.float16)")
        cuda=next(n for n in function.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=="pipeline.to")
        self.assertLess(loop.lineno,cuda.lineno);self.assertEqual(ast.unparse(cuda.value),"pipeline.to('cuda')")

    def test_existing_environment_is_never_reinstalled(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);python=root/"python";python.touch()
            versions=SimpleNamespace(stdout=json.dumps({"python":"test-fixture","packages":{}}))
            freeze=SimpleNamespace(stdout="test-fixture==1\n")
            with patch.object(F,"ROOT",root),patch.object(F,"HERE",root),patch.object(F.im,"PYTHON",python), \
                 patch.object(F.im,"ensure_kaggle"),patch.object(F.im,"verify") as verify,patch.object(F.im,"setup") as install, \
                 patch.object(F.subprocess,"run",side_effect=[versions,freeze]),contextlib.redirect_stdout(io.StringIO()):
                F.environment(approve_install=True)
            verify.assert_called_once();install.assert_not_called()
            self.assertTrue((root/"runtime-pip-freeze.txt").is_file())

    def test_missing_environment_requires_explicit_approval(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(F.im,"PYTHON",Path(directory)/"missing"), \
             patch.object(F.im,"ensure_kaggle"),patch.object(F.im,"setup") as install:
            with self.assertRaisesRegex(RuntimeError,"explicitly"):F.environment(False)
            install.assert_not_called()

    def test_matching_runtime_weights_skip_network_even_if_download_approved(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data=b"tiny unit-test fixture, not pretrained weights"
            item={"group":"instantmesh","path":"fixture.bin","bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}
            path=root/"weights/instantmesh/fixture.bin";path.parent.mkdir(parents=True);path.write_bytes(data)
            (root/"setup-status.json").write_text('{"status":"imports_cuda_rasterizer_passed"}')
            (root/"instantmesh-manifest.json").write_text('{}')
            with patch.object(F,"ROOT",root),patch.object(F,"HERE",root),patch.object(F.im,"ensure_kaggle"), \
                 patch.object(F.im,"manifest",return_value={"models":[item]}),patch.object(F.im,"fetch") as fetch, \
                 patch.object(F.shutil,"disk_usage",return_value=SimpleNamespace(free=10*1024**3)),contextlib.redirect_stdout(io.StringIO()):
                result=F.weights(True)
            self.assertEqual(result["downloaded_bytes"],0);self.assertEqual(result["reused_runtime_files"],1);fetch.assert_not_called()

    def test_gpu_gates_and_reference_run_preservation(self):
        with self.assertRaisesRegex(RuntimeError,"approval"):F.multiview(None,None,False)
        with self.assertRaisesRegex(RuntimeError,"approval"):F.reconstruct(None,False)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);reference=root/"runs"/F.REFERENCE_RUN;reference.mkdir(parents=True)
            model=reference/"model.glb";model.write_bytes(b"reference sentinel")
            with patch.object(F,"ROOT",root),patch.object(F.im,"ensure_kaggle"),patch.object(F,"_ready"),patch.object(F.im,"check_gpu_disk"),patch.object(F,"stage") as stage:
                with self.assertRaisesRegex(ValueError,"Preserve"):F.reconstruct(reference,True)
                stage.assert_not_called()
            self.assertEqual(model.read_bytes(),b"reference sentinel")

    def test_zip_export_is_unique_scoped_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=root/"runs"/"new-run";run.mkdir(parents=True);(run/"run.json").write_text('{"status":"failed"}')
            (root/"weights").mkdir();(root/"weights/huge.ckpt").write_bytes(b"do not archive")
            with patch.object(F,"ROOT",root),patch.object(F.im,"ensure_kaggle"):
                first=F.export(run);second=F.export(run)
            self.assertNotEqual(first,second)
            with zipfile.ZipFile(first) as archive:self.assertEqual(archive.namelist(),["run.json"])
            self.assertEqual((root/"weights/huge.ckpt").read_bytes(),b"do not archive")

    def test_failed_new_attempt_clears_previous_preview_or_run(self):
        nb,_,_=payload()
        for index,flags,variable in [(10,{"PREPARE_INPUT"},"PREVIEW"),(12,{"RUN_MULTIVIEW","INPUT_VISUALLY_APPROVED"},"RUN_DIR")]:
            tree=ast.parse("".join(nb["cells"][index]["source"]))
            for node in tree.body:
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in flags for t in node.targets):
                    node.value=ast.Constant(True)
            fake=Mock();fake.prepare.side_effect=RuntimeError("fixture failure");fake.multiview.side_effect=RuntimeError("fixture failure")
            namespace={"F":fake,"PREVIEW":Path("previous-preview"),"RUN_DIR":Path("previous-run"),"INPUT_IMAGE":Path("new-image"),"FOREGROUND_MASK":None}
            with self.assertRaisesRegex(RuntimeError,"fixture failure"):
                exec(compile(ast.fix_missing_locations(tree),"cell","exec"),namespace)
            self.assertIsNone(namespace[variable])


if __name__=="__main__":unittest.main()
