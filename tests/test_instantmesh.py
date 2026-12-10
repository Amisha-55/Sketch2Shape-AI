"""Offline gates/math/input tests; never pretrained inference evidence."""
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/"kaggle"/(name+".py"))
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result); return result


class InstantMeshGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.session = module("instantmesh_session")

    def test_all_expensive_actions_require_separate_approval(self):
        for action in (lambda: self.session.setup(False), lambda: self.session.download(False),
                       lambda: self.session.infer(False, None)):
            with self.subTest(action=action), patch.object(self.session,"ensure_kaggle") as ensure, \
                 patch.object(self.session,"run") as run, patch.object(self.session,"fetch") as fetch:
                with self.assertRaisesRegex(RuntimeError,"not approved"): action()
                ensure.assert_not_called(); run.assert_not_called(); fetch.assert_not_called()

    def test_windows_setup_is_refused(self):
        with patch.object(self.session.platform,"system",return_value="Windows"):
            with self.assertRaisesRegex(RuntimeError,"Kaggle Linux"):self.session.ensure_kaggle()

    def test_child_environment_isolated_and_credentials_not_forwarded(self):
        with patch.dict(self.session.os.environ,{"HF_TOKEN":"test-only-secret","KAGGLE_API_TOKEN":"test-only-secret",
                                              "PYTHONHOME":"bad","PIP_EXTRA_INDEX_URL":"bad"}):
            env=self.session.child_env(offline=True)
        self.assertNotIn("HF_TOKEN",env);self.assertNotIn("KAGGLE_API_TOKEN",env)
        self.assertNotIn("PYTHONHOME",env);self.assertNotIn("PIP_EXTRA_INDEX_URL",env)
        self.assertEqual(env["HF_HUB_OFFLINE"],"1");self.assertEqual(env["CUDA_VISIBLE_DEVICES"],"0")
        self.assertEqual(env["TORCH_CUDA_ARCH_LIST"],"7.5")

    def test_t4_memory_is_not_pooled(self):
        result=SimpleNamespace(stdout="Tesla T4, 15360, 8000\nTesla T4, 15360, 15000\n")
        with patch.object(self.session.subprocess,"run",return_value=result):
            with self.assertRaisesRegex(RuntimeError,"not pooled"):self.session.check_gpu_disk(0)

    def test_download_manifest_is_bounded_and_omits_unused_unet(self):
        manifest=json.loads((ROOT/"kaggle/instantmesh-manifest.json").read_text())
        self.assertEqual(sum(i["bytes"] for i in manifest["models"]),5704110689)
        self.assertTrue(all(len(i["sha256"])==64 for i in manifest["models"]))
        self.assertFalse(any(i["path"]=="unet/diffusion_pytorch_model.safetensors" for i in manifest["models"]))
        self.assertTrue(any(i["path"]=="instant_mesh_large.ckpt" for i in manifest["models"]))
        self.assertFalse(any("instant_nerf" in i["path"] for i in manifest["models"]))

    def test_streaming_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/"fixture";p.write_bytes(b"abc")
            self.assertEqual(self.session.sha_file(p),"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_archive_excludes_environment_weights_and_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ("runs/attempt/run.json","weights/large.ckpt","env/secret","hf-cache/cache"):
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text("fixture")
            with patch.object(self.session,"ROOT",root),patch.object(self.session,"ensure_kaggle"), contextlib.redirect_stdout(io.StringIO()):
                output=self.session.archive()
            import zipfile
            with zipfile.ZipFile(output) as archive:self.assertEqual(archive.namelist(),["runs/attempt/run.json"])

    def test_notebook_flags_skip_all_execution(self):
        notebook=json.loads((ROOT/"notebooks/kaggle_instantmesh_reconstruction.ipynb").read_text())
        namespace={"ROOT":Path("unused"),"Path":Path}
        with patch.dict("sys.modules",{"IPython.display":SimpleNamespace(display=lambda *a:None,Image=lambda *a:None)}), \
             patch("subprocess.run") as run,contextlib.redirect_stdout(io.StringIO()):
            for index in (5,7,9,11,13):exec("".join(notebook["cells"][index]["source"]),namespace)
        run.assert_not_called()
        for name in ("APPROVE_INSTALL","APPROVE_DOWNLOAD","RUN_PREPARATION","APPROVE_INFERENCE","INPUT_VISUALLY_APPROVED","CREATE_EVIDENCE_ZIP"):
            self.assertIs(namespace[name],False)

    def test_notebook_bundle_matches_new_source(self):
        notebook=json.loads((ROOT/"notebooks/kaggle_instantmesh_reconstruction.ipynb").read_text())
        for c in notebook["cells"]:
            if c["cell_type"]=="code":compile("".join(c["source"]),"cell","exec")
            self.assertFalse(c.get("outputs"))
        tree=ast.parse("".join(notebook["cells"][1]["source"]))
        bundle=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="BUNDLE" for t in n.targets))
        for name,value in bundle.items():
            if name=="sketch2shape/__init__.py":continue
            path=ROOT/name if name.startswith("sketch2shape/") else ROOT/"kaggle"/name
            self.assertEqual(value,path.read_text(),name)


class InstantMeshMath(unittest.TestCase):
    def test_chunked_geometry_matches_original_decoder_operations(self):
        memory=module("instantmesh_memory")
        torch.manual_seed(11)
        decoder=SimpleNamespace(net_sdf=torch.nn.Linear(12,1),net_deformation=torch.nn.Linear(12,3),
                                net_weight=torch.nn.Linear(96,21))
        synth=SimpleNamespace(plane_axes=torch.eye(3),rendering_kwargs={"box_warp":2.0},decoder=decoder)
        coords=torch.rand(1,41,3);planes=torch.zeros(1,3,4,4,4);indices=torch.randint(0,41,(13,8))
        def sampler(axes,planes,coordinates,**kwargs):
            features=coordinates[:,:,:1]+torch.arange(4).reshape(1,1,4)
            return features.unsqueeze(1).repeat(1,3,1,1)
        sampled=sampler(None,planes,coords).permute(0,2,1,3).reshape(1,41,12)
        expected=(decoder.net_sdf(sampled),decoder.net_deformation(sampled),
                  decoder.net_weight(torch.index_select(sampled,1,indices.reshape(-1)).reshape(1,13,96))*0.1)
        with torch.inference_mode():
            for v,c in ((7,3),(41,13),(100,100)):
                actual=memory.geometry_in_chunks(synth,planes,coords,indices,vertex_chunk=v,cube_chunk=c,sample_fn=sampler)
                for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        with self.assertRaises(ValueError):memory.geometry_in_chunks(synth,planes,coords,indices,vertex_chunk=0,sample_fn=sampler)

    def test_six_view_split_matches_official_row_major_layout(self):
        tree=ast.parse((ROOT/"kaggle/instantmesh_worker.py").read_text())
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=="images" for x in n.targets) and isinstance(n.value,ast.Call) and "torch.from_numpy" in ast.unparse(n.value))
        array=np.zeros((960,640,3),dtype=np.float32)
        for i in range(6):array[(i//2)*320:(i//2+1)*320,(i%2)*320:(i%2+1)*320]=i
        images=eval(compile(ast.Expression(node.value),"view-split","eval"),{"torch":torch,"array":array})
        self.assertEqual(tuple(images.shape),(6,3,320,320))
        for i in range(6):self.assertTrue(torch.all(images[i]==i))

    def test_white_background_preparation_retains_alpha_gaps_and_color(self):
        import sys
        with patch.dict(sys.modules,{"instantmesh_session":SimpleNamespace(ROOT=Path("unused"),ensure_kaggle=lambda:None)}):
            prepare=module("instantmesh_prepare")
        image=Image.new("RGBA",(100,100),(0,0,0,0));draw=ImageDraw.Draw(image)
        draw.rectangle((20,10,79,40),fill=(180,40,20,255))
        draw.rectangle((20,41,27,89),fill=(180,40,20,255));draw.rectangle((72,41,79,89),fill=(180,40,20,255))
        output=np.asarray(prepare.white_input(image))
        self.assertEqual(output.shape,(512,512,3));np.testing.assert_array_equal(output[0,0],[255,255,255])
        self.assertTrue(np.any(np.all(output==[180,40,20],axis=-1)))
        np.testing.assert_array_equal(output[380,256],[255,255,255])


if __name__=="__main__":unittest.main()
