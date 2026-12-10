"""Local API workflow tests. Procedural meshes are validation fixtures only."""
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from fastapi.testclient import TestClient
from PIL import Image,ImageDraw
import trimesh

from sketch2shape.api import app
from sketch2shape.manual_provider import ManualKaggleProvider
from sketch2shape.mesh_validation import validate_mesh_bytes


def sketch():
    image=Image.new("RGB",(160,128),"white")
    ImageDraw.Draw(image).line((25,20,120,100),fill="black",width=4)
    stream=BytesIO();image.save(stream,format="PNG");return stream.getvalue()


def fixture_glb():
    # Never distributed as an AI result or used as an application sample.
    return trimesh.creation.box(extents=(1,2,3)).export(file_type="glb")


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        self.env=patch.dict(os.environ,{"SKETCH2SHAPE_DATA_DIR":self.directory.name})
        self.env.start();self.client=TestClient(app)
    def tearDown(self):
        self.client.close();self.env.stop();self.directory.cleanup()

    def create(self,prompt=""):
        response=self.client.post("/api/app/jobs",files={"image":("sketch.png",sketch(),"image/png")},data={"prompt":prompt})
        self.assertEqual(response.status_code,201,response.text);return response.json()

    def test_request_is_manual_prompt_saved_but_not_applied(self):
        record=self.create("wooden chair")
        self.assertEqual(record["stage"],"awaiting_gpu")
        self.assertFalse(record["live_inference"]);self.assertFalse(record["prompt_applied"])
        self.assertEqual(record["prompt"],"wooden chair")
        caps=self.client.get("/api/app/capabilities").json()
        self.assertFalse(caps["live_generation"])
        self.assertEqual(self.client.get("/api/app/jobs/"+record["id"]).json(),record)
        archive=self.client.get(f'/api/app/jobs/{record["id"]}/request.zip')
        self.assertEqual(archive.status_code,200)
        with zipfile.ZipFile(BytesIO(archive.content)) as zip:
            self.assertIn("prepared.png",zip.namelist());self.assertIn("original.png",zip.namelist())
            self.assertFalse(json.loads(zip.read("request.json"))["generation_verified"])

    def test_real_import_export_flow_validates_both_formats(self):
        record=self.create();identifier=record["id"]
        response=self.client.post("/api/app/models",files={"model":("fixture.glb",fixture_glb(),"model/gltf-binary")},data={"identifier":identifier,"origin":"sample"})
        self.assertEqual(response.status_code,201,response.text)
        imported=response.json();self.assertEqual(imported["origin"],"sample")
        self.assertEqual(imported["stage"],"imported");self.assertFalse(imported["generation_verified"])
        self.assertEqual(imported["input_match"],"not_verified")
        for extension in ("glb","obj"):
            file=self.client.get(f"/api/app/jobs/{identifier}/files/model.{extension}")
            self.assertEqual(file.status_code,200)
            report=validate_mesh_bytes(file.content,extension)
            self.assertEqual(report.spatial_rank,3)
            self.assertGreater(report.faces,0)

    def test_empty_state_model_import_does_not_require_fake_request(self):
        response=self.client.post("/api/app/models",files={"model":("fixture.glb",fixture_glb())},data={"origin":"sample"})
        self.assertEqual(response.status_code,201,response.text)
        record=response.json();self.assertEqual(record["model"],"user-imported")
        self.assertFalse(record["live_inference"])

    def test_bad_or_external_models_are_rejected(self):
        response=self.client.post("/api/app/models",files={"model":("broken.glb",b"bad")})
        self.assertEqual(response.status_code,422)
        obj=b"mtllib https://example.org/model.mtl\nv 0 0 0\n"
        self.assertEqual(self.client.post("/api/app/models",files={"model":("bad.obj",obj)}).status_code,422)
        self.assertEqual(self.client.post("/api/app/models",files={"model":("bad.exe",fixture_glb())}).status_code,422)

    def test_blank_input_and_prompt_validation_still_apply(self):
        data=BytesIO();Image.new("RGB",(64,64),"white").save(data,format="PNG")
        self.assertEqual(self.client.post("/api/app/jobs",files={"image":("blank.png",data.getvalue())}).status_code,422)
        self.assertEqual(self.client.post("/api/app/jobs",files={"image":("sketch.png",sketch())},data={"prompt":"a"*1001}).status_code,422)
        self.assertEqual(self.create()["prompt"],"")

    def test_artifacts_cannot_expose_arbitrary_files(self):
        record=self.create();identifier=record["id"]
        self.assertEqual(self.client.get(f"/api/app/jobs/{identifier}/files/job.json").status_code,404)
        self.assertEqual(self.client.get(f"/api/app/jobs/{identifier}/files/model.glb").status_code,404)
        self.assertEqual(self.client.get("/api/app/jobs/not-an-id").status_code,422)
        self.assertEqual(self.client.get("/api/app/jobs/"+"0"*32).status_code,404)

    def test_second_import_cannot_overwrite_existing_result(self):
        first=self.client.post("/api/app/models",files={"model":("fixture.glb",fixture_glb())}).json()
        identifier=first["id"]
        old=self.client.get(f"/api/app/jobs/{identifier}/files/model.glb").content
        second=self.client.post("/api/app/models",files={"model":("fixture.glb",fixture_glb())},data={"identifier":identifier})
        self.assertEqual(second.status_code,422)
        self.assertEqual(self.client.get(f"/api/app/jobs/{identifier}/files/model.glb").content,old)

    def test_imported_refinement_preserves_color_and_is_unverified(self):
        record=self.create();identifier=record["id"]
        data=BytesIO();Image.new("RGB",(64,64),(220,80,30)).save(data,format="PNG")
        response=self.client.post(f"/api/app/jobs/{identifier}/refinement",files={"image":("gpu.png",data.getvalue())})
        self.assertEqual(response.status_code,200,response.text)
        self.assertFalse(response.json()["refinement_verified"])
        output=self.client.get(f"/api/app/jobs/{identifier}/files/refined.png")
        self.assertEqual(Image.open(BytesIO(output.content)).getpixel((20,20)),(220,80,30))
        repeated=self.client.post(f"/api/app/jobs/{identifier}/refinement",files={"image":("gpu.png",data.getvalue())})
        self.assertEqual(repeated.status_code,422)


if __name__=="__main__":unittest.main()
