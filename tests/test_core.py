"""Offline utility tests. Procedural geometry is ONLY a validator fixture, never AI output."""
import asyncio
from io import BytesIO
import json
from pathlib import Path
import struct
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw
import trimesh
from trimesh.visual.texture import TextureVisuals
from trimesh.visual.material import PBRMaterial

from sketch2shape.api import app
from sketch2shape.config import Settings
from sketch2shape.errors import InputError, MeshError, ProviderFailure, ProviderTimeout, ProviderUnavailable
from sketch2shape.mesh_validation import validate_mesh_bytes
from sketch2shape.pipeline import reconstruct, wait_for_mesh
from sketch2shape.preprocessing import decode_image, prepare_sketch, validate_prompt
from sketch2shape.providers import (
    Capabilities, JobState, JobStatus, ProviderJob, ProviderRegistry, RemoteArtifact,
)


def sketch(mode: str = "RGB", background="white", ink="black") -> bytes:
    image = Image.new(mode, (256, 192), background)
    draw = ImageDraw.Draw(image)
    draw.rectangle((60, 35, 190, 150), outline=ink, width=3)
    draw.line((60, 35, 125, 8, 190, 35), fill=ink, width=3)
    out = BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def fixture_glb(textured: bool = False) -> bytes:
    # This synthetic box proves serialization/validation logic ONLY.
    mesh = trimesh.creation.box()
    if textured:
        mesh.visual = TextureVisuals(
            uv=np.zeros((len(mesh.vertices), 2)),
            material=PBRMaterial(baseColorTexture=Image.new("RGB", (4, 4), "red")),
        )
    return mesh.export(file_type="glb")


class PreprocessingTests(unittest.TestCase):
    def test_aspect_padding_determinism_and_edges(self):
        data = sketch()
        result = prepare_sketch(data)
        self.assertEqual(result.png, prepare_sketch(data).png)
        image = np.asarray(Image.open(BytesIO(result.png)))
        self.assertEqual(image.shape, (512, 512, 3))
        self.assertTrue(np.all(image[0] == 255))
        self.assertTrue(np.any(np.asarray(Image.open(BytesIO(result.edges_png))) > 0))
        self.assertEqual(result.original_size, (256, 192))
        self.assertEqual(len(result.input_sha256), 64)

    def test_transparent_drawing(self):
        result = prepare_sketch(sketch("RGBA", (0, 0, 0, 0), (0, 0, 0, 255)))
        self.assertFalse(result.inverted)

    def test_white_on_black(self):
        self.assertTrue(prepare_sketch(sketch(background="black", ink="white")).inverted)

    def test_color_preserved(self):
        result = prepare_sketch(sketch(ink="red"))
        pixels = np.asarray(Image.open(BytesIO(result.png)))
        self.assertTrue(np.any(pixels[:, :, 0] > pixels[:, :, 1] + 20.0))

    def test_bad_images(self):
        for data in (b"", b"not an image", b"x" * (10 * 1024 * 1024 + 1)):
            with self.subTest(size=len(data)), self.assertRaises(InputError):
                decode_image(data)

    def test_blank_small_and_animated(self):
        for image in (Image.new("RGB", (64, 64), "white"), Image.new("RGB", (8, 8), "white")):
            out = BytesIO()
            image.save(out, "PNG")
            with self.assertRaises(InputError):
                prepare_sketch(out.getvalue())
        out = BytesIO()
        Image.new("RGB", (64, 64), "red").save(
            out, "PNG", save_all=True, append_images=[Image.new("RGB", (64, 64), "blue")]
        )
        with self.assertRaises(InputError):
            decode_image(out.getvalue())

    def test_limits_and_prompt(self):
        with self.assertRaises(InputError):
            prepare_sketch(sketch(), size=20)
        self.assertEqual(validate_prompt(None), "")
        self.assertEqual(validate_prompt(" red wood "), "red wood")
        for prompt in ("x" * 1001, "red\x00", 4):
            with self.assertRaises(InputError):
                validate_prompt(prompt)


class MeshTests(unittest.TestCase):
    def test_reopen_glb_and_textures(self):
        report = validate_mesh_bytes(fixture_glb(True), require_texture=True)
        self.assertEqual(report.faces, 12)
        self.assertEqual(report.spatial_rank, 3)
        self.assertEqual(report.textured_meshes, 1)
        self.assertTrue(report.watertight)

    def test_obj_geometry(self):
        data = trimesh.creation.box().export(file_type="obj").encode()
        self.assertEqual(validate_mesh_bytes(data, "obj").faces, 12)

    def test_texture_required(self):
        with self.assertRaises(MeshError):
            validate_mesh_bytes(fixture_glb(), require_texture=True)

    def test_rotated_plane_rejected(self):
        mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                               faces=[[0, 1, 2], [0, 2, 3]], process=False)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(0.7, [1, 1, 1]))
        with self.assertRaisesRegex(MeshError, "planar"):
            validate_mesh_bytes(mesh.export(file_type="glb"))

    def test_unreferenced_depth_cannot_hide_plane(self):
        data = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 99\nf 1 2 3\n"
        with self.assertRaises(MeshError):
            validate_mesh_bytes(data, "obj")

    def test_scene_transform_and_instances(self):
        scene = trimesh.Scene()
        scene.add_geometry(trimesh.creation.box(), transform=trimesh.transformations.scale_matrix(3))
        report = validate_mesh_bytes(scene.export(file_type="glb"))
        self.assertTrue(np.allclose(report.extents, (3, 3, 3)))

    def test_corrupt_empty_and_external(self):
        for data in (b"", b"glTF", fixture_glb()[:-4]):
            with self.assertRaises(MeshError):
                validate_mesh_bytes(data)
        with self.assertRaises(MeshError):
            validate_mesh_bytes(b"mtllib ../../secret.mtl\nv 0 0 0", "obj")
        document = json.dumps({"asset": {"version": "2.0"}, "buffers": [
            {"uri": "https://example.com/model.bin", "byteLength": 4}]}).encode()
        document += b" " * (-len(document) % 4)
        data = struct.pack("<4sIII", b"glTF", 2, 20 + len(document), len(document))
        data += struct.pack("<I", 0x4E4F534A) + document
        with self.assertRaisesRegex(MeshError, "external"):
            validate_mesh_bytes(data)

    def test_degenerate_and_nonfinite(self):
        for data in (b"v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n",
                     b"v nan 0 0\nv 1 0 0\nv 0 1 1\nf 1 2 3\n"):
            with self.assertRaises(MeshError):
                validate_mesh_bytes(data, "obj")


class ConfigurationTests(unittest.TestCase):
    def test_safe_defaults_and_secret_repr(self):
        settings = Settings.from_env({"TRIPO_API_KEY": "test-secret"})
        self.assertFalse(settings.allow_remote_generation)
        self.assertEqual(settings.provider, "disabled")
        self.assertNotIn("test-secret", repr(settings))

    def test_invalid_config(self):
        for env in ({"ALLOW_REMOTE_GENERATION": "yes"},
                    {"GENERATION_TIMEOUT_SECONDS": "nan"},
                    {"POLL_INTERVAL_SECONDS": "0"},
                    {"RECONSTRUCTION_PROVIDER": "unknown"}):
            with self.assertRaises(InputError):
                Settings.from_env(env)

    def test_registry_unconfigured(self):
        with self.assertRaises(ProviderUnavailable):
            ProviderRegistry().get("tripo")


class ScriptedProvider:
    """Deterministic offline test double, not an application backend."""
    name = "tripo"
    capabilities = Capabilities()

    def __init__(self, states=None, data=None):
        self.states = list(states or [JobStatus(JobState.RUNNING)])
        self.data = fixture_glb(True) if data is None else data
        self.submissions = 0

    async def submit(self, request):
        self.submissions += 1
        return ProviderJob("offline-test-only", self.name, request.model)

    async def poll(self, job):
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]

    async def download(self, artifact, max_bytes):
        return self.data


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_never_submits(self):
        provider = ScriptedProvider()
        with self.assertRaises(ProviderUnavailable):
            await reconstruct(sketch(), None, provider, Settings())
        self.assertEqual(provider.submissions, 0)

    async def test_prompt_not_silently_ignored(self):
        provider = ScriptedProvider()
        settings = Settings(provider="tripo", model="test-version", allow_remote_generation=True)
        with self.assertRaises(InputError):
            await reconstruct(sketch(), "red wood", provider, settings)
        self.assertEqual(provider.submissions, 0)

    async def test_offline_orchestration(self):
        provider = ScriptedProvider([JobStatus(
            JobState.SUCCEEDED, RemoteArtifact("offline-fixture", "glb"))])
        result = await reconstruct(sketch(), None, provider, Settings(
            provider="tripo", model="test-version", allow_remote_generation=True))
        self.assertEqual(provider.submissions, 1)
        self.assertEqual(result.report.textured_meshes, 1)

    async def test_resume_timeout_does_not_resubmit(self):
        provider = ScriptedProvider()
        with self.assertRaises(ProviderTimeout) as caught:
            await wait_for_mesh(provider, ProviderJob("resume-test", "tripo", "test"),
                                timeout_seconds=0.02, poll_interval_seconds=0.005)
        self.assertEqual(caught.exception.job_id, "resume-test")
        self.assertEqual(provider.submissions, 0)

    async def test_failure_and_false_success(self):
        for status in (JobStatus(JobState.FAILED), JobStatus(JobState.CANCELLED),
                       JobStatus(JobState.SUCCEEDED)):
            with self.subTest(status=status), self.assertRaises(ProviderFailure):
                await wait_for_mesh(ScriptedProvider([status]), ProviderJob("test", "tripo", "test"))

    async def test_bad_artifact_never_accepted(self):
        provider = ScriptedProvider([JobStatus(
            JobState.SUCCEEDED, RemoteArtifact("offline-fixture", "glb"))], data=b"not a mesh")
        with self.assertRaises(MeshError):
            await wait_for_mesh(provider, ProviderJob("test", "tripo", "test"))


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_is_honest(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["reconstruction"], "unavailable")

    def test_preprocess_endpoint(self):
        response = self.client.post("/preprocess", files={"image": ("sketch.png", sketch(), "image/png")},
                                    data={"prompt": "red wood"})
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["reconstruction_performed"])

    def test_disguised_image_rejected(self):
        response = self.client.post("/preprocess", files={"image": ("sketch.png", b"invalid", "image/png")})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
