"""Offline HTTP/async integration tests; generated primitives are test fixtures only."""
import asyncio
import hashlib
from io import BytesIO
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
from PIL import Image
import trimesh

from sketch2shape.api import app
from sketch2shape.errors import InputError
from sketch2shape.generation import GPUConfig, GPUError, GPUInferenceClient, GenerationManager, get_manager, validate_upload


def png():
    image = Image.new("RGBA", (64, 64), (100, 140, 60, 255))
    stream = BytesIO(); image.save(stream, format="PNG"); return stream.getvalue()


class FakeGPU:
    def __init__(self, failure=False, bad_hash=False, invalid_mesh=False):
        self.failure = failure; self.bad_hash = bad_hash; self.invalid_mesh = invalid_mesh
        self.digest = None; self.polls = 0
        self.data = trimesh.creation.icosphere(subdivisions=1).export(file_type="glb")

    async def submit(self, path, prompt):
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return "a" * 32

    async def get_status(self, identifier):
        self.polls += 1
        if self.failure:
            return {"status":"failed", "stage":"reconstruction"}
        if self.polls == 1:
            return {"status":"processing", "stage":"multiview"}
        data = b"not a mesh" if self.invalid_mesh else self.data
        return {"status":"completed", "stage":"export", "input_sha256":"wrong" if self.bad_hash else self.digest,
                "artifacts":{"glb":hashlib.sha256(data).hexdigest()}}

    async def get_result(self, identifier, extension):
        return b"not a mesh" if self.invalid_mesh else self.data


class GenerationTests(unittest.IsolatedAsyncioTestCase):
    async def execute(self, gpu):
        with tempfile.TemporaryDirectory() as root:
            service = GenerationManager(root, lambda: gpu, poll_seconds=0)
            created = await service.create(png(), "")
            self.assertEqual(created["status"], "queued")
            await asyncio.gather(*list(service.tasks))
            return dict(service.jobs[created["job_id"]])

    async def test_real_status_poll_and_validated_urls(self):
        gpu = FakeGPU(); state = await self.execute(gpu)
        self.assertEqual(state["status"], "completed")
        self.assertGreaterEqual(gpu.polls, 2)
        self.assertTrue(state["model_url"].startswith("/api/generate/"))
        self.assertIsNone(state["obj_url"])
        self.assertFalse(state["prompt_applied"])

    async def test_remote_failure_and_hash_binding(self):
        for gpu in (FakeGPU(failure=True), FakeGPU(bad_hash=True), FakeGPU(invalid_mesh=True)):
            state = await self.execute(gpu)
            self.assertEqual(state["status"], "failed")
            self.assertIsNone(state["model_url"])

    async def test_unique_jobs_and_raw_bytes_preserved(self):
        with tempfile.TemporaryDirectory() as root:
            service = GenerationManager(root, lambda: FakeGPU(), poll_seconds=0)
            first = await service.create(png(), "")
            second = await service.create(png(), "chair")
            self.assertNotEqual(first["job_id"], second["job_id"])
            self.assertEqual((service.root / first["job_id"] / "input.png").read_bytes(), png())
            await service.shutdown()

    async def test_timeout_is_failure(self):
        gpu = FakeGPU()
        async def wait(_):
            await asyncio.sleep(1)
        gpu.get_status = wait
        with tempfile.TemporaryDirectory() as root:
            service = GenerationManager(root, lambda: gpu, timeout=0.01)
            record = await service.create(png(), "")
            await asyncio.gather(*list(service.tasks))
            self.assertEqual(service.jobs[record["job_id"]]["status"], "failed")

    async def test_http_auth_contract_and_no_arbitrary_result_urls(self):
        seen = []
        async def handler(request):
            seen.append(request)
            if request.method == "POST":return httpx.Response(202, json={"job_id":"b"*32})
            if request.url.path.endswith("model.glb"):return httpx.Response(200, content=b"test-only")
            return httpx.Response(200, json={"status":"processing","stage":"multiview"})
        adapter = GPUInferenceClient(GPUConfig("https://gpu.invalid", "test-only-key"*4), httpx.MockTransport(handler))
        with tempfile.TemporaryDirectory() as root:
            from pathlib import Path
            image = Path(root)/"input.png";image.write_bytes(png())
            identifier = await adapter.submit(image, "")
            await adapter.get_status(identifier)
            self.assertEqual(await adapter.get_result(identifier), b"test-only")
        self.assertTrue(all(r.headers["Authorization"].startswith("Bearer ") for r in seen))
        self.assertTrue(all(r.url.host == "gpu.invalid" for r in seen))


    async def test_error_body_and_key_are_never_forwarded(self):
        secret = "test-credential-only" * 3
        async def handler(request):
            return httpx.Response(401, json={"detail":secret})
        adapter = GPUInferenceClient(GPUConfig("https://gpu.invalid",secret), httpx.MockTransport(handler))
        with self.assertRaises(GPUError) as error:
            await adapter.get_status("a"*32)
        self.assertNotIn(secret,str(error.exception))


class WorkerSafetyTests(unittest.TestCase):
    def worker(self):
        import importlib.util
        from pathlib import Path
        path = Path(__file__).resolve().parents[1]/"kaggle/instantmesh_http_worker.py"
        spec = importlib.util.spec_from_file_location("worker_safety_test",path)
        worker = importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
        return worker

    def test_worker_requires_explicit_gpu_approval(self):
        worker = self.worker()
        with patch.dict("os.environ", {"GPU_WORKER_ENABLE_INFERENCE":"0"}):
            with self.assertRaisesRegex(RuntimeError,"approval"):
                with TestClient(worker.app):pass

    def test_every_worker_route_requires_bearer_auth(self):
        worker = self.worker();worker.KEY="test-only-key"*4
        # No context manager: deliberately do not enter GPU startup/lifespan.
        client = TestClient(worker.app)
        for url in ("/health", "/jobs/"+"a"*32, "/jobs/"+"a"*32+"/files/model.glb"):
            self.assertEqual(client.get(url).status_code,401)
        self.assertEqual(client.post("/jobs",files={"image":("input.png",png())}).status_code,401)
        self.assertEqual(client.get("/docs").status_code,404)


class GenerationAPITests(unittest.TestCase):
    def test_upload_validation(self):
        for data in (b"", b"invalid", b"x"*(10*1024**2+1)):
            with self.assertRaises(InputError):validate_upload(data)
        stream = BytesIO(); Image.new("RGB", (8,8)).save(stream, "WEBP")
        with self.assertRaises(InputError):validate_upload(stream.getvalue())

    def test_configuration_rejects_non_tls_and_hides_key(self):
        with patch.dict("os.environ", {"GPU_INFERENCE_URL":"http://external.invalid","GPU_INFERENCE_API_KEY":"x"*40}):
            with self.assertRaises(GPUError):GPUConfig.from_env()
        self.assertNotIn("secret-value", repr(GPUConfig("https://gpu.invalid", "secret-value")))

    def test_api_job_status_artifacts_and_missing_config(self):
        import time
        with tempfile.TemporaryDirectory() as root:
            service = GenerationManager(root, lambda: FakeGPU(), poll_seconds=0)
            app.dependency_overrides[get_manager] = lambda: service
            try:
                with TestClient(app) as client:
                    self.assertEqual(client.post("/api/generate", headers={"Origin":"https://untrusted.invalid"}, files={"image":("input.png",png())}).status_code,403)
                    self.assertEqual(client.post("/api/generate", files={"image":("bad.png",b"bad")}).status_code,422)
                    response = client.post("/api/generate", files={"image":("input.png",png(),"image/png")})
                    self.assertEqual(response.status_code,202)
                    identifier = response.json()["job_id"]
                    for _ in range(100):
                        state = client.get(f"/api/generate/{identifier}/status").json()
                        if state["status"] in {"completed","failed"}:break
                        time.sleep(0.01)
                    self.assertEqual(state["status"],"completed")
                    self.assertEqual(client.get(state["model_url"]).status_code,200)
                    self.assertEqual(client.get(f"/api/generate/{identifier}/files/input.png").status_code,404)
                    self.assertEqual(client.get("/api/generate/missing/status").status_code,404)
            finally:app.dependency_overrides.clear()
        with patch.dict("os.environ", {"GPU_INFERENCE_URL":"","GPU_INFERENCE_API_KEY":""}),TestClient(app) as client:
            response = client.post("/api/generate", files={"image":("input.png",png())})
            self.assertEqual(response.status_code,503)


if __name__ == "__main__":unittest.main()
