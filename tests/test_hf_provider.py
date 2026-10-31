"""Offline adapter contract tests; mocks are never used in the application."""
import asyncio
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from PIL import Image, ImageDraw

from sketch2shape.errors import InputError, ProviderFailure, ProviderUnavailable
from sketch2shape.hf_provider import BACKENDS, HuggingFaceProvider, anonymous_client, artifact_url, safe_failure
from sketch2shape.providers import JobState, ReconstructionRequest, RemoteArtifact


def input_image():
    image = Image.new("RGB", (64, 64), "white")
    ImageDraw.Draw(image).rectangle((10, 10, 50, 50), outline="black", width=3)
    data = BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


class ImmediateJob:
    def __init__(self, result=None, error=None):
        self.value, self.error = result, error

    def done(self):
        return True

    def result(self):
        if self.error:
            raise self.error
        return self.value


class FakeClient:
    api_prefix = "gradio_api/"

    def __init__(self, host, error=None):
        self.host, self.error = host, error
        self.calls = []
        self.closed = False

    def view_api(self, **kwargs):
        return {"named_endpoints": {name: {} for name in (
            "/start_session", "/image_to_3d", "/extract_glb", "/generation_all")}}

    def submit(self, api_name, **kwargs):
        self.calls.append((api_name, kwargs))
        if api_name == "/image_to_3d" and self.error:
            return ImmediateJob(error=self.error)
        file = {"url": self.host + "/gradio_api/file=/tmp/test.glb"}
        return ImmediateJob((file, file) if api_name in ("/extract_glb", "/generation_all") else None)

    def close(self):
        self.closed = True


class UrlAndBudgetTests(unittest.TestCase):
    def test_anonymous_never_uses_cached_credentials(self):
        with patch("gradio_client.Client") as client:
            anonymous_client(BACKENDS["trellis2"]["host"])
            kwargs = client.call_args.kwargs
            self.assertIs(kwargs["token"], False)
            self.assertFalse(kwargs["download_files"])
            self.assertEqual(kwargs["headers"]["x-hf-authorization"], "")

    def test_urls_and_gradio_update(self):
        host = BACKENDS["trellis2"]["host"]
        self.assertEqual(artifact_url({"__type__": "update", "value": {"path": "/tmp/a.glb"}},
                                      host, "gradio_api/"),
                         host + "/gradio_api/file=/tmp/a.glb")
        for value in ("https://evil.test/a.glb", "https://user:pass@microsoft-trellis-2.hf.space/a.glb",
                      "https://microsoft-trellis-2.hf.space/a.png", "", {}):
            with self.subTest(value=value), self.assertRaises(ProviderFailure):
                artifact_url(value, host, "")

    def test_safe_error_classification(self):
        self.assertIn("quota", safe_failure(RuntimeError("GPU quota exceeded")))
        self.assertIn("Anonymous", safe_failure(RuntimeError("403 Unauthorized")))
        self.assertNotIn("secret", safe_failure(RuntimeError("secret access URL")))
        self.assertIn("timed out", safe_failure(TimeoutError()))

    def test_unreviewed_host_rejected(self):
        with self.assertRaises(InputError):
            HuggingFaceProvider("random-paid-host")


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def finish(self, provider, job):
        for _ in range(200):
            status = await provider.poll(job)
            if status.state == JobState.SUCCEEDED:
                return status
            await asyncio.sleep(0.01)
        self.fail("Offline test worker did not finish")

    async def test_trellis_session_stages(self):
        client = FakeClient(BACKENDS["trellis2"]["host"])
        provider = HuggingFaceProvider(client_factory=lambda host: client)
        try:
            job = await provider.submit(ReconstructionRequest(input_image(), provider.model))
            status = await self.finish(provider, job)
            self.assertEqual([call[0] for call in client.calls],
                             ["/start_session", "/image_to_3d", "/extract_glb"])
            self.assertEqual(client.calls[1][1]["resolution"], "512")
            self.assertEqual(client.calls[2][1]["texture_size"], 1024)
            self.assertEqual(status.artifact.format, "glb")
            self.assertTrue(client.closed)
        finally:
            provider.close()

    async def test_hunyuan_uses_textured_second_output(self):
        client = FakeClient(BACKENDS["hunyuan2"]["host"])
        provider = HuggingFaceProvider("hunyuan2", client_factory=lambda host: client)
        try:
            job = await provider.submit(ReconstructionRequest(input_image(), provider.model))
            await self.finish(provider, job)
            self.assertEqual(client.calls[0][0], "/generation_all")
            self.assertFalse(client.calls[0][1]["check_box_rembg"])
            self.assertFalse(client.calls[0][1]["randomize_seed"])
        finally:
            provider.close()

    async def test_quota_failure_is_not_fake_success(self):
        client = FakeClient(BACKENDS["trellis2"]["host"], error=RuntimeError("GPU quota exceeded"))
        provider = HuggingFaceProvider(client_factory=lambda host: client)
        try:
            job = await provider.submit(ReconstructionRequest(input_image(), provider.model))
            with self.assertRaisesRegex(ProviderFailure, "quota"):
                await self.finish(provider, job)
            self.assertNotIn("/extract_glb", [call[0] for call in client.calls])
            self.assertFalse(provider._artifacts)
        finally:
            provider.close()

    async def test_no_prompt_ignored_no_unknown_download(self):
        provider = HuggingFaceProvider()
        try:
            with self.assertRaises(InputError):
                await provider.submit(ReconstructionRequest(input_image(), provider.model, appearance_prompt="red"))
            with self.assertRaises(ProviderFailure):
                await provider.download(RemoteArtifact("https://evil.test/a.glb"), 1000)
        finally:
            provider.close()


if __name__ == "__main__":
    unittest.main()
