"""Read-only public Space metadata/schema probe. Never submits inference."""
from concurrent.futures import ThreadPoolExecutor
import json

import httpx

URLS = (
    "https://huggingface.co/api/spaces/microsoft/TRELLIS.2",
    "https://huggingface.co/api/spaces/tencent/Hunyuan3D-2",
    "https://microsoft-trellis-2.hf.space/gradio_api/info",
    "https://tencent-hunyuan3d-2.hf.space/info",
)


def check(url: str) -> dict:
    try:
        response = httpx.get(url, timeout=25, follow_redirects=True)
        result = {"url": url, "status_code": response.status_code}
        response.raise_for_status()
        data = response.json()
        for key in ("sha", "runtime"):
            if key in data:
                result[key] = data[key]
        if "named_endpoints" in data:
            result["endpoints"] = {
                name: {
                    "parameters": [
                        {"name": parameter.get("parameter_name"),
                         "default": parameter.get("parameter_default")}
                        for parameter in info.get("parameters", [])
                    ],
                    "returns": [item.get("label") for item in info.get("returns", [])],
                }
                for name, info in data["named_endpoints"].items()
            }
        return result
    except (httpx.HTTPError, ValueError) as exc:
        return {"url": url, "error_type": type(exc).__name__}


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        print(json.dumps(list(pool.map(check, URLS)), indent=2))
