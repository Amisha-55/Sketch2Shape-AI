# InstantMesh runtime fix and Gate 2 continuation

The user reports return code 0 from the real installed smoke test, including imports and CUDA rasterization. This is not pretrained inference. The successful runtime settings supersede the earlier failed-smoke state; dependencies do not need reinstalling for this fix.

Changes in instantmesh_session.py:
- PYTHONPATH is the source directory only. Python worker scripts still find sibling helpers through their own script directory.
- CUDA_HOME=/usr/local/cuda and CUDACXX=/usr/local/cuda/bin/nvcc.
- CPATH and CPLUS_INCLUDE_PATH prepend /usr/local/cuda/targets/x86_64-linux/include without dropping existing entries or repeating that path.
- The process runner uses source/ as cwd when present, including smoke and both inference workers. Initial installation commands can still run at workspace root before source exists.
- verify is a smoke-only command: it uses the existing interpreter, downloads/installs nothing, preserves the previous status under setup-history/, and writes the success marker only after return code 0. Failure invalidates any stale success marker.

Private compiler/package installations remain intact; runtime now uses the user-tested system CUDA toolkit. The system toolkit version is not inferred from torch.version.cuda. The reported smoke result establishes this installed combination passed compilation/rasterization, not that full model inference has been verified.

## Apply the one-file update in the existing session

Upload outputs/instantmesh-runtime-update.json as a new private Kaggle input. Run this transfer cell. It checks exact previous/new source hashes, backs up the old script, and refuses unknown edits. Do not rerun the original bootstrap or setup/install gate. No environment, checkpoint, or baseline data is changed.

```python
from pathlib import Path
import hashlib,json,sys,importlib
ROOT=Path("/kaggle/working/sketch2shape-instantmesh")
updates=list(Path("/kaggle/input").rglob("instantmesh-runtime-update.json"))
assert len(updates)==1,updates
update=json.loads(updates[0].read_text())
assert update["schema"]==1 and update["path"]=="instantmesh_session.py"
data=update["content"].encode("utf-8")
assert hashlib.sha256(data).hexdigest()==update["sha256"]
compile(update["content"],"instantmesh_session.py","exec")
target=ROOT/"instantmesh_session.py"
old=target.read_bytes();digest=hashlib.sha256(old).hexdigest()
assert digest in {update["previous_sha256"],update["sha256"]}, "Existing script differs; preserve it and share its changes."
backup=ROOT/"source-backups"/"instantmesh_session.py"/(digest+".bak")
backup.parent.mkdir(parents=True,exist_ok=True)
if not backup.exists():backup.write_bytes(old)
temporary=target.with_suffix(".runtime-update.tmp")
temporary.write_bytes(data);temporary.replace(target)
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import instantmesh_session as im
importlib.reload(im)
child_env=im.child_env  # Replace any old notebook function binding too.
print("Runtime script updated; no install, weights or inference executed.")
```

Internal hashes check corruption/version consistency, not trust in an unknown uploader. Use only the supplied project package.

## Exact next Gate 2 cell

The old downloader cannot ignore a stale setup-status.json failure: it explicitly requires imports_cuda_rasterizer_passed. Do not manually forge that marker. Refresh it with verify, which reruns only the already installed smoke test. Gate 2 stays independently approval-gated. Set APPROVE_DOWNLOAD=True yourself only when approving the existing 5704110689-byte (5.312 GiB) public checkpoint/config manifest. The script checks total download size plus 3 GiB headroom, exact lengths and SHA256. There is no paid API or billing action.

```python
from pathlib import Path
import sys,subprocess,json,shutil
ROOT=Path("/kaggle/working/sketch2shape-instantmesh")
APPROVE_INSTALL=False
APPROVE_INFERENCE=False
APPROVE_DOWNLOAD=False  # Set True only when you approve the 5.312 GiB Gate 2 download.

# Smoke only: no dependency installation, model download or pretrained inference.
subprocess.run([sys.executable,str(ROOT/"instantmesh_session.py"),"verify"],check=True)
status=json.loads((ROOT/"setup-status.json").read_text())
assert status["status"]=="imports_cuda_rasterizer_passed"
print("Gate 1 refreshed. Free disk GiB:",round(shutil.disk_usage(ROOT).free/1024**3,2))
if APPROVE_DOWNLOAD:
    subprocess.run([sys.executable,str(ROOT/"instantmesh_session.py"),"download","--approve-download"],check=True)
    print((ROOT/"download-status.json").read_text())
else:
    print("Gate 2 remains closed. No weights downloaded; inference disabled.")
```

After Gate 2 success, share download-status.json. Keep inference disabled until the clean chair foreground preview is accepted and the separate inference gate is approved. Do not reinstall dependencies. The source notebook contains the same runtime fix and a default-off RUN_SMOKE_ONLY option for future sessions.

## Verification boundaries

The user performed the successful Kaggle smoke. Local tests mock smoke subprocesses and model downloads and verify environment settings, source cwd, status refresh/history, failure invalidation, and refusal to install a missing environment. No local CUDA inference, checkpoint download, Kaggle remote modification, or dependency reinstall is performed by this update.
