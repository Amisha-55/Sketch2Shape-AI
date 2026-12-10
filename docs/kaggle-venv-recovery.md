# Kaggle venv / ensurepip failure and safe retry

## What is established

The user saw exit status 1 from .venv/bin/python3 -m ensurepip --upgrade --default-pip. Kaggle showed only the wrapper traceback. No underlying ensurepip stderr is available yet. We cannot truthfully diagnose a missing Debian package, a Python 3.13 bug, a broken wheel, or filesystem permissions from that wrapper alone.

CPython's venv implementation captures the pip-bootstrap subprocess output. A CalledProcessError traceback does not automatically display that captured output. CPython also temporarily disables system-site-packages until pip bootstrap succeeds. Consequently a failed creation can leave an executable in a partial environment whose configuration is not ready. The previous script's executable-exists check incorrectly skipped repair on retry.

Sources: [Python 3.13 venv documentation](https://docs.python.org/3.13/library/venv.html), [CPython venv implementation](https://github.com/python/cpython/blob/3.13/Lib/venv/__init__.py).

## Changes

- A RecordingEnvBuilder captures ensurepip's actual return code, stdout and stderr, including timeouts.
- Diagnostics are redacted, displayed and written to venv-diagnostics.json. Environment variables and credentials are not dumped.
- Every setup attempt configures/verifies the project environment. An existing executable no longer bypasses this step.
- A failed venv setup writes setup-status.json with status venv_setup_failed, invalidating any earlier success marker.
- Optional host-pip recovery defaults OFF. It is not used until diagnostics are reviewed and the recovery control is explicitly enabled.
- Filesystem errors, empty failure diagnostics, unsupported base pip, interpreter-prefix mismatches and globally inherited pip all stop recovery.
- Before dependency installation, the target venv must import the exact same PyTorch module/version/CUDA runtime as the Kaggle base environment.

## Documented recovery path, pending error review

pip >=22.3 supports managing a pip-free venv using python -m pip --python <venv-python>. See [official pip documentation](https://pip.pypa.io/en/stable/topics/python-option/).

When explicitly enabled after a captured ensurepip failure, recovery reconfigures only the project .venv with with_pip=False, system_site_packages=True and clear=False. It then uses existing base pip to install pinned pip 26.2.2 ONLY into that target environment. The public universal wheel is 1,819,850 bytes; its metadata supports Python >=3.10. No get-pip.py, apt, base-pip upgrade, PyTorch/CUDA reinstall or deletion is used.

The target interpreter prefix, target site-packages and pip module location are checked. The recovery command uses --python explicitly and --ignore-installed --no-deps for pip itself, so an inherited global pip does not satisfy the target bootstrap.

The code and mocked control flow are tested locally; successful recovery in the user's Kaggle image has NOT been verified. The exact underlying ensurepip cause remains pending the new diagnostics.

## First retry instructions

1. Start a new free Kaggle T4 x2 runtime with Internet enabled. Import the revised kaggle_triposr_reconstruction.ipynb, not the hardware-only notebook.
2. Run the bootstrap source-bundle cell. A fresh runtime avoids mixing old and revised source. No source or venv deletion is required.
3. Set APPROVE_INSTALL=True for the already approved Gate 1.
4. Keep USE_HOST_PIP_BOOTSTRAP=False, APPROVE_CHECKPOINT_DOWNLOAD=False and RUN_INFERENCE=False.
5. Run Gate 1. If ensurepip fails, the finally block displays the redacted diagnostic report and a file link. The report is also available in the Kaggle Output panel under /kaggle/working/sketch2shape-triposr/venv-diagnostics.json.
6. Return that JSON and setup-status.json. We will inspect the cause before deciding whether to enable the recovery control. Do not alter billing or token permissions.

If Gate 1 succeeds without recovery, return setup-status.json and venv-diagnostics.json anyway. A fresh runtime resolving the symptom does not establish the original root cause.

## Budget and verification boundaries

The original three approval gates remain separate. Diagnostic capture does not download the pretrained checkpoint or run inference. The diagnostic ensurepip process uses Python's bundled installer inside the project venv; optional recovery installs only the small pip wheel inside that venv before continuing the already approved Gate 1 packages.

No Windows dependencies were installed or changed. Local tests mock all venv creation and installation commands. No Kaggle setup success, model output or inference timing is claimed.
