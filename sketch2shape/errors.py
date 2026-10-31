"""Errors safe to present without logging provider credentials or URLs."""


class Sketch2ShapeError(Exception):
    pass


class InputError(Sketch2ShapeError):
    pass


class MeshError(Sketch2ShapeError):
    pass


class ProviderUnavailable(Sketch2ShapeError):
    pass


class ProviderFailure(Sketch2ShapeError):
    pass


class ProviderTimeout(Sketch2ShapeError):
    def __init__(self, job_id: str):
        self.job_id = job_id
        super().__init__(f"Stopped waiting for job {job_id}; the remote task may still be running. Resume polling; do not resubmit.")
