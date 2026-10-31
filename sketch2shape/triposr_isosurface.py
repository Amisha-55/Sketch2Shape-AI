"""TripoSR-compatible extraction from predicted densities using CPU scikit-image.

This is a numerical isosurface backend, not a reconstruction model or primitive
fallback. Grid axes match TripoSR's indexing='ij' coordinates; no xyz reversal.
"""
from typing import Optional
import numpy as np
import torch
from torch import nn
from skimage.measure import marching_cubes


class IsosurfaceHelper(nn.Module):
    points_range = (0.0, 1.0)


class MarchingCubeHelper(IsosurfaceHelper):
    def __init__(self, resolution: int):
        super().__init__()
        if type(resolution) is not int or resolution < 2:
            raise ValueError("Isosurface resolution must be an integer >= 2.")
        self.resolution = resolution
        self._grid_vertices: Optional[torch.Tensor] = None

    @property
    def grid_vertices(self):
        if self._grid_vertices is None:
            axis = torch.linspace(0.0, 1.0, self.resolution)
            self._grid_vertices = torch.stack(
                torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1
            ).reshape(-1, 3)
        return self._grid_vertices

    def forward(self, level):
        # TSR.extract_mesh supplies -(density - threshold); undo that sign.
        volume = -level.detach().float().reshape(
            self.resolution, self.resolution, self.resolution
        ).cpu().numpy()
        if not np.isfinite(volume).all() or not volume.min() < 0 < volume.max():
            raise ValueError("Predicted density has no finite zero-crossing surface.")
        vertices, faces, _, _ = marching_cubes(
            volume, level=0.0, gradient_direction="ascent", allow_degenerate=False
        )
        vertices = np.ascontiguousarray(vertices / (self.resolution - 1), dtype=np.float32)
        faces = np.ascontiguousarray(faces, dtype=np.int64)
        return torch.from_numpy(vertices).to(level.device), torch.from_numpy(faces).to(level.device)
