"""Reopen self-contained GLB or geometry-only OBJ without fetching external files."""
from dataclasses import asdict, dataclass
from io import BytesIO
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import trimesh

from .errors import MeshError

MAX_MESH_BYTES = 100 * 1024 * 1024
MAX_FACES = 2_000_000


@dataclass(frozen=True)
class MeshReport:
    format: str
    sha256: str
    bytes: int
    meshes: int
    vertices: int
    faces: int
    extents: tuple[float, float, float]
    spatial_rank: int
    watertight: bool
    material_count: int
    textured_meshes: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _check_container(data: bytes, file_type: str) -> None:
    if file_type == "glb":
        if len(data) < 20:
            raise MeshError("GLB header is truncated.")
        magic, version, length = struct.unpack_from("<4sII", data)
        if magic != b"glTF" or version != 2 or length != len(data):
            raise MeshError("Invalid GLB 2.0 header or file length.")
        json_length, chunk_type = struct.unpack_from("<II", data, 12)
        if chunk_type != 0x4E4F534A or json_length % 4 or 20 + json_length > len(data):
            raise MeshError("Invalid GLB JSON chunk.")
        try:
            document = json.loads(data[20:20 + json_length])
            if not isinstance(document, dict):
                raise ValueError("JSON object required")
            # A submitted GLB must be portable and must never resolve network or
            # local filesystem paths. Data URIs are self-contained and allowed.
            for entry in document.get("buffers", []) + document.get("images", []):
                uri = entry.get("uri", "")
                if uri and not uri.startswith("data:"):
                    raise MeshError("GLB references external resources; embed buffers and textures.")
        except (ValueError, TypeError, AttributeError) as exc:
            raise MeshError("Invalid GLB JSON document.") from exc
    elif file_type == "obj":
        try:
            lines = data.decode("utf-8-sig").splitlines()
        except UnicodeError as exc:
            raise MeshError("OBJ must be UTF-8 text.") from exc
        if any(line.strip().split(maxsplit=1)[0:1] in [["mtllib"], ["call"]] for line in lines):
            raise MeshError("OBJ sidecar resources are unsupported here; use embedded GLB for textured output.")
    else:
        raise MeshError("Only GLB and geometry-only OBJ are supported.")


def validate_mesh_bytes(data: bytes, file_type: str = "glb", require_texture: bool = False) -> MeshReport:
    file_type = file_type.lower().lstrip(".")
    if not data or len(data) > MAX_MESH_BYTES:
        raise MeshError("Mesh must be non-empty and no larger than 100 MiB.")
    _check_container(data, file_type)
    try:
        scene = trimesh.load_scene(BytesIO(data), file_type=file_type, process=False, resolver=None)
        world_vertices: list[np.ndarray] = []
        faces = vertices = materials = textured = mesh_count = 0
        watertight = True
        notes: list[str] = []
        for node in scene.graph.nodes_geometry:
            transform, name = scene.graph[node]
            mesh = scene.geometry[name]
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
                raise MeshError("Asset contains empty or non-triangle geometry.")
            if mesh.faces.ndim != 2 or mesh.faces.shape[1] != 3:
                raise MeshError("Mesh faces must be triangles.")
            if not np.isfinite(mesh.vertices).all() or not np.isfinite(transform).all():
                raise MeshError("Mesh has non-finite vertices or transforms.")
            if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
                raise MeshError("Mesh has invalid face indices.")
            faces += len(mesh.faces)
            vertices += len(mesh.vertices)
            mesh_count += 1
            if faces > MAX_FACES:
                raise MeshError("Mesh exceeds the two-million-face validation limit.")
            # Ignore unreferenced vertices: a plane plus one stray point must fail.
            used = np.unique(mesh.faces)
            world = trimesh.transform_points(mesh.vertices[used], transform)
            world_vertices.append(world)
            triangles = trimesh.transform_points(mesh.vertices, transform)[mesh.faces]
            area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                           triangles[:, 2] - triangles[:, 0]), axis=1) / 2
            if not np.isfinite(area).all() or not np.any(area > 0):
                raise MeshError("Mesh has no non-degenerate surface area.")
            if np.any(area == 0):
                notes.append("Some faces are degenerate; no automatic repair was applied.")
            watertight = watertight and bool(mesh.is_watertight)
            visual = mesh.visual
            material = getattr(visual, "material", None)
            if material is not None:
                materials += 1
            candidates = getattr(material, "materials", [material]) if material is not None else []
            has_image = any(
                getattr(item, "baseColorTexture", None) is not None or
                getattr(item, "image", None) is not None
                for item in candidates
            )
            uv = getattr(visual, "uv", None)
            if has_image and uv is not None and len(uv) == len(mesh.vertices) and np.isfinite(uv).all():
                textured += 1
        if not world_vertices:
            raise MeshError("Asset has no mesh geometry.")
        all_vertices = np.vstack(world_vertices)
        if not np.isfinite(all_vertices).all():
            raise MeshError("Transformed vertices are not finite.")
        extents = np.ptp(all_vertices, axis=0)
        scale = float(extents.max())
        if scale <= 0:
            raise MeshError("Mesh has zero extent.")
        # Rank test catches planes rotated away from world axes. Translation and
        # scale normalization make the check independent of provider units.
        centered = (all_vertices - all_vertices.mean(axis=0)) / scale
        rank = int(np.linalg.matrix_rank(centered, tol=1e-6))
        if rank < 3:
            raise MeshError("Geometry is planar or has no meaningful spatial depth.")
        if require_texture and textured != mesh_count:
            raise MeshError("Embedded image textures and valid UVs are required on every mesh.")
        if not watertight:
            notes.append("Mesh is not watertight; printing/manufacturing readiness is not established.")
        if textured < mesh_count:
            notes.append("Some meshes have no embedded image texture; colors/materials may still exist.")
        return MeshReport(
            format=file_type, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
            meshes=mesh_count, vertices=vertices, faces=faces,
            extents=tuple(float(x) for x in extents), spatial_rank=rank,
            watertight=watertight, material_count=materials, textured_meshes=textured,
            warnings=tuple(dict.fromkeys(notes)),
        )
    except MeshError:
        raise
    except Exception as exc:
        raise MeshError("Mesh could not be reopened and validated.") from exc


def validate_mesh_file(path: Path, require_texture: bool = False) -> MeshReport:
    if path.stat().st_size > MAX_MESH_BYTES:
        raise MeshError("Mesh exceeds 100 MiB.")
    return validate_mesh_bytes(path.read_bytes(), path.suffix, require_texture)
