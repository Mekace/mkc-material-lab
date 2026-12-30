"""Pure Python + NumPy 3D Mesh Loader for Wavefront .OBJ and Binary glTF 2.0 .GLB.

Produces normalized, centered, tangent-equipped triangle meshes ready for
PBRPreviewRenderer so materials can be tested directly on custom model UVs
without external 3D parsing libraries.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np


class MeshLoadError(ValueError):
    """Raised when an .OBJ or .GLB 3D model file cannot be parsed."""


@dataclass(frozen=True)
class MeshData:
    """Interleaved 3D mesh (pos3, normal3, tangent3, uv2) + uint32 triangle indices."""

    name: str
    vertices: np.ndarray   # shape (N, 11) float32
    indices: np.ndarray    # shape (M,) uint32
    has_uvs: bool
    source_path: Path | None = None

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.size // 3)


def _normalize_positions(positions: np.ndarray, target_radius: float = 1.15) -> np.ndarray:
    """Center bounding box at origin and uniformly scale to fit preview camera."""
    p_min = positions.min(axis=0)
    p_max = positions.max(axis=0)
    center = 0.5 * (p_min + p_max)
    centered = positions - center
    max_dist = float(np.linalg.norm(centered, axis=1).max())
    if max_dist > 1e-6:
        centered = centered * (target_radius / max_dist)
    return centered.astype(np.float32)


def _compute_vertex_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals from triangle geometry."""
    normals = np.zeros_like(positions, dtype=np.float32)
    tris = indices.reshape(-1, 3)
    p0 = positions[tris[:, 0]]
    p1 = positions[tris[:, 1]]
    p2 = positions[tris[:, 2]]
    face_n = np.cross(p1 - p0, p2 - p0)
    np.add.at(normals, tris[:, 0], face_n)
    np.add.at(normals, tris[:, 1], face_n)
    np.add.at(normals, tris[:, 2], face_n)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-6, lengths, 1.0)
    normals = normals / safe
    # Fallback +Y for degenerate isolated vertices
    zero_mask = (lengths[:, 0] <= 1e-6)
    normals[zero_mask] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return normals


def _compute_fallback_uvs(positions: np.ndarray) -> np.ndarray:
    """Spherical projection fallback when a mesh has no UV channel."""
    lengths = np.maximum(np.linalg.norm(positions, axis=1, keepdims=True), 1e-6)
    d = positions / lengths
    u = 0.5 + np.arctan2(d[:, 0], d[:, 2]) / (2.0 * math.pi)
    v = 0.5 + np.arcsin(np.clip(d[:, 1], -1.0, 1.0)) / math.pi
    return np.stack([u, v], axis=-1).astype(np.float32)


def _compute_tangents(
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Compute UV-aligned per-vertex tangents orthogonalized against vertex normals."""
    tangents = np.zeros_like(positions, dtype=np.float32)
    tris = indices.reshape(-1, 3)
    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]

    e1 = positions[i1] - positions[i0]
    e2 = positions[i2] - positions[i0]
    duv1 = uvs[i1] - uvs[i0]
    duv2 = uvs[i2] - uvs[i0]

    det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
    valid = np.abs(det) > 1e-8
    inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)

    t_face = (e1 * duv2[:, 1:2] - e2 * duv1[:, 1:2]) * inv_det[:, None]
    np.add.at(tangents, i0, t_face)
    np.add.at(tangents, i1, t_face)
    np.add.at(tangents, i2, t_face)

    # Gram-Schmidt orthogonalization against N
    dot_nt = np.sum(normals * tangents, axis=1, keepdims=True)
    tangents = tangents - normals * dot_nt
    lengths = np.linalg.norm(tangents, axis=1, keepdims=True)

    # Fallback tangent perpendicular to normal for degenerate UVs
    deg = lengths[:, 0] <= 1e-5
    if np.any(deg):
        n_deg = normals[deg]
        ref = np.where(
            np.abs(n_deg[:, 1:2]) < 0.9,
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
        )
        fb = np.cross(ref, n_deg)
        fb_len = np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-6)
        tangents[deg] = fb / fb_len
        lengths[deg] = 1.0

    tangents = tangents / np.maximum(lengths, 1e-6)
    return tangents.astype(np.float32)


def _finalize_mesh(
    name: str,
    positions: np.ndarray,
    normals: np.ndarray | None,
    uvs: np.ndarray | None,
    indices: np.ndarray,
    *,
    source_path: Path | None = None,
) -> MeshData:
    if positions.size == 0 or indices.size < 3:
        raise MeshLoadError(f"Mesh '{name}' contains no valid triangles.")

    pos = _normalize_positions(np.asarray(positions, dtype=np.float32))
    idx = np.asarray(indices, dtype=np.uint32).reshape(-1)
    idx = idx[: (idx.size // 3) * 3]

    if normals is None or normals.shape != pos.shape:
        norm = _compute_vertex_normals(pos, idx)
    else:
        n_arr = np.asarray(normals, dtype=np.float32)
        n_len = np.linalg.norm(n_arr, axis=1, keepdims=True)
        norm = np.where(n_len > 1e-6, n_arr / np.maximum(n_len, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32))

    has_uvs = uvs is not None and uvs.shape == (pos.shape[0], 2)
    uv = np.asarray(uvs, dtype=np.float32) if has_uvs else _compute_fallback_uvs(pos)

    tan = _compute_tangents(pos, norm, uv, idx)
    interleaved = np.ascontiguousarray(np.concatenate([pos, norm, tan, uv], axis=1), dtype=np.float32)
    return MeshData(
        name=name,
        vertices=interleaved,
        indices=np.ascontiguousarray(idx, dtype=np.uint32),
        has_uvs=has_uvs,
        source_path=source_path,
    )


def load_obj_mesh(path: str | Path) -> MeshData:
    """Parse a Wavefront .OBJ file (triangles, quads, n-gons, UVs, normals)."""
    src = Path(path)
    if not src.is_file():
        raise MeshLoadError(f"OBJ file not found: {src}")

    raw_pos: list[tuple[float, float, float]] = []
    raw_uv: list[tuple[float, float]] = []
    raw_norm: list[tuple[float, float, float]] = []

    vertex_map: dict[tuple[int, int, int], int] = {}
    out_pos: list[tuple[float, float, float]] = []
    out_uv: list[tuple[float, float]] = []
    out_norm: list[tuple[float, float, float]] = []
    out_indices: list[int] = []
    saw_uv = False
    saw_norm = False

    def _resolve_idx(raw_i: int, length: int) -> int:
        return (length + raw_i) if raw_i < 0 else (raw_i - 1)

    try:
        lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise MeshLoadError(f"Could not read OBJ file '{src}': {exc}") from exc

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "v" and len(parts) >= 4:
            raw_pos.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif cmd == "vt" and len(parts) >= 3:
            raw_uv.append((float(parts[1]), float(parts[2])))
        elif cmd == "vn" and len(parts) >= 4:
            raw_norm.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif cmd == "f" and len(parts) >= 4:
            face_verts: list[int] = []
            for token in parts[1:]:
                comps = token.split("/")
                vi = _resolve_idx(int(comps[0]), len(raw_pos))
                ti = _resolve_idx(int(comps[1]), len(raw_uv)) if len(comps) > 1 and comps[1] else -1
                ni = _resolve_idx(int(comps[2]), len(raw_norm)) if len(comps) > 2 and comps[2] else -1
                if not (0 <= vi < len(raw_pos)):
                    raise MeshLoadError(f"OBJ vertex index out of bounds in '{src}': {token}")
                key = (vi, ti, ni)
                idx = vertex_map.get(key)
                if idx is None:
                    idx = len(out_pos)
                    vertex_map[key] = idx
                    out_pos.append(raw_pos[vi])
                    if 0 <= ti < len(raw_uv):
                        out_uv.append(raw_uv[ti])
                        saw_uv = True
                    else:
                        out_uv.append((0.0, 0.0))
                    if 0 <= ni < len(raw_norm):
                        out_norm.append(raw_norm[ni])
                        saw_norm = True
                    else:
                        out_norm.append((0.0, 0.0, 0.0))
                face_verts.append(idx)

            # Fan triangulation for quads and convex n-gons
            for i in range(1, len(face_verts) - 1):
                out_indices.extend((face_verts[0], face_verts[i], face_verts[i + 1]))

    if not out_pos or not out_indices:
        raise MeshLoadError(f"No valid faces found in OBJ file '{src}'.")

    return _finalize_mesh(
        name=src.stem,
        positions=np.array(out_pos, dtype=np.float32),
        normals=np.array(out_norm, dtype=np.float32) if saw_norm else None,
        uvs=np.array(out_uv, dtype=np.float32) if saw_uv else None,
        indices=np.array(out_indices, dtype=np.uint32),
        source_path=src,
    )


_GLTF_COMP_DTYPE: dict[int, tuple[np.dtype[Any], int]] = {
    5120: (np.dtype("<i1"), 1),  # BYTE
    5121: (np.dtype("<u1"), 1),  # UNSIGNED_BYTE
    5122: (np.dtype("<i2"), 2),  # SHORT
    5123: (np.dtype("<u2"), 2),  # UNSIGNED_SHORT
    5125: (np.dtype("<u4"), 4),  # UNSIGNED_INT
    5126: (np.dtype("<f4"), 4),  # FLOAT
}

_GLTF_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def _read_gltf_accessor(gltf: dict[str, Any], bin_blob: bytes, accessor_idx: int) -> np.ndarray:
    accessor = gltf["accessors"][accessor_idx]
    comp_type = int(accessor["componentType"])
    if comp_type not in _GLTF_COMP_DTYPE:
        raise MeshLoadError(f"Unsupported glTF componentType: {comp_type}")
    dtype, comp_bytes = _GLTF_COMP_DTYPE[comp_type]
    num_comps = _GLTF_TYPE_COUNTS[accessor["type"]]
    count = int(accessor["count"])

    bv_idx = accessor.get("bufferView")
    if bv_idx is None:
        shape = (count,) if num_comps == 1 else (count, num_comps)
        return np.zeros(shape, dtype=dtype)

    bv = gltf["bufferViews"][bv_idx]
    byte_offset = int(bv.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    elem_bytes = comp_bytes * num_comps
    byte_stride = int(bv.get("byteStride", elem_bytes))

    if byte_stride == elem_bytes:
        raw = bin_blob[byte_offset : byte_offset + count * elem_bytes]
        arr = np.frombuffer(raw, dtype=dtype)
        return arr.copy() if num_comps == 1 else arr.reshape((count, num_comps)).copy()

    # Strided interleaved bufferView
    out = np.empty((count, num_comps), dtype=dtype)
    for i in range(count):
        start = byte_offset + i * byte_stride
        out[i] = np.frombuffer(bin_blob[start : start + elem_bytes], dtype=dtype)
    return out.reshape((count,)) if num_comps == 1 else out


def _node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        # glTF stores column-major 4x4 matrices
        return np.array(node["matrix"], dtype=np.float32).reshape((4, 4)).T

    m = np.eye(4, dtype=np.float32)
    t = node.get("translation", [0.0, 0.0, 0.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = node.get("scale", [1.0, 1.0, 1.0])

    # Quaternion (x, y, z, w) -> 3x3 rotation
    qx, qy, qz, qw = (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
    rot = np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float32,
    )
    scale = np.diag([float(s[0]), float(s[1]), float(s[2])]).astype(np.float32)
    m[:3, :3] = rot @ scale
    m[:3, 3] = [float(t[0]), float(t[1]), float(t[2])]
    return m


def load_glb_mesh(path: str | Path) -> MeshData:
    """Parse a binary glTF 2.0 (.GLB) model including node hierarchy transforms and UVs."""
    src = Path(path)
    if not src.is_file():
        raise MeshLoadError(f"GLB file not found: {src}")

    raw = src.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise MeshLoadError(f"Invalid GLB header in '{src}'.")

    version, _total_len = struct.unpack_from("<II", raw, 4)
    if version != 2:
        raise MeshLoadError(f"Unsupported glTF version {version} in '{src}' (expected 2).")

    offset = 12
    json_chunk: dict[str, Any] | None = None
    bin_chunk = b""

    while offset + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk_data = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            json_chunk = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:  # BIN
            bin_chunk = chunk_data

    if json_chunk is None or not json_chunk.get("meshes"):
        raise MeshLoadError(f"GLB file '{src}' contains no mesh geometry.")

    all_pos: list[np.ndarray] = []
    all_norm: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []
    all_idx: list[np.ndarray] = []
    vertex_offset = 0
    saw_uv = False
    saw_norm = False

    def _emit_mesh(mesh_idx: int, world_mat: np.ndarray) -> None:
        nonlocal vertex_offset, saw_uv, saw_norm
        mesh = json_chunk["meshes"][mesh_idx]
        normal_mat = np.linalg.inv(world_mat[:3, :3]).T if abs(np.linalg.det(world_mat[:3, :3])) > 1e-6 else np.eye(3, dtype=np.float32)

        for prim in mesh.get("primitives", []):
            if int(prim.get("mode", 4)) != 4:  # TRIANGLES only
                continue
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue

            pos_local = _read_gltf_accessor(json_chunk, bin_chunk, attrs["POSITION"]).astype(np.float32)
            hom = np.concatenate([pos_local, np.ones((pos_local.shape[0], 1), dtype=np.float32)], axis=1)
            pos_world = (hom @ world_mat.T)[:, :3].astype(np.float32)

            if "NORMAL" in attrs:
                n_local = _read_gltf_accessor(json_chunk, bin_chunk, attrs["NORMAL"]).astype(np.float32)
                n_world = (n_local @ normal_mat.T).astype(np.float32)
                saw_norm = True
            else:
                n_world = np.zeros_like(pos_world)

            if "TEXCOORD_0" in attrs:
                uv = _read_gltf_accessor(json_chunk, bin_chunk, attrs["TEXCOORD_0"]).astype(np.float32)
                # glTF UV origin is top-left; flip V to match OpenGL bottom-left texture space
                uv[:, 1] = 1.0 - uv[:, 1]
                saw_uv = True
            else:
                uv = np.zeros((pos_world.shape[0], 2), dtype=np.float32)

            if "indices" in prim:
                idx = _read_gltf_accessor(json_chunk, bin_chunk, prim["indices"]).astype(np.uint32).reshape(-1)
            else:
                idx = np.arange(pos_world.shape[0], dtype=np.uint32)

            all_pos.append(pos_world)
            all_norm.append(n_world)
            all_uv.append(uv)
            all_idx.append(idx + np.uint32(vertex_offset))
            vertex_offset += pos_world.shape[0]

    nodes = json_chunk.get("nodes", [])
    scenes = json_chunk.get("scenes", [])
    if nodes and scenes:
        scene_idx = int(json_chunk.get("scene", 0))
        root_nodes = scenes[scene_idx].get("nodes", [])

        def _walk(node_idx: int, parent_mat: np.ndarray) -> None:
            node = nodes[node_idx]
            world = parent_mat @ _node_local_matrix(node)
            if "mesh" in node:
                _emit_mesh(int(node["mesh"]), world)
            for child in node.get("children", []):
                _walk(int(child), world)

        identity = np.eye(4, dtype=np.float32)
        for root_n in root_nodes:
            _walk(int(root_n), identity)
    else:
        identity = np.eye(4, dtype=np.float32)
        for m_idx in range(len(json_chunk["meshes"])):
            _emit_mesh(m_idx, identity)

    if not all_pos or not all_idx:
        raise MeshLoadError(f"GLB file '{src}' contains no triangle primitives.")

    positions = np.concatenate(all_pos, axis=0)
    normals = np.concatenate(all_norm, axis=0) if saw_norm else None
    uvs = np.concatenate(all_uv, axis=0) if saw_uv else None
    indices = np.concatenate(all_idx, axis=0)

    return _finalize_mesh(
        name=src.stem,
        positions=positions,
        normals=normals,
        uvs=uvs,
        indices=indices,
        source_path=src,
    )


def load_mesh_file(path: str | Path) -> MeshData:
    """Load an .OBJ or .GLB 3D model file into normalized tangent-space MeshData."""
    src = Path(path)
    ext = src.suffix.lower()
    if ext == ".obj":
        return load_obj_mesh(src)
    if ext == ".glb":
        return load_glb_mesh(src)
    raise MeshLoadError(f"Unsupported 3D model extension '{ext}'. Supported: .obj, .glb")
