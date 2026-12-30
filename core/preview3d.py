"""Offscreen ModernGL 3D PBR Sphere & Cube Preview Renderer.

Shares ComputeEngine's EGL/OpenGL context so derived RGBA32F PBR textures
(Albedo, Normal, Roughness, AO, Metallic) bind directly on the GPU without any
CPU round-trip.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import moderngl
import numpy as np

from core.context import GLContextManager
from core.mesh_loader import MeshData
from core.pbr import PBRMapSet
from core.shader_loader import ShaderLoader


class PreviewMesh(str, Enum):
    SPHERE = "sphere"
    CUBE = "cube"
    CUSTOM = "custom"


@dataclass
class Preview3DState:
    """Interactive camera, mesh, UV tiling, and orbiting light state for 3D PBR preview."""

    mesh: PreviewMesh = PreviewMesh.SPHERE
    cam_yaw: float = 32.0        # degrees
    cam_pitch: float = 18.0      # degrees (-80..80)
    cam_distance: float = 3.65   # world units (1.6..7.0)
    light_azimuth: float = 42.0  # degrees (0..360)
    light_elevation: float = 38.0  # degrees (-60..85)
    uv_repeat: float = 1.0
    exposure: float = 1.05


def _perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    nf = 1.0 / (near - far)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) * nf
    m[2, 3] = (2.0 * far * near) * nf
    m[3, 2] = -1.0
    return m


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / max(float(np.linalg.norm(f)), 1e-6)
    s = np.cross(f, up)
    s = s / max(float(np.linalg.norm(s)), 1e-6)
    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def _build_uv_sphere(rings: int = 64, sectors: int = 96, radius: float = 1.05) -> tuple[np.ndarray, np.ndarray]:
    """Generate an indexed UV sphere with exact outward normals and right-handed tangents."""
    verts: list[float] = []
    indices: list[int] = []

    for r in range(rings + 1):
        v = r / float(rings)
        phi = (v - 0.5) * math.pi  # -pi/2 (south) .. +pi/2 (north)
        cos_p = math.cos(phi)
        sin_p = math.sin(phi)

        for s in range(sectors + 1):
            u = s / float(sectors)
            theta = u * 2.0 * math.pi
            cos_t = math.cos(theta)
            sin_t = math.sin(theta)

            nx = cos_p * sin_t
            ny = sin_p
            nz = cos_p * cos_t

            px = nx * radius
            py = ny * radius
            pz = nz * radius

            # Exact tangent along +u (dP/dtheta normalized) so cross(N, T) points along +v (+Y)
            tx = cos_t
            ty = 0.0
            tz = -sin_t

            verts.extend((px, py, pz, nx, ny, nz, tx, ty, tz, u * 2.0, v))

    stride = sectors + 1
    for r in range(rings):
        for s in range(sectors):
            v00 = r * stride + s
            v10 = v00 + 1
            v01 = (r + 1) * stride + s
            v11 = v01 + 1
            indices.extend((v00, v10, v11, v00, v11, v01))

    return np.array(verts, dtype=np.float32), np.array(indices, dtype=np.uint32)


def _build_cube(half_extent: float = 0.85) -> tuple[np.ndarray, np.ndarray]:
    """Generate an indexed cube with exact per-face normals, tangents, and [0, 1] UVs."""
    faces = (
        ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),    # +Z Front
        ((0.0, 0.0, -1.0), (-1.0, 0.0, 0.0)),  # -Z Back
        ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),   # +X Right
        ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),   # -X Left
        ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),    # +Y Top
        ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),   # -Y Bottom
    )

    verts: list[float] = []
    indices: list[int] = []

    for face_idx, (n_tup, t_tup) in enumerate(faces):
        n = np.array(n_tup, dtype=np.float32)
        t = np.array(t_tup, dtype=np.float32)
        b = np.cross(n, t)

        corners = (
            (n - t - b, (0.0, 0.0)),
            (n + t - b, (1.0, 0.0)),
            (n + t + b, (1.0, 1.0)),
            (n - t + b, (0.0, 1.0)),
        )
        base = face_idx * 4
        for pos, (u, v) in corners:
            p = pos * half_extent
            verts.extend(
                (
                    float(p[0]), float(p[1]), float(p[2]),
                    float(n[0]), float(n[1]), float(n[2]),
                    float(t[0]), float(t[1]), float(t[2]),
                    u, v,
                )
            )
        indices.extend((base, base + 1, base + 2, base, base + 2, base + 3))

    return np.array(verts, dtype=np.float32), np.array(indices, dtype=np.uint32)


class PBRPreviewRenderer:
    """Offscreen 3D PBR Sphere/Cube renderer with optional 4x MSAA anti-aliasing."""

    def __init__(
        self,
        gl: GLContextManager,
        shaders: ShaderLoader,
        width: int = 640,
        height: int = 640,
    ) -> None:
        self._gl = gl
        self._shaders = shaders
        self._width = max(64, int(width))
        self._height = max(64, int(height))
        self._released = False

        self._gl.make_current()
        ctx = self._gl.ctx

        vert_src = (shaders.shaders_dir / "pbr_preview.vert").read_text(encoding="utf-8")
        frag_src = (shaders.shaders_dir / "pbr_preview.frag").read_text(encoding="utf-8")
        self._program = ctx.program(vertex_shader=vert_src, fragment_shader=frag_src)

        self._meshes: dict[PreviewMesh, tuple[moderngl.Buffer, moderngl.Buffer, moderngl.VertexArray]] = {}
        self._custom_mesh_data: MeshData | None = None
        self._upload_mesh(PreviewMesh.SPHERE, *_build_uv_sphere())
        self._upload_mesh(PreviewMesh.CUBE, *_build_cube())

        self._msaa_color: moderngl.Renderbuffer | None = None
        self._msaa_depth: moderngl.Renderbuffer | None = None
        self._msaa_fbo: moderngl.Framebuffer | None = None
        self._resolve_tex: moderngl.Texture | None = None
        self._resolve_depth: moderngl.Renderbuffer | None = None
        self._resolve_fbo: moderngl.Framebuffer | None = None
        self._allocate_framebuffers(self._width, self._height)

    def _upload_mesh(
        self,
        mesh_id: PreviewMesh,
        vertices: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        ctx = self._gl.ctx
        if mesh_id in self._meshes:
            old_vbo, old_ibo, old_vao = self._meshes.pop(mesh_id)
            old_vao.release()
            old_ibo.release()
            old_vbo.release()
        vbo = ctx.buffer(vertices.tobytes())
        ibo = ctx.buffer(indices.tobytes())
        vao = ctx.vertex_array(
            self._program,
            [(vbo, "3f 3f 3f 2f", "in_pos", "in_normal", "in_tangent", "in_uv")],
            index_buffer=ibo,
        )
        self._meshes[mesh_id] = (vbo, ibo, vao)

    def set_custom_mesh(self, mesh: MeshData) -> None:
        """Upload a custom .OBJ or .GLB MeshData for live 3D PBR UV testing."""
        self._gl.make_current()
        self._upload_mesh(PreviewMesh.CUSTOM, mesh.vertices, mesh.indices)
        self._custom_mesh_data = mesh

    @property
    def custom_mesh_data(self) -> MeshData | None:
        return self._custom_mesh_data

    @property
    def has_custom_mesh(self) -> bool:
        return PreviewMesh.CUSTOM in self._meshes

    def _allocate_framebuffers(self, width: int, height: int) -> None:
        ctx = self._gl.ctx
        self._release_framebuffers()

        self._width = max(64, int(width))
        self._height = max(64, int(height))

        self._resolve_tex = ctx.texture((self._width, self._height), components=4, dtype="f1")
        self._resolve_depth = ctx.depth_renderbuffer((self._width, self._height))
        self._resolve_fbo = ctx.framebuffer(
            color_attachments=[self._resolve_tex],
            depth_attachment=self._resolve_depth,
        )

        # Try 4x MSAA for crisp anti-aliased silhouettes; fall back gracefully if unsupported
        try:
            self._msaa_color = ctx.renderbuffer((self._width, self._height), components=4, samples=4)
            self._msaa_depth = ctx.depth_renderbuffer((self._width, self._height), samples=4)
            self._msaa_fbo = ctx.framebuffer(
                color_attachments=[self._msaa_color],
                depth_attachment=self._msaa_depth,
            )
        except Exception:  # noqa: BLE001
            self._msaa_color = None
            self._msaa_depth = None
            self._msaa_fbo = None

    def _release_framebuffers(self) -> None:
        for obj in (
            self._msaa_fbo,
            self._msaa_color,
            self._msaa_depth,
            self._resolve_fbo,
            self._resolve_tex,
            self._resolve_depth,
        ):
            if obj is not None:
                obj.release()
        self._msaa_fbo = None
        self._msaa_color = None
        self._msaa_depth = None
        self._resolve_fbo = None
        self._resolve_tex = None
        self._resolve_depth = None

    def resize(self, width: int, height: int) -> None:
        w = max(64, int(width))
        h = max(64, int(height))
        if w == self._width and h == self._height:
            return
        self._gl.make_current()
        self._allocate_framebuffers(w, h)

    def render(
        self,
        maps: PBRMapSet,
        state: Preview3DState,
        *,
        normal_flip_y: bool = False,
        width: int | None = None,
        height: int | None = None,
    ) -> np.ndarray:
        """Render the lit 3D PBR Sphere or Cube and return top-down (H, W, 4) uint8 RGBA."""
        if self._released:
            raise RuntimeError("PBRPreviewRenderer has already been released.")

        self._gl.make_current()
        if width is not None and height is not None:
            self.resize(width, height)

        ctx = self._gl.ctx
        draw_fbo = self._msaa_fbo if self._msaa_fbo is not None else self._resolve_fbo
        assert draw_fbo is not None and self._resolve_fbo is not None

        draw_fbo.use()
        ctx.viewport = (0, 0, self._width, self._height)
        ctx.clear(0.031, 0.035, 0.051, 1.0, depth=1.0)

        # Pass 1: MKC Space Black architectural studio backdrop
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        bg_shader = self._shaders.get("studio_bg.frag")
        bg_shader.set_uniforms({"u_resolution": (float(self._width), float(self._height))})
        bg_shader.render()

        # Pass 2: 3D PBR Geometry (Sphere, Cube, or Custom .OBJ/.GLB)
        active_mesh = state.mesh if state.mesh in self._meshes else PreviewMesh.SPHERE
        ctx.enable(moderngl.DEPTH_TEST)
        if active_mesh == PreviewMesh.CUSTOM:
            # Render arbitrary user .OBJ/.GLB double-sided so open shells or mirrored
            # glTF nodes never lose faces.
            ctx.disable(moderngl.CULL_FACE)
        else:
            ctx.enable(moderngl.CULL_FACE)
            ctx.cull_face = "back"

        yaw = math.radians(state.cam_yaw)
        pitch = math.radians(max(-80.0, min(80.0, state.cam_pitch)))
        dist = max(1.6, min(7.0, float(state.cam_distance)))
        cam_pos = np.array(
            [
                dist * math.cos(pitch) * math.sin(yaw),
                dist * math.sin(pitch),
                dist * math.cos(pitch) * math.cos(yaw),
            ],
            dtype=np.float32,
        )

        view = _look_at(cam_pos, np.zeros(3, dtype=np.float32), np.array([0.0, 1.0, 0.0], dtype=np.float32))
        proj = _perspective(40.0, self._width / float(self._height), 0.1, 50.0)
        model = np.eye(4, dtype=np.float32)
        mvp = proj @ view @ model

        laz = math.radians(state.light_azimuth)
        lel = math.radians(max(-60.0, min(85.0, state.light_elevation)))
        light_dir = (
            float(math.cos(lel) * math.sin(laz)),
            float(math.sin(lel)),
            float(math.cos(lel) * math.cos(laz)),
        )

        # Bind derived RGBA32F PBR textures directly from VRAM
        maps.albedo.texture.use(location=0)
        maps.normal.texture.use(location=1)
        maps.roughness.texture.use(location=2)
        maps.ao.texture.use(location=3)
        maps.metallic.texture.use(location=4)

        prog = self._program
        # Transpose row-major NumPy matrices into OpenGL column-major mat4 layout
        prog["u_mvp"].write(np.ascontiguousarray(mvp.T, dtype=np.float32).tobytes())
        prog["u_model"].write(np.ascontiguousarray(model.T, dtype=np.float32).tobytes())
        prog["u_albedo"].value = 0
        prog["u_normal"].value = 1
        prog["u_roughness"].value = 2
        prog["u_ao"].value = 3
        prog["u_metallic"].value = 4
        prog["u_camera_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        prog["u_light_dir"].value = light_dir
        prog["u_uv_repeat"].value = float(state.uv_repeat)
        prog["u_normal_flip_y"].value = 1 if normal_flip_y else 0
        prog["u_exposure"].value = float(state.exposure)

        _, _, vao = self._meshes[active_mesh]
        vao.render(moderngl.TRIANGLES)

        ctx.disable(moderngl.CULL_FACE)
        ctx.disable(moderngl.DEPTH_TEST)

        if self._msaa_fbo is not None:
            ctx.copy_framebuffer(self._resolve_fbo, self._msaa_fbo)

        raw = self._resolve_fbo.read(components=4, dtype="f1")
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((self._height, self._width, 4))
        return np.flipud(arr).copy()

    def release(self) -> None:
        if self._released:
            return
        self._gl.make_current()
        self._released = True
        self._release_framebuffers()
        for vbo, ibo, vao in self._meshes.values():
            vao.release()
            ibo.release()
            vbo.release()
        self._meshes.clear()
        self._program.release()
