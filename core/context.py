"""ModernGL offscreen OpenGL context management.

Completely independent from PySide6 / UI so the compute engine can run
headless on Wayland/Linux (via EGL), X11, Windows, or macOS, or wrap an
existing OpenGL context when embedded in a viewport later.
"""

from __future__ import annotations

import platform
from typing import Any

import moderngl
import numpy as np


# Fullscreen quad vertices (TRIANGLE_STRIP): (ndc_x, ndc_y, u, v)
_FULLSCREEN_QUAD_DATA = np.array(
    [
        -1.0, -1.0, 0.0, 0.0,
         1.0, -1.0, 1.0, 0.0,
        -1.0,  1.0, 0.0, 1.0,
         1.0,  1.0, 1.0, 1.0,
    ],
    dtype=np.float32,
)


class GLContextError(RuntimeError):
    """Raised when an OpenGL 3.3+ offscreen context cannot be created."""


class GLContextManager:
    """Owns (or wraps) a ModernGL context and shared fullscreen quad buffer."""

    def __init__(
        self,
        require: int = 330,
        backend: str | None = None,
        external_ctx: moderngl.Context | None = None,
    ) -> None:
        self._owns_context = external_ctx is None
        self._released = False
        self._backend_used = "external"

        if external_ctx is not None:
            self.ctx = external_ctx
        else:
            self.ctx, self._backend_used = self._create_standalone(
                require=require,
                preferred_backend=backend,
            )

        self.quad_vbo: moderngl.Buffer = self.ctx.buffer(_FULLSCREEN_QUAD_DATA.tobytes())

    @staticmethod
    def _create_standalone(
        require: int,
        preferred_backend: str | None,
    ) -> tuple[moderngl.Context, str]:
        """Create an offscreen standalone ModernGL context.

        On Linux (including Arch/CachyOS under Wayland/KDE and headless CI),
        EGL is attempted first so X11/DISPLAY is not required.
        """
        attempts: list[tuple[str, dict[str, Any]]] = []
        if preferred_backend is not None:
            attempts.append((preferred_backend, {"require": require, "backend": preferred_backend}))
        elif platform.system() == "Linux":
            attempts.append(("egl", {"require": require, "backend": "egl"}))
            attempts.append(("default", {"require": require}))
        else:
            attempts.append(("default", {"require": require}))

        errors: list[str] = []
        for label, kwargs in attempts:
            try:
                ctx = moderngl.create_standalone_context(**kwargs)
                return ctx, label
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{label}: {exc}")

        joined = "; ".join(errors)
        raise GLContextError(
            f"Failed to initialize ModernGL OpenGL {require} context ({joined})."
        )

    @property
    def info(self) -> dict[str, str]:
        """Return GPU/driver metadata for diagnostics."""
        raw = self.ctx.info
        return {
            "vendor": str(raw.get("GL_VENDOR", "unknown")),
            "renderer": str(raw.get("GL_RENDERER", "unknown")),
            "version": str(raw.get("GL_VERSION", "unknown")),
            "backend": self._backend_used,
        }

    def make_current(self) -> None:
        """Bind this ModernGL context as current on the calling thread."""
        if not self._released and self._owns_context:
            self.ctx.__enter__()

    def create_fullscreen_vao(self, program: moderngl.Program) -> moderngl.VertexArray:
        """Create a VAO binding the shared fullscreen quad to a shader program."""
        self.make_current()
        if "in_uv" in program:
            return self.ctx.vertex_array(
                program,
                [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")],
            )
        # Custom shaders that do not reference v_uv let the GLSL linker strip in_uv;
        # skip the trailing 2 floats (8 bytes) while keeping the 16-byte vertex stride.
        return self.ctx.vertex_array(
            program,
            [(self.quad_vbo, "2f 2x4", "in_pos")],
        )

    def release(self) -> None:
        """Release GPU resources owned by this context manager."""
        if self._released:
            return
        self.make_current()
        self._released = True

        if hasattr(self, "quad_vbo") and self.quad_vbo is not None:
            self.quad_vbo.release()

        if self._owns_context and hasattr(self, "ctx") and self.ctx is not None:
            self.ctx.release()

    def __enter__(self) -> GLContextManager:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()
