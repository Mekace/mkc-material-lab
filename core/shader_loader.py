"""GLSL shader file loader, compiler, and program/VAO cache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import moderngl

from core.context import GLContextManager


DEFAULT_SHADERS_DIR = Path(__file__).resolve().parent.parent / "shaders"


class ShaderCompileError(RuntimeError):
    """Raised when a GLSL vertex or fragment shader fails to load or compile."""


@dataclass
class CompiledShader:
    """Cached ModernGL shader program paired with its fullscreen quad VAO."""

    program: moderngl.Program
    vao: moderngl.VertexArray
    vertex_name: str
    fragment_name: str

    def set_uniforms(self, uniforms: dict[str, Any]) -> None:
        """Set shader uniforms, ignoring uniforms optimized out by the GLSL compiler."""
        for name, value in uniforms.items():
            if name in self.program:
                self.program[name].value = value

    def render(self) -> None:
        """Draw the fullscreen quad using this shader program."""
        self.vao.render(moderngl.TRIANGLE_STRIP)

    def release(self) -> None:
        self.vao.release()
        self.program.release()


class ShaderLoader:
    """Loads, compiles, and caches GLSL shaders from the shaders/ directory."""

    def __init__(
        self,
        gl: GLContextManager,
        shaders_dir: Path | str | None = None,
    ) -> None:
        self._gl = gl
        self.shaders_dir = Path(shaders_dir) if shaders_dir is not None else DEFAULT_SHADERS_DIR
        self._cache: dict[tuple[str, str], CompiledShader] = {}
        self._released = False

    def _read_source(self, filename: str) -> str:
        path = self.shaders_dir / filename
        if not path.is_file():
            raise ShaderCompileError(f"Shader file not found: {path}")
        return path.read_text(encoding="utf-8")

    def get(
        self,
        fragment_name: str,
        vertex_name: str = "fullscreen.vert",
    ) -> CompiledShader:
        """Return a cached CompiledShader, compiling it on first request."""
        key = (vertex_name, fragment_name)
        if key in self._cache:
            return self._cache[key]

        vert_src = self._read_source(vertex_name)
        frag_src = self._read_source(fragment_name)

        try:
            program = self._gl.ctx.program(
                vertex_shader=vert_src,
                fragment_shader=frag_src,
            )
        except Exception as exc:  # noqa: BLE001
            raise ShaderCompileError(
                f"Failed to compile shader pair ({vertex_name}, {fragment_name}): {exc}"
            ) from exc

        vao = self._gl.create_fullscreen_vao(program)
        compiled = CompiledShader(
            program=program,
            vao=vao,
            vertex_name=vertex_name,
            fragment_name=fragment_name,
        )
        self._cache[key] = compiled
        return compiled

    def clear_cache(self) -> None:
        """Release all compiled shaders (enables reloading edited GLSL files)."""
        for shader in self._cache.values():
            shader.release()
        self._cache.clear()

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self.clear_cache()
