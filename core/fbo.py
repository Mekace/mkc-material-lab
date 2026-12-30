"""32-bit float (RGBA32F) framebuffer, Ping-Pong FBO, and per-layer GPU cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import moderngl
import numpy as np


class RenderTarget:
    """Single RGBA32F GPU texture paired with its offscreen Framebuffer."""

    def __init__(
        self,
        ctx: moderngl.Context,
        width: int,
        height: int,
        repeat: bool = True,
        linear_filter: bool = True,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid render target resolution: {width}x{height}")

        self._ctx = ctx
        self._width = int(width)
        self._height = int(height)
        self._repeat = repeat
        self._linear_filter = linear_filter
        self._released = False

        self.texture: moderngl.Texture
        self.fbo: moderngl.Framebuffer
        self._allocate(self._width, self._height)

    def _allocate(self, width: int, height: int) -> None:
        tex = self._ctx.texture((width, height), components=4, dtype="f4")
        tex.repeat_x = self._repeat
        tex.repeat_y = self._repeat
        filt = moderngl.LINEAR if self._linear_filter else moderngl.NEAREST
        tex.filter = (filt, filt)

        fbo = self._ctx.framebuffer(color_attachments=[tex])
        self.texture = tex
        self.fbo = fbo
        self._width = width
        self._height = height

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def size(self) -> tuple[int, int]:
        return (self._width, self._height)

    @property
    def dtype(self) -> str:
        """ModernGL texture dtype string ('f4' = 32-bit IEEE float per channel)."""
        return self.texture.dtype

    @property
    def components(self) -> int:
        return self.texture.components

    def _ensure_current(self) -> None:
        if not self._released:
            self._ctx.__enter__()

    def resize(self, width: int, height: int) -> bool:
        """Reallocate the RGBA32F texture/FBO if size changed. Returns True if resized."""
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid render target resolution: {width}x{height}")
        if width == self._width and height == self._height:
            return False

        self._ensure_current()
        self._release_gl_objects()
        self._allocate(int(width), int(height))
        return True

    def clear(self, r: float = 0.0, g: float = 0.0, b: float = 0.0, a: float = 0.0) -> None:
        self._ensure_current()
        self.fbo.clear(r, g, b, a)

    def copy_from(self, src: RenderTarget) -> None:
        """GPU-side blit from another RGBA32F RenderTarget of matching size."""
        if src.size != self.size:
            raise ValueError(
                f"Cannot blit RenderTarget of size {src.size} into {self.size}"
            )
        self._ensure_current()
        self._ctx.copy_framebuffer(self.fbo, src.fbo)

    def read_numpy(self, flip_y: bool = True) -> np.ndarray:
        """Read pixels into a (H, W, 4) float32 NumPy array.

        OpenGL framebuffers store row 0 at the bottom; flip_y=True returns
        standard top-down image row order for Pillow/NumPy consumers.
        """
        self._ensure_current()
        raw = self.fbo.read(components=4, dtype="f4")
        arr = np.frombuffer(raw, dtype=np.float32).reshape((self._height, self._width, 4))
        if flip_y:
            return np.flipud(arr).copy()
        return arr.copy()

    def _release_gl_objects(self) -> None:
        if hasattr(self, "fbo") and self.fbo is not None:
            self.fbo.release()
        if hasattr(self, "texture") and self.texture is not None:
            self.texture.release()

    def release(self) -> None:
        if self._released:
            return
        self._ensure_current()
        self._released = True
        self._release_gl_objects()


class PingPongFBO:
    """Two-buffer RGBA32F Ping-Pong FBO for zero-copy sequential layer chaining."""

    def __init__(self, ctx: moderngl.Context, width: int, height: int) -> None:
        self._ctx = ctx
        self._targets = [
            RenderTarget(ctx, width, height),
            RenderTarget(ctx, width, height),
        ]
        self._read_idx = 0
        self._released = False

    @property
    def width(self) -> int:
        return self._targets[0].width

    @property
    def height(self) -> int:
        return self._targets[0].height

    @property
    def size(self) -> tuple[int, int]:
        return self._targets[0].size

    @property
    def read_target(self) -> RenderTarget:
        return self._targets[self._read_idx]

    @property
    def write_target(self) -> RenderTarget:
        return self._targets[1 - self._read_idx]

    @property
    def read_texture(self) -> moderngl.Texture:
        return self.read_target.texture

    @property
    def write_fbo(self) -> moderngl.Framebuffer:
        return self.write_target.fbo

    def swap(self) -> None:
        """Promote the just-rendered write buffer to become the next read buffer."""
        self._read_idx = 1 - self._read_idx

    def resize(self, width: int, height: int) -> bool:
        """Resize both Ping-Pong RGBA32F buffers if dimensions changed."""
        r0 = self._targets[0].resize(width, height)
        r1 = self._targets[1].resize(width, height)
        return r0 or r1

    def clear_all(self) -> None:
        self._targets[0].clear(0.0, 0.0, 0.0, 0.0)
        self._targets[1].clear(0.0, 0.0, 0.0, 0.0)

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        for target in self._targets:
            target.release()


@dataclass
class _LayerCacheSlot:
    """Per-layer cached RGBA32F textures for source output and composite checkpoint."""

    source: RenderTarget | None = None
    composite: RenderTarget | None = None
    source_valid: bool = False
    composite_valid: bool = False


class LayerCache:
    """Manages per-layer RGBA32F source & composite caches for Dirty Flag evaluation.

    - ``source`` caches a generator layer's raw output so modifying blend mode or
      opacity skips re-executing the generator shader.
    - ``composite`` caches the accumulated stack result after each layer so
      editing layer ``k`` resumes directly from layer ``k - 1``'s checkpoint.
    """

    def __init__(
        self,
        ctx: moderngl.Context,
        width: int,
        height: int,
        enable_checkpoints: bool = True,
    ) -> None:
        self._ctx = ctx
        self._width = int(width)
        self._height = int(height)
        self.enable_checkpoints = enable_checkpoints
        self._slots: dict[str, _LayerCacheSlot] = {}
        # Shared scratch target used when source caching is disabled or temporary
        self._scratch_source = RenderTarget(ctx, self._width, self._height)
        self._released = False

    @property
    def size(self) -> tuple[int, int]:
        return (self._width, self._height)

    def ensure_resolution(self, width: int, height: int) -> bool:
        """Resize all cached RGBA32F buffers if resolution changed.

        Returns True when a resize occurred (invalidating all cached contents).
        """
        if width == self._width and height == self._height:
            return False

        self._width = int(width)
        self._height = int(height)
        self._scratch_source.resize(self._width, self._height)

        for slot in self._slots.values():
            if slot.source is not None:
                slot.source.resize(self._width, self._height)
            if slot.composite is not None:
                slot.composite.resize(self._width, self._height)
            slot.source_valid = False
            slot.composite_valid = False
        return True

    def get_source_target(self, layer_id: str) -> RenderTarget:
        """Get or allocate the RGBA32F source RenderTarget for a layer."""
        if not self.enable_checkpoints:
            return self._scratch_source

        slot = self._slots.setdefault(layer_id, _LayerCacheSlot())
        if slot.source is None:
            slot.source = RenderTarget(self._ctx, self._width, self._height)
            slot.source_valid = False
        return slot.source

    def has_valid_source(self, layer_id: str) -> bool:
        if not self.enable_checkpoints:
            return False
        slot = self._slots.get(layer_id)
        return bool(slot and slot.source is not None and slot.source_valid)

    def mark_source_valid(self, layer_id: str) -> None:
        if not self.enable_checkpoints:
            return
        slot = self._slots.setdefault(layer_id, _LayerCacheSlot())
        slot.source_valid = True

    def get_composite_target(self, layer_id: str) -> RenderTarget | None:
        """Return the cached composite checkpoint after ``layer_id`` if valid."""
        if not self.enable_checkpoints:
            return None
        slot = self._slots.get(layer_id)
        if slot and slot.composite is not None and slot.composite_valid:
            return slot.composite
        return None

    def store_composite(self, layer_id: str, source_target: RenderTarget) -> None:
        """Save a GPU copy of the accumulated composite at ``layer_id``."""
        if not self.enable_checkpoints:
            return
        slot = self._slots.setdefault(layer_id, _LayerCacheSlot())
        if slot.composite is None:
            slot.composite = RenderTarget(self._ctx, self._width, self._height)
        slot.composite.copy_from(source_target)
        slot.composite_valid = True

    def invalidate_composite_from(self, layer_ids: Iterable[str]) -> None:
        for layer_id in layer_ids:
            slot = self._slots.get(layer_id)
            if slot is not None:
                slot.composite_valid = False

    def invalidate_all(self) -> None:
        for slot in self._slots.values():
            slot.source_valid = False
            slot.composite_valid = False

    def prune(self, active_layer_ids: set[str]) -> None:
        """Release GPU buffers belonging to layers removed from the stack."""
        stale_ids = [lid for lid in self._slots if lid not in active_layer_ids]
        for lid in stale_ids:
            slot = self._slots.pop(lid)
            if slot.source is not None:
                slot.source.release()
            if slot.composite is not None:
                slot.composite.release()

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._scratch_source.release()
        for slot in self._slots.values():
            if slot.source is not None:
                slot.source.release()
            if slot.composite is not None:
                slot.composite.release()
        self._slots.clear()
