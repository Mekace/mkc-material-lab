"""MKC's Material Lab — UI-independent GPU compute engine and non-destructive data layer."""

from core.context import GLContextError, GLContextManager
from core.custom_glsl import CustomShaderStatus, parse_glsl_uniforms
from core.engine import ComputeEngine, RenderStats
from core.fbo import LayerCache, PingPongFBO, RenderTarget
from core.layer import Layer, LayerStack
from core.mesh_loader import MeshData, MeshLoadError, load_glb_mesh, load_mesh_file, load_obj_mesh
from core.palette import BUILTIN_RAMPS, ColorPalette, PaletteFileError, load_palette_file
from core.pbr import PBRChannel, PBRMapSet, PBRPipeline, PBRSettings
from core.presets import (
    BUILTIN_PRESETS,
    MaterialPreset,
    delete_user_preset,
    load_user_presets,
    render_preset_thumbnail,
    save_user_preset,
)
from core.preview3d import PBRPreviewRenderer, Preview3DState, PreviewMesh
from core.schema import (
    LAYER_REGISTRY,
    BlendMode,
    LayerCategory,
    LayerTypeSpec,
    ParamSpec,
    ParamType,
    get_layer_spec,
)
from core.shader_loader import CompiledShader, ShaderCompileError, ShaderLoader
from core.svg_loader import SVGLoadError, rasterize_svg, register_svg_rasterizer

__all__ = [
    "BUILTIN_PRESETS",
    "BUILTIN_RAMPS",
    "BlendMode",
    "ColorPalette",
    "CompiledShader",
    "ComputeEngine",
    "CustomShaderStatus",
    "GLContextError",
    "GLContextManager",
    "LAYER_REGISTRY",
    "Layer",
    "LayerCache",
    "LayerCategory",
    "LayerStack",
    "LayerTypeSpec",
    "MaterialPreset",
    "MeshData",
    "MeshLoadError",
    "PBRChannel",
    "PBRMapSet",
    "PBRPipeline",
    "PBRPreviewRenderer",
    "PBRSettings",
    "PaletteFileError",
    "ParamSpec",
    "ParamType",
    "PingPongFBO",
    "Preview3DState",
    "PreviewMesh",
    "RenderStats",
    "RenderTarget",
    "SVGLoadError",
    "ShaderCompileError",
    "ShaderLoader",
    "delete_user_preset",
    "get_layer_spec",
    "load_glb_mesh",
    "load_mesh_file",
    "load_obj_mesh",
    "load_palette_file",
    "load_user_presets",
    "parse_glsl_uniforms",
    "rasterize_svg",
    "register_svg_rasterizer",
    "render_preset_thumbnail",
    "save_user_preset",
]
