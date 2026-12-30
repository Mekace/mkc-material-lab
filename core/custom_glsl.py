"""Custom GLSL Fragment Shader Parser & Automatic Uniform-to-ParamSpec Discovery.

Allows users to load external .frag shaders without recompiling the app,
automatically detecting custom uniforms (`float`, `int`, `bool`, `vec3` colors)
to build dynamic inspector sliders, while reporting live GLSL compile logs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from core.schema import ParamSpec, ParamType


# Engine-provided built-in uniforms excluded from dynamic user sliders
BUILTIN_UNIFORMS: frozenset[str] = frozenset(
    {
        "u_resolution",
        "u_time",
        "u_seed",
        "u_input",
    }
)

_UNIFORM_RE = re.compile(
    r"^\s*uniform\s+(float|int|bool|vec3|sampler2D)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:=\s*([^;]+))?;\s*(?://\s*(.*))?$"
)


@dataclass(frozen=True)
class CustomShaderStatus:
    """Live compilation state, detected dynamic uniforms, and GLSL error log."""

    path: str
    ok: bool
    uses_input_texture: bool = False
    uniform_specs: tuple[ParamSpec, ...] = ()
    log: str = ""


def _strip_block_comments(source: str) -> str:
    return re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)


def _human_label(uniform_name: str) -> str:
    stripped = uniform_name[2:] if uniform_name.startswith("u_") else uniform_name
    return stripped.replace("_", " ").strip().title() or uniform_name


def _parse_hex_or_vec3(raw: str) -> tuple[float, float, float] | None:
    s = raw.strip()
    if re.fullmatch(r"#?[0-9a-fA-F]{6}", s):
        h = s.lstrip("#")
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
    m = re.search(r"vec3\s*\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^)]+)\s*\)", s)
    if m:
        try:
            return (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        except ValueError:
            return None
    parts = [p.strip() for p in s.split(",")]
    if len(parts) == 3:
        try:
            return (float(parts[0]), float(parts[1]), float(parts[2]))
        except ValueError:
            return None
    return None


def _parse_annotations(comment: str) -> dict[str, str]:
    """Parse optional inline uniform metadata like `// min=0.0 max=10.0 default=2.5 step=0.1`."""
    meta: dict[str, str] = {}
    if not comment:
        return meta
    for match in re.finditer(r"([a-zA-Z_]+)\s*=\s*([^\s;]+)", comment):
        meta[match.group(1).lower()] = match.group(2)
    return meta


def parse_glsl_uniforms(source: str) -> tuple[tuple[ParamSpec, ...], bool]:
    """Inspect GLSL .frag source and return (detected ParamSpecs, uses_u_input)."""
    cleaned = _strip_block_comments(source)
    specs: list[ParamSpec] = []
    seen: set[str] = set()
    uses_input = False

    for line in cleaned.splitlines():
        m = _UNIFORM_RE.match(line)
        if not m:
            continue
        glsl_type, name, init_expr, comment = m.group(1), m.group(2), m.group(3) or "", m.group(4) or ""
        if name == "u_input" and glsl_type == "sampler2D":
            uses_input = True
            continue
        if name in BUILTIN_UNIFORMS or glsl_type == "sampler2D" or name in seen:
            continue

        seen.add(name)
        meta = _parse_annotations(comment)
        label = _human_label(name)

        if glsl_type == "float":
            min_v = float(meta.get("min", "0.0"))
            max_v = float(meta.get("max", "10.0"))
            step_v = float(meta.get("step", "0.05"))
            default_raw = meta.get("default") or init_expr.strip()
            try:
                default_v = float(default_raw) if default_raw else max(min_v, min(max_v, 1.0))
            except ValueError:
                default_v = max(min_v, min(max_v, 1.0))
            if default_v < min_v:
                min_v = default_v
            if default_v > max_v:
                max_v = default_v
            specs.append(
                ParamSpec(
                    name=name,
                    label=label,
                    param_type=ParamType.FLOAT,
                    default=default_v,
                    min_value=min_v,
                    max_value=max_v,
                    step=step_v,
                    description=f"Custom GLSL uniform float {name}",
                )
            )
        elif glsl_type == "int":
            min_i = int(float(meta.get("min", "0")))
            max_i = int(float(meta.get("max", "32")))
            step_i = int(float(meta.get("step", "1")))
            default_raw = meta.get("default") or init_expr.strip()
            try:
                default_i = int(float(default_raw)) if default_raw else max(min_i, min(max_i, 1))
            except ValueError:
                default_i = max(min_i, min(max_i, 1))
            specs.append(
                ParamSpec(
                    name=name,
                    label=label,
                    param_type=ParamType.INT,
                    default=default_i,
                    min_value=min_i,
                    max_value=max_i,
                    step=step_i,
                    description=f"Custom GLSL uniform int {name}",
                )
            )
        elif glsl_type == "bool":
            default_raw = (meta.get("default") or init_expr.strip()).lower()
            default_b = default_raw in ("true", "1", "yes")
            specs.append(
                ParamSpec(
                    name=name,
                    label=label,
                    param_type=ParamType.BOOL,
                    default=default_b,
                    description=f"Custom GLSL uniform bool {name}",
                )
            )
        elif glsl_type == "vec3":
            parsed_col = _parse_hex_or_vec3(meta.get("default", "")) or _parse_hex_or_vec3(init_expr)
            default_col = parsed_col or (0.918, 0.345, 0.047)
            specs.append(
                ParamSpec(
                    name=name,
                    label=label,
                    param_type=ParamType.COLOR,
                    default=default_col,
                    description=f"Custom GLSL uniform vec3 {name}",
                )
            )

    return tuple(specs), uses_input


def coerce_custom_uniform_value(spec: ParamSpec, raw_value: Any) -> Any:
    """Coerce a dynamic custom uniform value into its GLSL-uploadable representation."""
    coerced = spec.coerce(raw_value)
    if spec.param_type == ParamType.BOOL:
        return bool(coerced)
    if spec.param_type == ParamType.INT:
        return int(coerced)
    if spec.param_type == ParamType.FLOAT:
        return float(coerced)
    if spec.param_type == ParamType.COLOR:
        return tuple(float(c) for c in coerced[:3])
    return coerced


def load_custom_glsl_source(path: str | Path) -> str:
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Custom GLSL shader file not found: {src}")
    return src.read_text(encoding="utf-8")
