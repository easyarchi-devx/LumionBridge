"""Canonical PBR Intermediate Representation (IR) for 3ds Max -> Lumion conversion.

Every source renderer adapter (Corona Physical, Corona Legacy, V-Ray, FStorm,
Autodesk Physical/Standard) parses its proprietary 3ds Max material graph into
these renderer-agnostic dataclasses. The image engine and Lumion builders only
ever operate on this IR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional, Tuple


ColorRGB = Tuple[float, float, float]  # Linear or sRGB normalized [0.0, 1.0]


class SourceRenderer(str, Enum):
    CORONA_PHYSICAL = "CoronaPhysicalMtl"
    CORONA_LEGACY = "CoronaLegacyMtl"
    CORONA_LIGHT = "CoronaLightMtl"
    VRAY = "VRayMtl"
    VRAY_LIGHT = "VRayLightMtl"
    FSTORM = "FStormMaterial"
    FSTORM_PBR = "FStormPBRMaterial"
    FSTORM_LIGHT = "FStormLightMaterial"
    PHYSICAL = "PhysicalMaterial"
    STANDARD = "Standardmaterial"
    GLTF = "glTFMaterial"
    UNKNOWN = "Unknown"


class DiagnosticSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass
class Diagnostic:
    """Actionable message surfaced in the Pre-Flight Inspector UI and export manifest."""

    severity: DiagnosticSeverity
    code: str
    message: str
    material_name: str = ""
    suggestion: str = ""


@dataclass
class UVTransform:
    """UV coordinates transform extracted from a 3ds Max Bitmap/CoronaBitmap/VRayBitmap/FStormBitmap."""

    map_channel: int = 1
    u_tiling: float = 1.0
    v_tiling: float = 1.0
    u_offset: float = 0.0
    v_offset: float = 0.0
    w_angle_deg: float = 0.0
    real_world_scale: bool = False
    real_world_width: float = 1.0
    real_world_height: float = 1.0
    crop_enabled: bool = False
    crop_u: float = 0.0
    crop_v: float = 0.0
    crop_w: float = 1.0
    crop_h: float = 1.0

    def is_identity(self) -> bool:
        return (
            abs(self.u_tiling - 1.0) < 1e-4
            and abs(self.v_tiling - 1.0) < 1e-4
            and abs(self.u_offset) < 1e-4
            and abs(self.v_offset) < 1e-4
            and abs(self.w_angle_deg) < 1e-4
            and not self.real_world_scale
            and not self.crop_enabled
        )


@dataclass
class ColorAdjustments:
    """Fast-path pixel operations extracted from ColorCorrection / Output / CoronaColorCorrect nodes."""

    brightness: float = 0.0  # Additive [-1.0, 1.0]
    contrast: float = 0.0  # [-1.0, 1.0]
    saturation: float = 0.0  # [-1.0, 1.0] (-1 = grayscale)
    hue_shift_deg: float = 0.0  # [-180, 180]
    gamma: float = 1.0  # > 0
    gain: float = 1.0  # Multiplicative RGB level
    tint: Optional[ColorRGB] = None
    tint_strength: float = 0.0
    invert: bool = False

    def is_identity(self) -> bool:
        return (
            abs(self.brightness) < 1e-4
            and abs(self.contrast) < 1e-4
            and abs(self.saturation) < 1e-4
            and abs(self.hue_shift_deg) < 1e-4
            and abs(self.gamma - 1.0) < 1e-4
            and abs(self.gain - 1.0) < 1e-4
            and (self.tint is None or self.tint_strength < 1e-4)
            and not self.invert
        )


@dataclass
class NormalMapFlags:
    """Convention flags extracted from CoronaNormal / VRayNormalMap / FStormNormal / NormalBump."""

    is_normal_map: bool = False
    flip_red: bool = False
    flip_green: bool = False
    swap_rg: bool = False
    strength: float = 1.0
    add_gamma_warning: bool = False  # True if CoronaNormal had addGamma=True erroneously
    source_is_opengl: bool = False  # If True, green channel must be flipped for Lumion DirectX (-Y)


class MapSourceKind(str, Enum):
    FILE_BITMAP = "file_bitmap"  # Direct image on disk (fast path)
    SOLID_COLOR = "solid_color"  # VRayColor / CoronaColor
    PROCEDURAL_2D = "procedural_2d"  # Noise, Tiles, Mix, Composite -> bake via renderMap
    OBJECT_SPACE_3D = "object_space_3d"  # Triplanar, AO, Dirt -> needs UV bake or fallback


@dataclass
class MapChannel:
    """A normalized texture input for any PBR channel."""

    kind: MapSourceKind = MapSourceKind.FILE_BITMAP
    file_path: Optional[str] = None
    solid_color: Optional[ColorRGB] = None
    mix_amount: float = 1.0  # 0.0..1.0 blend over base scalar/color (e.g. texmapDiffuseAmount)
    input_gamma_is_srgb: bool = True
    uv: UVTransform = field(default_factory=UVTransform)
    adjustments: ColorAdjustments = field(default_factory=ColorAdjustments)
    normal_flags: NormalMapFlags = field(default_factory=NormalMapFlags)

    # For procedural baking fallback: holds original pymxs texmap handle at runtime
    raw_texmap: Any = field(default=None, repr=False, compare=False)
    # Extra bump map attached inside VRayNormalMap / CoronaNormal / NormalBump
    additional_bump: Optional["MapChannel"] = None
    # Description of node chain for diagnostics
    node_chain: List[str] = field(default_factory=list)


@dataclass
class ProcessedMaps:
    """Disk paths to final Lumion-ready textures produced by ImageEngine."""

    base_color_path: Optional[str] = None
    roughness_path: Optional[str] = None
    glossiness_path: Optional[str] = None  # Populated when targeting Lumion <= 12.5
    metalness_path: Optional[str] = None
    normal_path: Optional[str] = None  # Always DirectX (-Y) tangent-space normal map
    opacity_path: Optional[str] = None
    emissive_path: Optional[str] = None
    displacement_path: Optional[str] = None
    ao_path: Optional[str] = None
    # glTF 2.0 packs AO (R), Roughness (G), Metalness (B) into one ORM texture
    orm_packed_path: Optional[str] = None


@dataclass
class CanonicalPBRMaterial:
    """Renderer-agnostic PBR material representation targeting Lumion 2023-2026+ and Legacy."""

    name: str
    sanitized_name: str = ""
    source_renderer: SourceRenderer = SourceRenderer.UNKNOWN
    source_class_name: str = ""

    # Core Metalness / Roughness PBR channels
    base_color: ColorRGB = (0.7, 0.7, 0.7)
    base_color_map: Optional[MapChannel] = None

    roughness: float = 0.5  # Canonical is always Roughness [0=mirror, 1=matte]
    roughness_map: Optional[MapChannel] = None
    roughness_source_was_gloss: bool = False

    metalness: float = 0.0  # [0=dielectric, 1=metal]
    metalness_map: Optional[MapChannel] = None

    # Specular / IOR metadata (used for dielectric Reflectivity & Glass)
    ior: float = 1.52
    reflectivity: float = 0.5  # Lumion Reflectivity slider [0..1]
    specular_tint: ColorRGB = (1.0, 1.0, 1.0)
    # Kept from Spec/Gloss materials when metalness map or heuristic needs specular color
    legacy_reflection_map: Optional[MapChannel] = None
    inferred_metal_from_ior: bool = False

    # Surface detail
    normal_map: Optional[MapChannel] = None
    bump_map: Optional[MapChannel] = None
    bump_strength: float = 1.0
    displacement_map: Optional[MapChannel] = None
    displacement_amount: float = 0.0

    # Transparency, Cutout & Glass
    opacity: float = 1.0  # [1=opaque, 0=invisible]
    opacity_map: Optional[MapChannel] = None
    is_alpha_cutout: bool = False

    refraction_amount: float = 0.0  # > 0 indicates transmissive/glass material
    refraction_color: ColorRGB = (1.0, 1.0, 1.0)
    refraction_roughness: float = 0.0
    is_glass: bool = False
    is_thin_walled: bool = False

    # Clearcoat, Sheen, Emissive, SSS
    clearcoat_amount: float = 0.0
    clearcoat_roughness: float = 0.05
    sheen_amount: float = 0.0
    sheen_color: ColorRGB = (1.0, 1.0, 1.0)

    emissive_color: ColorRGB = (0.0, 0.0, 0.0)
    emissive_intensity: float = 0.0
    emissive_map: Optional[MapChannel] = None

    subsurface_amount: float = 0.0
    subsurface_color: ColorRGB = (1.0, 1.0, 1.0)
    double_sided: bool = False

    # Ambient Occlusion (if explicitly wired via AO/Dirt)
    ao_map: Optional[MapChannel] = None

    # Output artifacts & pre-flight diagnostics
    processed_maps: ProcessedMaps = field(default_factory=ProcessedMaps)
    diagnostics: List[Diagnostic] = field(default_factory=list)
    raw_material: Any = field(default=None, repr=False, compare=False)

    def add_diagnostic(
        self,
        severity: DiagnosticSeverity,
        code: str,
        message: str,
        suggestion: str = "",
    ) -> None:
        self.diagnostics.append(
            Diagnostic(
                severity=severity,
                code=code,
                message=message,
                material_name=self.name,
                suggestion=suggestion,
            )
        )

    @property
    def warning_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == DiagnosticSeverity.WARNING)

    @property
    def error_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == DiagnosticSeverity.ERROR)
