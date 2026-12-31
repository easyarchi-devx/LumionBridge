"""Export configuration, presets, and target Lumion profiles."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class LumionTarget(str, Enum):
    """Target Lumion material pipeline generation."""

    LUMION_PBR = "lumion_2023_plus"  # Lumion 2023-2026+ Metalness/Roughness PBR
    LUMION_LEGACY = "lumion_12_legacy"  # Lumion 12.5 and earlier Diffuse/Gloss


class ExportFormat(str, Enum):
    """Supported 3D interchange formats for Lumion import."""

    GLB = "glb"  # Best PBR fidelity for Lumion 2024+ (embedded textures)
    GLTF = "gltf"  # Separate JSON + textures for inspection / Lumion 2024+
    FBX = "fbx"  # Universal Lumion format (best for animations + all versions)
    DAE = "dae"  # Collada fallback


class TargetMaxMaterial(str, Enum):
    """Which native 3ds Max material to construct during the staging export pass."""

    AUTO = "auto"  # glTFMaterial for GLB/GLTF, PhysicalMaterial for FBX PBR, Standard for Legacy
    GLTF_MATERIAL = "gltf_material"
    PHYSICAL_MATERIAL = "physical_material"
    STANDARD_MATERIAL = "standard_material"


class TextureFormat(str, Enum):
    """Output format for flattened/baked PBR textures."""

    PNG = "png"  # Lossless, supports alpha; best for data maps (normal, roughness, opacity)
    JPG = "jpg"  # Smaller VRAM footprint for opaque color maps


class PivotMode(str, Enum):
    """Controls where Lumion's Insertion Point / movement gizmo is placed on export.

    Lumion always places an imported model's handle at 3ds Max world (0,0,0).
    In non-destructive staging, LumionBridge shifts exported roots so the chosen
    reference lands exactly at (0,0,0), then restores the original 3ds Max scene.
    """

    SELECTED_PIVOT = "selected_pivot"  # Use active selected object's 3ds Max pivot
    BOTTOM_CENTER = "bottom_center"  # Bounding-box bottom center (snaps flush to Lumion ground)
    WORLD_ORIGIN = "world_origin"  # Keep 3ds Max world (0,0,0) for multi-file building alignment


@dataclass
class ExportSettings:
    """User-configurable settings for a LumionBridge export job."""

    output_dir: Path
    scene_name: str = "exported_scene"
    lumion_target: LumionTarget = LumionTarget.LUMION_PBR
    export_format: ExportFormat = ExportFormat.FBX
    target_max_material: TargetMaxMaterial = TargetMaxMaterial.AUTO

    # Texture processing controls
    max_texture_resolution: int = 2048  # 1024, 2048, or 4096 (0 = preserve original)
    bake_procedural_resolution: int = 2048
    color_texture_format: TextureFormat = TextureFormat.JPG
    data_texture_format: TextureFormat = TextureFormat.PNG
    jpg_quality: int = 88
    optimize_file_size: bool = True  # Compact JPG for albedo/normal/roughness (~5-10x smaller GLB!)
    pack_orm_sidecar: bool = False  # Optional sidecar ORM PNG (3ds Max glTFMaterial auto-packs ORM natively)
    convert_bump_to_normal: bool = True
    bump_to_normal_strength: float = 2.0
    calibrate_gloss_to_rough_curve: bool = True
    embed_textures: bool = True
    copy_sidecar_maps: bool = True
    organize_support_files: bool = True  # Pocket Maps, manifest & logs into _LumionBridge_Data/<scene>/

    # Material & Lumion workflow helpers
    prefix_glass_materials: bool = True
    prefix_emissive_materials: bool = False
    deduplicate_material_names: bool = True

    # Geometry & Scene Hygiene
    non_destructive: bool = True  # Always hold/restore original 3ds Max scene
    export_selected_only: bool = False
    pivot_mode: PivotMode = PivotMode.SELECTED_PIVOT
    fix_negative_scale_xform: bool = True
    convert_units_to_meters: bool = True
    center_pivot_at_origin: bool = False  # Legacy alias; superseded by pivot_mode
    collapse_proxies: bool = False
    include_animations: bool = True
    animation_fps: int = 25  # Lumion requires 25 FPS for animated FBX models

    def __post_init__(self) -> None:
        """Coerce plain strings (e.g. from PySide2 QComboBox.currentData()) back to Enum types."""
        if not isinstance(self.output_dir, Path):
            self.output_dir = Path(self.output_dir)
        if not isinstance(self.lumion_target, LumionTarget):
            self.lumion_target = LumionTarget(self.lumion_target)
        if not isinstance(self.export_format, ExportFormat):
            self.export_format = ExportFormat(self.export_format)
        if not isinstance(self.target_max_material, TargetMaxMaterial):
            self.target_max_material = TargetMaxMaterial(self.target_max_material)
        if not isinstance(self.color_texture_format, TextureFormat):
            self.color_texture_format = TextureFormat(self.color_texture_format)
        if not isinstance(self.data_texture_format, TextureFormat):
            self.data_texture_format = TextureFormat(self.data_texture_format)
        if not isinstance(self.pivot_mode, PivotMode):
            self.pivot_mode = PivotMode(self.pivot_mode)

    def resolved_target_material(self) -> TargetMaxMaterial:
        """Resolve AUTO into a concrete 3ds Max target material type.

        - .GLB / .glTF -> glTFMaterial (Full PBR Metal/Rough/Normal/AO/Clearcoat for Lumion 2024+)
        - .FBX / .DAE  -> Standardmaterial (Per Lumion KB 360007814853, 3ds Max PhysicalMaterial
                          exports untextured via FBX in Lumion; Standardmaterial guarantees textures!)
        """
        if self.target_max_material != TargetMaxMaterial.AUTO:
            return self.target_max_material
        if self.export_format in (ExportFormat.GLB, ExportFormat.GLTF):
            return TargetMaxMaterial.GLTF_MATERIAL
        return TargetMaxMaterial.STANDARD_MATERIAL
