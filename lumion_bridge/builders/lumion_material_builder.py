"""Constructs Lumion-compatible native 3ds Max materials from CanonicalPBRMaterial IR.

Supports three target material architectures:
  1. glTFMaterial      -> Best for .GLB / .glTF export into Lumion 2024-2026+
  2. PhysicalMaterial  -> Best for .FBX PBR export into Lumion 2023-2026+ (with animations)
  3. Standardmaterial  -> Compatibility fallback for Legacy Lumion <= 12.5
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional

from ..config import ExportSettings, TargetMaxMaterial
from ..ir import CanonicalPBRMaterial, ColorRGB, MapChannel, UVTransform
from ..max_bridge import MaxRuntimeBridge


class LumionMaterialBuilder:
    """Builds target native 3ds Max materials and cleanly reassigns them across the scene."""

    def __init__(self, bridge: MaxRuntimeBridge, settings: ExportSettings) -> None:
        self.bridge = bridge
        self.settings = settings
        self.last_stats: Dict[str, int] = {
            "materials_built": 0,
            "multis_rebuilt": 0,
            "nodes_reassigned": 0,
        }

    def build(self, ir: CanonicalPBRMaterial) -> Any:
        """Create a native 3ds Max material corresponding to settings.resolved_target_material()."""
        target = self.settings.resolved_target_material()
        if target == TargetMaxMaterial.GLTF_MATERIAL:
            return self._build_gltf_material(ir)
        if target == TargetMaxMaterial.STANDARD_MATERIAL:
            return self._build_standard_material(ir)
        return self._build_physical_material(ir)

    # ------------------------------------------------------------------
    # 1. glTFMaterial (Full PBR for glTF 2.0 / GLB -> Lumion 2024-2026+)
    # ------------------------------------------------------------------
    def _build_gltf_material(self, ir: CanonicalPBRMaterial) -> Any:
        rt = self.bridge.rt
        b = self.bridge
        try:
            mtl = rt.glTFMaterial(name=ir.sanitized_name or ir.name)
        except Exception:
            # Older 3ds Max (2020-2022) lacks glTFMaterial; fall back cleanly
            return self._build_standard_material(ir)

        # CRITICAL: In glTF 2.0, final albedo = baseColorFactor * baseColorTexture.
        # ImageEngine has already baked baseLevel & mix_amount into base_color_path, so
        # when a texture is present baseColor MUST be white (255,255,255) to avoid blacking it out!
        if ir.processed_maps.base_color_path:
            b.set_prop(mtl, ("baseColor", "base_color"), self._max_color((1.0, 1.0, 1.0)))
            bmp = self._make_bitmap(ir.processed_maps.base_color_path, ir.base_color_map, is_data=False)
            b.set_prop(mtl, ("baseColorMap", "base_color_map"), bmp)
            b.set_prop(mtl, ("enableBaseColorMap", "baseColorMapEnable"), True)
        else:
            b.set_prop(mtl, ("baseColor", "base_color"), self._max_color(ir.base_color))

        # CRITICAL: 3ds Max's glTFMaterial reads grayscale Lightness from each individual slot
        # (ambientOcclusionMap, roughnessMap, metalnessMap) and auto-packs ORM on export.
        # Never plug an RGB-packed ORM image into these slots (R=255 AO would make Metalness=1.0!).
        b.set_prop(mtl, "roughness", float(ir.roughness))
        b.set_prop(mtl, ("metalness", "metallic"), float(ir.metalness))

        if ir.processed_maps.roughness_path:
            b.set_prop(
                mtl,
                ("roughnessMap", "roughness_map"),
                self._make_bitmap(ir.processed_maps.roughness_path, ir.roughness_map, is_data=True),
            )
            b.set_prop(mtl, ("enableRoughnessMap", "roughnessMapEnable"), True)
            b.set_prop(mtl, "roughness", 1.0)

        if ir.processed_maps.metalness_path:
            b.set_prop(
                mtl,
                ("metalnessMap", "metalness_map"),
                self._make_bitmap(ir.processed_maps.metalness_path, ir.metalness_map, is_data=True),
            )
            b.set_prop(mtl, ("enableMetalnessMap", "metalnessMapEnable"), True)
            b.set_prop(mtl, ("metalness", "metallic"), 1.0)

        if ir.processed_maps.ao_path:
            b.set_prop(
                mtl,
                ("ambientOcclusionMap", "aoMap"),
                self._make_bitmap(ir.processed_maps.ao_path, ir.ao_map, is_data=True),
            )
            b.set_prop(mtl, ("enableAmbientOcclusionMap", "ambientOcclusionMapEnable"), True)

        # DirectX Normal Map
        if ir.processed_maps.normal_path:
            ref_ch = ir.normal_map or ir.bump_map
            b.set_prop(
                mtl,
                ("normalMap", "norm_map"),
                self._make_bitmap(ir.processed_maps.normal_path, ref_ch, is_data=True),
            )
            b.set_prop(mtl, ("enableNormalMap", "normalMapEnable"), True)

        # Transparency / Opacity / Glass
        b.set_prop(mtl, "alpha", float(ir.opacity))
        if ir.processed_maps.opacity_path:
            b.set_prop(
                mtl,
                ("alphaMap", "opacityMap"),
                self._make_bitmap(ir.processed_maps.opacity_path, ir.opacity_map, is_data=True),
            )
            # glTF AlphaMode: 1 = Opaque, 2 = Mask (cutout), 3 = Blend
            b.set_prop(mtl, "alphaMode", 2 if ir.is_alpha_cutout else 3)
        elif ir.is_glass or ir.opacity < 0.99:
            b.set_prop(mtl, "alphaMode", 3)
            b.set_prop(mtl, ("enableTransmission", "transmission_on"), True)
            b.set_prop(mtl, "transmission", float(ir.refraction_amount))
            b.set_prop(mtl, "ior", float(ir.ior))

        # Clearcoat
        if ir.clearcoat_amount > 0.01:
            b.set_prop(mtl, ("enableClearcoat", "clearcoat_on"), True)
            b.set_prop(mtl, "clearcoat", float(ir.clearcoat_amount))
            b.set_prop(mtl, "clearcoatRoughness", float(ir.clearcoat_roughness))

        # Emissive
        if ir.processed_maps.emissive_path:
            em_factor = min(1.0, max(0.5, ir.emissive_intensity or 1.0))
            b.set_prop(
                mtl,
                ("emissionColor", "emissiveColor"),
                self._max_color((em_factor, em_factor, em_factor)),
            )
            b.set_prop(
                mtl,
                ("emissionMap", "emissiveMap"),
                self._make_bitmap(ir.processed_maps.emissive_path, ir.emissive_map, is_data=False),
            )
            b.set_prop(mtl, ("enableEmissionMap", "emissionMapEnable"), True)
        elif ir.emissive_intensity > 0.01:
            em_scaled = b.scale_color(ir.emissive_color, min(1.0, max(0.2, ir.emissive_intensity)))
            b.set_prop(mtl, ("emissionColor", "emissiveColor"), self._max_color(em_scaled))

        b.set_prop(mtl, "doubleSided", bool(ir.double_sided))
        return mtl

    # ------------------------------------------------------------------
    # 2. Autodesk PhysicalMaterial (Explicit override / USD / advanced DCC)
    # ------------------------------------------------------------------
    def _build_physical_material(self, ir: CanonicalPBRMaterial) -> Any:
        rt = self.bridge.rt
        b = self.bridge
        mtl = rt.PhysicalMaterial(name=ir.sanitized_name or ir.name)

        b.set_prop(mtl, "material_mode", 0)  # Standard mode
        b.set_prop(mtl, "base_weight", 1.0)
        if ir.processed_maps.base_color_path:
            b.set_prop(mtl, "base_color", self._max_color((1.0, 1.0, 1.0)))
            b.set_prop(
                mtl,
                "base_color_map",
                self._make_bitmap(ir.processed_maps.base_color_path, ir.base_color_map, is_data=False),
            )
            b.set_prop(mtl, "base_color_map_on", True)
        else:
            b.set_prop(mtl, "base_color", self._max_color(ir.base_color))

        # Roughness & Metalness
        b.set_prop(mtl, "inv_roughness", False)
        b.set_prop(mtl, "roughness", float(ir.roughness))
        if ir.processed_maps.roughness_path:
            b.set_prop(
                mtl,
                "roughness_map",
                self._make_bitmap(ir.processed_maps.roughness_path, ir.roughness_map, is_data=True),
            )
            b.set_prop(mtl, "roughness_map_on", True)

        b.set_prop(mtl, "metalness", float(ir.metalness))
        if ir.processed_maps.metalness_path:
            b.set_prop(
                mtl,
                "metalness_map",
                self._make_bitmap(ir.processed_maps.metalness_path, ir.metalness_map, is_data=True),
            )
            b.set_prop(mtl, "metalness_map_on", True)

        # Dielectric Reflectivity / IOR
        b.set_prop(mtl, "reflectivity", float(max(0.1, min(1.0, ir.reflectivity))))
        b.set_prop(mtl, "trans_ior", float(max(1.0, min(3.0, ir.ior))))

        # Normal Map wrapped in native Normal_Bump (FBX recognizes Normal_Bump -> NormalMap)
        if ir.processed_maps.normal_path:
            ref_ch = ir.normal_map or ir.bump_map
            nrm_bmp = self._make_bitmap(ir.processed_maps.normal_path, ref_ch, is_data=True)
            nrm_node = rt.Normal_Bump()
            b.set_prop(nrm_node, "normal_map", nrm_bmp)
            b.set_prop(mtl, "bump_map", nrm_node)
            b.set_prop(mtl, "bump_map_on", True)
            b.set_prop(mtl, "bump_map_amt", 0.3)

        # Displacement
        if ir.processed_maps.displacement_path:
            b.set_prop(
                mtl,
                "displacement_map",
                self._make_bitmap(ir.processed_maps.displacement_path, ir.displacement_map, is_data=True),
            )
            b.set_prop(mtl, "displacement_map_on", True)

        # Glass / Transparency / Cutout
        if ir.is_glass:
            b.set_prop(mtl, "transparency", float(max(0.5, ir.refraction_amount)))
            b.set_prop(mtl, "trans_color", self._max_color(ir.refraction_color))
            b.set_prop(mtl, "thin_walled", bool(ir.is_thin_walled))
        elif ir.opacity < 0.99:
            b.set_prop(mtl, "transparency", float(1.0 - ir.opacity))

        if ir.processed_maps.opacity_path:
            b.set_prop(
                mtl,
                "cutout_map",
                self._make_bitmap(ir.processed_maps.opacity_path, ir.opacity_map, is_data=True),
            )
            b.set_prop(mtl, "cutout_map_on", True)

        # Clearcoat
        if ir.clearcoat_amount > 0.01:
            b.set_prop(mtl, "coating", float(ir.clearcoat_amount))
            b.set_prop(mtl, "coat_roughness", float(ir.clearcoat_roughness))

        # Subsurface Scattering
        if ir.subsurface_amount > 0.01:
            b.set_prop(mtl, "scattering", float(ir.subsurface_amount))
            b.set_prop(mtl, "sss_color", self._max_color(ir.subsurface_color))

        # Emissive
        if ir.emissive_intensity > 0.01 or ir.processed_maps.emissive_path:
            b.set_prop(mtl, "emission", float(min(10.0, max(0.5, ir.emissive_intensity))))
            emit_col = (1.0, 1.0, 1.0) if ir.processed_maps.emissive_path else ir.emissive_color
            b.set_prop(mtl, "emit_color", self._max_color(emit_col))
            if ir.processed_maps.emissive_path:
                b.set_prop(
                    mtl,
                    "emit_color_map",
                    self._make_bitmap(ir.processed_maps.emissive_path, ir.emissive_map, is_data=False),
                )
                b.set_prop(mtl, "emit_color_map_on", True)

        return mtl

    # ------------------------------------------------------------------
    # 3. Native Standardmaterial (Guaranteed FBX texture import into Lumion!)
    # ------------------------------------------------------------------
    def _build_standard_material(self, ir: CanonicalPBRMaterial) -> Any:
        rt = self.bridge.rt
        b = self.bridge
        mtl = rt.Standardmaterial(name=ir.sanitized_name or ir.name)

        if ir.processed_maps.base_color_path:
            b.set_prop(mtl, "diffuse", self._max_color((1.0, 1.0, 1.0)))
            b.set_prop(
                mtl,
                "diffuseMap",
                self._make_bitmap(ir.processed_maps.base_color_path, ir.base_color_map, is_data=False),
            )
            b.set_prop(mtl, "diffuseMapEnable", True)
        else:
            b.set_prop(mtl, "diffuse", self._max_color(ir.base_color))

        # Glossiness (0..100) and Specular Level
        gloss_100 = (1.0 - ir.roughness) * 100.0
        b.set_prop(mtl, "glossiness", float(max(0.0, min(100.0, gloss_100))))
        spec_level = 90.0 if ir.metalness >= 0.5 else ir.reflectivity * 70.0
        b.set_prop(mtl, "specularLevel", float(spec_level))

        gloss_path = ir.processed_maps.glossiness_path or ir.processed_maps.roughness_path
        if gloss_path:
            b.set_prop(
                mtl,
                "glossinessMap",
                self._make_bitmap(gloss_path, ir.roughness_map, is_data=True),
            )
            b.set_prop(mtl, "glossinessMapEnable", True)

        if ir.processed_maps.normal_path:
            ref_ch = ir.normal_map or ir.bump_map
            nrm_bmp = self._make_bitmap(ir.processed_maps.normal_path, ref_ch, is_data=True)
            nrm_node = rt.Normal_Bump()
            b.set_prop(nrm_node, "normal_map", nrm_bmp)
            b.set_prop(mtl, "bumpMap", nrm_node)
            b.set_prop(mtl, "bumpMapEnable", True)
            b.set_prop(mtl, "bumpMapAmount", 30.0)

        b.set_prop(mtl, "opacity", float(max(0.0, min(100.0, ir.opacity * 100.0))))
        if ir.processed_maps.opacity_path:
            b.set_prop(
                mtl,
                "opacityMap",
                self._make_bitmap(ir.processed_maps.opacity_path, ir.opacity_map, is_data=True),
            )
            b.set_prop(mtl, "opacityMapEnable", True)

        if ir.emissive_intensity > 0.01 or ir.processed_maps.emissive_path:
            b.set_prop(mtl, "useSelfIllumColor", True)
            emit_col = (1.0, 1.0, 1.0) if ir.processed_maps.emissive_path else ir.emissive_color
            b.set_prop(mtl, "selfIllumColor", self._max_color(emit_col))
            if ir.processed_maps.emissive_path:
                b.set_prop(
                    mtl,
                    "selfIllumMap",
                    self._make_bitmap(ir.processed_maps.emissive_path, ir.emissive_map, is_data=False),
                )
                b.set_prop(mtl, "selfIllumMapEnable", True)

        b.set_prop(mtl, "twoSided", bool(ir.double_sided))
        return mtl

    # ------------------------------------------------------------------
    # Scene-wide Material Reassignment (preserving Multi/Sub-Object IDs!)
    # ------------------------------------------------------------------
    def apply_converted_materials_to_scene(
        self,
        raw_id_to_ir: Dict[int, CanonicalPBRMaterial],
        selected_only: bool = False,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> Dict[int, Any]:
        """Replace all third-party materials on scene nodes with freshly built Lumion-ready materials.

        Uses 3ds Max's persistent AnimHandle (`bridge.anim_handle(mat)`) so lookups ALWAYS match
        across pymxs wrapper instances!
        """
        built_by_raw_handle: Dict[int, Any] = {}
        rebuilt_multis: Dict[int, Any] = {}

        logged_target_props = False
        for raw_handle, ir in raw_id_to_ir.items():
            built_mtl = self.build(ir)
            built_by_raw_handle[raw_handle] = built_mtl
            if log_fn is not None:
                if not logged_target_props:
                    logged_target_props = True
                    log_fn(
                        f"  Target material class '{self.bridge.class_name(built_mtl)}' props: "
                        f"{self.bridge.get_prop_names(built_mtl)}"
                    )
                wired: List[str] = []
                if ir.processed_maps.base_color_path:
                    wired.append(f"Albedo={os.path.basename(ir.processed_maps.base_color_path)}")
                if ir.processed_maps.roughness_path:
                    wired.append(f"Rough={os.path.basename(ir.processed_maps.roughness_path)}")
                if ir.processed_maps.metalness_path:
                    wired.append(f"Metal={os.path.basename(ir.processed_maps.metalness_path)}")
                if ir.processed_maps.normal_path:
                    wired.append(f"Normal={os.path.basename(ir.processed_maps.normal_path)}")
                if ir.processed_maps.opacity_path:
                    wired.append(f"Opacity={os.path.basename(ir.processed_maps.opacity_path)}")
                if ir.processed_maps.emissive_path:
                    wired.append(f"Emissive={os.path.basename(ir.processed_maps.emissive_path)}")
                log_fn(
                    f"  Built {self.bridge.class_name(built_mtl)} '{ir.sanitized_name}' "
                    f"(handle={raw_handle}, maps={wired or ['scalar-only']})"
                )

        def _remap(mat: Any) -> Any:
            if mat is None:
                return None
            handle = self.bridge.anim_handle(mat)
            cls_low = self.bridge.class_name(mat).lower()
            if cls_low in ("multimaterial", "multi_sub_object"):
                if handle in rebuilt_multis:
                    return rebuilt_multis[handle]
                sub_list = list(self.bridge.get_prop(mat, "materialList", []) or [])
                mat_ids = list(self.bridge.get_prop(mat, "materialIDList", []) or [])
                new_multi = self.bridge.rt.Multimaterial(numsubs=len(sub_list))
                self.bridge.set_prop(new_multi, "name", str(self.bridge.get_prop(mat, "name", "MultiSub")))
                new_subs = [_remap(sub) for sub in sub_list]
                # Assign element-by-element for 3ds Max pymxs ArrayParameter compatibility
                for idx, sub_mtl in enumerate(new_subs):
                    try:
                        new_multi.materialList[idx] = sub_mtl
                    except Exception:
                        pass
                if mat_ids and len(mat_ids) == len(new_subs):
                    for idx, mid in enumerate(mat_ids):
                        try:
                            new_multi.materialIDList[idx] = int(mid)
                        except Exception:
                            pass
                rebuilt_multis[handle] = new_multi
                return new_multi
            return built_by_raw_handle.get(handle, mat)

        nodes_reassigned = 0
        for node in self.bridge.get_scene_nodes(selected_only=selected_only):
            old_mat = self.bridge.get_prop(node, "material")
            if old_mat is not None:
                old_handle = self.bridge.anim_handle(old_mat)
                new_mat = _remap(old_mat)
                if new_mat is not None and self.bridge.anim_handle(new_mat) != old_handle:
                    self.bridge.set_prop(node, "material", new_mat)
                    nodes_reassigned += 1

        self.last_stats = {
            "materials_built": len(built_by_raw_handle),
            "multis_rebuilt": len(rebuilt_multis),
            "nodes_reassigned": nodes_reassigned,
        }
        if log_fn is not None:
            log_fn(
                f"Reassignment summary: built={len(built_by_raw_handle)}, "
                f"multis_rebuilt={len(rebuilt_multis)}, nodes_reassigned={nodes_reassigned}"
            )
            if built_by_raw_handle and nodes_reassigned == 0:
                log_fn("WARNING: 0 scene nodes were reassigned! Check material handle matching.")

        return built_by_raw_handle

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _make_bitmap(
        self,
        file_path: str,
        source_channel: Optional[MapChannel],
        *,
        is_data: bool,
    ) -> Any:
        rt = self.bridge.rt
        b = self.bridge
        abs_path = os.path.abspath(file_path)
        bmp = rt.Bitmaptexture(filename=abs_path)
        if source_channel is not None:
            self._apply_uv_transform(bmp, source_channel.uv)
        if is_data:
            b.set_prop(bmp, "gamma", 1.0)
        return bmp

    def _apply_uv_transform(self, bmp: Any, uv: UVTransform) -> None:
        b = self.bridge
        coords = b.get_prop(bmp, "coords")
        if coords is None:
            return
        b.set_prop(coords, "mapChannel", int(uv.map_channel))
        b.set_prop(coords, "U_Tiling", float(uv.u_tiling))
        b.set_prop(coords, "V_Tiling", float(uv.v_tiling))
        b.set_prop(coords, "U_Offset", float(uv.u_offset))
        b.set_prop(coords, "V_Offset", float(uv.v_offset))
        b.set_prop(coords, "W_Angle", float(uv.w_angle_deg))
        if uv.real_world_scale:
            b.set_prop(coords, "realWorldScale", True)
            b.set_prop(coords, "realWorldWidth", float(uv.real_world_width))
            b.set_prop(coords, "realWorldHeight", float(uv.real_world_height))

    def _max_color(self, rgb: ColorRGB) -> Any:
        return self.bridge.rt.Color(
            int(round(max(0.0, min(1.0, rgb[0])) * 255.0)),
            int(round(max(0.0, min(1.0, rgb[1])) * 255.0)),
            int(round(max(0.0, min(1.0, rgb[2])) * 255.0)),
        )
