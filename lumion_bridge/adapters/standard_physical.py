"""Pass-through adapter for native 3ds Max PhysicalMaterial, Standardmaterial, and glTFMaterial."""

from __future__ import annotations

from typing import Any

from ..ir import CanonicalPBRMaterial, SourceRenderer
from .base import BaseMaterialAdapter, gloss_to_roughness, ior_to_lumion_reflectivity


class NativeMaxAdapter(BaseMaterialAdapter):
    """Parses Autodesk PhysicalMaterial, Legacy Standardmaterial, and glTFMaterial."""

    supported_classes = (
        "PhysicalMaterial",
        "Standardmaterial",
        "Standard",
        "glTFMaterial",
        "PBRMetalRough",
    )

    def parse(self, mat: Any, registry: Any) -> CanonicalPBRMaterial:
        cls_name = self.bridge.class_name(mat)
        cls_low = cls_name.lower()

        if cls_low == "physicalmaterial":
            return self._parse_physical(mat, cls_name)
        if cls_low in ("gltfmaterial", "pbrmetalrough"):
            return self._parse_gltf_or_pbr(mat, cls_name)
        return self._parse_standard(mat, cls_name)

    def _parse_physical(self, mat: Any, cls_name: str) -> CanonicalPBRMaterial:
        b = self.bridge
        ir = CanonicalPBRMaterial(
            name=str(b.get_prop(mat, "name", "PhysicalMtl")),
            source_renderer=SourceRenderer.PHYSICAL,
            source_class_name=cls_name,
            raw_material=mat,
        )
        base_col = b.to_color_rgb(b.get_prop(mat, "base_color"), (0.5, 0.5, 0.5))
        base_w = b.to_float(b.get_prop(mat, "base_weight", 1.0), 1.0)
        ir.base_color = b.scale_color(base_col, base_w)

        if b.to_bool(b.get_prop(mat, "base_color_map_on", True)):
            t = b.get_prop(mat, "base_color_map")
            if t is not None:
                ir.base_color_map = self.tex.extract(t, expect_srgb=True, material=ir)

        ir.metalness = max(0.0, min(1.0, b.to_float(b.get_prop(mat, "metalness", 0.0), 0.0)))
        if b.to_bool(b.get_prop(mat, "metalness_map_on", True)):
            t = b.get_prop(mat, "metalness_map")
            if t is not None:
                ir.metalness_map = self.tex.extract(t, expect_srgb=False, material=ir)

        inv_rough = b.to_bool(b.get_prop(mat, "inv_roughness", False), False)
        raw_r = b.to_float(b.get_prop(mat, "roughness", 0.5), 0.5)
        ir.roughness = gloss_to_roughness(raw_r) if inv_rough else max(0.0, min(1.0, raw_r))
        ir.roughness_source_was_gloss = inv_rough
        if b.to_bool(b.get_prop(mat, "roughness_map_on", True)):
            t = b.get_prop(mat, "roughness_map")
            if t is not None:
                ir.roughness_map = self.tex.extract(t, expect_srgb=False, material=ir)

        ir.ior = b.to_float(b.get_prop(mat, "trans_ior", 1.52), 1.52)
        ir.reflectivity = ior_to_lumion_reflectivity(ir.ior)

        if b.to_bool(b.get_prop(mat, "bump_map_on", True)):
            t = b.get_prop(mat, "bump_map")
            if t is not None:
                ex = self.tex.extract(t, expect_srgb=False, material=ir)
                if ex is not None:
                    ir.bump_strength = b.to_float(b.get_prop(mat, "bump_map_amt", 0.3), 0.3) / 0.3
                    if ex.normal_flags.is_normal_map:
                        ir.normal_map = ex
                    else:
                        ir.bump_map = ex

        if b.to_bool(b.get_prop(mat, "cutout_map_on", True)):
            t = b.get_prop(mat, "cutout_map")
            if t is not None:
                ir.opacity_map = self.tex.extract(t, expect_srgb=False, material=ir)

        trans = b.to_float(b.get_prop(mat, "transparency", 0.0), 0.0)
        if trans >= 0.35:
            ir.is_glass = True
            ir.refraction_amount = trans
            ir.opacity = max(0.08, 1.0 - trans * 0.85)

        ir.clearcoat_amount = b.to_float(b.get_prop(mat, "coating", 0.0), 0.0)
        ir.clearcoat_roughness = b.to_float(b.get_prop(mat, "coat_roughness", 0.05), 0.05)

        em = b.to_float(b.get_prop(mat, "emission", 0.0), 0.0)
        if em > 1e-4:
            ir.emissive_intensity = em
            ir.emissive_color = b.to_color_rgb(b.get_prop(mat, "emit_color"), (1.0, 1.0, 1.0))
            t = b.get_prop(mat, "emit_color_map")
            if t is not None:
                ir.emissive_map = self.tex.extract(t, expect_srgb=True, material=ir)

        return ir

    def _parse_gltf_or_pbr(self, mat: Any, cls_name: str) -> CanonicalPBRMaterial:
        b = self.bridge
        ir = CanonicalPBRMaterial(
            name=str(b.get_prop(mat, "name", cls_name)),
            source_renderer=SourceRenderer.GLTF,
            source_class_name=cls_name,
            raw_material=mat,
        )
        ir.base_color = b.to_color_rgb(b.get_prop(mat, ("baseColor", "base_color")), (0.7, 0.7, 0.7))
        t = b.get_prop(mat, ("baseColorMap", "base_color_map"))
        if t is not None:
            ir.base_color_map = self.tex.extract(t, expect_srgb=True, material=ir)
        ir.roughness = b.to_float(b.get_prop(mat, "roughness", 0.5), 0.5)
        rt = b.get_prop(mat, ("roughnessMap", "roughness_map"))
        if rt is not None:
            ir.roughness_map = self.tex.extract(rt, expect_srgb=False, material=ir)
        ir.metalness = b.to_float(b.get_prop(mat, ("metalness", "metallic"), 0.0), 0.0)
        mt = b.get_prop(mat, ("metalnessMap", "metalness_map"))
        if mt is not None:
            ir.metalness_map = self.tex.extract(mt, expect_srgb=False, material=ir)
        nt = b.get_prop(mat, ("normalMap", "norm_map"))
        if nt is not None:
            ex = self.tex.extract(nt, expect_srgb=False, material=ir)
            if ex is not None:
                ex.normal_flags.is_normal_map = True
                ir.normal_map = ex
        return ir

    def _parse_standard(self, mat: Any, cls_name: str) -> CanonicalPBRMaterial:
        b = self.bridge
        ir = CanonicalPBRMaterial(
            name=str(b.get_prop(mat, "name", "StandardMtl")),
            source_renderer=SourceRenderer.STANDARD,
            source_class_name=cls_name,
            raw_material=mat,
        )
        ir.base_color = b.to_color_rgb(b.get_prop(mat, "diffuse"), (0.6, 0.6, 0.6))
        if b.to_bool(b.get_prop(mat, "diffuseMapEnable", True)):
            t = b.get_prop(mat, "diffuseMap")
            if t is not None:
                ir.base_color_map = self.tex.extract(t, expect_srgb=True, material=ir)

        gloss = b.to_float(b.get_prop(mat, "glossiness", 25.0), 25.0) / 100.0
        ir.roughness = gloss_to_roughness(gloss)
        ir.roughness_source_was_gloss = True
        if b.to_bool(b.get_prop(mat, "glossinessMapEnable", True)):
            t = b.get_prop(mat, "glossinessMap")
            if t is not None:
                ir.roughness_map = self.tex.extract(t, expect_srgb=False, material=ir)

        if b.to_bool(b.get_prop(mat, "bumpMapEnable", True)):
            t = b.get_prop(mat, "bumpMap")
            if t is not None:
                ex = self.tex.extract(t, expect_srgb=False, material=ir)
                if ex is not None:
                    ir.bump_strength = b.to_float(b.get_prop(mat, "bumpMapAmount", 30.0), 30.0) / 30.0
                    if ex.normal_flags.is_normal_map:
                        ir.normal_map = ex
                    else:
                        ir.bump_map = ex

        ir.opacity = max(0.0, min(1.0, b.to_float(b.get_prop(mat, "opacity", 100.0), 100.0) / 100.0))
        if b.to_bool(b.get_prop(mat, "opacityMapEnable", True)):
            t = b.get_prop(mat, "opacityMap")
            if t is not None:
                ir.opacity_map = self.tex.extract(t, expect_srgb=False, material=ir)

        ir.double_sided = b.to_bool(b.get_prop(mat, "twoSided", False), False)
        return ir
