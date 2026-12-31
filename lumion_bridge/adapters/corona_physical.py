"""Adapter for CoronaPhysicalMtl, CoronaLightMtl, and CoronaLayeredMtl."""

from __future__ import annotations

from typing import Any

from ..ir import (
    CanonicalPBRMaterial,
    DiagnosticSeverity,
    SourceRenderer,
)
from .base import BaseMaterialAdapter, gloss_to_roughness, ior_to_lumion_reflectivity


class CoronaPhysicalAdapter(BaseMaterialAdapter):
    """Parses Chaos Corona 7+ Physical Material, Light Material, and Layered Material."""

    supported_classes = (
        "CoronaPhysicalMtl",
        "CoronaLightMtl",
        "CoronaLayeredMtl",
    )

    def parse(self, mat: Any, registry: Any) -> CanonicalPBRMaterial:
        cls_name = self.bridge.class_name(mat)
        cls_low = cls_name.lower()

        if cls_low == "coronalightmtl":
            return self._parse_light_mtl(mat, cls_name)
        if cls_low == "coronalayeredmtl":
            return self._parse_layered_mtl(mat, cls_name, registry)
        return self._parse_physical_mtl(mat, cls_name)

    def _parse_physical_mtl(self, mat: Any, cls_name: str) -> CanonicalPBRMaterial:
        b = self.bridge
        name = str(b.get_prop(mat, "name", "CoronaPhysical"))
        ir = CanonicalPBRMaterial(
            name=name,
            source_renderer=SourceRenderer.CORONA_PHYSICAL,
            source_class_name=cls_name,
            raw_material=mat,
        )

        # 1. Base Color (Albedo) + Base Level multiplier
        base_col = b.to_color_rgb(b.get_prop(mat, ("baseColor", "colorDiffuse")), (0.7, 0.7, 0.7))
        base_lvl = b.to_float(b.get_prop(mat, ("baseLevel", "levelDiffuse"), 1.0), 1.0)
        ir.base_color = b.scale_color(base_col, base_lvl)

        if b.to_bool(b.get_prop(mat, ("baseTexmapOn", "texmapOnBase"), True)):
            base_tex = b.get_prop(mat, ("baseTexmap", "texmapBase"))
            if base_tex is not None:
                mix_amt = b.to_float(b.get_prop(mat, ("baseTexmapAmount", "texmapBaseAmount"), 100.0), 100.0) / 100.0
                ir.base_color_map = self.tex.extract(
                    base_tex, mix_amount=mix_amt, expect_srgb=True, material=ir
                )
                # Preserve baseLevel scalar attenuation on bitmap
                if ir.base_color_map is not None and abs(base_lvl - 1.0) > 1e-4:
                    ir.base_color_map.adjustments.gain *= base_lvl

        # 2. Metalness Mode (0 = Non-metal, 1 = Metal) + optional Metalness map
        metal_mode = int(b.to_float(b.get_prop(mat, ("metalnessMode", "metalness"), 0), 0))
        ir.metalness = 1.0 if metal_mode == 1 else 0.0
        if b.to_bool(b.get_prop(mat, ("metalnessTexmapOn", "texmapOnMetalness"), True)):
            metal_tex = b.get_prop(mat, ("metalnessTexmap", "texmapMetalness"))
            if metal_tex is not None:
                ir.metalness_map = self.tex.extract(
                    metal_tex, mix_amount=1.0, expect_srgb=False, material=ir
                )
                ir.metalness = 1.0  # Map controls 0..1 distribution

        # 3. Roughness vs Glossiness Mode (0 = Roughness, 1 = Glossiness)
        rough_mode = int(b.to_float(b.get_prop(mat, "roughnessMode", 0), 0))
        raw_rough_val = b.to_float(b.get_prop(mat, ("baseRoughness", "roughness"), 0.5), 0.5)
        if rough_mode == 1:
            ir.roughness = gloss_to_roughness(raw_rough_val)
            ir.roughness_source_was_gloss = True
        else:
            ir.roughness = max(0.0, min(1.0, raw_rough_val))
            ir.roughness_source_was_gloss = False

        if b.to_bool(b.get_prop(mat, ("baseRoughnessTexmapOn", "texmapOnBaseRoughness"), True)):
            r_tex = b.get_prop(mat, ("baseRoughnessTexmap", "texmapBaseRoughness"))
            if r_tex is not None:
                mix_amt = b.to_float(b.get_prop(mat, ("baseRoughnessTexmapAmount", "texmapBaseRoughnessAmount"), 100.0), 100.0) / 100.0
                ir.roughness_map = self.tex.extract(
                    r_tex, mix_amount=mix_amt, expect_srgb=False, material=ir
                )

        # 4. Dielectric IOR -> Lumion Reflectivity
        ir.ior = b.to_float(b.get_prop(mat, ("baseIor", "ior"), 1.52), 1.52)
        ir.reflectivity = ior_to_lumion_reflectivity(ir.ior)

        # 5. Bump / Normal & Displacement
        if b.to_bool(b.get_prop(mat, ("baseBumpTexmapOn", "texmapOnBaseBump"), True)):
            bump_tex = b.get_prop(mat, ("baseBumpTexmap", "texmapBaseBump"))
            bump_amt = b.to_float(b.get_prop(mat, ("baseBumpMapAmount", "texmapBaseBumpAmount"), 1.0), 1.0)
            if bump_tex is not None:
                extracted = self.tex.extract(bump_tex, mix_amount=1.0, expect_srgb=False, material=ir)
                if extracted is not None:
                    ir.bump_strength = bump_amt
                    if extracted.normal_flags.is_normal_map:
                        ir.normal_map = extracted
                    else:
                        ir.bump_map = extracted

        if b.to_bool(b.get_prop(mat, ("displacementTexmapOn", "texmapOnDisplacement"), True)):
            disp_tex = b.get_prop(mat, ("displacementTexmap", "texmapDisplacement"))
            if disp_tex is not None:
                ir.displacement_map = self.tex.extract(disp_tex, expect_srgb=False, material=ir)
                disp_max = b.to_float(b.get_prop(mat, "displacementMaximum", 1.0), 1.0)
                disp_min = b.to_float(b.get_prop(mat, "displacementMinimum", 0.0), 0.0)
                ir.displacement_amount = max(0.0, disp_max - disp_min)

        # 6. Refraction & Architectural Glass
        refract_amt = b.to_float(b.get_prop(mat, ("refractAmount", "levelRefract"), 0.0), 0.0)
        ir.refraction_amount = max(0.0, min(1.0, refract_amt))
        ir.is_thin_walled = b.to_bool(b.get_prop(mat, ("refractThinMode", "thinModeOn"), False))
        if ir.refraction_amount >= 0.35:
            ir.is_glass = True
            ir.refraction_color = ir.base_color
            ir.refraction_roughness = ir.roughness
            # Translate glass transmission into visible transparency for initial Lumion import
            ir.opacity = max(0.08, 1.0 - ir.refraction_amount * 0.85)
            ir.add_diagnostic(
                DiagnosticSeverity.INFO,
                "GLASS_MATERIAL",
                f"Refractive glass detected (amount={ir.refraction_amount:.2f}, IOR={ir.ior:.2f}).",
                suggestion="Prefixed for quick assignment to Lumion's native Ray-Traced Glass shader if desired.",
            )

        # 7. Opacity / Cutout
        op_col = b.to_color_rgb(b.get_prop(mat, ("opacityColor", "colorOpacity")), (1.0, 1.0, 1.0))
        op_lvl = b.to_float(b.get_prop(mat, ("opacityLevel", "levelOpacity"), 1.0), 1.0)
        eff_op = b.luminance(op_col) * op_lvl
        if not ir.is_glass:
            ir.opacity = max(0.0, min(1.0, eff_op))
        ir.is_alpha_cutout = b.to_bool(b.get_prop(mat, ("opacityClip", "alphaModeClip"), False))
        if b.to_bool(b.get_prop(mat, ("opacityTexmapOn", "texmapOnOpacity"), True)):
            op_tex = b.get_prop(mat, ("opacityTexmap", "texmapOpacity"))
            if op_tex is not None:
                ir.opacity_map = self.tex.extract(op_tex, expect_srgb=False, material=ir)

        # 8. Clearcoat, Sheen, SSS, Self-Illumination
        ir.clearcoat_amount = b.to_float(b.get_prop(mat, "clearcoatAmount", 0.0), 0.0)
        cc_r = b.to_float(b.get_prop(mat, "clearcoatRoughness", 0.05), 0.05)
        ir.clearcoat_roughness = gloss_to_roughness(cc_r) if rough_mode == 1 else cc_r

        ir.sheen_amount = b.to_float(b.get_prop(mat, "sheenAmount", 0.0), 0.0)
        ir.sheen_color = b.to_color_rgb(b.get_prop(mat, "sheenColor"), (1.0, 1.0, 1.0))

        ir.subsurface_amount = b.to_float(b.get_prop(mat, ("sssAmount", "volumetricScatteringAmount"), 0.0), 0.0)
        ir.subsurface_color = b.to_color_rgb(b.get_prop(mat, ("sssScatterColor", "attenuationColor")), (1.0, 1.0, 1.0))

        em_lvl = b.to_float(b.get_prop(mat, ("selfIllumLevel", "levelSelfIllum"), 0.0), 0.0)
        if em_lvl > 1e-4:
            ir.emissive_intensity = em_lvl
            ir.emissive_color = b.to_color_rgb(b.get_prop(mat, ("selfIllumColor", "colorSelfIllum")), (1.0, 1.0, 1.0))
            if b.to_bool(b.get_prop(mat, ("selfIllumTexmapOn", "texmapOnSelfIllum"), True)):
                em_tex = b.get_prop(mat, ("selfIllumTexmap", "texmapSelfIllum"))
                if em_tex is not None:
                    ir.emissive_map = self.tex.extract(em_tex, expect_srgb=True, material=ir)

        return ir

    def _parse_light_mtl(self, mat: Any, cls_name: str) -> CanonicalPBRMaterial:
        b = self.bridge
        name = str(b.get_prop(mat, "name", "CoronaLight"))
        col = b.to_color_rgb(b.get_prop(mat, "color"), (1.0, 1.0, 1.0))
        intensity = b.to_float(b.get_prop(mat, "intensity", 1.0), 1.0)
        ir = CanonicalPBRMaterial(
            name=name,
            source_renderer=SourceRenderer.CORONA_LIGHT,
            source_class_name=cls_name,
            base_color=col,
            roughness=0.9,
            emissive_color=col,
            emissive_intensity=max(0.1, intensity),
            raw_material=mat,
        )
        tex = b.get_prop(mat, "texmap")
        if tex is not None and b.to_bool(b.get_prop(mat, "texmapOn", True)):
            ir.emissive_map = self.tex.extract(tex, expect_srgb=True, material=ir)
            ir.base_color_map = ir.emissive_map
        op_tex = b.get_prop(mat, "opacityTexmap")
        if op_tex is not None and b.to_bool(b.get_prop(mat, "opacityTexmapOn", True)):
            ir.opacity_map = self.tex.extract(op_tex, expect_srgb=False, material=ir)
        return ir

    def _parse_layered_mtl(self, mat: Any, cls_name: str, registry: Any) -> CanonicalPBRMaterial:
        b = self.bridge
        name = str(b.get_prop(mat, "name", "CoronaLayered"))
        base_mtl = b.get_prop(mat, "baseMtl")
        if base_mtl is not None:
            ir = registry.parse_material(base_mtl)
            ir.name = name
            ir.raw_material = mat
        else:
            ir = CanonicalPBRMaterial(
                name=name,
                source_renderer=SourceRenderer.CORONA_PHYSICAL,
                source_class_name=cls_name,
                raw_material=mat,
            )

        # Inspect coat layers: if an active glossy coat exists (e.g. wet/varnish coat), map to PBR Clearcoat
        layers = b.get_prop(mat, "layers", []) or []
        amounts = b.get_prop(mat, "amounts", []) or []
        mapped_coat = False
        for idx, layer_mtl in enumerate(layers):
            if layer_mtl is None:
                continue
            amt = b.to_float(amounts[idx], 1.0) if idx < len(amounts) else 1.0
            if amt <= 0.01:
                continue
            coat_ir = registry.parse_material(layer_mtl)
            if coat_ir.roughness <= 0.25:
                ir.clearcoat_amount = max(ir.clearcoat_amount, min(1.0, amt))
                ir.clearcoat_roughness = min(ir.clearcoat_roughness, coat_ir.roughness)
                mapped_coat = True
                break

        if mapped_coat:
            ir.add_diagnostic(
                DiagnosticSeverity.INFO,
                "LAYERED_COAT_MAPPED",
                f"CoronaLayeredMtl base + glossy coat mapped to PBR Clearcoat ({ir.clearcoat_amount:.2f}).",
            )
        else:
            ir.add_diagnostic(
                DiagnosticSeverity.WARNING,
                "LAYERED_MATERIAL_FLATTENED",
                "CoronaLayeredMtl flattened using its base material. Additional diffuse layers are approximated.",
                suggestion="Check layered surfaces in Lumion or bake layered materials to textures for hero objects.",
            )
        return ir
