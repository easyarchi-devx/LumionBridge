"""Adapter for FStorm Render materials (FStorm, FStorm PBR, FStormMixMat, FStormLightMat)."""

from __future__ import annotations

from typing import Any

from ..ir import (
    CanonicalPBRMaterial,
    DiagnosticSeverity,
    SourceRenderer,
)
from .base import (
    BaseMaterialAdapter,
    gloss_to_roughness,
    infer_metal_from_spec_gloss,
    ior_to_lumion_reflectivity,
)


class FStormAdapter(BaseMaterialAdapter):
    """Parses FStorm classic materials, newer FStorm PBR materials, MixMat, and LightMat."""

    supported_classes = (
        "FStorm",
        "FStormMaterial",
        "FStormPBR",
        "FStormPBRMaterial",
        "FStormMixMat",
        "FStormMixMaterial",
        "FStormLightMat",
        "FStormLightMaterial",
        "FStormEmissionMaterial",
    )

    def parse(self, mat: Any, registry: Any) -> CanonicalPBRMaterial:
        cls_name = self.bridge.class_name(mat)
        cls_low = cls_name.lower()

        if "light" in cls_low or "emission" in cls_low:
            return self._parse_light_mtl(mat, cls_name)
        if "mix" in cls_low:
            return self._parse_mix_mtl(mat, cls_name, registry)
        if "pbr" in cls_low or self.bridge.has_prop(mat, "metalness") or self.bridge.has_prop(mat, "metalness_tex"):
            return self._parse_pbr_mtl(mat, cls_name)
        return self._parse_classic_mtl(mat, cls_name)

    def _parse_classic_mtl(self, mat: Any, cls_name: str) -> CanonicalPBRMaterial:
        b = self.bridge
        name = str(b.get_prop(mat, "name", "FStormMtl"))
        ir = CanonicalPBRMaterial(
            name=name,
            source_renderer=SourceRenderer.FSTORM,
            source_class_name=cls_name,
            raw_material=mat,
        )

        # 1. Diffuse & Reflection
        diff_col = b.to_color_rgb(b.get_prop(mat, ("diffuse_color", "diffuse")), (0.6, 0.6, 0.6))
        refl_col = b.to_color_rgb(b.get_prop(mat, ("refl_color", "reflection_color", "reflection")), (0.0, 0.0, 0.0))
        refl_lum = b.luminance(refl_col)
        ior = b.to_float(b.get_prop(mat, ("ior", "refl_ior", "fresnel_ior"), 1.52), 1.52)

        # Extract Diffuse & Reflection maps (versioned property names across FStorm releases)
        diff_tex = b.get_prop(mat, ("diffuse_tex", "texmap_diffuse", "diffuse_map"))
        diff_map = self.tex.extract(diff_tex, expect_srgb=True, material=ir) if diff_tex is not None else None

        refl_tex = b.get_prop(mat, ("refl_tex", "reflection_tex", "texmap_reflection"))
        refl_map = self.tex.extract(refl_tex, expect_srgb=True, material=ir) if refl_tex is not None else None
        ir.legacy_reflection_map = refl_map

        # Infer metalness from Fresnel IOR + Diffuse/Reflection colors
        fresnel_on = b.to_bool(b.get_prop(mat, ("refl_fresnel", "fresnel", "use_fresnel"), True), True)
        metalness, base_rgb, inferred_metal = infer_metal_from_spec_gloss(
            diffuse_rgb=diff_col,
            reflect_rgb=refl_col,
            reflect_level=1.0,
            fresnel_enabled=fresnel_on,
            fresnel_ior=ior,
        )
        ir.metalness = metalness
        ir.base_color = base_rgb
        ir.inferred_metal_from_ior = inferred_metal
        ir.ior = ior
        ir.reflectivity = ior_to_lumion_reflectivity(ior) * max(0.2, refl_lum) if refl_lum > 0.01 else 0.1

        if inferred_metal:
            ir.base_color_map = refl_map if refl_map is not None else diff_map
            ir.add_diagnostic(
                DiagnosticSeverity.INFO,
                "FSTORM_METAL_INFERRED",
                f"Converted classic FStorm metal (IOR={ior:.1f}) -> PBR Metalness={metalness:.2f}.",
            )
        else:
            ir.base_color_map = diff_map

        # 2. Glossy vs Roughness toggle (reflection_roughness inverts glossy into roughness!)
        refl_is_roughness = b.to_bool(
            b.get_prop(mat, ("refl_roughness", "reflection_roughness", "roughness_mode"), False),
            False,
        )
        raw_glossy = b.to_float(b.get_prop(mat, ("refl_glossy", "reflection_glossy", "glossy"), 0.7), 0.7)
        if refl_is_roughness:
            ir.roughness = max(0.0, min(1.0, raw_glossy))
            ir.roughness_source_was_gloss = False
        else:
            ir.roughness = gloss_to_roughness(raw_glossy)
            ir.roughness_source_was_gloss = True

        gloss_tex = b.get_prop(mat, ("refl_glossy_tex", "reflection_glossy_tex", "glossy_tex", "roughness_tex"))
        if gloss_tex is not None:
            ir.roughness_map = self.tex.extract(gloss_tex, expect_srgb=False, material=ir)

        # 3. Bump / Normal
        bump_tex = b.get_prop(mat, ("bump_tex", "texmap_bump", "normal_tex", "bump_map"))
        bump_power = b.to_float(b.get_prop(mat, ("bump_power", "bump_amount", "bump_mult"), 1.0), 1.0)
        if bump_tex is not None:
            extracted = self.tex.extract(bump_tex, expect_srgb=False, material=ir)
            if extracted is not None:
                ir.bump_strength = bump_power
                if extracted.normal_flags.is_normal_map:
                    ir.normal_map = extracted
                else:
                    ir.bump_map = extracted

        # 4. Refraction & Glass
        refr_col = b.to_color_rgb(b.get_prop(mat, ("refr_color", "refraction_color", "refraction")), (0.0, 0.0, 0.0))
        refr_lum = b.luminance(refr_col)
        ir.refraction_amount = refr_lum
        ir.double_sided = b.to_bool(b.get_prop(mat, ("double_sided", "doublesided"), False), False)
        if refr_lum >= 0.35:
            ir.is_glass = True
            ir.refraction_color = refr_col
            refr_is_rough = b.to_bool(b.get_prop(mat, ("refr_roughness", "refraction_roughness"), False), False)
            refr_g = b.to_float(b.get_prop(mat, ("refr_glossy", "refraction_glossy"), 1.0), 1.0)
            ir.refraction_roughness = refr_g if refr_is_rough else gloss_to_roughness(refr_g)
            ir.opacity = max(0.08, 1.0 - refr_lum * 0.85)
            ir.double_sided = False  # FStorm manual: double sided must be off for refraction
            ir.add_diagnostic(
                DiagnosticSeverity.INFO,
                "GLASS_MATERIAL",
                f"FStorm refractive glass detected (refraction={refr_lum:.2f}, IOR={ior:.2f}).",
            )

        # 5. Opacity (FStorm opacity: 1.0 = opaque, 0.0 = invisible)
        op_val = b.to_float(b.get_prop(mat, "opacity", 1.0), 1.0)
        if not ir.is_glass:
            ir.opacity = max(0.0, min(1.0, op_val))
        op_tex = b.get_prop(mat, ("opacity_tex", "texmap_opacity", "opacity_map"))
        if op_tex is not None:
            ir.opacity_map = self.tex.extract(op_tex, expect_srgb=False, material=ir)

        # 6. Translucency / SSS
        trans_col = b.to_color_rgb(b.get_prop(mat, ("translucency_color", "translucency")), (0.0, 0.0, 0.0))
        if b.luminance(trans_col) > 0.01:
            ir.subsurface_amount = b.luminance(trans_col)
            ir.subsurface_color = trans_col

        # 7. Emission
        em_power = b.to_float(b.get_prop(mat, ("emission_power", "light_power", "self_illum"), 0.0), 0.0)
        if em_power > 1e-4:
            ir.emissive_intensity = em_power
            ir.emissive_color = b.to_color_rgb(b.get_prop(mat, ("emission_color", "light_color")), (1.0, 1.0, 1.0))
            em_tex = b.get_prop(mat, ("emission_tex", "light_tex"))
            if em_tex is not None:
                ir.emissive_map = self.tex.extract(em_tex, expect_srgb=True, material=ir)

        return ir

    def _parse_pbr_mtl(self, mat: Any, cls_name: str) -> CanonicalPBRMaterial:
        """Parse FStorm's newer native PBR-compatible material (metalness, roughness, sheen)."""
        b = self.bridge
        name = str(b.get_prop(mat, "name", "FStormPBR"))
        ir = CanonicalPBRMaterial(
            name=name,
            source_renderer=SourceRenderer.FSTORM_PBR,
            source_class_name=cls_name,
            raw_material=mat,
        )

        ir.base_color = b.to_color_rgb(b.get_prop(mat, ("base_color", "albedo_color", "diffuse_color")), (0.7, 0.7, 0.7))
        base_tex = b.get_prop(mat, ("base_tex", "albedo_tex", "diffuse_tex"))
        if base_tex is not None:
            ir.base_color_map = self.tex.extract(base_tex, expect_srgb=True, material=ir)

        ir.metalness = max(0.0, min(1.0, b.to_float(b.get_prop(mat, "metalness", 0.0), 0.0)))
        metal_tex = b.get_prop(mat, ("metalness_tex", "metallic_tex"))
        if metal_tex is not None:
            ir.metalness_map = self.tex.extract(metal_tex, expect_srgb=False, material=ir)
            ir.metalness = 1.0

        ir.roughness = max(0.0, min(1.0, b.to_float(b.get_prop(mat, "roughness", 0.5), 0.5)))
        ir.roughness_source_was_gloss = False
        r_tex = b.get_prop(mat, ("roughness_tex", "refl_glossy_tex"))
        if r_tex is not None:
            ir.roughness_map = self.tex.extract(r_tex, expect_srgb=False, material=ir)

        ir.ior = b.to_float(b.get_prop(mat, "ior", 1.52), 1.52)
        ir.reflectivity = ior_to_lumion_reflectivity(ir.ior)

        bump_tex = b.get_prop(mat, ("bump_tex", "normal_tex"))
        if bump_tex is not None:
            extracted = self.tex.extract(bump_tex, expect_srgb=False, material=ir)
            if extracted is not None:
                ir.bump_strength = b.to_float(b.get_prop(mat, "bump_power", 1.0), 1.0)
                if extracted.normal_flags.is_normal_map:
                    ir.normal_map = extracted
                else:
                    ir.bump_map = extracted

        op_tex = b.get_prop(mat, "opacity_tex")
        ir.opacity = max(0.0, min(1.0, b.to_float(b.get_prop(mat, "opacity", 1.0), 1.0)))
        if op_tex is not None:
            ir.opacity_map = self.tex.extract(op_tex, expect_srgb=False, material=ir)

        ir.sheen_amount = b.to_float(b.get_prop(mat, ("sheen", "sheen_amount"), 0.0), 0.0)
        ir.sheen_color = b.to_color_rgb(b.get_prop(mat, "sheen_color"), (1.0, 1.0, 1.0))

        em_power = b.to_float(b.get_prop(mat, "emission_power", 0.0), 0.0)
        if em_power > 1e-4:
            ir.emissive_intensity = em_power
            ir.emissive_color = b.to_color_rgb(b.get_prop(mat, "emission_color"), (1.0, 1.0, 1.0))
            em_tex = b.get_prop(mat, "emission_tex")
            if em_tex is not None:
                ir.emissive_map = self.tex.extract(em_tex, expect_srgb=True, material=ir)

        return ir

    def _parse_mix_mtl(self, mat: Any, cls_name: str, registry: Any) -> CanonicalPBRMaterial:
        """Parse FStormMixMat (frequently used for Clearcoat or blended materials)."""
        b = self.bridge
        name = str(b.get_prop(mat, "name", "FStormMix"))
        mat1 = b.get_prop(mat, ("material1", "mtl1", "base_mtl"))
        mat2 = b.get_prop(mat, ("material2", "mtl2", "coat_mtl"))
        mix_val = b.to_float(b.get_prop(mat, ("mix", "mix_amount", "amount"), 0.0), 0.0)

        base_ir = registry.parse_material(mat1) if mat1 is not None else CanonicalPBRMaterial(
            name=name, source_renderer=SourceRenderer.FSTORM, source_class_name=cls_name
        )
        base_ir.name = name

        # Detect common FStorm Clearcoat pattern: glossy dielectric mat2 layered over mat1
        if mat2 is not None:
            coat_ir = registry.parse_material(mat2)
            if coat_ir.roughness <= 0.15 and coat_ir.metalness < 0.2:
                base_ir.clearcoat_amount = max(base_ir.clearcoat_amount, max(0.3, mix_val))
                base_ir.clearcoat_roughness = coat_ir.roughness
                base_ir.add_diagnostic(
                    DiagnosticSeverity.INFO,
                    "FSTORM_MIX_CLEARCOAT",
                    "Detected FStormMixMat clearcoat layer and mapped to PBR Clearcoat.",
                )
            else:
                base_ir.add_diagnostic(
                    DiagnosticSeverity.WARNING,
                    "FSTORM_MIX_FLATTENED",
                    "FStormMixMat flattened to primary material1.",
                )
        return base_ir

    def _parse_light_mtl(self, mat: Any, cls_name: str) -> CanonicalPBRMaterial:
        b = self.bridge
        name = str(b.get_prop(mat, "name", "FStormLight"))
        col = b.to_color_rgb(b.get_prop(mat, ("color", "emission_color")), (1.0, 1.0, 1.0))
        power = b.to_float(b.get_prop(mat, ("power", "intensity", "emission_power"), 1.0), 1.0)
        ir = CanonicalPBRMaterial(
            name=name,
            source_renderer=SourceRenderer.FSTORM_LIGHT,
            source_class_name=cls_name,
            base_color=col,
            roughness=0.9,
            emissive_color=col,
            emissive_intensity=max(0.1, power),
            raw_material=mat,
        )
        tex = b.get_prop(mat, ("color_tex", "tex", "emission_tex"))
        if tex is not None:
            ir.emissive_map = self.tex.extract(tex, expect_srgb=True, material=ir)
            ir.base_color_map = ir.emissive_map
        return ir
