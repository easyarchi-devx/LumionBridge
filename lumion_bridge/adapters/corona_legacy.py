"""Adapter for CoronaLegacyMtl (and older CoronaMtl).

Corona Legacy uses a Specular/Glossiness + Fresnel IOR model with no Metalness
slider. Metals are authored with dark/black Diffuse, tinted Reflection, and high
Fresnel IOR (6..999). This adapter translates both dielectrics and conductors
cleanly into Lumion's Metalness/Roughness PBR IR.
"""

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


class CoronaLegacyAdapter(BaseMaterialAdapter):
    """Parses CoronaLegacyMtl and pre-Corona-7 CoronaMtl."""

    supported_classes = ("CoronaLegacyMtl", "CoronaMtl")

    def parse(self, mat: Any, registry: Any) -> CanonicalPBRMaterial:
        b = self.bridge
        cls_name = b.class_name(mat)
        name = str(b.get_prop(mat, "name", "CoronaLegacy"))

        ir = CanonicalPBRMaterial(
            name=name,
            source_renderer=SourceRenderer.CORONA_LEGACY,
            source_class_name=cls_name,
            raw_material=mat,
        )

        # 1. Read Diffuse & Reflection scalars (supporting aliases across Corona versions)
        diff_col = b.to_color_rgb(b.get_prop(mat, ("colorDiffuse", "diffuseColor")), (0.7, 0.7, 0.7))
        diff_lvl = b.to_float(b.get_prop(mat, ("levelDiffuse", "diffuseLevel"), 1.0), 1.0)
        eff_diff = b.scale_color(diff_col, diff_lvl)

        refl_col = b.to_color_rgb(b.get_prop(mat, ("colorReflect", "reflectColor")), (1.0, 1.0, 1.0))
        refl_lvl = b.to_float(b.get_prop(mat, ("levelReflect", "reflectLevel"), 0.0), 0.0)
        fresnel_ior = b.to_float(b.get_prop(mat, ("fresnelIor", "reflectFresnelIor"), 1.52), 1.52)

        # Diffuse map
        diff_map = None
        if b.to_bool(b.get_prop(mat, ("texmapOnDiffuse", "texmapDiffuseOn"), True)):
            t = b.get_prop(mat, "texmapDiffuse")
            if t is not None:
                amt = b.to_float(b.get_prop(mat, "texmapDiffuseAmount", 100.0), 100.0) / 100.0
                diff_map = self.tex.extract(t, mix_amount=amt, expect_srgb=True, material=ir)
                if diff_map is not None and abs(diff_lvl - 1.0) > 1e-4:
                    diff_map.adjustments.gain *= diff_lvl

        # Reflection map
        refl_map = None
        if b.to_bool(b.get_prop(mat, ("texmapOnReflect", "texmapReflectOn"), True)):
            t = b.get_prop(mat, "texmapReflect")
            if t is not None:
                amt = b.to_float(b.get_prop(mat, "texmapReflectAmount", 100.0), 100.0) / 100.0
                refl_map = self.tex.extract(t, mix_amount=amt, expect_srgb=True, material=ir)
                ir.legacy_reflection_map = refl_map

        # 2. Infer Metalness vs Dielectric from Fresnel IOR + Diffuse/Reflect colors
        metalness, base_rgb, inferred_metal = infer_metal_from_spec_gloss(
            diffuse_rgb=eff_diff,
            reflect_rgb=refl_col,
            reflect_level=refl_lvl,
            fresnel_enabled=True,
            fresnel_ior=fresnel_ior,
            has_reflect_map=(refl_map is not None),
            has_diffuse_map=(diff_map is not None),
        )
        ir.metalness = metalness
        ir.base_color = base_rgb
        ir.inferred_metal_from_ior = inferred_metal
        ir.ior = fresnel_ior
        ir.reflectivity = ior_to_lumion_reflectivity(fresnel_ior) * max(0.2, min(1.0, refl_lvl)) if refl_lvl > 0 else 0.1

        # If metal was inferred and there is a reflection color map (or no diffuse map), use reflection map as Albedo
        if inferred_metal:
            ir.base_color_map = refl_map if refl_map is not None else diff_map
            ir.add_diagnostic(
                DiagnosticSeverity.INFO,
                "LEGACY_METAL_INFERRED",
                f"Converted Corona Legacy metal (fresnelIor={fresnel_ior:.1f}) -> PBR Metalness={metalness:.2f}.",
            )
        else:
            ir.base_color_map = diff_map

        # 3. Glossiness -> Roughness (Corona Legacy is ALWAYS Glossiness)
        gloss = b.to_float(b.get_prop(mat, ("reflectGlossiness", "reflectionGlossiness"), 0.5), 0.5)
        ir.roughness = gloss_to_roughness(gloss)
        ir.roughness_source_was_gloss = True

        if b.to_bool(b.get_prop(mat, ("texmapOnReflectGlossiness", "texmapReflectGlossinessOn"), True)):
            g_tex = b.get_prop(mat, ("texmapReflectGlossiness", "texmapReflectionGlossiness"))
            if g_tex is not None:
                amt = b.to_float(b.get_prop(mat, "texmapReflectGlossinessAmount", 100.0), 100.0) / 100.0
                ir.roughness_map = self.tex.extract(g_tex, mix_amount=amt, expect_srgb=False, material=ir)

        # 4. Bump / Normal & Displacement
        if b.to_bool(b.get_prop(mat, "texmapOnBump", True)):
            bump_tex = b.get_prop(mat, "texmapBump")
            bump_amt = b.to_float(b.get_prop(mat, "texmapBumpAmount", 1.0), 1.0)
            if bump_tex is not None:
                extracted = self.tex.extract(bump_tex, expect_srgb=False, material=ir)
                if extracted is not None:
                    ir.bump_strength = bump_amt
                    if extracted.normal_flags.is_normal_map:
                        ir.normal_map = extracted
                    else:
                        ir.bump_map = extracted

        if b.to_bool(b.get_prop(mat, "texmapOnDisplacement", True)):
            disp_tex = b.get_prop(mat, "texmapDisplacement")
            if disp_tex is not None:
                ir.displacement_map = self.tex.extract(disp_tex, expect_srgb=False, material=ir)
                disp_max = b.to_float(b.get_prop(mat, "displacementMaximum", 1.0), 1.0)
                disp_min = b.to_float(b.get_prop(mat, "displacementMinimum", 0.0), 0.0)
                ir.displacement_amount = max(0.0, disp_max - disp_min)

        # 5. Refraction & Glass
        refr_lvl = b.to_float(b.get_prop(mat, "levelRefract", 0.0), 0.0)
        refr_col = b.to_color_rgb(b.get_prop(mat, "colorRefract"), (1.0, 1.0, 1.0))
        eff_refr = refr_lvl * b.luminance(refr_col)
        ir.refraction_amount = max(0.0, min(1.0, eff_refr))
        ir.is_thin_walled = b.to_bool(b.get_prop(mat, "thin", False))
        if ir.refraction_amount >= 0.35:
            ir.is_glass = True
            ir.refraction_color = refr_col
            ir.refraction_roughness = gloss_to_roughness(
                b.to_float(b.get_prop(mat, "refractGlossiness", 1.0), 1.0)
            )
            ir.opacity = max(0.08, 1.0 - ir.refraction_amount * 0.85)
            ir.ior = b.to_float(b.get_prop(mat, "ior", 1.52), 1.52)

        # 6. Opacity & Translucency
        op_lvl = b.to_float(b.get_prop(mat, "levelOpacity", 1.0), 1.0)
        op_col = b.to_color_rgb(b.get_prop(mat, "colorOpacity"), (1.0, 1.0, 1.0))
        if not ir.is_glass:
            ir.opacity = max(0.0, min(1.0, op_lvl * b.luminance(op_col)))
        ir.is_alpha_cutout = b.to_bool(b.get_prop(mat, "opacityClip", False))
        if b.to_bool(b.get_prop(mat, "texmapOnOpacity", True)):
            op_tex = b.get_prop(mat, "texmapOpacity")
            if op_tex is not None:
                ir.opacity_map = self.tex.extract(op_tex, expect_srgb=False, material=ir)

        trans_lvl = b.to_float(b.get_prop(mat, "levelTranslucency", 0.0), 0.0)
        if trans_lvl > 1e-4:
            ir.subsurface_amount = trans_lvl
            ir.subsurface_color = b.to_color_rgb(b.get_prop(mat, "colorTranslucency"), (1.0, 1.0, 1.0))

        # 7. Self-Illumination
        em_lvl = b.to_float(b.get_prop(mat, "levelSelfIllum", 0.0), 0.0)
        if em_lvl > 1e-4:
            ir.emissive_intensity = em_lvl
            ir.emissive_color = b.to_color_rgb(b.get_prop(mat, "colorSelfIllum"), (1.0, 1.0, 1.0))
            if b.to_bool(b.get_prop(mat, "texmapOnSelfIllum", True)):
                em_tex = b.get_prop(mat, "texmapSelfIllum")
                if em_tex is not None:
                    ir.emissive_map = self.tex.extract(em_tex, expect_srgb=True, material=ir)

        return ir
