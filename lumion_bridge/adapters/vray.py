"""Adapter for VRayMtl and companion V-Ray materials.

Supports:
  - VRayMtl (both classic Specular/Glossiness AND V-Ray Next/5/6/7 Metalness/Roughness)
  - VRay2SidedMtl (curtains, foliage, translucent paper)
  - VRayBlendMtl (layered base + coats)
  - VRayLightMtl (emissive light fixtures & screens)
  - VRayOverrideMtl (unwraps baseMtl)
  - VRayCarPaintMtl (metallic base + glossy clearcoat)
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


class VRayAdapter(BaseMaterialAdapter):
    """Parses V-Ray material families into CanonicalPBRMaterial IR."""

    supported_classes = (
        "VRayMtl",
        "VRay2SidedMtl",
        "VRayBlendMtl",
        "VRayLightMtl",
        "VRayOverrideMtl",
        "VRayCarPaintMtl",
        "VRayCarPaintMtl2",
    )

    def parse(self, mat: Any, registry: Any) -> CanonicalPBRMaterial:
        cls_name = self.bridge.class_name(mat)
        cls_low = cls_name.lower()

        if cls_low == "vraylightmtl":
            return self._parse_light_mtl(mat, cls_name)
        if cls_low == "vray2sidedmtl":
            return self._parse_2sided_mtl(mat, cls_name, registry)
        if cls_low == "vrayblendmtl":
            return self._parse_blend_mtl(mat, cls_name, registry)
        if cls_low == "vrayoverridemtl":
            return self._parse_override_mtl(mat, cls_name, registry)
        if cls_low in ("vraycarpaintmtl", "vraycarpaintmtl2"):
            return self._parse_carpaint_mtl(mat, cls_name)
        return self._parse_vray_mtl(mat, cls_name)

    def _parse_vray_mtl(self, mat: Any, cls_name: str) -> CanonicalPBRMaterial:
        b = self.bridge
        name = str(b.get_prop(mat, "name", "VRayMtl"))
        ir = CanonicalPBRMaterial(
            name=name,
            source_renderer=SourceRenderer.VRAY,
            source_class_name=cls_name,
            raw_material=mat,
        )

        # 1. Diffuse, Reflection & Metalness
        diff_col = b.to_color_rgb(b.get_prop(mat, "diffuse"), (0.5, 0.5, 0.5))
        refl_col = b.to_color_rgb(b.get_prop(mat, "reflection"), (0.0, 0.0, 0.0))
        refl_lum = b.luminance(refl_col)

        explicit_metalness = b.to_float(b.get_prop(mat, "reflection_metalness", 0.0), 0.0)
        use_fresnel = b.to_bool(b.get_prop(mat, "reflection_fresnel", True), True)
        lock_ior = b.to_bool(b.get_prop(mat, "reflection_lockIOR", True), True)
        refr_ior = b.to_float(b.get_prop(mat, "refraction_ior", 1.6), 1.6)
        refl_ior = refr_ior if lock_ior else b.to_float(b.get_prop(mat, "reflection_ior", 1.6), 1.6)

        # Extract Diffuse & Reflection maps
        diff_map = None
        if b.to_bool(b.get_prop(mat, "texmap_diffuse_on", True)):
            t = b.get_prop(mat, "texmap_diffuse")
            if t is not None:
                amt = b.to_float(b.get_prop(mat, "texmap_diffuse_multiplier", 100.0), 100.0) / 100.0
                diff_map = self.tex.extract(t, mix_amount=amt, expect_srgb=True, material=ir)

        refl_map = None
        if b.to_bool(b.get_prop(mat, "texmap_reflection_on", True)):
            t = b.get_prop(mat, "texmap_reflection")
            if t is not None:
                amt = b.to_float(b.get_prop(mat, "texmap_reflection_multiplier", 100.0), 100.0) / 100.0
                refl_map = self.tex.extract(t, mix_amount=amt, expect_srgb=True, material=ir)
                ir.legacy_reflection_map = refl_map

        # Metalness map (V-Ray Next / 5 / 6 / 7)
        metal_map = None
        if b.to_bool(b.get_prop(mat, "texmap_metalness_on", True)):
            t = b.get_prop(mat, "texmap_metalness")
            if t is not None:
                metal_map = self.tex.extract(t, expect_srgb=False, material=ir)

        if explicit_metalness > 0.01 or metal_map is not None:
            # Modern V-Ray Metalness workflow: Diffuse carries Base Color even for metals!
            ir.metalness = max(0.0, min(1.0, explicit_metalness if metal_map is None else 1.0))
            ir.metalness_map = metal_map
            ir.base_color = diff_col
            ir.base_color_map = diff_map
        else:
            # Classic V-Ray Specular/Glossiness workflow: detect Fresnel-IOR metals
            metalness, base_rgb, inferred_metal = infer_metal_from_spec_gloss(
                diffuse_rgb=diff_col,
                reflect_rgb=refl_col,
                reflect_level=1.0,
                fresnel_enabled=use_fresnel,
                fresnel_ior=refl_ior,
            )
            ir.metalness = metalness
            ir.base_color = base_rgb
            ir.inferred_metal_from_ior = inferred_metal
            if inferred_metal:
                ir.base_color_map = refl_map if refl_map is not None else diff_map
                ir.add_diagnostic(
                    DiagnosticSeverity.INFO,
                    "VRAY_LEGACY_METAL_INFERRED",
                    f"Converted classic V-Ray metal (fresnel={use_fresnel}, IOR={refl_ior:.1f}) -> PBR Metalness={metalness:.2f}.",
                )
            else:
                ir.base_color_map = diff_map

        ir.ior = refl_ior
        ir.reflectivity = ior_to_lumion_reflectivity(refl_ior) * max(0.15, refl_lum) if refl_lum > 0.01 else 0.05

        # 2. Roughness vs Glossiness (brdf_useRoughness)
        use_roughness = b.to_bool(b.get_prop(mat, "brdf_useRoughness", False), False)
        raw_gloss = b.to_float(b.get_prop(mat, "reflection_glossiness", 1.0), 1.0)
        if use_roughness:
            ir.roughness = max(0.0, min(1.0, raw_gloss))
            ir.roughness_source_was_gloss = False
        else:
            ir.roughness = gloss_to_roughness(raw_gloss)
            ir.roughness_source_was_gloss = True

        if b.to_bool(b.get_prop(mat, "texmap_reflectionGlossiness_on", True)):
            g_tex = b.get_prop(mat, "texmap_reflectionGlossiness")
            if g_tex is not None:
                amt = b.to_float(b.get_prop(mat, "texmap_reflectionGlossiness_multiplier", 100.0), 100.0) / 100.0
                ir.roughness_map = self.tex.extract(g_tex, mix_amount=amt, expect_srgb=False, material=ir)

        # 3. Bump / Normal & Displacement
        if b.to_bool(b.get_prop(mat, "texmap_bump_on", True)):
            bump_tex = b.get_prop(mat, "texmap_bump")
            # V-Ray bump multiplier defaults to 30.0 (equivalent to ~1.0 normal strength)
            bump_mult = b.to_float(b.get_prop(mat, "texmap_bump_multiplier", 30.0), 30.0)
            if bump_tex is not None:
                extracted = self.tex.extract(bump_tex, expect_srgb=False, material=ir)
                if extracted is not None:
                    ir.bump_strength = bump_mult / 30.0
                    if extracted.normal_flags.is_normal_map:
                        ir.normal_map = extracted
                    else:
                        ir.bump_map = extracted

        if b.to_bool(b.get_prop(mat, "texmap_displacement_on", True)):
            disp_tex = b.get_prop(mat, "texmap_displacement")
            if disp_tex is not None:
                ir.displacement_map = self.tex.extract(disp_tex, expect_srgb=False, material=ir)
                ir.displacement_amount = b.to_float(b.get_prop(mat, "texmap_displacement_multiplier", 100.0), 100.0) / 100.0

        # 4. Refraction & Glass
        refr_col = b.to_color_rgb(b.get_prop(mat, "refraction"), (0.0, 0.0, 0.0))
        refr_lum = b.luminance(refr_col)
        ir.refraction_amount = refr_lum
        ir.is_thin_walled = b.to_bool(b.get_prop(mat, "refraction_thinWalled", False), False)
        if refr_lum >= 0.35:
            ir.is_glass = True
            ir.ior = refr_ior
            fog_col = b.to_color_rgb(b.get_prop(mat, "refraction_fogColor"), (1.0, 1.0, 1.0))
            ir.refraction_color = (
                refr_col[0] * fog_col[0],
                refr_col[1] * fog_col[1],
                refr_col[2] * fog_col[2],
            )
            refr_g = b.to_float(b.get_prop(mat, "refraction_glossiness", 1.0), 1.0)
            ir.refraction_roughness = refr_g if use_roughness else gloss_to_roughness(refr_g)
            ir.opacity = max(0.08, 1.0 - refr_lum * 0.85)
            ir.add_diagnostic(
                DiagnosticSeverity.INFO,
                "GLASS_MATERIAL",
                f"V-Ray refractive glass detected (refraction={refr_lum:.2f}, IOR={refr_ior:.2f}).",
            )

        # 5. Opacity
        if b.to_bool(b.get_prop(mat, "texmap_opacity_on", True)):
            op_tex = b.get_prop(mat, "texmap_opacity")
            if op_tex is not None:
                ir.opacity_map = self.tex.extract(op_tex, expect_srgb=False, material=ir)
                op_mode = int(b.to_float(b.get_prop(mat, "option_opacityMode", 2), 2))
                if op_mode == 1:  # Clip mode
                    ir.is_alpha_cutout = True

        # 6. V-Ray 5+ Coat, Sheen, Translucency, Self-Illumination
        ir.clearcoat_amount = b.to_float(b.get_prop(mat, "coat_amount", 0.0), 0.0)
        cc_g = b.to_float(b.get_prop(mat, "coat_glossiness", 1.0), 1.0)
        ir.clearcoat_roughness = cc_g if use_roughness else gloss_to_roughness(cc_g)

        sheen_col = b.to_color_rgb(b.get_prop(mat, "sheen_color"), (0.0, 0.0, 0.0))
        if b.luminance(sheen_col) > 0.01:
            ir.sheen_color = sheen_col
            ir.sheen_amount = b.luminance(sheen_col)

        trans_amt = b.to_float(b.get_prop(mat, "translucency_amount", 0.0), 0.0)
        if trans_amt > 0.01:
            ir.subsurface_amount = trans_amt
            ir.subsurface_color = b.to_color_rgb(b.get_prop(mat, "translucency_color"), (1.0, 1.0, 1.0))

        em_col = b.to_color_rgb(b.get_prop(mat, "selfIllumination"), (0.0, 0.0, 0.0))
        em_mult = b.to_float(b.get_prop(mat, "selfIllumination_multiplier", 1.0), 1.0)
        if b.luminance(em_col) * em_mult > 1e-4:
            ir.emissive_color = em_col
            ir.emissive_intensity = em_mult
        if b.to_bool(b.get_prop(mat, "texmap_self_illumination_on", True)):
            em_tex = b.get_prop(mat, "texmap_self_illumination")
            if em_tex is not None:
                ir.emissive_map = self.tex.extract(em_tex, expect_srgb=True, material=ir)
                if ir.emissive_intensity <= 0.0:
                    ir.emissive_intensity = max(1.0, em_mult)

        return ir

    def _parse_light_mtl(self, mat: Any, cls_name: str) -> CanonicalPBRMaterial:
        b = self.bridge
        name = str(b.get_prop(mat, "name", "VRayLightMtl"))
        col = b.to_color_rgb(b.get_prop(mat, "color"), (1.0, 1.0, 1.0))
        mult = b.to_float(b.get_prop(mat, "multiplier", 1.0), 1.0)
        ir = CanonicalPBRMaterial(
            name=name,
            source_renderer=SourceRenderer.VRAY_LIGHT,
            source_class_name=cls_name,
            base_color=col,
            roughness=0.9,
            emissive_color=col,
            emissive_intensity=max(0.1, mult),
            double_sided=b.to_bool(b.get_prop(mat, "twoSided", False)),
            raw_material=mat,
        )
        tex = b.get_prop(mat, "texmap")
        if tex is not None and b.to_bool(b.get_prop(mat, "texmap_on", True)):
            ir.emissive_map = self.tex.extract(tex, expect_srgb=True, material=ir)
            ir.base_color_map = ir.emissive_map
        op = b.get_prop(mat, "opacity_texmap")
        if op is not None and b.to_bool(b.get_prop(mat, "opacity_texmap_on", True)):
            ir.opacity_map = self.tex.extract(op, expect_srgb=False, material=ir)
        return ir

    def _parse_2sided_mtl(self, mat: Any, cls_name: str, registry: Any) -> CanonicalPBRMaterial:
        b = self.bridge
        name = str(b.get_prop(mat, "name", "VRay2Sided"))
        front = b.get_prop(mat, "frontMtl")
        ir = registry.parse_material(front) if front is not None else CanonicalPBRMaterial(
            name=name, source_renderer=SourceRenderer.VRAY, source_class_name=cls_name
        )
        ir.name = name
        ir.double_sided = True
        trans_col = b.to_color_rgb(b.get_prop(mat, "translucency"), (0.5, 0.5, 0.5))
        ir.subsurface_amount = max(ir.subsurface_amount, b.luminance(trans_col))
        ir.subsurface_color = trans_col
        ir.add_diagnostic(
            DiagnosticSeverity.INFO,
            "VRAY_2SIDED_CONVERTED",
            "Converted VRay2SidedMtl using front material + double-sided & subsurface translucency.",
        )
        return ir

    def _parse_blend_mtl(self, mat: Any, cls_name: str, registry: Any) -> CanonicalPBRMaterial:
        b = self.bridge
        name = str(b.get_prop(mat, "name", "VRayBlend"))
        base = b.get_prop(mat, "baseMtl")
        ir = registry.parse_material(base) if base is not None else CanonicalPBRMaterial(
            name=name, source_renderer=SourceRenderer.VRAY, source_class_name=cls_name
        )
        ir.name = name
        ir.add_diagnostic(
            DiagnosticSeverity.WARNING,
            "VRAY_BLEND_FLATTENED",
            "VRayBlendMtl flattened to its baseMtl. Coat layers may need manual adjustment or baking.",
        )
        return ir

    def _parse_override_mtl(self, mat: Any, cls_name: str, registry: Any) -> CanonicalPBRMaterial:
        b = self.bridge
        name = str(b.get_prop(mat, "name", "VRayOverride"))
        base = b.get_prop(mat, "baseMtl")
        ir = registry.parse_material(base) if base is not None else CanonicalPBRMaterial(
            name=name, source_renderer=SourceRenderer.VRAY, source_class_name=cls_name
        )
        ir.name = name
        return ir

    def _parse_carpaint_mtl(self, mat: Any, cls_name: str) -> CanonicalPBRMaterial:
        b = self.bridge
        name = str(b.get_prop(mat, "name", "VRayCarPaint"))
        base_col = b.to_color_rgb(b.get_prop(mat, "base_color"), (0.15, 0.2, 0.4))
        refl = b.to_float(b.get_prop(mat, "base_reflection", 0.6), 0.6)
        gloss = b.to_float(b.get_prop(mat, "base_glossiness", 0.7), 0.7)
        coat_str = b.to_float(b.get_prop(mat, "coat_strength", 0.5), 0.5)
        coat_gloss = b.to_float(b.get_prop(mat, "coat_glossiness", 0.98), 0.98)
        return CanonicalPBRMaterial(
            name=name,
            source_renderer=SourceRenderer.VRAY,
            source_class_name=cls_name,
            base_color=base_col,
            metalness=min(1.0, max(0.3, refl)),
            roughness=gloss_to_roughness(gloss),
            roughness_source_was_gloss=True,
            clearcoat_amount=min(1.0, coat_str),
            clearcoat_roughness=gloss_to_roughness(coat_gloss),
            raw_material=mat,
        )
