"""Unit tests for Corona Physical, Corona Legacy, V-Ray, FStorm, and Multi/Sub adapters."""

from __future__ import annotations

import unittest

from lumion_bridge.adapters import AdapterRegistry
from lumion_bridge.ir import DiagnosticSeverity, MapSourceKind, SourceRenderer
from lumion_bridge.max_bridge import MaxRuntimeBridge
from tests.mock_max import MaxColor, MaxObject, MockMaxRuntime


class TestMaterialAdapters(unittest.TestCase):
    def setUp(self) -> None:
        self.rt = MockMaxRuntime()
        self.bridge = MaxRuntimeBridge(self.rt)
        self.registry = AdapterRegistry(self.bridge)

    def test_corona_physical_roughness_and_glossiness_modes(self) -> None:
        # Roughness mode (default = 0) with CoronaNormal addGamma warning & CoronaColorCorrect
        c_bmp = MaxObject("CoronaBitmap", filename="/tex/oak_diff.png", gamma=2.2)
        c_cc = MaxObject("CoronaColorCorrect", inputTexmap=c_bmp, brightness=0.1, saturation=-0.2, gamma=1.1)
        nrm_bmp = MaxObject("CoronaBitmap", filename="/tex/oak_nrm.png", gamma=1.0)
        c_nrm = MaxObject("CoronaNormal", normalMap=nrm_bmp, flipGreen=True, addGamma=True, strengthMultiplier=0.8)

        mat_rough = MaxObject(
            "CoronaPhysicalMtl",
            name="Oak_Wood",
            baseColor=MaxColor(200, 150, 100),
            baseLevel=0.8,
            baseTexmap=c_cc,
            baseTexmapOn=True,
            metalnessMode=0,
            roughnessMode=0,
            baseRoughness=0.35,
            baseIor=1.52,
            baseBumpTexmap=c_nrm,
            baseBumpTexmapOn=True,
            baseBumpMapAmount=1.0,
        )
        ir = self.registry.parse_material(mat_rough)
        self.assertEqual(ir.source_renderer, SourceRenderer.CORONA_PHYSICAL)
        self.assertAlmostEqual(ir.roughness, 0.35, places=3)
        self.assertFalse(ir.roughness_source_was_gloss)
        self.assertEqual(ir.metalness, 0.0)
        self.assertIsNotNone(ir.base_color_map)
        self.assertEqual(ir.base_color_map.file_path, "/tex/oak_diff.png")
        self.assertAlmostEqual(ir.base_color_map.adjustments.gain, 0.8, places=3)
        self.assertAlmostEqual(ir.base_color_map.adjustments.brightness, 0.1, places=3)
        self.assertIsNotNone(ir.normal_map)
        self.assertTrue(ir.normal_map.normal_flags.flip_green)
        self.assertTrue(ir.normal_map.normal_flags.add_gamma_warning)
        self.assertEqual(ir.warning_count, 0)  # CoronaNormal addGamma=True is normal default, no warning spam

        # Glossiness mode (roughnessMode = 1) + Metalness = 1
        mat_gloss = MaxObject(
            "CoronaPhysicalMtl",
            name="Brushed_Brass",
            baseColor=MaxColor(230, 190, 100),
            metalnessMode=1,
            roughnessMode=1,
            baseRoughness=0.8,  # Glossiness 0.8 -> Roughness 0.2
        )
        ir_g = self.registry.parse_material(mat_gloss)
        self.assertEqual(ir_g.metalness, 1.0)
        self.assertTrue(ir_g.roughness_source_was_gloss)
        self.assertAlmostEqual(ir_g.roughness, 0.2, places=3)

    def test_corona_legacy_metal_inference_from_fresnel_ior(self) -> None:
        # Classic CoronaLegacyMtl gold: black diffuse, gold reflection, high Fresnel IOR = 25
        refl_bmp = MaxObject("CoronaBitmap", filename="/tex/gold_refl.png")
        gloss_bmp = MaxObject("CoronaBitmap", filename="/tex/gold_gloss.png")
        mat = MaxObject(
            "CoronaLegacyMtl",
            name="Gold_Trim",
            colorDiffuse=MaxColor(5, 5, 5),
            levelDiffuse=1.0,
            colorReflect=MaxColor(245, 200, 90),
            levelReflect=1.0,
            fresnelIor=25.0,
            texmapReflect=refl_bmp,
            texmapOnReflect=True,
            reflectGlossiness=0.85,
            texmapReflectGlossiness=gloss_bmp,
            texmapOnReflectGlossiness=True,
        )
        ir = self.registry.parse_material(mat)
        self.assertEqual(ir.source_renderer, SourceRenderer.CORONA_LEGACY)
        self.assertTrue(ir.inferred_metal_from_ior)
        self.assertAlmostEqual(ir.metalness, 1.0, places=2)
        # Albedo must come from Reflection color & map, NOT black diffuse!
        self.assertGreater(ir.base_color[0], 0.9)
        self.assertEqual(ir.base_color_map.file_path, "/tex/gold_refl.png")
        self.assertTrue(ir.roughness_source_was_gloss)
        self.assertAlmostEqual(ir.roughness, 0.15, places=3)

    def test_vray_modern_pbr_vs_classic_spec_gloss_and_vraybitmap(self) -> None:
        # Modern V-Ray 6 with VRayBitmap (HDRIMapName!) + brdf_useRoughness + metalness
        v_bmp = MaxObject("VRayBitmap", HDRIMapName="/tex/steel_albedo.jpg", color_space=2)
        v_nrm = MaxObject(
            "VRayNormalMap",
            normal_map=MaxObject("VRayBitmap", HDRIMapName="/tex/steel_nrm.png", color_space=0),
            flip_green=False,
            normal_map_multiplier=1.2,
        )
        mat_pbr = MaxObject(
            "VRayMtl",
            name="Steel_PBR",
            diffuse=MaxColor(180, 180, 190),
            texmap_diffuse=v_bmp,
            texmap_diffuse_on=True,
            reflection_metalness=0.95,
            brdf_useRoughness=True,
            reflection_glossiness=0.28,
            texmap_bump=v_nrm,
            texmap_bump_on=True,
            texmap_bump_multiplier=30.0,
            coat_amount=0.4,
            coat_glossiness=0.1,
        )
        ir = self.registry.parse_material(mat_pbr)
        self.assertEqual(ir.source_renderer, SourceRenderer.VRAY)
        self.assertAlmostEqual(ir.metalness, 0.95, places=2)
        self.assertAlmostEqual(ir.roughness, 0.28, places=3)
        self.assertFalse(ir.roughness_source_was_gloss)
        self.assertEqual(ir.base_color_map.file_path, "/tex/steel_albedo.jpg")
        self.assertEqual(ir.normal_map.file_path, "/tex/steel_nrm.png")
        self.assertAlmostEqual(ir.clearcoat_amount, 0.4, places=2)

        # Classic V-Ray chrome with reflection_fresnel=False
        mat_chrome = MaxObject(
            "VRayMtl",
            name="Chrome_Classic",
            diffuse=MaxColor(0, 0, 0),
            reflection=MaxColor(235, 235, 235),
            reflection_fresnel=False,
            brdf_useRoughness=False,
            reflection_glossiness=0.97,
        )
        ir_c = self.registry.parse_material(mat_chrome)
        self.assertTrue(ir_c.inferred_metal_from_ior)
        self.assertEqual(ir_c.metalness, 1.0)
        self.assertAlmostEqual(ir_c.roughness, 0.03, places=3)

        # VRay2SidedMtl curtain
        curtain_front = MaxObject("VRayMtl", name="Linen", diffuse=MaxColor(240, 235, 225))
        curtain = MaxObject(
            "VRay2SidedMtl",
            name="Sheer_Curtain",
            frontMtl=curtain_front,
            translucency=MaxColor(150, 150, 150),
        )
        ir_2s = self.registry.parse_material(curtain)
        self.assertTrue(ir_2s.double_sided)
        self.assertGreater(ir_2s.subsurface_amount, 0.5)

    def test_fstorm_classic_roughness_toggle_and_mix_clearcoat(self) -> None:
        fs_diff = MaxObject("FStormBitmap", filename="/tex/walnut.jpg", input_gamma=True)
        fs_rough = MaxObject("FStormBitmap", filename="/tex/walnut_rough.png", input_gamma=False)
        fs_nrm = MaxObject(
            "FStormNormal",
            texmap=MaxObject("FStormBitmap", filename="/tex/walnut_nrm.png", input_gamma=False),
            normal_map_green=True,
        )
        base_wood = MaxObject(
            "FStormMaterial",
            name="Walnut_Base",
            diffuse_color=MaxColor(120, 80, 50),
            diffuse_tex=fs_diff,
            refl_color=MaxColor(255, 255, 255),
            ior=1.5,
            refl_roughness=True,
            refl_glossy=0.42,
            refl_glossy_tex=fs_rough,
            bump_tex=fs_nrm,
            bump_power=1.0,
        )
        coat = MaxObject(
            "FStormMaterial",
            name="Varnish",
            diffuse_color=MaxColor(0, 0, 0),
            refl_color=MaxColor(255, 255, 255),
            ior=1.52,
            refl_roughness=False,
            refl_glossy=0.95,
        )
        mix = MaxObject("FStormMixMat", name="Lacquered_Walnut", material1=base_wood, material2=coat, mix=0.5)

        ir = self.registry.parse_material(mix)
        self.assertEqual(ir.name, "Lacquered_Walnut")
        self.assertFalse(ir.roughness_source_was_gloss)
        self.assertAlmostEqual(ir.roughness, 0.42, places=3)
        self.assertEqual(ir.base_color_map.file_path, "/tex/walnut.jpg")
        self.assertTrue(ir.normal_map.normal_flags.flip_green)
        self.assertGreaterEqual(ir.clearcoat_amount, 0.5)

    def test_multisub_expansion_and_missing_mtl_diagnostic(self) -> None:
        m1 = MaxObject("CoronaPhysicalMtl", name="Glass_Panel", refractAmount=0.95, baseIor=1.52)
        m2 = MaxObject("MissingMtl", name="Unloaded_Plugin_Mat")
        multi = MaxObject("Multimaterial", name="Window_Assembly", materialList=[m1, m2], materialIDList=[1, 2])
        self.rt.objects.append(MaxObject("Editable_Mesh", name="Window01", material=multi))

        mats, id_map = self.registry.collect_and_parse_scene()
        self.assertEqual(len(mats), 2)
        self.assertEqual(len(id_map), 2)
        self.assertTrue(mats[0].is_glass)
        self.assertEqual(mats[1].error_count, 1)
        self.assertEqual(mats[1].diagnostics[0].severity, DiagnosticSeverity.ERROR)
        self.assertEqual(mats[1].diagnostics[0].code, "MISSING_RENDERER_PLUGIN")

    def test_object_space_triplanar_and_corona_ao_unwrapping(self) -> None:
        inner = MaxObject("CoronaBitmap", filename="/tex/concrete.jpg")
        tri = MaxObject("CoronaTriplanar", texmapX=inner)
        mat = MaxObject("CoronaPhysicalMtl", name="Concrete", baseTexmap=tri, baseTexmapOn=True)

        ir = self.registry.parse_material(mat)
        self.assertEqual(ir.base_color_map.kind, MapSourceKind.FILE_BITMAP)
        self.assertEqual(ir.base_color_map.file_path, "/tex/concrete.jpg")
        self.assertIn("CoronaTriplanar", ir.base_color_map.node_chain)
        self.assertTrue(any(d.code == "OBJECT_SPACE_UNWRAPPED" for d in ir.diagnostics))

        # CoronaAO wrapping real concrete texture in texmapUnoccluded
        ao_node = MaxObject("CoronaAO", texmapUnoccluded=MaxObject("CoronaBitmap", filename="/tex/concrete_ao_base.jpg"))
        mat_ao = MaxObject("CoronaLegacyMtl", name="concrete 01", texmapDiffuse=ao_node, texmapOnDiffuse=True)
        ir_ao = self.registry.parse_material(mat_ao)
        self.assertEqual(ir_ao.base_color_map.kind, MapSourceKind.FILE_BITMAP)
        self.assertEqual(ir_ao.base_color_map.file_path, "/tex/concrete_ao_base.jpg")
        self.assertEqual(ir_ao.warning_count, 0)

    def test_dark_black_metal_and_layered_wet_coat(self) -> None:
        # Black/dark iron metal: dark diffuse (10,10,10), dark reflection (40,40,40), fresnelIor=15
        black_iron = MaxObject(
            "CoronaLegacyMtl",
            name="black metal dirt",
            colorDiffuse=MaxColor(10, 10, 10),
            colorReflect=MaxColor(40, 40, 40),
            levelReflect=1.0,
            fresnelIor=15.0,
            reflectGlossiness=0.6,
        )
        ir_iron = self.registry.parse_material(black_iron)
        self.assertTrue(ir_iron.inferred_metal_from_ior)
        self.assertAlmostEqual(ir_iron.metalness, 1.0, places=2)

        # CoronaLayeredMtl with glossy wet coat
        wet_coat = MaxObject("CoronaLegacyMtl", name="WetCoat", reflectGlossiness=0.95)
        layered = MaxObject(
            "CoronaLayeredMtl",
            name="black metal dirt wet",
            baseMtl=black_iron,
            layers=[wet_coat],
            amounts=[0.7],
        )
        ir_wet = self.registry.parse_material(layered)
        self.assertAlmostEqual(ir_wet.clearcoat_amount, 0.7, places=2)
        self.assertAlmostEqual(ir_wet.clearcoat_roughness, 0.05, places=2)
        self.assertEqual(ir_wet.warning_count, 0)

        # Falloff wrapping texture in map1 -> unwraps cleanly without warning
        falloff = MaxObject("Falloff", map1=MaxObject("CoronaBitmap", filename="/tex/stone.jpg"), map1On=True)
        stone = MaxObject("CoronaLegacyMtl", name="fire stone", texmapDiffuse=falloff, texmapOnDiffuse=True)
        ir_stone = self.registry.parse_material(stone)
        self.assertEqual(ir_stone.base_color_map.file_path, "/tex/stone.jpg")
        self.assertEqual(ir_stone.base_color_map.kind, MapSourceKind.FILE_BITMAP)

        # Polished concrete with fresnelIor=5.0 AND diffuse bitmap must stay dielectric (NOT metal!)
        polished_concrete = MaxObject(
            "CoronaLegacyMtl",
            name="concrete 01",
            colorDiffuse=MaxColor(40, 40, 40),
            texmapDiffuse=MaxObject("CoronaBitmap", filename="/tex/concrete.jpg"),
            texmapOnDiffuse=True,
            colorReflect=MaxColor(200, 200, 200),
            levelReflect=1.0,
            fresnelIor=5.0,
            reflectGlossiness=0.6,
        )
        ir_conc = self.registry.parse_material(polished_concrete)
        self.assertEqual(ir_conc.metalness, 0.0)
        self.assertFalse(ir_conc.inferred_metal_from_ior)


if __name__ == "__main__":
    unittest.main()
