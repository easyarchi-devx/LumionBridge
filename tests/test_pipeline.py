"""End-to-end pipeline tests covering multi-renderer scenes, non-destructive restore, and MZP build."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from build_mzp import build_mzp
from lumion_bridge.builders.exporter import LumionBridgeExporter
from lumion_bridge.config import ExportFormat, ExportSettings, LumionTarget
from lumion_bridge.max_bridge import MaxRuntimeBridge
from tests.mock_max import MaxColor, MaxObject, MockMaxRuntime, Point3


class TestEndToEndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.tex_dir = self.tmp_dir / "textures"
        self.tex_dir.mkdir()

        # Generate real sample textures on disk
        self.wood_albedo = self.tex_dir / "wood_albedo.png"
        self.wood_bump = self.tex_dir / "wood_bump.png"
        self.brass_gloss = self.tex_dir / "brass_gloss.png"
        Image.new("RGB", (128, 128), (180, 120, 70)).save(self.wood_albedo)
        # Bump with a center square step
        bump = Image.new("L", (64, 64), 60)
        for y in range(16, 48):
            for x in range(16, 48):
                bump.putpixel((x, y), 200)
        bump.save(self.wood_bump)
        Image.new("L", (64, 64), 220).save(self.brass_gloss)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _build_mixed_archviz_scene(self) -> MockMaxRuntime:
        rt = MockMaxRuntime()

        # 1. Corona Physical Oak (with grayscale bump -> should auto-convert to DirectX normal!)
        corona_phys = MaxObject(
            "CoronaPhysicalMtl",
            name="Oak Floor",
            baseColor=MaxColor(255, 255, 255),
            baseTexmap=MaxObject("CoronaBitmap", filename=str(self.wood_albedo)),
            baseTexmapOn=True,
            baseRoughness=0.4,
            baseBumpTexmap=MaxObject("CoronaBitmap", filename=str(self.wood_bump)),
            baseBumpTexmapOn=True,
            baseBumpMapAmount=1.0,
        )

        # 2. Corona Legacy Brass (Spec/Gloss metal + duplicate name test!)
        corona_leg = MaxObject(
            "CoronaLegacyMtl",
            name="Oak Floor",  # Deliberate duplicate name to verify Lumion deduplication!
            colorDiffuse=MaxColor(0, 0, 0),
            colorReflect=MaxColor(235, 195, 100),
            levelReflect=1.0,
            fresnelIor=20.0,
            reflectGlossiness=0.85,
            texmapReflectGlossiness=MaxObject("CoronaBitmap", filename=str(self.brass_gloss)),
            texmapOnReflectGlossiness=True,
        )

        # 3. V-Ray Glass + FStorm Wood inside a Multi/Sub-Object
        vray_glass = MaxObject(
            "VRayMtl",
            name="FacadeWindow",
            diffuse=MaxColor(240, 250, 255),
            refraction=MaxColor(245, 245, 245),
            refraction_ior=1.52,
            refraction_thinWalled=True,
        )
        fstorm_wood = MaxObject(
            "FStormMaterial",
            name="DoorFrame",
            diffuse_color=MaxColor(130, 90, 60),
            diffuse_tex=MaxObject("FStormBitmap", filename=str(self.wood_albedo), input_gamma=True),
            refl_roughness=False,
            refl_glossy=0.6,
        )
        multi = MaxObject(
            "Multimaterial",
            name="DoorAndWindow",
            materialList=[vray_glass, fstorm_wood],
            materialIDList=[1, 2],
        )

        # Nodes including a negative-scale mirrored mesh and a CoronaProxy
        rt.objects = [
            MaxObject("Editable_Poly", name="FloorMesh", material=corona_phys, scale=Point3(1, 1, 1), pos=Point3(0, 0, 0)),
            MaxObject("Editable_Poly", name="MirroredHandle", material=corona_leg, scale=Point3(-1, 1, 1), pos=Point3(10, 0, 0)),
            MaxObject("Editable_Poly", name="FacadeMesh", material=multi, scale=Point3(1, 1, 1), pos=Point3(0, 0, 0)),
            MaxObject("CoronaProxy", name="TreeProxy01", material=None, scale=Point3(1, 1, 1), pos=Point3(50, 0, 0)),
        ]
        return rt

    def test_full_glb_export_and_non_destructive_restore(self) -> None:
        rt = self._build_mixed_archviz_scene()
        orig_mats = [n.material for n in rt.objects]
        bridge = MaxRuntimeBridge(rt)

        settings = ExportSettings(
            output_dir=self.tmp_dir / "export_glb",
            scene_name="villa_interior",
            lumion_target=LumionTarget.LUMION_PBR,
            export_format=ExportFormat.GLB,
            non_destructive=True,
            collapse_proxies=True,
        )
        exporter = LumionBridgeExporter(bridge, settings)

        # 1. Pre-flight read-only audit
        report = exporter.inspect_scene()
        self.assertEqual(len(report.materials), 4)
        self.assertEqual(report.geometry.negative_scale_nodes, ["MirroredHandle"])
        self.assertEqual(report.geometry.proxy_nodes, ["TreeProxy01"])

        # 2. Full export
        progress_steps = []
        result = exporter.export(progress_cb=lambda p, m: progress_steps.append((p, m)))

        self.assertTrue(result.success)
        self.assertTrue(result.scene_restored)
        self.assertEqual(result.materials_converted, 4)
        self.assertEqual(result.bump_maps_converted_to_normal, 1)
        self.assertTrue(Path(result.output_file).is_file())
        self.assertTrue(Path(result.manifest_file).is_file())
        self.assertEqual(rt.hold_count, 1)
        self.assertEqual(rt.fetch_count, 1)
        self.assertEqual(rt.reset_xform_calls, ["MirroredHandle"])
        self.assertEqual(rt.collapsed_meshes, ["TreeProxy01"])
        self.assertEqual(progress_steps[-1][0], 100)

        # 3. Verify original scene materials & scale & FPS were cleanly restored!
        for node, orig_mat in zip(rt.objects, orig_mats):
            self.assertIs(node.material, orig_mat)
        self.assertEqual(rt.objects[1].scale.x, -1)
        self.assertEqual(rt.frameRate, 30)

        # 4. Verify JSON manifest (unique deduplicated names + Glass_ prefix + ORM map)
        manifest = json.loads(Path(result.manifest_file).read_text(encoding="utf-8"))
        exported_names = [m["exported_name"] for m in manifest["materials"]]
        self.assertEqual(len(exported_names), len(set(exported_names)))
        self.assertIn("Oak_Floor", exported_names)
        self.assertIn("Oak_Floor_02", exported_names)
        self.assertIn("Glass_FacadeWindow", exported_names)

        # Check Oak_Floor generated a DirectX normal map from its bump map
        oak_entry = next(m for m in manifest["materials"] if m["exported_name"] == "Oak_Floor")
        self.assertTrue(Path(oak_entry["maps"]["normal_path"]).is_file())

    def test_fbx_legacy_and_scene_restored_even_on_export_error(self) -> None:
        rt = self._build_mixed_archviz_scene()
        orig_mats = [n.material for n in rt.objects]
        rt.fail_on_export = True

        bridge = MaxRuntimeBridge(rt)
        settings = ExportSettings(
            output_dir=self.tmp_dir / "export_err",
            lumion_target=LumionTarget.LUMION_LEGACY,
            export_format=ExportFormat.FBX,
            non_destructive=True,
        )
        exporter = LumionBridgeExporter(bridge, settings)

        with self.assertRaises(RuntimeError):
            exporter.export()

        # Critical safety invariant: original scene MUST be restored even on crash!
        self.assertEqual(rt.hold_count, 1)
        self.assertEqual(rt.fetch_count, 1)
        for node, orig_mat in zip(rt.objects, orig_mats):
            self.assertIs(node.material, orig_mat)

    def test_mzp_installer_packaging(self) -> None:
        mzp_out = self.tmp_dir / "LumionBridge.mzp"
        built = build_mzp(mzp_out)
        self.assertTrue(built.is_file())
        with zipfile.ZipFile(built, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("mzp.run", names)
            self.assertIn("lumion_bridge_launcher.ms", names)
            self.assertIn("lumion_bridge/builders/exporter.py", names)
            self.assertIn("lumion_bridge/image_engine.py", names)
            self.assertIn("lumion_bridge/assets/lumion_bridge_logo.png", names)
            self.assertIn("lumion_bridge/assets/icons/LumionBridge_24i.bmp", names)
            self.assertIn("lumion_bridge/assets/icons/LumionBridge_24a.bmp", names)
            self.assertIn("lumion_bridge/assets/icons/LumionBridge_16i.bmp", names)
            self.assertIn("lumion_bridge/assets/icons/LumionBridge_16a.bmp", names)

    def test_pivot_modes_and_non_destructive_position_restore(self) -> None:
        from lumion_bridge.config import PivotMode

        rt = MockMaxRuntime()
        root_kitchen = MaxObject(
            "Editable_Poly",
            name="OutdoorKitchen_Root",
            material=MaxObject("CoronaPhysicalMtl", name="Body"),
            pos=Point3(500.0, 300.0, 100.0),
            pivot=Point3(500.0, 300.0, 100.0),
            min=Point3(400.0, 250.0, 100.0),
            max=Point3(600.0, 350.0, 220.0),
            scale=Point3(1, 1, 1),
            parent=None,
        )
        child_faucet = MaxObject(
            "Editable_Poly",
            name="Faucet_Child",
            material=MaxObject("CoronaPhysicalMtl", name="Chrome"),
            pos=Point3(520.0, 310.0, 180.0),
            pivot=Point3(520.0, 310.0, 180.0),
            scale=Point3(1, 1, 1),
            parent=root_kitchen,
        )
        # Distant sun should NOT trigger FAR_FROM_ORIGIN warning
        distant_sun = MaxObject("CoronaSun", name="CoronaSun01", pos=Point3(999999.0, 0.0, 500000.0))

        rt.objects = [root_kitchen, child_faucet, distant_sun]
        rt.selection = [root_kitchen, child_faucet]

        bridge = MaxRuntimeBridge(rt)
        settings = ExportSettings(
            output_dir=self.tmp_dir / "pivot_test",
            export_format=ExportFormat.FBX,
            export_selected_only=True,
            pivot_mode=PivotMode.SELECTED_PIVOT,
            non_destructive=True,
        )
        exporter = LumionBridgeExporter(bridge, settings)

        # Verify distant sun is ignored in full-scene audit
        full_audit = LumionBridgeExporter(
            bridge, ExportSettings(output_dir=self.tmp_dir / "audit", export_selected_only=False)
        ).inspect_scene()
        self.assertEqual(full_audit.geometry.far_from_origin_nodes, [])

        # Export using SELECTED_PIVOT -> root shifted by (-500, -300, -100), child NOT double-shifted,
        # and original pos restored cleanly afterwards!
        res = exporter.export()
        self.assertTrue(any("selected_pivot" in a and "-500.0, -300.0, -100.0" in a for a in res.hygiene_actions))
        self.assertEqual((root_kitchen.pos.x, root_kitchen.pos.y, root_kitchen.pos.z), (500.0, 300.0, 100.0))

    def test_pyside2_string_enum_coercion(self) -> None:
        """PySide2 QComboBox.currentData() returns plain str for (str, Enum) subclasses."""
        from lumion_bridge.config import PivotMode

        s = ExportSettings(
            output_dir=str(self.tmp_dir / "pyside2_str"),  # type: ignore
            lumion_target="lumion_2023_plus",  # type: ignore
            export_format="fbx",  # type: ignore
            pivot_mode="selected_pivot",  # type: ignore
        )
        self.assertIsInstance(s.lumion_target, LumionTarget)
        self.assertIsInstance(s.export_format, ExportFormat)
        self.assertIsInstance(s.pivot_mode, PivotMode)
        self.assertEqual(s.export_format.value, "fbx")

    def test_pymxs_fresh_wrappers_closed_group_and_gltf_material_wiring(self) -> None:
        """Regression test for v0.1.6 bugs:
        1. pymxs allocates a fresh wrapper (different Python id()) on EVERY node.material / node.parent access.
        2. Materials MUST actually be replaced with glTFMaterial (not left as CoronaLegacyMtl -> black!).
        3. Closed Group (GroupHead + child meshes) MUST NOT double-translate children, and GroupHead pivot MUST land at (0,0,0).
        4. glTFMaterial with baseColorMap MUST have white baseColor (255,255,255) even when source diffuse was dark.
        5. glTFMaterial MUST wire individual grayscale roughnessMap (leaving metalnessMap=None for dielectrics).
        """
        from lumion_bridge.config import PivotMode

        # Enable real pymxs fresh-wrapper simulation!
        rt = MockMaxRuntime(simulate_pymxs_wrappers=True)

        # Dark-diffuse textured CoronaLegacyMtl (like real concrete_01 / black_metal_dirt!)
        concrete_mat = MaxObject(
            "CoronaLegacyMtl",
            name="concrete 01",
            colorDiffuse=MaxColor(15, 15, 15),  # Very dark fallback color!
            levelDiffuse=1.0,
            texmapDiffuse=MaxObject("CoronaBitmap", filename=str(self.wood_albedo)),
            texmapOnDiffuse=True,
            reflectGlossiness=0.6,
            texmapReflectGlossiness=MaxObject("CoronaBitmap", filename=str(self.brass_gloss)),
            texmapOnReflectGlossiness=True,
            fresnelIor=5.0,
        )
        wood_mat = MaxObject(
            "CoronaLegacyMtl",
            name="wood planks",
            colorDiffuse=MaxColor(20, 10, 5),
            levelDiffuse=1.0,
            texmapDiffuse=MaxObject("CoronaBitmap", filename=str(self.wood_albedo)),
            texmapOnDiffuse=True,
        )
        multi = MaxObject(
            "Multimaterial",
            name="KitchenMulti",
            materialList=[concrete_mat, wood_mat],
            materialIDList=[1, 2],
        )

        # Closed 3ds Max Group: GroupHead pivot at bottom-center (896.0, -51.0, 104.0)
        group_head = MaxObject(
            "Dummy",
            name="OutdoorKitchen_Group",
            _is_group_head=True,
            material=None,
            pos=Point3(896.0, -51.0, 104.0),
            pivot=Point3(896.0, -51.0, 104.0),
            scale=Point3(1, 1, 1),
            parent=None,
        )
        child_counter = MaxObject(
            "Editable_Poly",
            name="CounterMesh",
            material=concrete_mat,
            pos=Point3(896.0, -51.0, 190.0),
            pivot=Point3(896.0, -51.0, 190.0),
            scale=Point3(1, 1, 1),
            parent=group_head,
        )
        child_cabinet = MaxObject(
            "Editable_Poly",
            name="CabinetMesh",
            material=multi,
            pos=Point3(920.0, -30.0, 140.0),
            pivot=Point3(920.0, -30.0, 140.0),
            scale=Point3(1, 1, 1),
            parent=group_head,
        )

        rt.objects = [group_head, child_counter, child_cabinet]
        # Selecting a closed Group in 3ds Max selects BOTH the GroupHead and its member meshes
        rt.selection = [group_head, child_counter, child_cabinet]

        bridge = MaxRuntimeBridge(rt)
        settings = ExportSettings(
            output_dir=self.tmp_dir / "pymxs_group_glb",
            scene_name="outdoor_kitchen",
            lumion_target=LumionTarget.LUMION_PBR,
            export_format=ExportFormat.GLB,
            export_selected_only=True,
            pivot_mode=PivotMode.SELECTED_PIVOT,
            non_destructive=True,
        )
        exporter = LumionBridgeExporter(bridge, settings)
        result = exporter.export()
        self.assertTrue(result.success)

        # Verify what was ACTUALLY exported at exportFile() time!
        by_name = {entry["name"]: entry for entry in rt.exported_scene_snapshot}

        # 1. Pivot check: GroupHead pivot MUST be at exact (0, 0, 0), and children shifted ONCE (not twice!)
        self.assertEqual(by_name["OutdoorKitchen_Group"]["pivot"], (0.0, 0.0, 0.0))
        self.assertEqual(by_name["CounterMesh"]["pos"], (0.0, 0.0, 86.0))
        self.assertEqual(by_name["CabinetMesh"]["pos"], (24.0, 21.0, 36.0))

        # 2. Material replacement check: CounterMesh MUST have glTFMaterial (NOT CoronaLegacyMtl!)
        self.assertEqual(by_name["CounterMesh"]["material_class"], "glTFMaterial")
        exported_concrete = by_name["CounterMesh"]["material"]
        # BaseColor MUST be white (255,255,255) because baseColorMap is wired!
        self.assertEqual((exported_concrete.baseColor.r, exported_concrete.baseColor.g, exported_concrete.baseColor.b), (255, 255, 255))
        self.assertIsNotNone(exported_concrete.baseColorMap)
        self.assertTrue(Path(exported_concrete.baseColorMap.filename).is_file())
        # RoughnessMap wired individually; metalnessMap MUST be None for dielectric (no RGB ORM bleed!)
        self.assertIsNotNone(exported_concrete.roughnessMap)
        self.assertIsNone(exported_concrete.metalnessMap)
        self.assertEqual(exported_concrete.metalness, 0.0)

        # 3. Multi/Sub-Object sub-materials MUST also be converted to glTFMaterial!
        self.assertEqual(by_name["CabinetMesh"]["material_class"], "Multimaterial")
        exported_multi = by_name["CabinetMesh"]["material"]
        self.assertEqual(rt.classOf(exported_multi.materialList[0]), "glTFMaterial")
        self.assertEqual(rt.classOf(exported_multi.materialList[1]), "glTFMaterial")

        # 4. Non-destructive restore check: original Group position & CoronaLegacyMtl restored cleanly!
        self.assertEqual((group_head.pos.x, group_head.pos.y, group_head.pos.z), (896.0, -51.0, 104.0))
        self.assertEqual((child_counter.pos.x, child_counter.pos.y, child_counter.pos.z), (896.0, -51.0, 190.0))
        self.assertEqual(rt.classOf(child_counter.material), "CoronaLegacyMtl")

        # 5. Clean export folder check: ONLY outdoor_kitchen.glb and _LumionBridge_Data/ at top level!
        top_entries = sorted(p.name for p in (self.tmp_dir / "pymxs_group_glb").iterdir())
        self.assertEqual(top_entries, ["_LumionBridge_Data", "outdoor_kitchen.glb"])
        support_path = Path(result.support_dir)
        self.assertTrue((support_path / "Maps").is_dir())
        self.assertTrue((support_path / "outdoor_kitchen_lumion_manifest.json").is_file())
        self.assertTrue((support_path / "lumion_bridge_debug.log").is_file())
        self.assertTrue((support_path / "outdoor_kitchen.glb.log").is_file())

    def test_dae_collada_configuration_and_empty_selection_guard(self) -> None:
        rt = self._build_mixed_archviz_scene()
        rt.selection = []  # Nothing selected!
        bridge = MaxRuntimeBridge(rt)

        # 1. Empty selection with export_selected_only=True MUST fail early with a helpful message
        empty_settings = ExportSettings(
            output_dir=self.tmp_dir / "dae_empty",
            scene_name="fire place 10",
            export_format=ExportFormat.DAE,
            export_selected_only=True,
        )
        with self.assertRaises(ValueError):
            LumionBridgeExporter(bridge, empty_settings).export()

        # 2. Valid Collada DAE export configures ColladaTriangulate, ColladaSingleMatrix, EmbedTextures=False
        #    and normalizes file:/// URIs into clean relative POSIX paths without spaces!
        rt.selection = [rt._objects[0]]
        dae_settings = ExportSettings(
            output_dir=self.tmp_dir / "dae_ok",
            scene_name="fire place 10",
            export_format=ExportFormat.DAE,
            export_selected_only=True,
        )
        res = LumionBridgeExporter(bridge, dae_settings).export()
        self.assertTrue(res.success)
        self.assertTrue(rt.fbx_params.get("ColladaTriangulate"))
        self.assertTrue(rt.fbx_params.get("ColladaSingleMatrix"))
        self.assertFalse(rt.fbx_params.get("EmbedTextures"))
        # Support folder name must have underscores (no spaces) for Collada URI safety
        self.assertNotIn(" ", Path(res.support_dir).name)
        dae_xml = Path(res.output_file).read_text(encoding="utf-8")
        self.assertIn("<init_from>_LumionBridge_Data/fire_place_10/Maps/Oak_BaseColor.jpg</init_from>", dae_xml)


if __name__ == "__main__":
    unittest.main()
