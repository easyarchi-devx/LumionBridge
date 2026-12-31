"""Material adapter registry and recursive Multi/Sub-Object material resolver."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ..ir import CanonicalPBRMaterial, DiagnosticSeverity, SourceRenderer
from ..max_bridge import MaxRuntimeBridge
from .base import BaseMaterialAdapter, TexmapExtractor
from .corona_legacy import CoronaLegacyAdapter
from .corona_physical import CoronaPhysicalAdapter
from .fstorm import FStormAdapter
from .standard_physical import NativeMaxAdapter
from .vray import VRayAdapter


class AdapterRegistry:
    """Dispatches any 3ds Max material (including Multi/Sub-Object) to the right adapter."""

    def __init__(self, bridge: MaxRuntimeBridge) -> None:
        self.bridge = bridge
        self.tex_extractor = TexmapExtractor(bridge)
        self.adapters: List[BaseMaterialAdapter] = [
            CoronaPhysicalAdapter(bridge, self.tex_extractor),
            CoronaLegacyAdapter(bridge, self.tex_extractor),
            VRayAdapter(bridge, self.tex_extractor),
            FStormAdapter(bridge, self.tex_extractor),
            NativeMaxAdapter(bridge, self.tex_extractor),
        ]

    def parse_material(self, mat: Any) -> CanonicalPBRMaterial:
        """Parse a single non-multi material into CanonicalPBRMaterial IR."""
        cls_name = self.bridge.class_name(mat)
        cls_low = cls_name.lower()

        # Handle Shell_Material (commonly created by Render-To-Texture / Bake-To-Texture)
        if cls_low == "shell_material":
            baked = self.bridge.get_prop(mat, ("bakedMaterial", "originalMaterial"))
            if baked is not None:
                return self.parse_material(baked)

        # Handle native DoubleSided wrapper
        if cls_low == "doublesided":
            front = self.bridge.get_prop(mat, "material1")
            if front is not None:
                ir = self.parse_material(front)
                ir.double_sided = True
                return ir

        # Handle MissingMtl (when Corona/V-Ray/FStorm trial DLL is not installed)
        if "missing" in cls_low:
            name = str(self.bridge.get_prop(mat, "name", "MissingMaterial"))
            ir = CanonicalPBRMaterial(
                name=name,
                source_renderer=SourceRenderer.UNKNOWN,
                source_class_name=cls_name,
                raw_material=mat,
            )
            ir.add_diagnostic(
                DiagnosticSeverity.ERROR,
                "MISSING_RENDERER_PLUGIN",
                f"Material '{name}' is a MissingMtl placeholder (source renderer DLL not loaded in 3ds Max).",
                suggestion="Install the free trial/demo version of Corona, V-Ray, or FStorm so 3ds Max can expose material parameters (no paid license needed).",
            )
            return ir

        for adapter in self.adapters:
            if adapter.can_handle(cls_name):
                return adapter.parse(mat, self)

        # Graceful fallback for unsupported custom shader classes
        name = str(self.bridge.get_prop(mat, "name", cls_name))
        ir = CanonicalPBRMaterial(
            name=name,
            source_renderer=SourceRenderer.UNKNOWN,
            source_class_name=cls_name,
            raw_material=mat,
        )
        ir.add_diagnostic(
            DiagnosticSeverity.WARNING,
            "UNSUPPORTED_MATERIAL_CLASS",
            f"Unsupported material class '{cls_name}' fell back to default neutral PBR.",
        )
        return ir

    def collect_and_parse_scene(
        self, selected_only: bool = False
    ) -> Tuple[List[CanonicalPBRMaterial], Dict[int, CanonicalPBRMaterial]]:
        """Walk all scene materials (expanding Multimaterials) and return unique CanonicalPBRMaterials.

        Returns:
            (ordered_ir_list, raw_material_id_to_ir_map)
        """
        top_materials = self.bridge.collect_scene_materials(selected_only=selected_only)
        parsed_by_id: Dict[int, CanonicalPBRMaterial] = {}
        ordered: List[CanonicalPBRMaterial] = []

        def _visit(mat: Any) -> None:
            if mat is None:
                return
            cls_low = self.bridge.class_name(mat).lower()
            if cls_low in ("multimaterial", "multi_sub_object"):
                sub_list = self.bridge.get_prop(mat, "materialList", []) or []
                for sub in sub_list:
                    _visit(sub)
                return

            key = self.bridge.anim_handle(mat)
            if key in parsed_by_id:
                return
            ir = self.parse_material(mat)
            parsed_by_id[key] = ir
            ordered.append(ir)

        for m in top_materials:
            _visit(m)

        return ordered, parsed_by_id
