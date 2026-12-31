"""End-to-end LumionBridge Export Orchestrator.

Coordinates:
  1. Pre-flight scene inspection & audit (read-only)
  2. Non-destructive Hold/Fetch staging session
  3. Material parsing (Corona Physical/Legacy, V-Ray, FStorm, Native) -> Canonical PBR IR
  4. Lumion-safe material name sanitization & deduplication
  5. Fast PBR texture flattening, normal synthesis & ORM packing
  6. Target 3ds Max material construction & Multi/Sub-Object remapping
  7. Geometry hygiene (Reset XForm on negative scales, 25 FPS, proxy collapse)
  8. Native 3ds Max export to .GLB, .glTF, .FBX, or .DAE
  9. JSON Export Manifest generation + automatic restoration of original scene
"""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .. import __version__
from ..adapters import AdapterRegistry
from ..config import ExportFormat, ExportSettings
from ..image_engine import ImageEngine
from ..ir import CanonicalPBRMaterial, Diagnostic
from ..max_bridge import MaxRuntimeBridge
from ..scene_hygiene import (
    GeometryAudit,
    NonDestructiveSession,
    audit_scene_geometry,
    prepare_geometry_for_lumion,
    sanitize_and_deduplicate_material_names,
)
from .lumion_material_builder import LumionMaterialBuilder


ProgressCallback = Callable[[int, str], None]


@dataclass
class SceneAuditReport:
    """Read-only pre-flight audit report for the UI and CLI."""

    materials: List[CanonicalPBRMaterial] = field(default_factory=list)
    geometry: GeometryAudit = field(default_factory=GeometryAudit)

    @property
    def all_diagnostics(self) -> List[Diagnostic]:
        diags = list(self.geometry.diagnostics)
        for m in self.materials:
            diags.extend(m.diagnostics)
        return diags

    @property
    def renderer_breakdown(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for m in self.materials:
            key = m.source_renderer.value
            counts[key] = counts.get(key, 0) + 1
        return counts


@dataclass
class ExportResult:
    """Outcome and metrics returned by LumionBridgeExporter.export()."""

    success: bool
    output_file: str
    manifest_file: str
    materials_converted: int
    textures_processed: int
    textures_reused_from_cache: int
    bump_maps_converted_to_normal: int
    hygiene_actions: List[str] = field(default_factory=list)
    diagnostics: List[Diagnostic] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    scene_restored: bool = False
    support_dir: str = ""
    output_size_bytes: int = 0


class LumionBridgeExporter:
    """Main entry point orchestrating scene audit and non-destructive export to Lumion."""

    def __init__(self, bridge: MaxRuntimeBridge, settings: ExportSettings) -> None:
        self.bridge = bridge
        self.settings = settings
        self.registry = AdapterRegistry(bridge)

    def inspect_scene(self) -> SceneAuditReport:
        """Perform a completely read-only audit of all scene materials and geometry."""
        materials, _ = self.registry.collect_and_parse_scene(
            selected_only=self.settings.export_selected_only
        )
        sanitize_and_deduplicate_material_names(materials, self.settings)
        geom = audit_scene_geometry(self.bridge, selected_only=self.settings.export_selected_only)
        return SceneAuditReport(materials=materials, geometry=geom)

    def export(self, progress_cb: Optional[ProgressCallback] = None) -> ExportResult:
        """Execute the full non-destructive export pipeline to Lumion."""
        t0 = time.monotonic()
        self._report(progress_cb, 5, "Inspecting scene materials and geometry...")

        # Guard against exporting an empty 0-polygon file (causes Lumion 'Error importing model')
        if self.settings.export_selected_only:
            if not self.bridge.get_scene_nodes(selected_only=True):
                raise ValueError(
                    "Export Selected Objects Only is checked, but nothing is currently selected in 3ds Max.\n\n"
                    "Select your model(s) in the viewport or uncheck 'Export Selected Objects Only' and try again."
                )

        out_dir = Path(self.settings.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = self.settings.export_format.value
        output_file = out_dir / f"{self.settings.scene_name}.{ext}"

        # Keep the top-level export folder clean: only the exported model is visible!
        # Use underscore-only folder names (no spaces) so Collada (.DAE) texture URIs stay 100% valid.
        if self.settings.organize_support_files:
            safe_scene = re.sub(r"[^A-Za-z0-9_\-]+", "_", self.settings.scene_name).strip("_") or "exported_scene"
            support_dir = out_dir / "_LumionBridge_Data" / safe_scene
            support_dir.mkdir(parents=True, exist_ok=True)
            maps_dir = support_dir / "Maps"
        else:
            support_dir = out_dir
            maps_dir = out_dir / "Maps"

        manifest_file = support_dir / f"{self.settings.scene_name}_lumion_manifest.json"
        debug_log = support_dir / "lumion_bridge_debug.log"

        def _log(msg: str) -> None:
            try:
                with debug_log.open("a", encoding="utf-8") as fh:
                    fh.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
                    fh.flush()
            except Exception:
                pass

        debug_log.write_text(
            f"=== LumionBridge v{__version__} Export Log ({self.settings.export_format.value}) ===\n",
            encoding="utf-8",
        )

        session = NonDestructiveSession(self.bridge, enabled=self.settings.non_destructive)
        _log("Entering NonDestructiveSession (holdMaxFile)...")
        with session:
            _log("1. Parsing scene materials...")
            materials, raw_id_to_ir = self.registry.collect_and_parse_scene(
                selected_only=self.settings.export_selected_only
            )
            sanitize_and_deduplicate_material_names(materials, self.settings)
            geom_audit = audit_scene_geometry(
                self.bridge, selected_only=self.settings.export_selected_only
            )
            _log(f"Parsed {len(materials)} materials, {geom_audit.total_nodes} nodes.")

            # 2. Flatten, convert, and deduplicate all PBR texture maps
            image_engine = ImageEngine(self.settings, bridge=self.bridge, maps_dir=maps_dir)
            _log(
                f"2. ImageEngine initialized (backend={image_engine.stats.get('backend')}, "
                f"max_res={self.settings.max_texture_resolution}, "
                f"optimize_size={self.settings.optimize_file_size})."
            )
            total_mats = max(1, len(materials))
            for idx, mat in enumerate(materials, start=1):
                pct = 10 + int((idx / total_mats) * 45)
                self._report(progress_cb, pct, f"Processing textures ({idx}/{len(materials)}): {mat.sanitized_name}")
                _log(f"  Processing material {idx}/{len(materials)}: {mat.sanitized_name}")
                image_engine.process_material(mat)

            # 3. Build Lumion-ready native 3ds Max materials & reassign across scene
            self._report(progress_cb, 65, "Building Lumion-compatible materials...")
            _log(f"3. Building target materials ({self.settings.resolved_target_material().value})...")
            builder = LumionMaterialBuilder(self.bridge, self.settings)
            builder.apply_converted_materials_to_scene(
                raw_id_to_ir,
                selected_only=self.settings.export_selected_only,
                log_fn=_log,
            )

            # 4. Run staging-pass geometry hygiene
            self._report(progress_cb, 75, "Running Lumion geometry hygiene...")
            _log(f"4. Running geometry hygiene (pivot_mode={self.settings.pivot_mode.value})...")
            hygiene_actions = prepare_geometry_for_lumion(self.bridge, self.settings, geom_audit)
            _log(f"Hygiene actions: {hygiene_actions}")

            # 5. Export file via 3ds Max native exporter
            self._report(progress_cb, 85, f"Exporting {output_file.name}...")
            _log(f"5. Calling 3ds Max exportFile -> {output_file}")
            self._run_max_export(str(output_file))
            _log("Export file written successfully.")

            # Tidy up 3ds Max's auto-generated "<model>.glb.log" into the support subfolder
            if self.settings.organize_support_files:
                max_sidecar_log = Path(f"{output_file}.log")
                if max_sidecar_log.is_file():
                    try:
                        dest_log = support_dir / max_sidecar_log.name
                        if dest_log.exists():
                            dest_log.unlink()
                        shutil.move(str(max_sidecar_log), str(dest_log))
                    except Exception:
                        pass

            # 6. Collect diagnostics and write JSON manifest
            all_diags = list(geom_audit.diagnostics)
            for m in materials:
                all_diags.extend(m.diagnostics)

            elapsed = time.monotonic() - t0
            self._write_manifest(
                manifest_file=manifest_file,
                output_file=output_file,
                materials=materials,
                hygiene_actions=hygiene_actions,
                image_stats=image_engine.stats,
                diagnostics=all_diags,
                elapsed=elapsed,
            )
            _log("6. Manifest written. Restoring original scene via fetchMaxFile...")

        _log("7. Original scene restored. Export finished cleanly.")

        output_size = output_file.stat().st_size if output_file.is_file() else 0
        self._report(progress_cb, 100, "Export complete! Original 3ds Max scene safely restored.")

        return ExportResult(
            success=True,
            output_file=str(output_file),
            manifest_file=str(manifest_file),
            materials_converted=len(materials),
            textures_processed=image_engine.stats["processed"],
            textures_reused_from_cache=image_engine.stats["cache_hits"],
            bump_maps_converted_to_normal=image_engine.stats["bump_to_normal"],
            hygiene_actions=hygiene_actions,
            diagnostics=all_diags,
            elapsed_seconds=round(elapsed, 3),
            scene_restored=self.settings.non_destructive,
            support_dir=str(support_dir),
            output_size_bytes=output_size,
        )

    # ------------------------------------------------------------------
    # 3ds Max Exporter Configuration (FBX / GLB / glTF / DAE)
    # ------------------------------------------------------------------
    def _run_max_export(self, output_path: str) -> None:
        rt = self.bridge.rt
        fmt = self.settings.export_format

        if fmt == ExportFormat.FBX:
            self._configure_fbx_exporter()
        elif fmt == ExportFormat.DAE:
            self._configure_dae_exporter()
        elif fmt in (ExportFormat.GLB, ExportFormat.GLTF):
            self._configure_gltf_exporter()

        rt.exportFile(
            output_path,
            rt.Name("noPrompt"),
            selectedOnly=self.settings.export_selected_only,
        )

        if fmt == ExportFormat.DAE:
            self._sanitize_dae_for_lumion(Path(output_path))

    def _configure_fbx_exporter(self) -> None:
        rt = self.bridge.rt
        try:
            rt.FBXExporterSetParam("SmoothingGroups", True)
            rt.FBXExporterSetParam("NormalsPerPoly", False)
            rt.FBXExporterSetParam("TangentSpaceExport", True)
            rt.FBXExporterSetParam("Triangulate", False)
            rt.FBXExporterSetParam("PreserveEdgeOrientation", True)
            rt.FBXExporterSetParam("EmbedTextures", bool(self.settings.embed_textures))
            rt.FBXExporterSetParam("Animation", bool(self.settings.include_animations))
            rt.FBXExporterSetParam("BakeAnimation", bool(self.settings.include_animations))
            if self.settings.convert_units_to_meters:
                rt.FBXExporterSetParam("ConvertUnit", "m")
            rt.FBXExporterSetParam("UpAxis", "Y")
            rt.FBXExporterSetParam("ASCII", False)
            rt.FBXExporterSetParam("FileVersion", "FBX202000")
        except Exception:
            pass

    def _configure_dae_exporter(self) -> None:
        """Configure 3ds Max's Autodesk Collada (DAEEXP) exporter for Lumion compatibility.

        CRITICAL: Autodesk Collada shares FBXExporterSetParam state with FBX!
        Without ColladaTriangulate=True, ColladaSingleMatrix=True, and EmbedTextures=False,
        Lumion throws 'An error occurred while importing the model' on 3ds Max .DAE files.
        """
        rt = self.bridge.rt
        try:
            rt.FBXExporterSetParam("ResetExport")
        except Exception:
            pass
        try:
            rt.FBXExporterSetParam("ColladaTriangulate", True)
            rt.FBXExporterSetParam("ColladaSingleMatrix", True)
            rt.FBXExporterSetParam("ColladaFrameRate", float(self.settings.animation_fps or 25))
            rt.FBXExporterSetParam("Triangulate", True)
            rt.FBXExporterSetParam("SmoothingGroups", True)
            rt.FBXExporterSetParam("NormalsPerPoly", False)
            rt.FBXExporterSetParam("EmbedTextures", False)
            rt.FBXExporterSetParam("Animation", bool(self.settings.include_animations))
            rt.FBXExporterSetParam("BakeAnimation", bool(self.settings.include_animations))
            if self.settings.convert_units_to_meters:
                rt.FBXExporterSetParam("ConvertUnit", "m")
            rt.FBXExporterSetParam("UpAxis", "Y")
        except Exception:
            pass

    def _configure_gltf_exporter(self) -> None:
        # 3ds Max 2023+ built-in glTF exporter picks up glTFMaterial cleanly
        rt = self.bridge.rt
        try:
            if hasattr(rt, "glTFExporter"):
                rt.glTFExporter.exportSelected = bool(self.settings.export_selected_only)
        except Exception:
            pass

    @staticmethod
    def _sanitize_dae_for_lumion(dae_path: Path) -> None:
        """Normalize Autodesk Collada <init_from> file:// texture paths to clean relative POSIX URIs.

        Autodesk Collada writes `file:///C:/Users/...` paths with unencoded spaces/backslashes
        that can fail in Lumion's Collada XML loader. Converting them to relative paths (like
        `_LumionBridge_Data/scene/Maps/tex.jpg`) matches SketchUp's Lumion-native Collada layout.
        """
        if not dae_path.is_file():
            return
        try:
            raw_text = dae_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return
        if "<COLLADA" not in raw_text and "<collada" not in raw_text:
            return

        from urllib.parse import quote, unquote

        base_dir = dae_path.parent.resolve()

        def _rewrite_init_from(match: re.Match[str]) -> str:
            inner = match.group(1).strip()
            if not inner:
                return match.group(0)
            cleaned = unquote(inner)
            if cleaned.lower().startswith("file:///"):
                rest = cleaned[8:]
                cleaned = rest if (len(rest) >= 2 and rest[1] == ":") else ("/" + rest)
            elif cleaned.lower().startswith("file://"):
                cleaned = cleaned[7:]
            # Normalize Windows/POSIX separators for comparison
            norm = cleaned.replace("\\", "/")
            base_norm = str(base_dir).replace("\\", "/").rstrip("/")
            if norm.lower().startswith(base_norm.lower() + "/"):
                rel = norm[len(base_norm) + 1 :]
                return f"<init_from>{quote(rel, safe='/_-.')}</init_from>"
            # Even if external, percent-encode spaces safely
            if " " in inner:
                return f"<init_from>{inner.replace(' ', '%20')}</init_from>"
            return match.group(0)

        sanitized = re.sub(r"<init_from>([^<]+)</init_from>", _rewrite_init_from, raw_text)
        if sanitized != raw_text:
            try:
                dae_path.write_text(sanitized, encoding="utf-8")
            except Exception:
                pass

    def _write_manifest(
        self,
        *,
        manifest_file: Path,
        output_file: Path,
        materials: List[CanonicalPBRMaterial],
        hygiene_actions: List[str],
        image_stats: Dict[str, int],
        diagnostics: List[Diagnostic],
        elapsed: float,
    ) -> None:
        payload = {
            "plugin": "LumionBridge",
            "version": __version__,
            "output_file": str(output_file),
            "lumion_target": self.settings.lumion_target.value,
            "export_format": self.settings.export_format.value,
            "target_max_material": self.settings.resolved_target_material().value,
            "elapsed_seconds": round(elapsed, 3),
            "image_stats": image_stats,
            "hygiene_actions": hygiene_actions,
            "materials": [
                {
                    "original_name": m.name,
                    "exported_name": m.sanitized_name,
                    "source_renderer": m.source_renderer.value,
                    "source_class": m.source_class_name,
                    "base_color": [round(c, 4) for c in m.base_color],
                    "roughness": round(m.roughness, 4),
                    "metalness": round(m.metalness, 4),
                    "inferred_metal_from_ior": m.inferred_metal_from_ior,
                    "ior": round(m.ior, 3),
                    "reflectivity": round(m.reflectivity, 4),
                    "is_glass": m.is_glass,
                    "opacity": round(m.opacity, 4),
                    "clearcoat": round(m.clearcoat_amount, 4),
                    "emissive_intensity": round(m.emissive_intensity, 4),
                    "double_sided": m.double_sided,
                    "maps": asdict(m.processed_maps),
                }
                for m in materials
            ],
            "diagnostics": [
                {
                    "severity": d.severity.value,
                    "code": d.code,
                    "material": d.material_name,
                    "message": d.message,
                    "suggestion": d.suggestion,
                }
                for d in diagnostics
            ],
        }
        manifest_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def _report(cb: Optional[ProgressCallback], pct: int, msg: str) -> None:
        if cb is not None:
            cb(pct, msg)
