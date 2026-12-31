"""Non-destructive 3ds Max scene snapshot, geometry audit, pivot alignment, and Lumion hygiene."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Set, Tuple

from .config import ExportSettings, PivotMode
from .ir import CanonicalPBRMaterial, Diagnostic, DiagnosticSeverity
from .max_bridge import MaxRuntimeBridge


PROXY_CLASSES = {
    "coronaproxy",
    "cproxy",
    "vrayproxy",
    "fstormproxy",
}

SCATTER_CLASSES = {
    "chaosscatter",
    "coronascatter",
    "forest_pro",
    "forestpro",
    "fstormscatter",
    "railclone_pro",
}

NON_GEOMETRY_SUPERCLASSES = {
    "camera",
    "light",
    "spacewarpobject",
}


@dataclass
class GeometryAudit:
    """Summary of geometry & scene issues that affect Lumion imports."""

    total_nodes: int = 0
    negative_scale_nodes: List[str] = field(default_factory=list)
    proxy_nodes: List[str] = field(default_factory=list)
    scatter_nodes: List[str] = field(default_factory=list)
    far_from_origin_nodes: List[str] = field(default_factory=list)
    diagnostics: List[Diagnostic] = field(default_factory=list)


class NonDestructiveSession:
    """Context manager guaranteeing the artist's 3ds Max scene is restored after export.

    Fixes Lime Exporter's #1 pain point (in-place destructive scene mutation).
    Uses 3ds Max's native Hold/Fetch buffer when enabled.
    """

    def __init__(self, bridge: MaxRuntimeBridge, enabled: bool = True) -> None:
        self.bridge = bridge
        self.enabled = enabled
        self._held = False

    def __enter__(self) -> "NonDestructiveSession":
        if self.enabled:
            self.bridge.rt.holdMaxFile()
            self._held = True
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if self._held:
            try:
                self.bridge.rt.fetchMaxFile(quiet=True)
            finally:
                self._held = False
        return False


def sanitize_and_deduplicate_material_names(
    materials: List[CanonicalPBRMaterial],
    settings: ExportSettings,
) -> None:
    """Ensure every exported material has a clean, unique name.

    CRITICAL for Lumion: Lumion automatically merges all surfaces that share the
    exact same material name into one editable slot.
    """
    used: Set[str] = set()
    for idx, mat in enumerate(materials, start=1):
        raw = (mat.name or f"Material_{idx:03d}").strip()
        cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", raw).strip("_") or f"Material_{idx:03d}"

        if settings.prefix_glass_materials and mat.is_glass and not cleaned.lower().startswith("glass_"):
            cleaned = f"Glass_{cleaned}"
        elif (
            settings.prefix_emissive_materials
            and mat.emissive_intensity > 0.05
            and not cleaned.lower().startswith("emissive_")
        ):
            cleaned = f"Emissive_{cleaned}"

        candidate = cleaned
        if settings.deduplicate_material_names:
            suffix = 2
            while candidate.lower() in used:
                candidate = f"{cleaned}_{suffix:02d}"
                suffix += 1
        used.add(candidate.lower())
        mat.sanitized_name = candidate


def _is_non_geometry_node(bridge: MaxRuntimeBridge, node: Any) -> bool:
    """Skip cameras, lights, targets, and space warps during geometry origin checks."""
    cls_low = bridge.class_name(node).lower()
    if any(tok in cls_low for tok in ("camera", "light", "sun", "targetobject")):
        return True
    try:
        scls = str(bridge.rt.superClassOf(node)).lower()
        if scls in NON_GEOMETRY_SUPERCLASSES:
            return True
    except Exception:
        pass
    return False


def audit_scene_geometry(bridge: MaxRuntimeBridge, selected_only: bool = False) -> GeometryAudit:
    """Non-destructive geometry audit flagging common 3ds Max -> Lumion failure modes."""
    audit = GeometryAudit()
    nodes = bridge.get_scene_nodes(selected_only=selected_only)
    audit.total_nodes = len(nodes)

    for node in nodes:
        if _is_non_geometry_node(bridge, node):
            continue

        node_name = str(bridge.get_prop(node, "name", "UnnamedNode"))
        cls_low = bridge.class_name(node).lower()

        if cls_low in PROXY_CLASSES:
            audit.proxy_nodes.append(node_name)
        elif cls_low in SCATTER_CLASSES:
            audit.scatter_nodes.append(node_name)

        # Check negative scale (causes inverted inside-out normals in Lumion!)
        scale = bridge.get_prop(node, "scale")
        if scale is not None and hasattr(scale, "x") and hasattr(scale, "y") and hasattr(scale, "z"):
            det = float(scale.x) * float(scale.y) * float(scale.z)
            if det < 0.0:
                audit.negative_scale_nodes.append(node_name)

        # Check distance from world origin (0,0,0) — Lumion places insertion point at Max (0,0,0)
        pos = bridge.get_prop(node, "pos")
        if pos is not None and hasattr(pos, "x") and hasattr(pos, "y") and hasattr(pos, "z"):
            dist = math.sqrt(float(pos.x) ** 2 + float(pos.y) ** 2 + float(pos.z) ** 2)
            if dist > 50000.0:
                audit.far_from_origin_nodes.append(node_name)

    if audit.negative_scale_nodes:
        audit.diagnostics.append(
            Diagnostic(
                severity=DiagnosticSeverity.WARNING,
                code="NEGATIVE_SCALE_NODES",
                message=f"{len(audit.negative_scale_nodes)} object(s) have negative scale (mirrored transforms).",
                suggestion="Lumion renders mirrored negative-scale meshes inside-out. Keep 'Fix Negative Scale (Reset XForm)' enabled.",
            )
        )
    if audit.proxy_nodes:
        audit.diagnostics.append(
            Diagnostic(
                severity=DiagnosticSeverity.WARNING,
                code="RENDERER_PROXIES_DETECTED",
                message=f"{len(audit.proxy_nodes)} renderer proxy object(s) detected ({', '.join(audit.proxy_nodes[:3])}).",
                suggestion="Enable 'Convert Proxies to Mesh' to export full geometry to Lumion (watch polygon budget).",
            )
        )
    if audit.scatter_nodes:
        audit.diagnostics.append(
            Diagnostic(
                severity=DiagnosticSeverity.WARNING,
                code="SCATTER_SYSTEMS_DETECTED",
                message=f"{len(audit.scatter_nodes)} scatter/instancer object(s) detected.",
                suggestion="Convert scatters to meshes or replace vegetation with native Lumion Library trees for best FPS.",
            )
        )
    if audit.far_from_origin_nodes:
        audit.diagnostics.append(
            Diagnostic(
                severity=DiagnosticSeverity.INFO,
                code="FAR_FROM_ORIGIN",
                message=f"{len(audit.far_from_origin_nodes)} geometry object(s) sit far from 3ds Max world origin (0,0,0).",
                suggestion="Use 'Selected Object Pivot' or 'Bottom-Center' under Lumion Pivot so the handle snaps cleanly to your model.",
            )
        )
    return audit


def _compute_pivot_offset(
    bridge: MaxRuntimeBridge,
    nodes: List[Any],
    pivot_mode: PivotMode,
) -> Optional[Tuple[float, float, float]]:
    """Compute the world-space (x, y, z) reference point to align to (0, 0, 0) for Lumion."""
    if pivot_mode == PivotMode.WORLD_ORIGIN:
        return None

    geom_nodes = [n for n in nodes if not _is_non_geometry_node(bridge, n)]
    if not geom_nodes:
        return None

    # Mode 1: Active Selected Object's 3ds Max Pivot (keeps the artist's exact component pivot!)
    if pivot_mode == PivotMode.SELECTED_PIVOT:
        sel = bridge.get_scene_nodes(selected_only=True)
        sel_geom = [n for n in sel if not _is_non_geometry_node(bridge, n)]
        # Prefer top-level group head / first selected object's pivot
        targets = sel_geom if sel_geom else geom_nodes
        roots = _filter_top_level_roots(bridge, targets)
        group_heads = [r for r in roots if bridge.is_group_head(r)]
        pivot_roots = group_heads if group_heads else (roots if roots else targets)
        primary = pivot_roots[0]

        if len(pivot_roots) == 1:
            piv = bridge.get_prop(primary, "pivot") or bridge.get_prop(primary, "pos")
            if piv is not None and hasattr(piv, "x"):
                return (float(piv.x), float(piv.y), float(piv.z))

        # Multiple separate ungrouped roots selected -> average XY pivot, lowest Z pivot
        xs, ys, zs = [], [], []
        for r in pivot_roots:
            piv = bridge.get_prop(r, "pivot") or bridge.get_prop(r, "pos")
            if piv is not None and hasattr(piv, "x"):
                xs.append(float(piv.x))
                ys.append(float(piv.y))
                zs.append(float(piv.z))
        if xs:
            return (sum(xs) / len(xs), sum(ys) / len(ys), min(zs))
        return None

    # Mode 2: Bottom-Center of combined bounding box (snaps flush onto Lumion floor/ground)
    if pivot_mode == PivotMode.BOTTOM_CENTER:
        min_x = min_y = min_z = float("inf")
        max_x = max_y = float("-inf")
        found_bounds = False

        for n in geom_nodes:
            bmin = bridge.get_prop(n, "min")
            bmax = bridge.get_prop(n, "max")
            if bmin is not None and bmax is not None and hasattr(bmin, "x") and hasattr(bmax, "x"):
                min_x = min(min_x, float(bmin.x))
                min_y = min(min_y, float(bmin.y))
                min_z = min(min_z, float(bmin.z))
                max_x = max(max_x, float(bmax.x))
                max_y = max(max_y, float(bmax.y))
                found_bounds = True

        if found_bounds:
            return ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5, min_z)

        # Fallback to node positions if bounds unavailable
        xs, ys, zs = [], [], []
        for n in geom_nodes:
            p = bridge.get_prop(n, "pos")
            if p is not None and hasattr(p, "x"):
                xs.append(float(p.x))
                ys.append(float(p.y))
                zs.append(float(p.z))
        if xs:
            return ((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, min(zs))

    return None


def _filter_top_level_roots(bridge: MaxRuntimeBridge, nodes: List[Any]) -> List[Any]:
    """Return only nodes whose parent is NOT also in `nodes` (prevents double-translating hierarchies).

    Uses 3ds Max's persistent AnimHandle (NOT Python `id()`) because `node.parent` returns a
    fresh pymxs wrapper object on every property read!
    """
    node_handles = {bridge.anim_handle(n) for n in nodes if n is not None}
    roots: List[Any] = []
    seen_roots: Set[int] = set()
    for n in nodes:
        if n is None:
            continue
        nh = bridge.anim_handle(n)
        if nh in seen_roots:
            continue
        parent = bridge.get_prop(n, "parent")
        has_exported_ancestor = False
        visited = 0
        while parent is not None and visited < 64:
            if bridge.anim_handle(parent) in node_handles:
                has_exported_ancestor = True
                break
            parent = bridge.get_prop(parent, "parent")
            visited += 1
        if not has_exported_ancestor:
            seen_roots.add(nh)
            roots.append(n)
    return roots


def prepare_geometry_for_lumion(
    bridge: MaxRuntimeBridge,
    settings: ExportSettings,
    audit: GeometryAudit,
) -> List[str]:
    """Apply safe staging-pass geometry fixes inside the NonDestructiveSession."""
    actions: List[str] = []
    rt = bridge.rt
    nodes = bridge.get_scene_nodes(selected_only=settings.export_selected_only)

    # 1. Fix negative scale transforms (Reset XForm) — NEVER run on GroupHead/Dummy helpers!
    if settings.fix_negative_scale_xform and audit.negative_scale_nodes:
        fixed = 0
        neg_set = set(audit.negative_scale_nodes)
        for node in nodes:
            if bridge.is_group_head(node) or bridge.class_name(node).lower() == "dummy":
                continue
            if str(bridge.get_prop(node, "name", "")) in neg_set:
                try:
                    rt.resetXForm(node)
                    rt.collapseStack(node)
                    fixed += 1
                except Exception:
                    continue
        if fixed:
            actions.append(f"Reset XForm on {fixed} negative-scale node(s)")

    # 2. Optional proxy-to-mesh conversion
    if settings.collapse_proxies and audit.proxy_nodes:
        converted = 0
        proxy_set = set(audit.proxy_nodes)
        for node in nodes:
            if str(bridge.get_prop(node, "name", "")) in proxy_set:
                try:
                    bridge.set_prop(node, ("previzType", "display", "displayMode"), 2)
                    rt.convertToMesh(node)
                    converted += 1
                except Exception:
                    continue
        if converted:
            actions.append(f"Collapsed {converted} proxy node(s) to editable mesh")

    # 3. Align chosen Lumion Pivot / Insertion Point to 3ds Max world (0, 0, 0)
    effective_mode = (
        PivotMode.BOTTOM_CENTER
        if settings.center_pivot_at_origin and settings.pivot_mode == PivotMode.WORLD_ORIGIN
        else settings.pivot_mode
    )
    offset = _compute_pivot_offset(bridge, nodes, effective_mode)
    if offset is not None:
        ox, oy, oz = offset
        if abs(ox) > 1e-4 or abs(oy) > 1e-4 or abs(oz) > 1e-4:
            roots = _filter_top_level_roots(bridge, nodes)
            moved = 0
            delta = rt.Point3(-ox, -oy, -oz)
            for r in roots:
                try:
                    # rt.move applies an exact world-space translation delta cleanly across
                    # closed Groups & parent-child hierarchies without disturbing local pivots.
                    if hasattr(rt, "move"):
                        rt.move(r, delta)
                        moved += 1
                        continue
                except Exception:
                    pass
                pos = bridge.get_prop(r, "pos")
                if pos is not None and hasattr(pos, "x"):
                    try:
                        bridge.set_prop(
                            r,
                            "pos",
                            rt.Point3(float(pos.x) - ox, float(pos.y) - oy, float(pos.z) - oz),
                        )
                        moved += 1
                    except Exception:
                        continue
            if moved:
                actions.append(
                    f"Aligned Lumion Insertion Point via {effective_mode.value} "
                    f"(shifted {moved} root(s) by {-ox:.1f}, {-oy:.1f}, {-oz:.1f})"
                )

    # 4. Lumion animation frame rate (Lumion expects 25 FPS for animated FBX)
    if settings.include_animations and settings.animation_fps > 0:
        try:
            rt.frameRate = settings.animation_fps
            actions.append(f"Set staging frameRate={settings.animation_fps} FPS for Lumion")
        except Exception:
            pass

    return actions
