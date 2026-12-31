"""Version-resilient abstraction layer over 3ds Max's pymxs runtime.

Allows all plugin modules to run natively inside 3ds Max (2020-2027) AND under
headless Python unit tests via an injected mock runtime.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Sequence, Tuple

from .ir import ColorRGB


class MaxRuntimeBridge:
    """Safe wrapper around pymxs.runtime with dynamic ParamBlock property helpers."""

    def __init__(self, rt: Any = None) -> None:
        if rt is None:
            try:
                import pymxs  # type: ignore

                rt = pymxs.runtime
            except ImportError as exc:
                raise RuntimeError(
                    "pymxs is not available. Run inside 3ds Max or inject a mock runtime."
                ) from exc
        self.rt = rt

    # ------------------------------------------------------------------
    # Dynamic class & property inspection (renderer version resilient!)
    # ------------------------------------------------------------------
    def class_name(self, obj: Any) -> str:
        """Return the 3ds Max class name (e.g. 'CoronaPhysicalMtl', 'VRayMtl')."""
        if obj is None:
            return "None"
        try:
            cls = self.rt.classOf(obj)
            return str(cls)
        except Exception:
            return type(obj).__name__

    def has_prop(self, obj: Any, prop_name: str) -> bool:
        if obj is None:
            return False
        try:
            return bool(self.rt.isProperty(obj, prop_name))
        except Exception:
            return hasattr(obj, prop_name)

    def get_prop(
        self,
        obj: Any,
        candidates: Sequence[str] | str,
        default: Any = None,
    ) -> Any:
        """Read the first available property from a list of versioned candidate names.

        Corona, V-Ray, and FStorm occasionally rename ParamBlock2 properties across
        major releases. Passing ordered candidate names prevents crashes on older or
        newer renderer DLLs.
        """
        if obj is None:
            return default
        names = (candidates,) if isinstance(candidates, str) else candidates
        for name in names:
            if self.has_prop(obj, name):
                try:
                    val = self.rt.getProperty(obj, name)
                    if val is not None:
                        return val
                except Exception:
                    try:
                        val = getattr(obj, name)
                        if val is not None:
                            return val
                    except Exception:
                        continue
        return default

    def set_prop(self, obj: Any, candidates: Sequence[str] | str, value: Any) -> bool:
        """Set the first matching property name on a 3ds Max object."""
        if obj is None:
            return False
        names = (candidates,) if isinstance(candidates, str) else candidates
        for name in names:
            if self.has_prop(obj, name):
                try:
                    self.rt.setProperty(obj, name, value)
                    return True
                except Exception:
                    try:
                        setattr(obj, name, value)
                        return True
                    except Exception:
                        continue
        return False

    def get_prop_names(self, obj: Any) -> List[str]:
        if obj is None:
            return []
        try:
            return [str(p) for p in self.rt.getPropNames(obj)]
        except Exception:
            return [k for k in dir(obj) if not k.startswith("_")]

    # ------------------------------------------------------------------
    # Value normalization helpers
    # ------------------------------------------------------------------
    @staticmethod
    def to_color_rgb(val: Any, default: ColorRGB = (0.5, 0.5, 0.5)) -> ColorRGB:
        """Convert a 3ds Max Color (0..255), Point3 (0..1), or tuple to normalized [0..1] RGB."""
        if val is None:
            return default
        if isinstance(val, (tuple, list)) and len(val) >= 3:
            r, g, b = float(val[0]), float(val[1]), float(val[2])
            if max(r, g, b) > 1.0:
                return (_clamp01(r / 255.0), _clamp01(g / 255.0), _clamp01(b / 255.0))
            return (_clamp01(r), _clamp01(g), _clamp01(b))
        # 3ds Max Color object (.r, .g, .b in 0..255)
        if hasattr(val, "r") and hasattr(val, "g") and hasattr(val, "b"):
            r, g, b = float(val.r), float(val.g), float(val.b)
            scale = 255.0 if max(r, g, b) > 1.0 or getattr(val, "_is_max_255", True) else 1.0
            # Guard against 0..255 Color(0,0,0) vs Color(1,1,1): Max Color is always 0..255
            if scale == 255.0:
                return (_clamp01(r / 255.0), _clamp01(g / 255.0), _clamp01(b / 255.0))
            return (_clamp01(r), _clamp01(g), _clamp01(b))
        # 3ds Max Point3 (.x, .y, .z in 0..1)
        if hasattr(val, "x") and hasattr(val, "y") and hasattr(val, "z"):
            return (_clamp01(float(val.x)), _clamp01(float(val.y)), _clamp01(float(val.z)))
        return default

    @staticmethod
    def to_float(val: Any, default: float = 0.0) -> float:
        if val is None:
            return default
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def to_bool(val: Any, default: bool = False) -> bool:
        if val is None:
            return default
        return bool(val)

    @staticmethod
    def luminance(rgb: ColorRGB) -> float:
        return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]

    @staticmethod
    def scale_color(rgb: ColorRGB, factor: float) -> ColorRGB:
        return (
            _clamp01(rgb[0] * factor),
            _clamp01(rgb[1] * factor),
            _clamp01(rgb[2] * factor),
        )

    # ------------------------------------------------------------------
    # Stable 3ds Max AnimHandle Identity (CRITICAL for pymxs!)
    # ------------------------------------------------------------------
    def anim_handle(self, obj: Any) -> int:
        """Return a stable unique integer ID for any 3ds Max Animatable (node, material, texmap).

        In 3ds Max pymxs, accessing `node.material`, `node.parent`, or a `Multimaterial`
        sub-material creates a fresh Python MXSWrapperBase object on every call, so Python's
        `id(obj)` NEVER matches across calls! `rt.getHandleByAnim(obj)` returns 3ds Max's
        persistent native C++ AnimHandle which stays identical across all Python wrappers.
        """
        if obj is None:
            return 0
        try:
            handle = int(self.rt.getHandleByAnim(obj))
            if handle:
                return handle
        except Exception:
            pass
        return id(obj)

    def is_group_head(self, node: Any) -> bool:
        """Return True if `node` is a 3ds Max GroupHead dummy."""
        if node is None:
            return False
        try:
            return bool(self.rt.isGroupHead(node))
        except Exception:
            return bool(getattr(node, "_is_group_head", False))

    # ------------------------------------------------------------------
    # Scene access helpers
    # ------------------------------------------------------------------
    def get_scene_nodes(self, selected_only: bool = False) -> List[Any]:
        nodes: Iterable[Any] = self.rt.selection if selected_only else self.rt.objects
        return list(nodes)

    def collect_scene_materials(self, selected_only: bool = False) -> List[Any]:
        """Collect all unique top-level materials assigned to scene geometry."""
        seen_handles = set()
        materials: List[Any] = []
        for node in self.get_scene_nodes(selected_only=selected_only):
            mat = self.get_prop(node, "material")
            if mat is not None:
                handle = self.anim_handle(mat)
                if handle not in seen_handles:
                    seen_handles.add(handle)
                    materials.append(mat)
        return materials

    def resolve_asset_path(self, raw_path: Optional[str]) -> Optional[str]:
        """Resolve relative or Max asset-tracked file paths into absolute disk paths."""
        if not raw_path:
            return None
        path_str = str(raw_path).strip()
        if not path_str:
            return None
        try:
            resolved = self.rt.mapPaths.getFullFilePath(path_str)
            if resolved:
                return str(resolved)
        except Exception:
            pass
        return path_str

    def render_texmap_to_file(
        self,
        texmap: Any,
        output_path: str,
        width: int = 1024,
        height: int = 1024,
    ) -> bool:
        """Bake any 2D 3ds Max procedural/nested texmap using native renderMap()."""
        if texmap is None:
            return False
        try:
            bmp = self.rt.renderMap(
                texmap,
                size=self.rt.Point2(width, height),
                fileName=output_path,
                display=False,
            )
            if bmp is not None:
                self.rt.save(bmp)
                self.rt.close(bmp)
                return True
        except Exception:
            return False
        return False


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)
