"""Realistic mock of 3ds Max pymxs.runtime for headless unit & integration testing."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image


class MaxColor:
    """Mimics 3ds Max Color (0..255 r/g/b)."""

    _is_max_255 = True

    def __init__(self, r: float, g: float, b: float) -> None:
        self.r = r
        self.g = g
        self.b = b


class Point2:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y


class Point3:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = x
        self.y = y
        self.z = z


_NEXT_ANIM_HANDLE = 1000


def _alloc_handle() -> int:
    global _NEXT_ANIM_HANDLE
    _NEXT_ANIM_HANDLE += 1
    return _NEXT_ANIM_HANDLE


class MaxObject:
    """Dynamic 3ds Max object/material/texmap stand-in with custom classOf name and persistent AnimHandle."""

    def __init__(self, class_name: str, **props: Any) -> None:
        object.__setattr__(self, "_max_class", class_name)
        object.__setattr__(self, "_anim_handle", _alloc_handle())
        for k, v in props.items():
            object.__setattr__(self, k, v)


class PyMXSWrapper:
    """Simulates real 3ds Max pymxs MXSWrapperBase where EVERY access allocates a fresh Python id()!"""

    def __init__(self, target: MaxObject) -> None:
        object.__setattr__(self, "_target", target)

    def __getattr__(self, name: str) -> Any:
        val = getattr(object.__getattribute__(self, "_target"), name)
        if isinstance(val, MaxObject):
            return PyMXSWrapper(val)
        if isinstance(val, list):
            return [PyMXSWrapper(x) if isinstance(x, MaxObject) else x for x in val]
        return val

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, PyMXSWrapper):
            value = object.__getattribute__(value, "_target")
        setattr(object.__getattribute__(self, "_target"), name, value)


def _unwrap(obj: Any) -> Any:
    while isinstance(obj, PyMXSWrapper):
        obj = object.__getattribute__(obj, "_target")
    return obj


class MockBitmapObj:
    def __init__(self, path: str, width: int, height: int) -> None:
        self.path = path
        self.width = width
        self.height = height


class MockMapPaths:
    def getFullFilePath(self, path: str) -> str:
        return path


class MockMaxRuntime:
    """Headless pymxs.runtime simulator with Hold/Fetch scene snapshots and optional pymxs wrapper proxying."""

    def __init__(self, simulate_pymxs_wrappers: bool = False) -> None:
        self._simulate_wrappers = simulate_pymxs_wrappers
        self._objects: List[MaxObject] = []
        self._selection: List[MaxObject] = []
        self.mapPaths = MockMapPaths()
        self.frameRate: int = 30
        self.fbx_params: Dict[str, Any] = {}
        self.exported_files: List[str] = []
        self.exported_scene_snapshot: List[Dict[str, Any]] = []
        self.reset_xform_calls: List[str] = []
        self.collapsed_meshes: List[str] = []
        self.hold_count = 0
        self.fetch_count = 0
        self._held_snapshot: Any = None
        self.fail_on_export = False

    @property
    def objects(self) -> List[Any]:
        if self._simulate_wrappers:
            return [PyMXSWrapper(o) for o in self._objects]
        return self._objects

    @objects.setter
    def objects(self, value: List[Any]) -> None:
        self._objects = [_unwrap(o) for o in value]

    @property
    def selection(self) -> List[Any]:
        if self._simulate_wrappers:
            return [PyMXSWrapper(o) for o in self._selection]
        return self._selection

    @selection.setter
    def selection(self, value: List[Any]) -> None:
        self._selection = [_unwrap(o) for o in value]

    # ------------------------------------------------------------------
    # Reflection & Property API
    # ------------------------------------------------------------------
    def classOf(self, obj: Any) -> str:
        raw = _unwrap(obj)
        return getattr(raw, "_max_class", type(raw).__name__)

    def getHandleByAnim(self, obj: Any) -> int:
        raw = _unwrap(obj)
        return int(getattr(raw, "_anim_handle", 0))

    def isGroupHead(self, obj: Any) -> bool:
        raw = _unwrap(obj)
        return bool(getattr(raw, "_is_group_head", False))

    def isProperty(self, obj: Any, name: str) -> bool:
        return hasattr(_unwrap(obj), name)

    def getProperty(self, obj: Any, name: str) -> Any:
        val = getattr(_unwrap(obj), name)
        if self._simulate_wrappers and isinstance(val, MaxObject):
            return PyMXSWrapper(val)
        if self._simulate_wrappers and isinstance(val, list):
            return [PyMXSWrapper(x) if isinstance(x, MaxObject) else x for x in val]
        return val

    def setProperty(self, obj: Any, name: str, value: Any) -> None:
        setattr(_unwrap(obj), name, _unwrap(value))

    def getPropNames(self, obj: Any) -> List[str]:
        raw = _unwrap(obj)
        return [k for k in vars(raw).keys() if not k.startswith("_")]

    def Name(self, s: str) -> str:
        return s

    def Color(self, r: float, g: float, b: float) -> MaxColor:
        return MaxColor(r, g, b)

    def Point2(self, x: float, y: float) -> Point2:
        return Point2(x, y)

    def Point3(self, x: float, y: float, z: float) -> Point3:
        return Point3(x, y, z)

    # ------------------------------------------------------------------
    # Target Material & Map Constructors
    # ------------------------------------------------------------------
    def PhysicalMaterial(self, name: str = "Physical") -> MaxObject:
        return MaxObject(
            "PhysicalMaterial",
            name=name,
            material_mode=0,
            base_weight=1.0,
            base_color=MaxColor(128, 128, 128),
            base_color_map=None,
            base_color_map_on=False,
            inv_roughness=False,
            roughness=0.5,
            roughness_map=None,
            roughness_map_on=False,
            metalness=0.0,
            metalness_map=None,
            metalness_map_on=False,
            reflectivity=0.5,
            trans_ior=1.52,
            bump_map=None,
            bump_map_on=False,
            bump_map_amt=0.3,
            displacement_map=None,
            displacement_map_on=False,
            transparency=0.0,
            trans_color=MaxColor(255, 255, 255),
            thin_walled=False,
            cutout_map=None,
            cutout_map_on=False,
            coating=0.0,
            coat_roughness=0.05,
            scattering=0.0,
            sss_color=MaxColor(255, 255, 255),
            emission=0.0,
            emit_color=MaxColor(0, 0, 0),
            emit_color_map=None,
            emit_color_map_on=False,
        )

    def Standardmaterial(self, name: str = "Standard") -> MaxObject:
        return MaxObject(
            "Standardmaterial",
            name=name,
            diffuse=MaxColor(128, 128, 128),
            diffuseMap=None,
            diffuseMapEnable=False,
            glossiness=25.0,
            specularLevel=0.0,
            glossinessMap=None,
            glossinessMapEnable=False,
            bumpMap=None,
            bumpMapEnable=False,
            bumpMapAmount=30.0,
            opacity=100.0,
            opacityMap=None,
            opacityMapEnable=False,
            useSelfIllumColor=False,
            selfIllumColor=MaxColor(0, 0, 0),
            selfIllumMap=None,
            selfIllumMapEnable=False,
            twoSided=False,
        )

    def glTFMaterial(self, name: str = "glTF") -> MaxObject:
        return MaxObject(
            "glTFMaterial",
            name=name,
            baseColor=MaxColor(128, 128, 128),
            baseColorMap=None,
            roughness=0.5,
            roughnessMap=None,
            metalness=0.0,
            metalnessMap=None,
            ambientOcclusionMap=None,
            normalMap=None,
            alpha=1.0,
            alphaMap=None,
            alphaMode=1,
            enableTransmission=False,
            transmission=0.0,
            ior=1.52,
            enableClearcoat=False,
            clearcoat=0.0,
            clearcoatRoughness=0.05,
            emissionColor=MaxColor(0, 0, 0),
            emissionMap=None,
            doubleSided=False,
        )

    def Multimaterial(self, numsubs: int = 0) -> MaxObject:
        return MaxObject(
            "Multimaterial",
            name="MultiSub",
            materialList=[None] * numsubs,
            materialIDList=list(range(1, numsubs + 1)),
        )

    def Bitmaptexture(self, filename: str = "") -> MaxObject:
        coords = MaxObject(
            "StandardUVGen",
            mapChannel=1,
            U_Tiling=1.0,
            V_Tiling=1.0,
            U_Offset=0.0,
            V_Offset=0.0,
            W_Angle=0.0,
            realWorldScale=False,
            realWorldWidth=1.0,
            realWorldHeight=1.0,
        )
        return MaxObject("Bitmaptexture", filename=filename, coords=coords, gamma=2.2)

    def Normal_Bump(self) -> MaxObject:
        return MaxObject("Normal_Bump", normal_map=None, bump_map=None)

    # ------------------------------------------------------------------
    # Hold / Fetch, Transform, Baking & Export Operations
    # ------------------------------------------------------------------
    def holdMaxFile(self) -> None:
        self.hold_count += 1
        # Snapshot node material assignments, positions, pivots, scales, and frameRate
        self._held_snapshot = (
            [
                (
                    node,
                    getattr(node, "material", None),
                    copy.copy(getattr(node, "pos", None)),
                    copy.copy(getattr(node, "pivot", None)),
                    copy.copy(getattr(node, "scale", None)),
                )
                for node in self._objects
            ],
            self.frameRate,
        )

    def fetchMaxFile(self, quiet: bool = True) -> None:
        self.fetch_count += 1
        if self._held_snapshot is not None:
            saved_nodes, saved_fps = self._held_snapshot
            for node, orig_mat, orig_pos, orig_piv, orig_scale in saved_nodes:
                node.material = orig_mat
                if orig_pos is not None:
                    node.pos = orig_pos
                if orig_piv is not None:
                    node.pivot = orig_piv
                if orig_scale is not None:
                    node.scale = orig_scale
            self.frameRate = saved_fps

    def move(self, node: Any, delta: Point3) -> None:
        """World-space move propagating to all descendant children (matching 3ds Max behavior)."""
        root = _unwrap(node)
        dx, dy, dz = float(delta.x), float(delta.y), float(delta.z)

        def _shift(n: MaxObject) -> None:
            if hasattr(n, "pos") and n.pos is not None:
                n.pos = Point3(n.pos.x + dx, n.pos.y + dy, n.pos.z + dz)
            if hasattr(n, "pivot") and n.pivot is not None:
                n.pivot = Point3(n.pivot.x + dx, n.pivot.y + dy, n.pivot.z + dz)

        # Shift root and all descendants in self._objects
        to_shift = {root}
        changed = True
        while changed:
            changed = False
            for obj in self._objects:
                if obj not in to_shift and _unwrap(getattr(obj, "parent", None)) in to_shift:
                    to_shift.add(obj)
                    changed = True
        for obj in to_shift:
            _shift(obj)

    def resetXForm(self, node: Any) -> None:
        raw = _unwrap(node)
        self.reset_xform_calls.append(getattr(raw, "name", "unnamed"))
        if hasattr(raw, "scale"):
            raw.scale = Point3(abs(raw.scale.x), abs(raw.scale.y), abs(raw.scale.z))

    def collapseStack(self, node: Any) -> None:
        pass

    def convertToMesh(self, node: Any) -> None:
        raw = _unwrap(node)
        self.collapsed_meshes.append(getattr(raw, "name", "unnamed"))

    def renderMap(self, texmap: Any, size: Point2, fileName: str, display: bool = False) -> MockBitmapObj:
        return MockBitmapObj(fileName, int(size.x), int(size.y))

    def save(self, bmp: MockBitmapObj) -> None:
        img = Image.new("RGB", (bmp.width, bmp.height), (140, 120, 100))
        img.save(bmp.path, format="PNG")

    def close(self, bmp: MockBitmapObj) -> None:
        pass

    def FBXExporterSetParam(self, param: str, value: Any = None) -> None:
        self.fbx_params[param] = value

    def exportFile(self, output_path: str, prompt_flag: Any = None, selectedOnly: bool = False) -> bool:
        if self.fail_on_export:
            raise RuntimeError("Simulated 3ds Max exporter failure")
        target_nodes = self._selection if selectedOnly else self._objects
        self.exported_scene_snapshot = [
            {
                "name": getattr(n, "name", ""),
                "material": getattr(n, "material", None),
                "material_class": self.classOf(getattr(n, "material", None))
                if getattr(n, "material", None) is not None
                else None,
                "pos": (
                    (n.pos.x, n.pos.y, n.pos.z)
                    if hasattr(n, "pos") and n.pos is not None
                    else None
                ),
                "pivot": (
                    (n.pivot.x, n.pivot.y, n.pivot.z)
                    if hasattr(n, "pivot") and n.pivot is not None
                    else None
                ),
            }
            for n in target_nodes
        ]
        if output_path.lower().endswith(".dae"):
            # Write realistic Autodesk Collada XML with an absolute file:/// texture URI
            out_p = Path(output_path).resolve()
            tex_uri = f"file://{out_p.parent}/_LumionBridge_Data/fire_place_10/Maps/Oak_BaseColor.jpg"
            Path(output_path).write_text(
                f'<?xml version="1.0" encoding="utf-8"?>\n'
                f'<COLLADA version="1.4.1"><library_images><image id="img1">'
                f'<init_from>{tex_uri}</init_from></image></library_images></COLLADA>\n',
                encoding="utf-8",
            )
        else:
            Path(output_path).write_bytes(b"MOCK_EXPORT_BINARY")
        if output_path.lower().endswith((".glb", ".gltf")):
            Path(f"{output_path}.log").write_text("Mock 3ds Max glTF exporter log\n", encoding="utf-8")
        self.exported_files.append(output_path)
        return True
