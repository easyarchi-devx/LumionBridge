"""Base material adapter, recursive texmap unwrapper, and PBR conversion math."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple

from ..ir import (
    CanonicalPBRMaterial,
    ColorAdjustments,
    ColorRGB,
    DiagnosticSeverity,
    MapChannel,
    MapSourceKind,
    NormalMapFlags,
    UVTransform,
)
from ..max_bridge import MaxRuntimeBridge


class TexmapExtractor:
    """Recursively parses 3ds Max / Corona / V-Ray / FStorm texture graphs into MapChannel IR.

    Handles:
      - Bitmaps: Bitmaptexture, CoronaBitmap, VRayBitmap, VRayHDRI, FStormBitmap
      - Color modifiers: ColorCorrection, CoronaColorCorrect, FStormColorCorrection, Output
      - Normal wrappers: CoronaNormal, VRayNormalMap, FStormNormal, Normal_Bump
      - Solid colors: CoronaColor, VRayColor
      - Blend/Mix/Multi/Procedural: CoronaMix, VRayCompTex, FStormMix, Mix, Composite,
        Noise, Cellular, Tiles, Gradient, Falloff, CoronaMultiMap, VRayMultiSubTex,
        MultiTexture, FStormMultiTexture
      - Object-space 3D maps: CoronaTriplanar, VRayTriplanarTex, CoronaAO, VRayDirt, FStormDirt
    """

    MAX_RECURSION_DEPTH = 12

    OBJECT_SPACE_CLASSES = {
        "coronatriplanar",
        "vraytriplanartex",
        "coronaao",
        "vraydirt",
        "fstormdirt",
        "vrayedgestex",
        "coronaedgestex",
    }

    PROCEDURAL_2D_CLASSES = {
        "noise",
        "cellular",
        "dent",
        "marble",
        "speckle",
        "splat",
        "stucco",
        "wood",
        "tiles",
        "bricks",
        "checker",
        "gradient",
        "gradient_ramp",
        "fstormgradient",
        "fstormnoise",
        "fstormtile",
        "falloff",
        "fstormfalloff",
        "composite",
        "compositetexturemap",
        "mix",
        "rgb_multiply",
        "coronamix",
        "vraycomptex",
        "fstormmix",
        "coronamultimap",
        "vraymultisubtex",
        "multitexture",
        "fstormmultitexture",
        "fstormrandomcolor",
        "coronacolor2bump",
        "vraycolor2bump",
    }

    def __init__(self, bridge: MaxRuntimeBridge) -> None:
        self.bridge = bridge

    def extract(
        self,
        texmap: Any,
        *,
        mix_amount: float = 1.0,
        expect_srgb: bool = True,
        material: Optional[CanonicalPBRMaterial] = None,
        _depth: int = 0,
    ) -> Optional[MapChannel]:
        if texmap is None:
            return None
        if _depth > self.MAX_RECURSION_DEPTH:
            if material is not None:
                material.add_diagnostic(
                    DiagnosticSeverity.WARNING,
                    "TEXMAP_CYCLE",
                    "Maximum texture graph depth exceeded; falling back to 2D bake.",
                )
            return MapChannel(
                kind=MapSourceKind.PROCEDURAL_2D,
                mix_amount=mix_amount,
                input_gamma_is_srgb=expect_srgb,
                raw_texmap=texmap,
            )

        cls_name = self.bridge.class_name(texmap)
        cls_low = cls_name.lower()

        # ------------------------------------------------------------------
        # 1. Direct Bitmap Nodes (Fast Path)
        # ------------------------------------------------------------------
        if cls_low in ("bitmaptexture", "bitmaptex", "coronabitmap", "vraybitmap", "vrayhdri", "fstormbitmap"):
            return self._extract_bitmap(texmap, cls_name, mix_amount, expect_srgb, material)

        # ------------------------------------------------------------------
        # 2. Solid Color Nodes
        # ------------------------------------------------------------------
        if cls_low in ("coronacolor", "vraycolor"):
            rgb = self.bridge.to_color_rgb(
                self.bridge.get_prop(texmap, ("color", "rgb", "solidColor"), None),
                default=(0.5, 0.5, 0.5),
            )
            mult = self.bridge.to_float(
                self.bridge.get_prop(texmap, ("multiplier", "rgb_multiplier"), 1.0), 1.0
            )
            return MapChannel(
                kind=MapSourceKind.SOLID_COLOR,
                solid_color=self.bridge.scale_color(rgb, mult),
                mix_amount=mix_amount,
                input_gamma_is_srgb=expect_srgb,
                raw_texmap=texmap,
                node_chain=[cls_name],
            )

        # ------------------------------------------------------------------
        # 3. Normal Map Wrappers
        # ------------------------------------------------------------------
        if cls_low in ("coronanormal", "vraynormalmap", "fstormnormal", "normal_bump"):
            return self._extract_normal_wrapper(texmap, cls_name, mix_amount, material, _depth)

        # ------------------------------------------------------------------
        # 4. Color Correction & Output Wrappers (Fast Path if leaf is bitmap)
        # ------------------------------------------------------------------
        if cls_low in ("colorcorrection", "color_correction", "coronacolorcorrect", "fstormcolorcorrection"):
            return self._extract_color_correction(texmap, cls_name, mix_amount, expect_srgb, material, _depth)

        if cls_low == "output":
            return self._extract_output_node(texmap, cls_name, mix_amount, expect_srgb, material, _depth)

        # ------------------------------------------------------------------
        # 5. Object-Space 3D Nodes (Triplanar / CoronaAO / VRayDirt / FStormDirt)
        # ------------------------------------------------------------------
        if cls_low in self.OBJECT_SPACE_CLASSES:
            inner_tex = self.bridge.get_prop(
                texmap,
                (
                    "texmapUnoccluded",
                    "unoccludedTexmap",
                    "unoccluded_color_map",
                    "texmap_unoccluded",
                    "unoccludedMap",
                    "texmapX",
                    "texture_x",
                    "texmap",
                ),
            )
            if inner_tex is not None:
                child = self.extract(
                    inner_tex,
                    mix_amount=mix_amount,
                    expect_srgb=expect_srgb,
                    material=material,
                    _depth=_depth + 1,
                )
                if child is not None:
                    child.node_chain.insert(0, cls_name)
                    if material is not None:
                        material.add_diagnostic(
                            DiagnosticSeverity.INFO,
                            "OBJECT_SPACE_UNWRAPPED",
                            f"Unwrapped base texture from '{cls_name}' (Lumion computes real-time AO/shading natively).",
                        )
                    return child

            # If CoronaAO / VRayDirt has only a solid unoccluded color (no map), preserve that color cleanly
            solid_unocc = self.bridge.get_prop(
                texmap, ("colorUnoccluded", "unoccludedColor", "unoccluded_color")
            )
            if solid_unocc is not None and ("ao" in cls_low or "dirt" in cls_low):
                return MapChannel(
                    kind=MapSourceKind.SOLID_COLOR,
                    solid_color=self.bridge.to_color_rgb(solid_unocc),
                    mix_amount=mix_amount,
                    input_gamma_is_srgb=expect_srgb,
                    raw_texmap=texmap,
                    node_chain=[cls_name],
                )

            if material is not None:
                material.add_diagnostic(
                    DiagnosticSeverity.WARNING,
                    "OBJECT_SPACE_MAP",
                    f"Material uses object-space node '{cls_name}' with no unwrappable bitmap.",
                    suggestion="Verify appearance in Lumion or bake to texture for exact 3D procedural effects.",
                )
            return MapChannel(
                kind=MapSourceKind.OBJECT_SPACE_3D,
                mix_amount=mix_amount,
                input_gamma_is_srgb=expect_srgb,
                raw_texmap=texmap,
                node_chain=[cls_name],
            )

        # ------------------------------------------------------------------
        # 5b. Falloff Maps: unwrap front map1 if wired (avoids flat 2D renderMap bake)
        # ------------------------------------------------------------------
        if cls_low in ("falloff", "fstormfalloff"):
            front_tex = self.bridge.get_prop(texmap, ("map1", "front_tex", "texmap1"))
            front_on = self.bridge.to_bool(self.bridge.get_prop(texmap, "map1On", True), True)
            if front_tex is not None and front_on:
                child = self.extract(
                    front_tex,
                    mix_amount=mix_amount,
                    expect_srgb=expect_srgb,
                    material=material,
                    _depth=_depth + 1,
                )
                if child is not None:
                    child.node_chain.insert(0, cls_name)
                    if material is not None:
                        material.add_diagnostic(
                            DiagnosticSeverity.INFO,
                            "FALLOFF_UNWRAPPED",
                            f"Unwrapped primary texture from '{cls_name}' for crisp Lumion shading.",
                        )
                    return child

        # ------------------------------------------------------------------
        # 6. Procedural / Multi / Mix 2D Graphs -> Bake via renderMap()
        # ------------------------------------------------------------------
        if cls_low in self.PROCEDURAL_2D_CLASSES:
            fallback_path = self._probe_first_bitmap_path(texmap, _depth + 1)
            if material is not None:
                material.add_diagnostic(
                    DiagnosticSeverity.INFO,
                    "PROCEDURAL_MAP_BAKE",
                    f"Procedural/composite map '{cls_name}' scheduled for 2D texture baking.",
                )
            return MapChannel(
                kind=MapSourceKind.PROCEDURAL_2D,
                file_path=fallback_path,
                mix_amount=mix_amount,
                input_gamma_is_srgb=expect_srgb,
                raw_texmap=texmap,
                node_chain=[cls_name],
            )

        # Unknown map type -> schedule safe 2D bake
        if material is not None:
            material.add_diagnostic(
                DiagnosticSeverity.WARNING,
                "UNKNOWN_TEXMAP",
                f"Unrecognized texture node '{cls_name}'; falling back to 2D map bake.",
            )
        return MapChannel(
            kind=MapSourceKind.PROCEDURAL_2D,
            file_path=self._probe_first_bitmap_path(texmap, _depth + 1),
            mix_amount=mix_amount,
            input_gamma_is_srgb=expect_srgb,
            raw_texmap=texmap,
            node_chain=[cls_name],
        )

    # ------------------------------------------------------------------
    # Node-specific extractors
    # ------------------------------------------------------------------
    def _extract_bitmap(
        self,
        texmap: Any,
        cls_name: str,
        mix_amount: float,
        expect_srgb: bool,
        material: Optional[CanonicalPBRMaterial],
    ) -> MapChannel:
        cls_low = cls_name.lower()

        # VRayBitmap / VRayHDRI stores its path in HDRIMapName!
        raw_path = self.bridge.get_prop(
            texmap,
            ("HDRIMapName", "filename", "fileName", "bitmap_filename", "file"),
        )
        # Fallback for native Bitmaptexture where .bitmap.filename holds the path
        if not raw_path:
            bmp = self.bridge.get_prop(texmap, "bitmap")
            if bmp is not None:
                raw_path = self.bridge.get_prop(bmp, ("filename", "fileName"))

        resolved = self.bridge.resolve_asset_path(raw_path)

        # Extract UV transform from coordinates sub-object or direct Corona/FStorm properties
        uv = self._extract_uv(texmap, cls_low)

        # Gamma handling
        is_srgb = expect_srgb
        if cls_low == "fstormbitmap":
            fg = self.bridge.get_prop(texmap, ("input_gamma", "gamma_enable"))
            if fg is not None:
                is_srgb = bool(fg)
        elif cls_low == "coronabitmap":
            gamma_val = self.bridge.get_prop(texmap, "gamma")
            if gamma_val is not None:
                g = self.bridge.to_float(gamma_val, -1.0)
                if 0.0 < g <= 1.1:
                    is_srgb = False
                elif g >= 1.8:
                    is_srgb = True
        elif cls_low in ("vraybitmap", "vrayhdri"):
            cs = self.bridge.get_prop(texmap, "color_space")
            if cs is not None:
                # 0 = None/Linear, 1 = Inverse gamma, 2 = sRGB, 3 = From 3ds Max
                if int(cs) == 0:
                    is_srgb = False
                elif int(cs) == 2:
                    is_srgb = True

        # Output sub-object adjustments (invert, rgbLevel) on Bitmaptexture / CoronaBitmap
        adj = ColorAdjustments()
        output_obj = self.bridge.get_prop(texmap, "output")
        if output_obj is not None:
            if self.bridge.to_bool(self.bridge.get_prop(output_obj, "invert", False)):
                adj.invert = not adj.invert
            rgb_lvl = self.bridge.to_float(self.bridge.get_prop(output_obj, "rgb_level", 1.0), 1.0)
            if abs(rgb_lvl - 1.0) > 1e-4:
                adj.gain *= rgb_lvl
        # FStormBitmap has direct invert / gamma / multiplier properties
        if cls_low == "fstormbitmap":
            if self.bridge.to_bool(self.bridge.get_prop(texmap, "invert", False)):
                adj.invert = not adj.invert
            fmult = self.bridge.to_float(self.bridge.get_prop(texmap, ("power", "multiplier"), 1.0), 1.0)
            if abs(fmult - 1.0) > 1e-4:
                adj.gain *= fmult

        if not resolved and material is not None:
            material.add_diagnostic(
                DiagnosticSeverity.WARNING,
                "MISSING_TEXTURE_PATH",
                f"Bitmap node '{cls_name}' has an empty or unresolved file path.",
                suggestion="Relink missing bitmaps in 3ds Max Asset Tracking before exporting.",
            )

        return MapChannel(
            kind=MapSourceKind.FILE_BITMAP,
            file_path=resolved,
            mix_amount=mix_amount,
            input_gamma_is_srgb=is_srgb,
            uv=uv,
            adjustments=adj,
            raw_texmap=texmap,
            node_chain=[cls_name],
        )

    def _extract_uv(self, texmap: Any, cls_low: str) -> UVTransform:
        coords = self.bridge.get_prop(texmap, ("coords", "coordinates"))
        src = coords if coords is not None else texmap

        uv = UVTransform(
            map_channel=int(self.bridge.to_float(self.bridge.get_prop(src, ("mapChannel", "uvwChannel", "uvw_channel"), 1), 1)),
            u_tiling=self.bridge.to_float(self.bridge.get_prop(src, ("U_Tiling", "uTiling", "u_tile", "scale_u"), 1.0), 1.0),
            v_tiling=self.bridge.to_float(self.bridge.get_prop(src, ("V_Tiling", "vTiling", "v_tile", "scale_v"), 1.0), 1.0),
            u_offset=self.bridge.to_float(self.bridge.get_prop(src, ("U_Offset", "uOffset", "u_offset", "offset_u"), 0.0), 0.0),
            v_offset=self.bridge.to_float(self.bridge.get_prop(src, ("V_Offset", "vOffset", "v_offset", "offset_v"), 0.0), 0.0),
            w_angle_deg=self.bridge.to_float(self.bridge.get_prop(src, ("W_Angle", "wAngle", "w_angle", "angle"), 0.0), 0.0),
            real_world_scale=self.bridge.to_bool(
                self.bridge.get_prop(src, ("realWorldScale", "realWorldMapSize"), False)
            ),
            real_world_width=self.bridge.to_float(self.bridge.get_prop(src, ("realWorldWidth", "realWorldScaleX"), 1.0), 1.0),
            real_world_height=self.bridge.to_float(self.bridge.get_prop(src, ("realWorldHeight", "realWorldScaleY"), 1.0), 1.0),
        )
        # Cropping (Bitmaptexture / CoronaBitmap / VRayBitmap)
        if self.bridge.to_bool(self.bridge.get_prop(texmap, ("apply", "cropApply", "croppingApply"), False)):
            uv.crop_enabled = True
            uv.crop_u = self.bridge.to_float(self.bridge.get_prop(texmap, ("clipu", "cropU"), 0.0), 0.0)
            uv.crop_v = self.bridge.to_float(self.bridge.get_prop(texmap, ("clipv", "cropV"), 0.0), 0.0)
            uv.crop_w = self.bridge.to_float(self.bridge.get_prop(texmap, ("clipw", "cropW"), 1.0), 1.0)
            uv.crop_h = self.bridge.to_float(self.bridge.get_prop(texmap, ("cliph", "cropH"), 1.0), 1.0)
        return uv

    def _extract_normal_wrapper(
        self,
        texmap: Any,
        cls_name: str,
        mix_amount: float,
        material: Optional[CanonicalPBRMaterial],
        depth: int,
    ) -> Optional[MapChannel]:
        cls_low = cls_name.lower()
        normal_child_tex = self.bridge.get_prop(
            texmap,
            ("normalMap", "normal_map", "texmap", "normal", "map"),
        )
        extra_bump_tex = self.bridge.get_prop(
            texmap,
            ("additionalBump", "bump_map", "bumpMap", "bump"),
        )

        child = self.extract(
            normal_child_tex,
            mix_amount=mix_amount,
            expect_srgb=False,
            material=material,
            _depth=depth + 1,
        )
        if child is None:
            return None

        flags = NormalMapFlags(
            is_normal_map=True,
            flip_red=self.bridge.to_bool(
                self.bridge.get_prop(texmap, ("flipRed", "flip_red", "flipred", "normal_map_red"), False)
            ),
            flip_green=self.bridge.to_bool(
                self.bridge.get_prop(texmap, ("flipGreen", "flip_green", "flipgreen", "normal_map_green"), False)
            ),
            swap_rg=self.bridge.to_bool(
                self.bridge.get_prop(texmap, ("swapRedGreen", "swap_red_and_green", "swap_rg"), False)
            ),
            strength=self.bridge.to_float(
                self.bridge.get_prop(texmap, ("strengthMultiplier", "normal_map_multiplier", "mult_spin", "power"), 1.0),
                1.0,
            ),
        )

        if cls_low == "coronanormal":
            if self.bridge.to_bool(self.bridge.get_prop(texmap, "addGamma", False)):
                # addGamma=True is Corona's normal factory default in 3ds Max; handle silently as linear DirectX
                flags.add_gamma_warning = True

        child.normal_flags = flags
        child.input_gamma_is_srgb = False
        child.node_chain.insert(0, cls_name)

        if extra_bump_tex is not None:
            child.additional_bump = self.extract(
                extra_bump_tex,
                mix_amount=1.0,
                expect_srgb=False,
                material=material,
                _depth=depth + 1,
            )

        return child

    def _extract_color_correction(
        self,
        texmap: Any,
        cls_name: str,
        mix_amount: float,
        expect_srgb: bool,
        material: Optional[CanonicalPBRMaterial],
        depth: int,
    ) -> Optional[MapChannel]:
        cls_low = cls_name.lower()
        inner = self.bridge.get_prop(texmap, ("map", "inputTexmap", "input", "texmap", "texture"))
        child = self.extract(
            inner,
            mix_amount=mix_amount,
            expect_srgb=expect_srgb,
            material=material,
            _depth=depth + 1,
        )
        if child is None:
            # ColorCorrection with solid color and no map
            col = self.bridge.get_prop(texmap, "color")
            if col is not None:
                return MapChannel(
                    kind=MapSourceKind.SOLID_COLOR,
                    solid_color=self.bridge.to_color_rgb(col),
                    mix_amount=mix_amount,
                    input_gamma_is_srgb=expect_srgb,
                    raw_texmap=texmap,
                    node_chain=[cls_name],
                )
            return None

        adj = child.adjustments
        if cls_low in ("colorcorrection", "color_correction"):
            # Native 3ds Max ColorCorrection: brightness/contrast/saturation in [-100..100], hue in [-180..180]
            adj.brightness += self.bridge.to_float(self.bridge.get_prop(texmap, "brightness", 0.0)) / 100.0
            adj.contrast += self.bridge.to_float(self.bridge.get_prop(texmap, "contrast", 0.0)) / 100.0
            adj.saturation += self.bridge.to_float(self.bridge.get_prop(texmap, "saturation", 0.0)) / 100.0
            adj.hue_shift_deg += self.bridge.to_float(self.bridge.get_prop(texmap, "hueShift", 0.0))
            if self.bridge.to_bool(self.bridge.get_prop(texmap, "lightnessMode", 0)) == 1:
                g = self.bridge.to_float(self.bridge.get_prop(texmap, "gammaRGB", 1.0), 1.0)
                if g > 0.0:
                    adj.gamma *= g
            if int(self.bridge.to_float(self.bridge.get_prop(texmap, "rewireMode", 0), 0)) == 2:
                adj.invert = not adj.invert
            tint_str = self.bridge.to_float(self.bridge.get_prop(texmap, "tintStrength", 0.0)) / 100.0
            if tint_str > 1e-4:
                adj.tint = self.bridge.to_color_rgb(self.bridge.get_prop(texmap, "tint"))
                adj.tint_strength = tint_str

        elif cls_low == "coronacolorcorrect":
            adj.brightness += self.bridge.to_float(self.bridge.get_prop(texmap, "brightness", 0.0))
            adj.contrast += (self.bridge.to_float(self.bridge.get_prop(texmap, "contrast", 1.0), 1.0) - 1.0)
            adj.saturation += self.bridge.to_float(self.bridge.get_prop(texmap, "saturation", 0.0))
            adj.hue_shift_deg += self.bridge.to_float(self.bridge.get_prop(texmap, "hue", 0.0))
            g = self.bridge.to_float(self.bridge.get_prop(texmap, "gamma", 1.0), 1.0)
            if g > 0.0:
                adj.gamma *= g
            if self.bridge.to_bool(self.bridge.get_prop(texmap, "invert", False)):
                adj.invert = not adj.invert
            tint_col = self.bridge.get_prop(texmap, "tint")
            if tint_col is not None:
                tc = self.bridge.to_color_rgb(tint_col, default=(1.0, 1.0, 1.0))
                if tc != (1.0, 1.0, 1.0):
                    adj.tint = tc
                    adj.tint_strength = 1.0

        elif cls_low == "fstormcolorcorrection":
            adj.brightness += self.bridge.to_float(self.bridge.get_prop(texmap, "brightness", 0.0))
            adj.contrast += (self.bridge.to_float(self.bridge.get_prop(texmap, "contrast", 1.0), 1.0) - 1.0)
            adj.saturation += (self.bridge.to_float(self.bridge.get_prop(texmap, "saturation", 1.0), 1.0) - 1.0)
            g = self.bridge.to_float(self.bridge.get_prop(texmap, "gamma", 1.0), 1.0)
            if g > 0.0:
                adj.gamma *= g
            mult = self.bridge.to_float(self.bridge.get_prop(texmap, "multiplier", 1.0), 1.0)
            if abs(mult - 1.0) > 1e-4:
                adj.gain *= mult
            if self.bridge.to_bool(self.bridge.get_prop(texmap, "invert", False)):
                adj.invert = not adj.invert

        child.node_chain.insert(0, cls_name)
        return child

    def _extract_output_node(
        self,
        texmap: Any,
        cls_name: str,
        mix_amount: float,
        expect_srgb: bool,
        material: Optional[CanonicalPBRMaterial],
        depth: int,
    ) -> Optional[MapChannel]:
        inner = self.bridge.get_prop(texmap, ("map1", "map"))
        child = self.extract(
            inner,
            mix_amount=mix_amount,
            expect_srgb=expect_srgb,
            material=material,
            _depth=depth + 1,
        )
        if child is None:
            return None
        out = self.bridge.get_prop(texmap, "output") or texmap
        if self.bridge.to_bool(self.bridge.get_prop(out, "invert", False)):
            child.adjustments.invert = not child.adjustments.invert
        rgb_lvl = self.bridge.to_float(self.bridge.get_prop(out, "rgb_level", 1.0), 1.0)
        child.adjustments.gain *= rgb_lvl
        child.node_chain.insert(0, cls_name)
        return child

    def _probe_first_bitmap_path(self, texmap: Any, depth: int) -> Optional[str]:
        """Best-effort lookup of a primary bitmap inside a composite/mix map for offline inspection."""
        if texmap is None or depth > 5:
            return None
        for prop in ("texmapTop", "texmapBottom", "map1", "map2", "sourceA", "sourceB", "tex0", "texmap1", "texture1"):
            sub = self.bridge.get_prop(texmap, prop)
            if sub is not None:
                sub_cls = self.bridge.class_name(sub).lower()
                if sub_cls in ("bitmaptexture", "bitmaptex", "coronabitmap", "vraybitmap", "vrayhdri", "fstormbitmap"):
                    p = self.bridge.get_prop(sub, ("HDRIMapName", "filename", "fileName"))
                    if p:
                        return self.bridge.resolve_asset_path(p)
                nested = self._probe_first_bitmap_path(sub, depth + 1)
                if nested:
                    return nested
        return None


# ----------------------------------------------------------------------
# Shared PBR Conversion Math
# ----------------------------------------------------------------------
def ior_to_lumion_reflectivity(ior: float) -> float:
    """Convert dielectric IOR (e.g. 1.52 -> F0=0.04) to Lumion's 0..1 Reflectivity slider.

    Lumion maps F0=0.04 (typical plastic/wood/glass IOR ~1.5) near ~0.5 on its
    Reflectivity slider, and F0=0.08 (IOR ~1.8) near ~1.0.
    """
    ior = max(1.0, min(ior, 3.0))
    f0 = ((ior - 1.0) / (ior + 1.0)) ** 2
    # Normalize F0 relative to 0.08 dielectric max -> [0..1]
    return max(0.0, min(1.0, f0 / 0.08))


def infer_metal_from_spec_gloss(
    diffuse_rgb: ColorRGB,
    reflect_rgb: ColorRGB,
    reflect_level: float,
    fresnel_enabled: bool,
    fresnel_ior: float,
    has_reflect_map: bool = False,
    has_diffuse_map: bool = False,
) -> Tuple[float, ColorRGB, bool]:
    """Infer PBR (metalness, base_color, was_inferred) from Specular/Glossiness parameters.

    In Corona Legacy, classic V-Ray, and classic FStorm:
      - Real metals set Fresnel disabled OR Fresnel IOR >= 8.0 (often 10..999) with dark diffuse.
      - Wet/polished concrete or stone sometimes pushes Fresnel IOR to 3.0..6.5 WITH a diffuse
        texture map; those must remain dielectrics (Metalness=0, higher Reflectivity) rather than
        turning into chrome!
    """
    diff_lum = MaxRuntimeBridge.luminance(diffuse_rgb)
    refl_scaled = MaxRuntimeBridge.scale_color(reflect_rgb, reflect_level)
    refl_lum = MaxRuntimeBridge.luminance(refl_scaled)

    has_reflection = (reflect_level >= 0.08) and (refl_lum >= 0.04 or has_reflect_map)
    min_metal_ior = 10.0 if has_diffuse_map else 8.0
    high_ior_or_no_fresnel = (not fresnel_enabled) or (fresnel_ior >= min_metal_ior)

    # Strong conductor signature (includes dark/black metals like cast iron & gunmetal)
    if high_ior_or_no_fresnel and has_reflection and diff_lum <= 0.30:
        if not fresnel_enabled or fresnel_ior >= 12.0:
            metalness = 1.0
        else:
            metalness = 0.70 + 0.30 * ((fresnel_ior - min_metal_ior) / max(1.0, 12.0 - min_metal_ior))
        base_out = refl_scaled if refl_lum >= 0.05 else diffuse_rgb
        return (min(1.0, metalness), base_out, True)

    # Semi-metallic / coated alloy signature (only when no diffuse texture map is overriding diffuse)
    if (not has_diffuse_map) and fresnel_ior >= 5.5 and has_reflection and diff_lum <= 0.18:
        metalness = 0.55 + 0.35 * ((fresnel_ior - 5.5) / 2.5)
        blended = (
            diffuse_rgb[0] * (1.0 - metalness) + refl_scaled[0] * metalness,
            diffuse_rgb[1] * (1.0 - metalness) + refl_scaled[1] * metalness,
            diffuse_rgb[2] * (1.0 - metalness) + refl_scaled[2] * metalness,
        )
        return (min(1.0, metalness), blended, True)

    # Standard dielectric (glossy stone/concrete with IOR 3..7 stays dielectric!)
    return (0.0, diffuse_rgb, False)


def gloss_to_roughness(gloss: float, calibrate_curve: bool = False) -> float:
    """Convert Glossiness [0..1] to canonical Roughness [0..1].

    If calibrate_curve=True, applies a subtle perceptual adjustment so GGX
    microfacet highlights in Corona/V-Ray closely match Lumion's roughness response.
    """
    g = max(0.0, min(1.0, gloss))
    r = 1.0 - g
    if calibrate_curve and 0.0 < r < 1.0:
        # Gentle power curve (gamma ~0.92) keeps mid-roughness materials from looking overly plastic in Lumion
        r = math.pow(r, 0.92)
    return max(0.0, min(1.0, r))


class BaseMaterialAdapter(ABC):
    """Abstract base class for all 3ds Max renderer material adapters."""

    supported_classes: Tuple[str, ...] = ()

    def __init__(self, bridge: MaxRuntimeBridge, tex_extractor: TexmapExtractor) -> None:
        self.bridge = bridge
        self.tex = tex_extractor

    def can_handle(self, class_name: str) -> bool:
        return class_name.lower() in {c.lower() for c in self.supported_classes}

    @abstractmethod
    def parse(self, mat: Any, registry: Any) -> CanonicalPBRMaterial:
        """Convert a 3ds Max material object into CanonicalPBRMaterial IR."""
        raise NotImplementedError
