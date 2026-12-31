"""Fast PBR Texture Flattening, Normal Synthesis, and Deduplication Engine.

Runs seamlessly on BOTH:
  - Built-in 3ds Max Qt QImage (PySide2 / PySide6) — ZERO external packages required!
  - Pillow (PIL) when available (e.g., headless tests or Python envs with Pillow)
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple

from .config import ExportFormat, ExportSettings, LumionTarget, TextureFormat
from .image_backend import (
    HAS_PILLOW,
    HAS_QT,
    Image,
    ImageSurface,
    active_backend_name,
    has_any_image_backend,
    height_surface_to_directx_normal,
    probe_image_size,
)
from .ir import (
    CanonicalPBRMaterial,
    ColorAdjustments,
    ColorRGB,
    DiagnosticSeverity,
    MapChannel,
    MapSourceKind,
)
from .max_bridge import MaxRuntimeBridge

_INVERT_LUT = [255 - i for i in range(256)]


class ImageEngine:
    """Processes CanonicalPBRMaterial texture channels into Lumion-ready maps on disk."""

    def __init__(
        self,
        settings: ExportSettings,
        bridge: Optional[MaxRuntimeBridge] = None,
        maps_dir: Optional[Path] = None,
    ) -> None:
        if not has_any_image_backend():
            raise RuntimeError(
                "No image backend available. Run inside 3ds Max (PySide2/PySide6 QImage) or install Pillow."
            )
        self.settings = settings
        self.bridge = bridge
        self.maps_dir = Path(maps_dir) if maps_dir is not None else (Path(settings.output_dir) / "Maps")
        self.maps_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, str] = {}
        self.stats = {
            "processed": 0,
            "cache_hits": 0,
            "baked_procedural": 0,
            "bump_to_normal": 0,
            "backend": active_backend_name(),
        }

    # ------------------------------------------------------------------
    # Public Material Processing Entry Point
    # ------------------------------------------------------------------
    def process_material(self, mat: CanonicalPBRMaterial) -> None:
        """Flatten, convert, and save all PBR texture maps for one CanonicalPBRMaterial."""
        prefix = mat.sanitized_name or _safe_filename(mat.name)

        # 1. Base Color (Albedo, sRGB)
        if mat.base_color_map is not None:
            mat.processed_maps.base_color_path = self._process_color_channel(
                mat.base_color_map,
                base_rgb=mat.base_color,
                out_stem=f"{prefix}_BaseColor",
                material=mat,
                is_emissive=False,
            )

        # 2. Roughness (Lumion 2023+) and/or Glossiness (Lumion <= 12.5)
        if mat.roughness_map is not None:
            if self.settings.lumion_target == LumionTarget.LUMION_PBR:
                mat.processed_maps.roughness_path = self._process_roughness_channel(
                    mat.roughness_map,
                    base_roughness=mat.roughness,
                    invert_from_gloss=mat.roughness_source_was_gloss,
                    target_is_gloss=False,
                    out_stem=f"{prefix}_Roughness",
                    material=mat,
                )
            else:
                mat.processed_maps.glossiness_path = self._process_roughness_channel(
                    mat.roughness_map,
                    base_roughness=mat.roughness,
                    invert_from_gloss=mat.roughness_source_was_gloss,
                    target_is_gloss=True,
                    out_stem=f"{prefix}_Glossiness",
                    material=mat,
                )

        # 3. Metalness (Linear grayscale)
        if mat.metalness_map is not None:
            mat.processed_maps.metalness_path = self._process_scalar_data_channel(
                mat.metalness_map,
                base_scalar=mat.metalness,
                out_stem=f"{prefix}_Metalness",
                material=mat,
                force_lossless=False,
            )

        # 4. Normal Map (DirectX -Y) OR Bump -> DirectX Normal Map synthesis
        if mat.normal_map is not None:
            mat.processed_maps.normal_path = self._process_normal_channel(
                mat.normal_map,
                strength_scale=mat.bump_strength,
                out_stem=f"{prefix}_NormalDX",
                material=mat,
            )
        elif mat.bump_map is not None and self.settings.convert_bump_to_normal:
            mat.processed_maps.normal_path = self._convert_bump_to_normal_channel(
                mat.bump_map,
                strength=mat.bump_strength * self.settings.bump_to_normal_strength,
                out_stem=f"{prefix}_NormalDX_FromBump",
                material=mat,
            )

        # 5. Opacity (Linear grayscale, white=opaque — keep lossless PNG for sharp cutout masks!)
        if mat.opacity_map is not None:
            mat.processed_maps.opacity_path = self._process_scalar_data_channel(
                mat.opacity_map,
                base_scalar=mat.opacity,
                out_stem=f"{prefix}_Opacity",
                material=mat,
                force_lossless=True,
            )

        # 6. Emissive (sRGB)
        if mat.emissive_map is not None:
            mat.processed_maps.emissive_path = self._process_color_channel(
                mat.emissive_map,
                base_rgb=mat.emissive_color,
                out_stem=f"{prefix}_Emissive",
                material=mat,
                is_emissive=True,
            )

        # 7. Displacement (Linear height)
        if mat.displacement_map is not None:
            mat.processed_maps.displacement_path = self._process_scalar_data_channel(
                mat.displacement_map,
                base_scalar=0.5,
                out_stem=f"{prefix}_Displacement",
                material=mat,
                force_lossless=False,
            )

        # 8. AO Map (if explicitly present)
        if mat.ao_map is not None:
            mat.processed_maps.ao_path = self._process_scalar_data_channel(
                mat.ao_map,
                base_scalar=1.0,
                out_stem=f"{prefix}_AO",
                material=mat,
                force_lossless=False,
            )

        # 9. Optional sidecar glTF 2.0 ORM Packing (3ds Max glTFMaterial auto-packs ORM natively)
        if self.settings.pack_orm_sidecar and self.settings.export_format in (ExportFormat.GLB, ExportFormat.GLTF):
            if (
                mat.processed_maps.roughness_path
                or mat.processed_maps.metalness_path
                or mat.processed_maps.ao_path
            ):
                mat.processed_maps.orm_packed_path = self._pack_orm(mat, f"{prefix}_ORM")

    # ------------------------------------------------------------------
    # Channel Processors
    # ------------------------------------------------------------------
    def _process_color_channel(
        self,
        channel: MapChannel,
        *,
        base_rgb: ColorRGB,
        out_stem: str,
        material: CanonicalPBRMaterial,
        is_emissive: bool,
    ) -> Optional[str]:
        want_jpg = self.settings.optimize_file_size or self.settings.color_texture_format == TextureFormat.JPG
        cache_key = self._make_cache_key("color", channel, extra=(base_rgb, is_emissive, want_jpg))
        if cache_key in self._cache:
            self.stats["cache_hits"] += 1
            return self._cache[cache_key]

        # Fast zero-copy path: untouched JPG (or PNG when not optimizing to JPG) within resolution cap
        passthrough = self._try_zero_copy_passthrough(
            channel, out_stem, require_png=not want_jpg, prefer_jpg=want_jpg
        )
        if passthrough is not None:
            self._cache[cache_key] = passthrough
            self.stats["processed"] += 1
            return passthrough

        img = self._load_channel_image(channel, material, mode="RGB")
        if img is None:
            return None

        img = self._apply_uv_crop(img, channel)
        img = self._apply_color_adjustments(img, channel.adjustments)

        if channel.mix_amount < 0.999:
            solid = ImageSurface.new("RGB", img.size, _rgb_to_byte(base_rgb))
            img = ImageSurface.blend(solid, img, max(0.0, min(1.0, channel.mix_amount)))

        img = self._cap_resolution(img)
        ext = "jpg" if want_jpg else "png"
        out_path = self._save_image(img, out_stem, ext)
        self._cache[cache_key] = out_path
        self.stats["processed"] += 1
        return out_path

    def _process_roughness_channel(
        self,
        channel: MapChannel,
        *,
        base_roughness: float,
        invert_from_gloss: bool,
        target_is_gloss: bool,
        out_stem: str,
        material: CanonicalPBRMaterial,
    ) -> Optional[str]:
        need_invert = invert_from_gloss != target_is_gloss
        calibrate = self.settings.calibrate_gloss_to_rough_curve and (invert_from_gloss and not target_is_gloss)
        out_ext = "jpg" if self.settings.optimize_file_size else "png"

        cache_key = self._make_cache_key(
            "rough",
            channel,
            extra=(round(base_roughness, 4), need_invert, calibrate, target_is_gloss, out_ext),
        )
        if cache_key in self._cache:
            self.stats["cache_hits"] += 1
            return self._cache[cache_key]

        img = self._load_channel_image(channel, material, mode="RGB")
        if img is None:
            return None

        img = self._apply_uv_crop(img, channel)
        img = self._apply_color_adjustments(img, channel.adjustments)
        gray = img.to_gray()

        if need_invert or calibrate:
            lut = []
            for i in range(256):
                v = i / 255.0
                if need_invert:
                    v = 1.0 - v
                if calibrate and 0.0 < v < 1.0:
                    v = math.pow(v, 0.92)
                lut.append(max(0, min(255, int(round(v * 255.0)))))
            gray = gray.apply_lut(lut)

        if channel.mix_amount < 0.999:
            target_scalar = (1.0 - base_roughness) if target_is_gloss else base_roughness
            solid = ImageSurface.new("L", gray.size, int(round(max(0.0, min(1.0, target_scalar)) * 255.0)))
            gray = ImageSurface.blend(solid, gray, max(0.0, min(1.0, channel.mix_amount)))

        gray = self._cap_resolution(gray)
        out_path = self._save_image(gray, out_stem, out_ext, quality=92)
        self._cache[cache_key] = out_path
        self.stats["processed"] += 1
        return out_path

    def _process_scalar_data_channel(
        self,
        channel: MapChannel,
        *,
        base_scalar: float,
        out_stem: str,
        material: CanonicalPBRMaterial,
        force_lossless: bool = False,
    ) -> Optional[str]:
        out_ext = "jpg" if (self.settings.optimize_file_size and not force_lossless) else "png"
        cache_key = self._make_cache_key("scalar", channel, extra=(round(base_scalar, 4), out_ext))
        if cache_key in self._cache:
            self.stats["cache_hits"] += 1
            return self._cache[cache_key]

        img = self._load_channel_image(channel, material, mode="RGB")
        if img is None:
            return None

        img = self._apply_uv_crop(img, channel)
        img = self._apply_color_adjustments(img, channel.adjustments)
        gray = img.to_gray()

        if channel.mix_amount < 0.999:
            solid = ImageSurface.new("L", gray.size, int(round(max(0.0, min(1.0, base_scalar)) * 255.0)))
            gray = ImageSurface.blend(solid, gray, max(0.0, min(1.0, channel.mix_amount)))

        gray = self._cap_resolution(gray)
        out_path = self._save_image(gray, out_stem, out_ext, quality=92)
        self._cache[cache_key] = out_path
        self.stats["processed"] += 1
        return out_path

    def _process_normal_channel(
        self,
        channel: MapChannel,
        *,
        strength_scale: float,
        out_stem: str,
        material: CanonicalPBRMaterial,
    ) -> Optional[str]:
        flags = channel.normal_flags
        eff_strength = max(0.0, flags.strength * strength_scale)
        flip_g = flags.flip_green ^ flags.source_is_opengl
        want_jpg = self.settings.optimize_file_size
        out_ext = "jpg" if want_jpg else "png"

        cache_key = self._make_cache_key(
            "normal_dx",
            channel,
            extra=(flags.flip_red, flip_g, flags.swap_rg, round(eff_strength, 3), out_ext),
        )
        if cache_key in self._cache:
            self.stats["cache_hits"] += 1
            return self._cache[cache_key]

        # Fast zero-copy path when normal map needs no channel flips, swap, or strength scaling
        if (
            not flags.swap_rg
            and not flags.flip_red
            and not flip_g
            and abs(eff_strength - 1.0) <= 1e-3
        ):
            passthrough = self._try_zero_copy_passthrough(
                channel, out_stem, require_png=not want_jpg, prefer_jpg=want_jpg
            )
            if passthrough is not None:
                self._cache[cache_key] = passthrough
                self.stats["processed"] += 1
                return passthrough

        img = self._load_channel_image(channel, material, mode="RGB")
        if img is None:
            return None

        img = self._apply_uv_crop(img, channel)
        r, g, b = img.split_rgb()

        if flags.swap_rg:
            r, g = g, r
        inv_table = bytes(_INVERT_LUT)
        if flags.flip_red:
            r = bytearray(r.translate(inv_table))
        if flip_g:
            g = bytearray(g.translate(inv_table))

        if abs(eff_strength - 1.0) > 1e-3:
            str_table = bytes(
                max(0, min(255, int(round(128.0 + (i - 128.0) * eff_strength))))
                for i in range(256)
            )
            r = bytearray(r.translate(str_table))
            g = bytearray(g.translate(str_table))

        out = ImageSurface.merge_rgb(img.size, r, g, b)
        out = self._cap_resolution(out)
        # Normal maps use high-quality JPG Q92 in compact mode (~10-15x smaller than 24-bit PNG!)
        out_path = self._save_image(out, out_stem, out_ext, quality=92)
        self._cache[cache_key] = out_path
        self.stats["processed"] += 1
        return out_path

    def _convert_bump_to_normal_channel(
        self,
        channel: MapChannel,
        *,
        strength: float,
        out_stem: str,
        material: CanonicalPBRMaterial,
    ) -> Optional[str]:
        out_ext = "jpg" if self.settings.optimize_file_size else "png"
        cache_key = self._make_cache_key("bump2nrm", channel, extra=(round(strength, 3), out_ext))
        if cache_key in self._cache:
            self.stats["cache_hits"] += 1
            return self._cache[cache_key]

        img = self._load_channel_image(channel, material, mode="RGB")
        if img is None:
            return None

        img = self._apply_uv_crop(img, channel)
        img = self._apply_color_adjustments(img, channel.adjustments)
        gray = self._cap_resolution(img.to_gray())

        normal_img = height_surface_to_directx_normal(gray, strength=max(0.1, strength))
        out_path = self._save_image(normal_img, out_stem, out_ext, quality=92)
        self._cache[cache_key] = out_path
        self.stats["processed"] += 1
        self.stats["bump_to_normal"] += 1
        return out_path

    def _pack_orm(self, mat: CanonicalPBRMaterial, out_stem: str) -> Optional[str]:
        """Pack glTF 2.0 ORM texture: R = Ambient Occlusion, G = Roughness, B = Metalness."""
        paths = [
            mat.processed_maps.ao_path,
            mat.processed_maps.roughness_path,
            mat.processed_maps.metalness_path,
        ]
        existing = [p for p in paths if p and os.path.isfile(p)]
        if not existing:
            return None

        loaded = [ImageSurface.open(p, mode="L") for p in existing]
        target_size = max((im.size for im in loaded), key=lambda s: s[0] * s[1])

        def _load_or_fill(path: Optional[str], scalar: float) -> bytearray:
            if path and os.path.isfile(path):
                ch = ImageSurface.open(path, mode="L")
                if ch.size != target_size:
                    ch = ch.resize(target_size)
                return ch.data
            return bytearray([int(round(max(0.0, min(1.0, scalar)) * 255.0))]) * (target_size[0] * target_size[1])

        r_ao = _load_or_fill(mat.processed_maps.ao_path, 1.0)
        g_rough = _load_or_fill(mat.processed_maps.roughness_path, mat.roughness)
        b_metal = _load_or_fill(mat.processed_maps.metalness_path, mat.metalness)

        orm = ImageSurface.merge_rgb(target_size, r_ao, g_rough, b_metal)
        return self._save_image(orm, out_stem, "png")

    # ------------------------------------------------------------------
    # Low-Level Loading, Zero-Copy Pass-Through, Baking & Pixel Transforms
    # ------------------------------------------------------------------
    def _try_zero_copy_passthrough(
        self,
        channel: MapChannel,
        out_stem: str,
        *,
        require_png: bool,
        prefer_jpg: bool = False,
    ) -> Optional[str]:
        """Copy an untouched JPG/PNG bitmap straight to Maps/ without decoding pixels."""
        if (
            channel.kind != MapSourceKind.FILE_BITMAP
            or not channel.file_path
            or not os.path.isfile(channel.file_path)
            or channel.uv.crop_enabled
            or not channel.adjustments.is_identity()
            or channel.mix_amount < 0.999
        ):
            return None

        src_ext = Path(channel.file_path).suffix.lower().lstrip(".")
        if require_png:
            if src_ext != "png":
                return None
            out_ext = "png"
        elif prefer_jpg:
            # Only zero-copy if the source is ALREADY a compact JPG; re-encode bulky PNGs to JPG!
            if src_ext not in ("jpg", "jpeg"):
                return None
            out_ext = "jpg"
        else:
            if src_ext not in ("jpg", "jpeg", "png"):
                return None
            out_ext = "jpg" if src_ext in ("jpg", "jpeg") else "png"

        # Check resolution cap via header-only probe
        cap = self.settings.max_texture_resolution
        if cap > 0:
            dims = probe_image_size(channel.file_path)
            if dims is None or max(dims[0], dims[1]) > cap:
                return None

        out_path = str(self.maps_dir / f"{out_stem}.{out_ext}")
        shutil.copy2(channel.file_path, out_path)
        return out_path

    def _load_channel_image(
        self,
        channel: MapChannel,
        material: CanonicalPBRMaterial,
        mode: str = "RGB",
    ) -> Optional[ImageSurface]:
        if channel.kind == MapSourceKind.SOLID_COLOR and channel.solid_color is not None:
            return ImageSurface.new(mode, (16, 16), _rgb_to_byte(channel.solid_color))

        if channel.kind in (MapSourceKind.PROCEDURAL_2D, MapSourceKind.OBJECT_SPACE_3D):
            if self.bridge is not None and channel.raw_texmap is not None:
                bake_res = self.settings.bake_procedural_resolution
                bake_tmp = self.maps_dir / f"_baked_{self._texmap_handle(channel.raw_texmap)}.png"
                if self.bridge.render_texmap_to_file(
                    channel.raw_texmap, str(bake_tmp), width=bake_res, height=bake_res
                ) and bake_tmp.is_file():
                    self.stats["baked_procedural"] += 1
                    return ImageSurface.open(str(bake_tmp), mode=mode)
            if channel.file_path and os.path.isfile(channel.file_path):
                return ImageSurface.open(channel.file_path, mode=mode)
            material.add_diagnostic(
                DiagnosticSeverity.WARNING,
                "PROCEDURAL_BAKE_SKIPPED",
                f"Could not bake procedural map chain ({' -> '.join(channel.node_chain)}); using scalar fallback.",
            )
            return None

        if not channel.file_path or not os.path.isfile(channel.file_path):
            material.add_diagnostic(
                DiagnosticSeverity.WARNING,
                "TEXTURE_FILE_NOT_FOUND",
                f"Texture file missing on disk: '{channel.file_path}'. Using material base value instead.",
            )
            return None

        try:
            return ImageSurface.open(channel.file_path, mode=mode)
        except Exception:
            # Fallback for exotic formats (EXR, HDR, TGA, DDS) via 3ds Max's native renderMap
            if self.bridge is not None and channel.raw_texmap is not None:
                res = self.settings.max_texture_resolution or self.settings.bake_procedural_resolution
                res = min(max(res, 512), 2048)
                bake_tmp = self.maps_dir / f"_conv_{self._texmap_handle(channel.raw_texmap)}.png"
                if self.bridge.render_texmap_to_file(
                    channel.raw_texmap, str(bake_tmp), width=res, height=res
                ) and bake_tmp.is_file():
                    return ImageSurface.open(str(bake_tmp), mode=mode)
            material.add_diagnostic(
                DiagnosticSeverity.WARNING,
                "UNSUPPORTED_TEXTURE_FORMAT",
                f"Could not decode texture '{channel.file_path}'; falling back to scalar value.",
            )
            return None

    @staticmethod
    def _apply_uv_crop(img: ImageSurface, channel: MapChannel) -> ImageSurface:
        if not channel.uv.crop_enabled:
            return img
        w, h = img.size
        left = max(0, min(w - 1, int(round(channel.uv.crop_u * w))))
        top = max(0, min(h - 1, int(round(channel.uv.crop_v * h))))
        right = max(left + 1, min(w, int(round((channel.uv.crop_u + channel.uv.crop_w) * w))))
        bottom = max(top + 1, min(h, int(round((channel.uv.crop_v + channel.uv.crop_h) * h))))
        return img.crop((left, top, right, bottom))

    @staticmethod
    def _apply_color_adjustments(img: ImageSurface, adj: ColorAdjustments) -> ImageSurface:
        if adj.is_identity():
            return img

        out = img.to_rgb()

        # 1. Hue / Saturation / Contrast / Tint
        if (
            abs(adj.hue_shift_deg) > 1e-3
            or abs(adj.saturation) > 1e-3
            or abs(adj.contrast) > 1e-3
        ):
            out = out.adjust_hsv_sat_contrast_tint(
                hue_shift_deg=adj.hue_shift_deg,
                saturation=adj.saturation,
                contrast=adj.contrast,
            )

        # 2. Gain + Brightness + Gamma + Invert in one single-pass C-speed LUT
        if (
            abs(adj.gain - 1.0) > 1e-4
            or abs(adj.brightness) > 1e-4
            or abs(adj.gamma - 1.0) > 1e-4
            or adj.invert
        ):
            inv_gamma = 1.0 / max(0.05, adj.gamma)
            lut = []
            for i in range(256):
                v = (i / 255.0) * adj.gain + adj.brightness
                v = max(0.0, min(1.0, v))
                if abs(adj.gamma - 1.0) > 1e-4:
                    v = math.pow(v, inv_gamma)
                if adj.invert:
                    v = 1.0 - v
                lut.append(max(0, min(255, int(round(v * 255.0)))))
            out = out.apply_lut(lut)

        # 3. Tint multiply/blend
        if adj.tint is not None and adj.tint_strength > 1e-4:
            out = out.adjust_hsv_sat_contrast_tint(
                tint=adj.tint,
                tint_strength=adj.tint_strength,
            )

        return out

    def _cap_resolution(self, img: ImageSurface) -> ImageSurface:
        cap = self.settings.max_texture_resolution
        if cap <= 0:
            return img
        w, h = img.size
        longest = max(w, h)
        if longest <= cap:
            return img
        scale = cap / float(longest)
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        return img.resize(new_size)

    def _save_image(self, img: ImageSurface, stem: str, ext: str, quality: Optional[int] = None) -> str:
        out_path = str(self.maps_dir / f"{stem}.{ext}")
        q = self.settings.jpg_quality if quality is None else int(quality)
        img.save(out_path, ext=ext, jpg_quality=q)
        return out_path

    def _texmap_handle(self, raw_texmap: object) -> int:
        if self.bridge is not None and raw_texmap is not None:
            return self.bridge.anim_handle(raw_texmap)
        return id(raw_texmap)

    def _make_cache_key(self, kind: str, channel: MapChannel, extra: Tuple = ()) -> str:
        src_id = (
            f"proc:{self._texmap_handle(channel.raw_texmap)}"
            if channel.kind in (MapSourceKind.PROCEDURAL_2D, MapSourceKind.OBJECT_SPACE_3D)
            else f"file:{channel.file_path}|solid:{channel.solid_color}"
        )
        payload = repr(
            (
                kind,
                src_id,
                channel.mix_amount,
                channel.uv.crop_enabled,
                channel.uv.crop_u,
                channel.uv.crop_v,
                channel.uv.crop_w,
                channel.uv.crop_h,
                channel.adjustments,
                self.settings.max_texture_resolution,
                extra,
            )
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


# ----------------------------------------------------------------------
# Public Helper: Height -> DirectX (-Y) Tangent-Space Normal Map
# ----------------------------------------------------------------------
def height_to_directx_normal(height_gray, strength: float = 2.0):
    """Accept either a PIL.Image or ImageSurface and return the same type as DirectX Normal Map."""
    if isinstance(height_gray, ImageSurface):
        return height_surface_to_directx_normal(height_gray, strength=strength)
    # PIL.Image compatibility
    pil_g = height_gray.convert("L")
    surf = ImageSurface(pil_g.width, pil_g.height, "L", bytearray(pil_g.tobytes()))
    out_surf = height_surface_to_directx_normal(surf, strength=strength)
    return Image.frombytes("RGB", out_surf.size, bytes(out_surf.data))


def _rgb_to_byte(rgb: ColorRGB) -> Tuple[int, int, int]:
    return (
        max(0, min(255, int(round(rgb[0] * 255.0)))),
        max(0, min(255, int(round(rgb[1] * 255.0)))),
        max(0, min(255, int(round(rgb[2] * 255.0)))),
    )


def _safe_filename(name: str) -> str:
    cleaned = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in name.strip())
    return cleaned[:48] or "Material"
