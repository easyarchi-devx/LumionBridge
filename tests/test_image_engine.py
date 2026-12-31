"""Pixel-level tests for LumionBridge's Pillow-based ImageEngine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from lumion_bridge.config import ExportFormat, ExportSettings, LumionTarget, TextureFormat
from lumion_bridge.image_engine import ImageEngine, height_to_directx_normal
from lumion_bridge.ir import (
    CanonicalPBRMaterial,
    ColorAdjustments,
    MapChannel,
    MapSourceKind,
    NormalMapFlags,
    UVTransform,
)


class TestImageEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.src_dir = self.tmp_dir / "src"
        self.out_dir = self.tmp_dir / "out"
        self.src_dir.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_gloss_to_roughness_inversion_and_legacy_polarity(self) -> None:
        # Source glossiness texture: bright (230/255 ~= 0.90 glossy -> ~0.10 rough)
        gloss_path = self.src_dir / "gloss.png"
        Image.new("L", (64, 64), 230).save(gloss_path)

        mat = CanonicalPBRMaterial(
            name="GlossyTile",
            sanitized_name="GlossyTile",
            roughness=0.1,
            roughness_source_was_gloss=True,
            roughness_map=MapChannel(file_path=str(gloss_path), input_gamma_is_srgb=False),
        )

        # Target Lumion 2023+ PBR (expects Roughness -> inverted dark pixel ~25-35)
        settings_pbr = ExportSettings(
            output_dir=self.out_dir / "pbr",
            lumion_target=LumionTarget.LUMION_PBR,
            calibrate_gloss_to_rough_curve=False,
            optimize_file_size=False,
        )
        engine_pbr = ImageEngine(settings_pbr)
        engine_pbr.process_material(mat)
        self.assertIsNotNone(mat.processed_maps.roughness_path)
        with Image.open(mat.processed_maps.roughness_path) as im:
            self.assertEqual(im.getpixel((32, 32)), 25)  # 255 - 230 = 25

        # Target Legacy Lumion <= 12.5 (expects Glossiness -> preserved bright 230)
        mat_legacy = CanonicalPBRMaterial(
            name="GlossyTile",
            sanitized_name="GlossyTile",
            roughness=0.1,
            roughness_source_was_gloss=True,
            roughness_map=MapChannel(file_path=str(gloss_path), input_gamma_is_srgb=False),
        )
        settings_leg = ExportSettings(
            output_dir=self.out_dir / "legacy",
            lumion_target=LumionTarget.LUMION_LEGACY,
            optimize_file_size=False,
        )
        engine_leg = ImageEngine(settings_leg)
        engine_leg.process_material(mat_legacy)
        self.assertIsNotNone(mat_legacy.processed_maps.glossiness_path)
        with Image.open(mat_legacy.processed_maps.glossiness_path) as im:
            self.assertEqual(im.getpixel((32, 32)), 230)

    def test_normal_flip_green_and_swap_rg(self) -> None:
        nrm_path = self.src_dir / "nrm.png"
        Image.new("RGB", (32, 32), (100, 200, 255)).save(nrm_path)

        mat = CanonicalPBRMaterial(
            name="Brick",
            sanitized_name="Brick",
            normal_map=MapChannel(
                file_path=str(nrm_path),
                normal_flags=NormalMapFlags(is_normal_map=True, flip_green=True, flip_red=False),
            ),
        )
        engine = ImageEngine(ExportSettings(output_dir=self.out_dir, optimize_file_size=False))
        engine.process_material(mat)
        with Image.open(mat.processed_maps.normal_path) as im:
            r, g, b = im.getpixel((16, 16))
            self.assertEqual(r, 100)
            self.assertEqual(g, 55)  # 255 - 200 = 55
            self.assertEqual(b, 255)

    def test_height_to_directx_normal_synthesis(self) -> None:
        # 1. Flat height map -> neutral tangent-space normal (128, 128, 255)
        flat = Image.new("L", (32, 32), 128)
        flat_nrm = height_to_directx_normal(flat, strength=2.0)
        r, g, b = flat_nrm.getpixel((16, 16))
        self.assertAlmostEqual(r, 128, delta=1)
        self.assertAlmostEqual(g, 128, delta=1)
        self.assertEqual(b, 255)

        # 2. Horizontal ramp rising left -> right: nx < 0 -> R < 128
        ramp = Image.new("L", (64, 64))
        for x in range(64):
            val = int(x * 4)
            for y in range(64):
                ramp.putpixel((x, y), min(255, val))
        ramp_nrm = height_to_directx_normal(ramp, strength=4.0)
        rx, gy, bz = ramp_nrm.getpixel((32, 32))
        self.assertLess(rx, 120)
        self.assertAlmostEqual(gy, 128, delta=2)
        self.assertGreater(bz, 180)

    def test_color_correction_mix_weight_crop_resize_and_dedup_cache(self) -> None:
        big_path = self.src_dir / "big_albedo.png"
        # Top half red, bottom half blue (256x256)
        im = Image.new("RGB", (256, 256), (200, 40, 40))
        for y in range(128, 256):
            for x in range(256):
                im.putpixel((x, y), (40, 40, 200))
        im.save(big_path)

        ch = MapChannel(
            file_path=str(big_path),
            mix_amount=0.5,  # 50% blend with base_color
            uv=UVTransform(crop_enabled=True, crop_u=0.0, crop_v=0.5, crop_w=1.0, crop_h=0.5),
            adjustments=ColorAdjustments(gain=1.0),
        )
        m1 = CanonicalPBRMaterial(name="MatA", sanitized_name="MatA", base_color=(0.0, 0.0, 0.0), base_color_map=ch)
        m2 = CanonicalPBRMaterial(name="MatB", sanitized_name="MatB", base_color=(0.0, 0.0, 0.0), base_color_map=ch)

        settings = ExportSettings(
            output_dir=self.out_dir,
            max_texture_resolution=64,
            color_texture_format=TextureFormat.PNG,
            optimize_file_size=False,
        )
        engine = ImageEngine(settings)
        engine.process_material(m1)
        engine.process_material(m2)

        # Deduplication: m2 must reuse m1's exact cached output!
        self.assertEqual(m1.processed_maps.base_color_path, m2.processed_maps.base_color_path)
        self.assertEqual(engine.stats["cache_hits"], 1)

        with Image.open(m1.processed_maps.base_color_path) as out:
            # Cropped 256x128 capped to longest=64 -> 64x32
            self.assertEqual(out.size, (64, 32))
            # Bottom half was blue (40,40,200) blended 50% with black -> ~(20,20,100)
            r, g, b = out.getpixel((32, 16))
            self.assertAlmostEqual(r, 20, delta=3)
            self.assertAlmostEqual(b, 100, delta=3)

    def test_gltf_orm_channel_packing(self) -> None:
        r_path = self.src_dir / "rough.png"
        m_path = self.src_dir / "metal.png"
        ao_path = self.src_dir / "ao.png"
        Image.new("L", (64, 64), 100).save(r_path)
        Image.new("L", (64, 64), 220).save(m_path)
        Image.new("L", (64, 64), 180).save(ao_path)

        mat = CanonicalPBRMaterial(
            name="PackedMetal",
            sanitized_name="PackedMetal",
            roughness_map=MapChannel(file_path=str(r_path)),
            metalness_map=MapChannel(file_path=str(m_path)),
            ao_map=MapChannel(file_path=str(ao_path)),
        )
        settings = ExportSettings(
            output_dir=self.out_dir,
            export_format=ExportFormat.GLB,
            optimize_file_size=False,
            pack_orm_sidecar=True,
        )
        engine = ImageEngine(settings)
        engine.process_material(mat)

        self.assertIsNotNone(mat.processed_maps.orm_packed_path)
        with Image.open(mat.processed_maps.orm_packed_path) as orm:
            r, g, b = orm.getpixel((32, 32))
            self.assertEqual((r, g, b), (180, 100, 220))  # R=AO, G=Rough, B=Metal

    def test_compact_file_size_reduces_normal_and_albedo_footprint(self) -> None:
        """Compact mode encodes noisy high-res Albedo & Normal maps as JPG (far smaller than PNG)
        while preserving lossless PNG for Opacity cutout masks."""
        import random

        rng = random.Random(42)
        noisy_nrm = self.src_dir / "noisy_normal.png"
        w, h = 256, 256
        px = bytearray(w * h * 3)
        for i in range(0, len(px), 3):
            px[i] = rng.randint(90, 165)
            px[i + 1] = rng.randint(90, 165)
            px[i + 2] = 255
        Image.frombytes("RGB", (w, h), bytes(px)).save(noisy_nrm)

        opac_src = self.src_dir / "leaf_alpha.png"
        Image.new("L", (64, 64), 255).save(opac_src)

        m_lossless = CanonicalPBRMaterial(
            name="Stone",
            sanitized_name="Stone",
            normal_map=MapChannel(file_path=str(noisy_nrm), normal_flags=NormalMapFlags(is_normal_map=True, flip_green=True)),
            opacity_map=MapChannel(file_path=str(opac_src)),
        )
        m_compact = CanonicalPBRMaterial(
            name="Stone",
            sanitized_name="Stone",
            normal_map=MapChannel(file_path=str(noisy_nrm), normal_flags=NormalMapFlags(is_normal_map=True, flip_green=True)),
            opacity_map=MapChannel(file_path=str(opac_src)),
        )

        ImageEngine(ExportSettings(output_dir=self.out_dir / "lossless", optimize_file_size=False)).process_material(m_lossless)
        ImageEngine(ExportSettings(output_dir=self.out_dir / "compact", optimize_file_size=True)).process_material(m_compact)

        lossless_bytes = Path(m_lossless.processed_maps.normal_path).stat().st_size
        compact_bytes = Path(m_compact.processed_maps.normal_path).stat().st_size
        self.assertTrue(m_compact.processed_maps.normal_path.endswith(".jpg"))
        self.assertTrue(m_compact.processed_maps.opacity_path.endswith(".png"))
        self.assertLess(compact_bytes, lossless_bytes * 0.4)

    def test_non_pillow_qt_fallback_pixel_math(self) -> None:
        """Verify pure-Python/Qt pixel math (used in 3ds Max 2023 without Pillow) matches Pillow."""
        from lumion_bridge import image_backend

        # Build a 32x32 sloped height ramp and compare Pillow vs non-Pillow Sobel normals
        w, h = 32, 32
        ramp_data = bytearray(w * h)
        for y in range(h):
            for x in range(w):
                ramp_data[y * w + x] = min(255, x * 8)
        surf = image_backend.ImageSurface(w, h, "L", ramp_data)

        pil_nrm = image_backend.height_surface_to_directx_normal(surf, strength=3.0)

        orig_flag = image_backend.HAS_PILLOW
        try:
            image_backend.HAS_PILLOW = False
            qt_nrm = image_backend.height_surface_to_directx_normal(surf, strength=3.0)

            # Interior pixels should match Pillow within +/- 1 LSB rounding
            idx = (16 * w + 16) * 3
            for ch in range(3):
                self.assertAlmostEqual(pil_nrm.data[idx + ch], qt_nrm.data[idx + ch], delta=2)

            # Test blend, contrast, saturation, hue, tint, and grayscale without Pillow
            red = image_backend.ImageSurface.new("RGB", (16, 16), (200, 40, 40))
            black = image_backend.ImageSurface.new("RGB", (16, 16), (0, 0, 0))
            blended = image_backend.ImageSurface.blend(black, red, 0.5)
            self.assertAlmostEqual(blended.data[0], 100, delta=2)

            tinted = red.adjust_hsv_sat_contrast_tint(
                saturation=-0.5, contrast=0.1, tint=(0.5, 1.0, 1.0), tint_strength=1.0
            )
            self.assertEqual(tinted.size, (16, 16))
            self.assertLess(tinted.data[0], 120)

            gray = red.to_gray()
            self.assertEqual(gray.mode, "L")
            self.assertGreater(gray.data[0], 60)
        finally:
            image_backend.HAS_PILLOW = orig_flag

    def test_pnm_codec_roundtrip_and_odd_widths(self) -> None:
        """Verify zero-pointer PPM/PGM codec handles odd (non-4-byte-aligned) widths & comments."""
        import io
        from lumion_bridge.image_backend import decode_pnm, encode_pnm

        # Odd dimensions 17x13 (not divisible by 4!) where raw QImage(RGB888) previously crashed
        w, h = 17, 13
        rgb_bytes = bytearray((i * 37) % 256 for i in range(w * h * 3))
        ppm = encode_pnm(w, h, "RGB", rgb_bytes)

        # Verify Pillow can decode our PPM natively
        with Image.open(io.BytesIO(ppm)) as pil_im:
            self.assertEqual(pil_im.size, (w, h))
            self.assertEqual(pil_im.tobytes(), bytes(rgb_bytes))

        # Verify our decoder parses PNM with embedded '# Created by Qt' comment lines
        commented_ppm = b"P6\n# Created by Qt\n17 13\n# comment 2\n255\n" + bytes(rgb_bytes)
        dw, dh, dmode, dpx = decode_pnm(commented_ppm)
        self.assertEqual((dw, dh, dmode), (w, h, "RGB"))
        self.assertEqual(dpx, rgb_bytes)

        # Grayscale PGM P5 round-trip
        gray_bytes = bytearray((i * 19) % 256 for i in range(w * h))
        pgm = encode_pnm(w, h, "L", gray_bytes)
        gw, gh, gmode, gpx = decode_pnm(pgm)
        self.assertEqual((gw, gh, gmode), (w, h, "L"))
        self.assertEqual(gpx, gray_bytes)


if __name__ == "__main__":
    unittest.main()
