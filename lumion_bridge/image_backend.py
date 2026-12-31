"""Crash-proof dual-backend image I/O and pixel processing (Pillow OR 3ds Max Qt QImage).

Safety Architecture for PySide2 (3ds Max 2020-2024) & PySide6 (3ds Max 2025-2027):
  Never touches QImage.constBits() or raw pointer QImage(uchar*, ...) constructors
  (which cause C++ Access Violations on unaligned RGB widths or temporary Python buffers
  in PySide2 5.15). Instead, exchanges pixels with Qt C++ exclusively through in-memory
  binary PPM (P6) / PGM (P5) via QBuffer + QImage.fromData() / QImage.save() — 100%
  memory-safe, 32-bit aligned, and zero external dependencies!
"""

from __future__ import annotations

import colorsys
import math
from typing import List, Optional, Tuple

try:
    from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps  # type: ignore

    HAS_PILLOW = True
except ImportError:
    Image = ImageChops = ImageEnhance = ImageFilter = ImageOps = None  # type: ignore
    HAS_PILLOW = False

try:
    from PySide6 import QtCore, QtGui  # type: ignore

    HAS_QT = True
except ImportError:
    try:
        from PySide2 import QtCore, QtGui  # type: ignore

        HAS_QT = True
    except ImportError:
        QtCore = QtGui = None  # type: ignore
        HAS_QT = False


def active_backend_name() -> str:
    if HAS_PILLOW:
        return "Pillow"
    if HAS_QT:
        return "Qt QImage (Built-in 3ds Max)"
    return "None"


def has_any_image_backend() -> bool:
    return HAS_PILLOW or HAS_QT


# ----------------------------------------------------------------------
# Crash-Proof PNM (PPM P6 / PGM P5) Codec for Zero-Pointer Qt Exchange
# ----------------------------------------------------------------------
def encode_pnm(width: int, height: int, mode: str, data: bytes | bytearray) -> bytes:
    """Encode tightly packed RGB ('P6') or L ('P5') bytes into binary PNM for QImage.fromData."""
    magic = "P6" if mode == "RGB" else "P5"
    header = f"{magic}\n{int(width)} {int(height)}\n255\n".encode("ascii")
    return header + bytes(data)


def decode_pnm(raw: bytes | bytearray) -> Tuple[int, int, str, bytearray]:
    """Parse binary PPM (P6) or PGM (P5) bytes (supporting # comments) into tightly packed bytes."""
    buf = bytes(raw)
    n = len(buf)
    i = 0
    tokens: List[bytes] = []

    while len(tokens) < 4 and i < n:
        # Skip whitespace
        while i < n and buf[i] in (9, 10, 13, 32):
            i += 1
        if i >= n:
            break
        # Skip comment lines
        if buf[i] == 35:  # '#'
            while i < n and buf[i] != 10:
                i += 1
            continue
        start = i
        while i < n and buf[i] not in (9, 10, 13, 32, 35):
            i += 1
        tokens.append(buf[start:i])

    if len(tokens) < 4:
        raise ValueError("Invalid PNM header returned by QImage")

    magic = tokens[0].decode("ascii")
    if magic == "P6":
        mode, channels = "RGB", 3
    elif magic == "P5":
        mode, channels = "L", 1
    else:
        raise ValueError(f"Unsupported PNM magic: {magic!r}")

    width = int(tokens[1])
    height = int(tokens[2])
    maxval = int(tokens[3])
    if maxval > 255:
        raise ValueError(f"Unsupported 16-bit PNM maxval: {maxval}")

    # Exactly one whitespace byte separates maxval from raw binary pixel data
    if i < n and buf[i] in (9, 10, 13, 32):
        i += 1

    expected = width * height * channels
    pixels = buf[i : i + expected]
    if len(pixels) != expected:
        raise ValueError(f"Truncated PNM payload: got {len(pixels)}, expected {expected}")

    return width, height, mode, bytearray(pixels)


def _qt_format(name: str):
    fmt_enum = getattr(QtGui.QImage, "Format", QtGui.QImage)
    return getattr(fmt_enum, name)


def _qt_qimage_to_surface(qimg, mode: str) -> "ImageSurface":
    """Extract tightly packed RGB or L bytes from QImage using QBuffer + PPM/PGM (zero raw pointers!)."""
    if mode == "L":
        conv = qimg.convertToFormat(_qt_format("Format_Grayscale8"))
        fmt_tag = "PGM"
    else:
        conv = qimg.convertToFormat(_qt_format("Format_RGB888"))
        fmt_tag = "PPM"

    qba = QtCore.QByteArray()
    qbuf = QtCore.QBuffer(qba)
    open_mode = getattr(
        getattr(QtCore.QIODevice, "OpenModeFlag", QtCore.QIODevice),
        "WriteOnly",
        QtCore.QIODevice.WriteOnly,
    )
    qbuf.open(open_mode)
    ok = conv.save(qbuf, fmt_tag)
    qbuf.close()
    if not ok:
        raise IOError(f"Qt QImage failed to serialize in-memory {fmt_tag}")

    raw_bytes = bytes(qba.data())
    w, h, parsed_mode, pixels = decode_pnm(raw_bytes)
    return ImageSurface(w, h, parsed_mode, pixels)


def _surface_to_qt_qimage(surf: "ImageSurface"):
    """Construct a Qt-owned QImage safely via QImage.fromData(PPM/PGM) (zero raw pointers!)."""
    fmt_tag = "PPM" if surf.mode == "RGB" else "PGM"
    payload = encode_pnm(surf.width, surf.height, surf.mode, surf.data)
    qimg = QtGui.QImage.fromData(payload, fmt_tag)
    if qimg.isNull():
        raise IOError(f"Qt QImage.fromData failed for {fmt_tag} ({surf.width}x{surf.height})")
    return qimg


def probe_image_size(file_path: str) -> Optional[Tuple[int, int]]:
    """Fast header-only dimension probe without decoding full pixels."""
    if HAS_PILLOW:
        try:
            with Image.open(file_path) as im:
                return (int(im.width), int(im.height))
        except Exception:
            return None
    if HAS_QT:
        try:
            reader = QtGui.QImageReader(str(file_path))
            sz = reader.size()
            if sz.isValid():
                return (int(sz.width()), int(sz.height()))
        except Exception:
            return None
    return None


# ----------------------------------------------------------------------
# Unified ImageSurface Abstraction (Pillow or Crash-Proof Qt QImage)
# ----------------------------------------------------------------------
class ImageSurface:
    """Backend-agnostic 8-bit RGB or Grayscale ('L') image container."""

    def __init__(self, width: int, height: int, mode: str, data: bytearray) -> None:
        if mode not in ("RGB", "L"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.width = int(width)
        self.height = int(height)
        self.mode = mode
        self.channels = 3 if mode == "RGB" else 1
        self.data = data

    @property
    def size(self) -> Tuple[int, int]:
        return (self.width, self.height)

    # ------------------------------------------------------------------
    # Constructors & File I/O
    # ------------------------------------------------------------------
    @classmethod
    def new(cls, mode: str, size: Tuple[int, int], color: int | Tuple[int, int, int]) -> "ImageSurface":
        w, h = int(size[0]), int(size[1])
        if mode == "L":
            val = int(color) if isinstance(color, (int, float)) else int(color[0])
            return cls(w, h, "L", bytearray([max(0, min(255, val))]) * (w * h))
        if isinstance(color, (int, float)):
            c = max(0, min(255, int(color)))
            px = bytes((c, c, c))
        else:
            px = bytes((max(0, min(255, int(color[0]))), max(0, min(255, int(color[1]))), max(0, min(255, int(color[2])))))
        return cls(w, h, "RGB", bytearray(px * (w * h)))

    @classmethod
    def open(cls, file_path: str, mode: str = "RGB", force_backend: Optional[str] = None) -> "ImageSurface":
        use_pil = (force_backend == "pil") or (force_backend is None and HAS_PILLOW)
        if use_pil and HAS_PILLOW:
            with Image.open(file_path) as im:
                conv = im.convert(mode)
                return cls(conv.width, conv.height, mode, bytearray(conv.tobytes()))

        if HAS_QT:
            qimg = QtGui.QImage(str(file_path))
            if qimg.isNull():
                raise IOError(f"Qt QImage could not load image: {file_path}")
            return _qt_qimage_to_surface(qimg, mode)

        raise RuntimeError("No image backend available (neither Pillow nor PySide/Qt QImage found).")

    def save(self, out_path: str, ext: str = "png", jpg_quality: int = 88) -> None:
        ext_low = ext.lower().lstrip(".")
        if HAS_PILLOW:
            im = Image.frombytes(self.mode, (self.width, self.height), bytes(self.data))
            if ext_low in ("jpg", "jpeg"):
                im.convert("RGB").save(out_path, format="JPEG", quality=jpg_quality, optimize=True)
            else:
                im.save(out_path, format="PNG", compress_level=9, optimize=True)
            return

        if HAS_QT:
            if ext_low in ("jpg", "jpeg"):
                rgb = self.to_rgb()
                qimg = _surface_to_qt_qimage(rgb)
                if not qimg.save(str(out_path), "JPG", int(jpg_quality)):
                    raise IOError(f"Qt QImage failed to save JPEG: {out_path}")
            else:
                qimg = _surface_to_qt_qimage(self)
                # Qt PNG quality 10 -> maximum lossless zlib compression (level 9)
                if not qimg.save(str(out_path), "PNG", 10):
                    raise IOError(f"Qt QImage failed to save PNG: {out_path}")
            return

        raise RuntimeError("No image backend available to save image.")

    # ------------------------------------------------------------------
    # Fast Conversions & Geometric Ops
    # ------------------------------------------------------------------
    def to_rgb(self) -> "ImageSurface":
        if self.mode == "RGB":
            return self
        out = bytearray(self.width * self.height * 3)
        src = self.data
        out[0::3] = src
        out[1::3] = src
        out[2::3] = src
        return ImageSurface(self.width, self.height, "RGB", out)

    def to_gray(self) -> "ImageSurface":
        if self.mode == "L":
            return self
        if HAS_PILLOW:
            im = Image.frombytes("RGB", (self.width, self.height), bytes(self.data)).convert("L")
            return ImageSurface(self.width, self.height, "L", bytearray(im.tobytes()))
        if HAS_QT:
            qimg = _surface_to_qt_qimage(self)
            return _qt_qimage_to_surface(qimg, "L")
        src = self.data
        n = self.width * self.height
        out = bytearray(n)
        for i in range(n):
            p = i * 3
            out[i] = (src[p] * 77 + src[p + 1] * 150 + src[p + 2] * 29) >> 8
        return ImageSurface(self.width, self.height, "L", out)

    def crop(self, box: Tuple[int, int, int, int]) -> "ImageSurface":
        left, top, right, bottom = box
        new_w = max(1, right - left)
        new_h = max(1, bottom - top)
        ch = self.channels
        row_src = self.width * ch
        row_dst = new_w * ch
        out = bytearray(row_dst * new_h)
        src = self.data
        for y in range(new_h):
            s_off = (top + y) * row_src + left * ch
            d_off = y * row_dst
            out[d_off : d_off + row_dst] = src[s_off : s_off + row_dst]
        return ImageSurface(new_w, new_h, self.mode, out)

    def resize(self, new_size: Tuple[int, int]) -> "ImageSurface":
        nw, nh = max(1, int(new_size[0])), max(1, int(new_size[1]))
        if (nw, nh) == (self.width, self.height):
            return self
        if HAS_PILLOW:
            im = Image.frombytes(self.mode, (self.width, self.height), bytes(self.data))
            im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            return ImageSurface(nw, nh, self.mode, bytearray(im.tobytes()))
        if HAS_QT:
            qimg = _surface_to_qt_qimage(self)
            aspect = getattr(
                getattr(QtCore.Qt, "AspectRatioMode", QtCore.Qt),
                "IgnoreAspectRatio",
                QtCore.Qt.IgnoreAspectRatio,
            )
            smooth = getattr(
                getattr(QtCore.Qt, "TransformationMode", QtCore.Qt),
                "SmoothTransformation",
                QtCore.Qt.SmoothTransformation,
            )
            scaled = qimg.scaled(nw, nh, aspect, smooth)
            return _qt_qimage_to_surface(scaled, self.mode)
        ch = self.channels
        out = bytearray(nw * nh * ch)
        src = self.data
        for y in range(nh):
            sy = (y * self.height) // nh
            for x in range(nw):
                sx = (x * self.width) // nw
                si = (sy * self.width + sx) * ch
                di = (y * nw + x) * ch
                out[di : di + ch] = src[si : si + ch]
        return ImageSurface(nw, nh, self.mode, out)

    # ------------------------------------------------------------------
    # Pixel-Level LUT, Blend, Channel Split/Merge & Adjustments
    # ------------------------------------------------------------------
    def apply_lut(self, lut: List[int]) -> "ImageSurface":
        """Apply a 256-entry byte lookup table to every channel in C speed via bytes.translate()."""
        table = bytes(max(0, min(255, int(v))) for v in lut)
        return ImageSurface(self.width, self.height, self.mode, bytearray(self.data.translate(table)))

    def split_rgb(self) -> Tuple[bytearray, bytearray, bytearray]:
        rgb = self.to_rgb()
        return (bytearray(rgb.data[0::3]), bytearray(rgb.data[1::3]), bytearray(rgb.data[2::3]))

    @classmethod
    def merge_rgb(cls, size: Tuple[int, int], r: bytearray, g: bytearray, b: bytearray) -> "ImageSurface":
        w, h = int(size[0]), int(size[1])
        out = bytearray(w * h * 3)
        out[0::3] = r
        out[1::3] = g
        out[2::3] = b
        return cls(w, h, "RGB", out)

    @classmethod
    def blend(cls, a: "ImageSurface", b: "ImageSurface", alpha: float) -> "ImageSurface":
        """Linear blend: out = a * (1 - alpha) + b * alpha."""
        t = max(0.0, min(1.0, float(alpha)))
        if t <= 1e-5:
            return a
        if t >= 1.0 - 1e-5:
            return b
        if HAS_PILLOW:
            im_a = Image.frombytes(a.mode, a.size, bytes(a.data))
            im_b = Image.frombytes(b.mode, b.size, bytes(b.data))
            out = Image.blend(im_a, im_b, t)
            return cls(a.width, a.height, a.mode, bytearray(out.tobytes()))
        w1 = int(round((1.0 - t) * 256.0))
        w2 = 256 - w1
        out = bytearray(((x * w1 + y * w2) >> 8) for x, y in zip(a.data, b.data))
        return cls(a.width, a.height, a.mode, out)

    def adjust_hsv_sat_contrast_tint(
        self,
        *,
        hue_shift_deg: float = 0.0,
        saturation: float = 0.0,
        contrast: float = 0.0,
        tint: Optional[Tuple[float, float, float]] = None,
        tint_strength: float = 0.0,
    ) -> "ImageSurface":
        """Apply hue, saturation, contrast, and tint adjustments using Pillow or pure Python."""
        rgb = self.to_rgb()
        if HAS_PILLOW:
            im = Image.frombytes("RGB", rgb.size, bytes(rgb.data))
            if abs(hue_shift_deg) > 1e-3:
                hsv = im.convert("HSV")
                h_ch, s_ch, v_ch = hsv.split()
                shift = int(round((hue_shift_deg / 360.0) * 255.0)) % 256
                h_ch = h_ch.point(lambda p: (p + shift) % 256)
                im = Image.merge("HSV", (h_ch, s_ch, v_ch)).convert("RGB")
            if abs(saturation) > 1e-3:
                im = ImageEnhance.Color(im).enhance(max(0.0, 1.0 + saturation))
            if abs(contrast) > 1e-3:
                im = ImageEnhance.Contrast(im).enhance(max(0.0, 1.0 + contrast))
            if tint is not None and tint_strength > 1e-4:
                t_col = (
                    max(0, min(255, int(round(tint[0] * 255.0)))),
                    max(0, min(255, int(round(tint[1] * 255.0)))),
                    max(0, min(255, int(round(tint[2] * 255.0)))),
                )
                tint_im = Image.new("RGB", im.size, t_col)
                im = Image.blend(im, ImageChops.multiply(im, tint_im), max(0.0, min(1.0, tint_strength)))
            return ImageSurface(im.width, im.height, "RGB", bytearray(im.tobytes()))

        out = rgb
        if abs(contrast) > 1e-3:
            factor = max(0.0, 1.0 + contrast)
            lut = [max(0, min(255, int(round(128.0 + (i - 128.0) * factor)))) for i in range(256)]
            out = out.apply_lut(lut)

        if abs(hue_shift_deg) > 1e-3 or abs(saturation) > 1e-3:
            src = out.data
            dst = bytearray(len(src))
            h_shift = (hue_shift_deg / 360.0) % 1.0
            sat_f = max(0.0, 1.0 + saturation)
            do_hue = abs(hue_shift_deg) > 1e-3
            for i in range(0, len(src), 3):
                r, g, b = src[i], src[i + 1], src[i + 2]
                if not do_hue:
                    lum = 0.299 * r + 0.587 * g + 0.114 * b
                    dst[i] = max(0, min(255, int(round(lum + (r - lum) * sat_f))))
                    dst[i + 1] = max(0, min(255, int(round(lum + (g - lum) * sat_f))))
                    dst[i + 2] = max(0, min(255, int(round(lum + (b - lum) * sat_f))))
                else:
                    h_v, s_v, v_v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
                    h_v = (h_v + h_shift) % 1.0
                    s_v = max(0.0, min(1.0, s_v * sat_f))
                    nr, ng, nb = colorsys.hsv_to_rgb(h_v, s_v, v_v)
                    dst[i] = int(round(nr * 255.0))
                    dst[i + 1] = int(round(ng * 255.0))
                    dst[i + 2] = int(round(nb * 255.0))
            out = ImageSurface(out.width, out.height, "RGB", dst)

        if tint is not None and tint_strength > 1e-4:
            ts = max(0.0, min(1.0, tint_strength))
            tr, tg, tb = tint
            r_ch, g_ch, b_ch = out.split_rgb()
            r_lut = bytes(max(0, min(255, int(round(i * (1.0 - ts + ts * tr))))) for i in range(256))
            g_lut = bytes(max(0, min(255, int(round(i * (1.0 - ts + ts * tg))))) for i in range(256))
            b_lut = bytes(max(0, min(255, int(round(i * (1.0 - ts + ts * tb))))) for i in range(256))
            out = ImageSurface.merge_rgb(
                out.size,
                bytearray(r_ch.translate(r_lut)),
                bytearray(g_ch.translate(g_lut)),
                bytearray(b_ch.translate(b_lut)),
            )

        return out


# ----------------------------------------------------------------------
# Height/Bump -> DirectX (-Y) Tangent-Space Normal Map Synthesis
# ----------------------------------------------------------------------
def height_surface_to_directx_normal(height_gray: ImageSurface, strength: float = 2.0) -> ImageSurface:
    """Convert a grayscale ImageSurface into a DirectX (-Y) tangent-space Normal Map."""
    gray = height_gray.to_gray()
    w, h = gray.width, gray.height

    if HAS_PILLOW:
        pil_gray = Image.frombytes("L", (w, h), bytes(gray.data))
        gx_bytes = pil_gray.filter(
            ImageFilter.Kernel(size=(3, 3), kernel=(-1, 0, 1, -2, 0, 2, -1, 0, 1), scale=8.0, offset=128.0)
        ).tobytes()
        gy_bytes = pil_gray.filter(
            ImageFilter.Kernel(size=(3, 3), kernel=(-1, -2, -1, 0, 0, 0, 1, 2, 1), scale=8.0, offset=128.0)
        ).tobytes()

        out_bytes = bytearray(w * h * 3)
        scale = strength / 64.0
        _sqrt = math.sqrt
        for idx in range(w * h):
            dx = (gx_bytes[idx] - 128) * scale
            dy = (gy_bytes[idx] - 128) * scale
            nx = -dx
            ny = dy
            inv_len = 1.0 / _sqrt(nx * nx + ny * ny + 1.0)
            p = idx * 3
            out_bytes[p] = max(0, min(255, int(round((nx * inv_len * 0.5 + 0.5) * 255.0))))
            out_bytes[p + 1] = max(0, min(255, int(round((ny * inv_len * 0.5 + 0.5) * 255.0))))
            out_bytes[p + 2] = max(0, min(255, int(round((inv_len * 0.5 + 0.5) * 255.0))))
        return ImageSurface(w, h, "RGB", out_bytes)

    # Pure-Python Sobel pass (runs inside 3ds Max Qt without Pillow)
    # Cap ultra-high-res 4K/8K bump synthesis to max 2048px so pure-Python Sobel stays snappy (<2s)
    if max(w, h) > 2048:
        factor = 2048.0 / float(max(w, h))
        gray = gray.resize((max(1, int(round(w * factor))), max(1, int(round(h * factor)))))
        w, h = gray.width, gray.height

    src = gray.data
    out_bytes = bytearray(w * h * 3)
    scale = strength / (64.0 * 8.0)
    _sqrt = math.sqrt

    for y in range(h):
        ym1 = (y - 1 if y > 0 else 0) * w
        y0 = y * w
        yp1 = (y + 1 if y + 1 < h else h - 1) * w
        for x in range(w):
            xm1 = x - 1 if x > 0 else 0
            xp1 = x + 1 if x + 1 < w else w - 1

            tl = src[ym1 + xm1]
            tc = src[ym1 + x]
            tr = src[ym1 + xp1]
            ml = src[y0 + xm1]
            mr = src[y0 + xp1]
            bl = src[yp1 + xm1]
            bc = src[yp1 + x]
            br = src[yp1 + xp1]

            dx = ((tr + 2 * mr + br) - (tl + 2 * ml + bl)) * scale
            dy = ((bl + 2 * bc + br) - (tl + 2 * tc + tr)) * scale

            nx = -dx
            ny = dy
            inv_len = 1.0 / _sqrt(nx * nx + ny * ny + 1.0)
            p = (y0 + x) * 3
            out_bytes[p] = max(0, min(255, int(round((nx * inv_len * 0.5 + 0.5) * 255.0))))
            out_bytes[p + 1] = max(0, min(255, int(round((ny * inv_len * 0.5 + 0.5) * 255.0))))
            out_bytes[p + 2] = max(0, min(255, int(round((inv_len * 0.5 + 0.5) * 255.0))))

    return ImageSurface(w, h, "RGB", out_bytes)
