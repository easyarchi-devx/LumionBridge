"""Packages LumionBridge into a drag-and-drop 3ds Max .mzp installer archive."""

from __future__ import annotations

import zipfile
from pathlib import Path

MZP_RUN_SCRIPT = """name "LumionBridge"
version 1.0
treeCopy "lumion_bridge" to "$userScripts\\LumionBridge\\lumion_bridge"
treeCopy "lumion_bridge\\assets\\icons" to "$userIcons"
copy "lumion_bridge_launcher.ms" to "$userScripts\\LumionBridge"
run "$userScripts\\LumionBridge\\lumion_bridge_launcher.ms"
drop "$userScripts\\LumionBridge\\lumion_bridge_launcher.ms"
clear temp
"""

_INCLUDED_SUFFIXES = {".py", ".png", ".bmp"}


def build_mzp(output_path: Path = Path("dist/LumionBridge.mzp")) -> Path:
    root = Path(__file__).resolve().parent
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mzp.run", MZP_RUN_SCRIPT)
        zf.write(root / "lumion_bridge_launcher.ms", arcname="lumion_bridge_launcher.ms")

        pkg_dir = root / "lumion_bridge"
        for file_path in sorted(pkg_dir.rglob("*")):
            if not file_path.is_file() or "__pycache__" in file_path.parts:
                continue
            if file_path.suffix.lower() not in _INCLUDED_SUFFIXES:
                continue
            rel = file_path.relative_to(root)
            zf.write(file_path, arcname=rel.as_posix())

    return output_path


if __name__ == "__main__":
    out = build_mzp()
    print(f"Built 3ds Max installer package: {out}")
