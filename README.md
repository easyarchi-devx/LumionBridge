<p align="center">
  <img src="lumion_bridge/assets/lumion_bridge_logo.png" alt="LumionBridge Logo" width="112" />
</p>

<h1 align="center">LumionBridge v1.0.0</h1>
<p align="center">
  <strong>Non-Destructive 3ds Max (Corona • V-Ray • FStorm) → Lumion PBR Exporter</strong><br />
  Zero external dependencies • Native 3ds Max 2020–2027 • Lumion 12.5 – 2026+
</p>

---

**LumionBridge** understands **Corona Physical**, **Corona Legacy**, **V-Ray**, and **FStorm** materials—including nested shader trees (`CoronaAO`, `ColorCorrection`, `Falloff`, `Normal`, `Mix`, `Layered`) and `Multi/Sub-Object` hierarchies—normalizes them into a **Canonical PBR Metalness/Roughness IR**, flattens/synthesizes Lumion-ready maps using 3ds Max's built-in Qt image engine (no `pip` or `Pillow` required), and exports clean **`.GLB`**, **`.FBX`**, **`.glTF`**, or **`.DAE`** files **without mutating your working `.max` scene**.

---

## Key Features

| Capability | Details |
| :--- | :--- |
| **100% Non-Destructive** | Snapshots your 3ds Max scene (`Hold` / `Fetch`) and restores original materials, transforms, and FPS automatically after export. |
| **Zero External Dependencies** | Runs natively on 3ds Max's built-in Qt `QImage` (PySide2 / PySide6) — no `pip` or `Pillow` installation required. |
| **Full Lumion PBR Pipeline** | **`.GLB`** (`glTFMaterial` full Metal/Rough/Normal/Clearcoat for Lumion 2024–2026+), **`.FBX`** (`Standardmaterial` + 25 FPS animations), **`.glTF`**, and triangulated **`.DAE`**. |
| **Smart Pivot Control** | Aligns Lumion's Insertion Point cleanly to your **Selected Model Pivot** (including closed 3ds Max Groups), **Bottom-Center**, or **World Origin (0,0,0)**. |
| **Bump → DirectX Normal** | Automatic Sobel height-to-DirectX (`-Y`) normal map synthesis plus `CoronaNormal`/`VRayNormalMap`/`FStormNormal` channel normalization. |
| **Compact File Sizes** | High-quality JPEG compression for Albedo/Normal/Roughness (~5–10× smaller `.GLB`) while preserving lossless PNG for Opacity cutout masks. |
| **Clean Export Folder** | Keeps only your exported `.glb`/`.fbx` model visible at top level; pockets `Maps/`, manifest, and logs inside `_LumionBridge_Data/<model>/`. |
| **Pre-Flight Audit** | Read-only Qt inspector flagging `MissingMtl`, negative-scale meshes, proxies, scatter systems, and raw 3ds Max material properties. |

---

## Supported Source Materials & Maps

* **Chaos Corona:** `CoronaPhysicalMtl` (Roughness & Glossiness modes), `CoronaLegacyMtl` / `CoronaMtl`, `CoronaLightMtl`, `CoronaLayeredMtl`, `CoronaBitmap`, `CoronaNormal`, `CoronaColorCorrect`, `CoronaColor`, `CoronaMix`, `CoronaTriplanar`, `CoronaAO`, `CoronaMultiMap`.
* **Chaos V-Ray:** `VRayMtl` (classic Spec/Gloss & modern Metalness/Roughness), `VRay2SidedMtl`, `VRayBlendMtl`, `VRayLightMtl`, `VRayOverrideMtl`, `VRayCarPaintMtl`, `VRayBitmap`/`VRayHDRI`, `VRayNormalMap`, `VRayColor`, `VRayCompTex`, `VRayTriplanarTex`, `VRayDirt`.
* **FStorm Render:** `FStormMaterial`, `FStormPBRMaterial`, `FStormMixMat`, `FStormLightMat`, `FStormBitmap`, `FStormNormal`, `FStormColorCorrection`, `FStormMix`, `FStormDirt`.
* **Native 3ds Max:** `PhysicalMaterial`, `Standardmaterial`, `glTFMaterial`, `Multimaterial` (`Multi/Sub-Object`), `Shell_Material`, `DoubleSided`, `Bitmaptexture`, `ColorCorrection`, `Output`, `Falloff`, `Normal_Bump`.

> **Note on Render Licenses:** No paid Corona/V-Ray/FStorm license is required—only the free trial/demo plugin DLLs installed in 3ds Max so `ParamBlock2` properties load instead of `MissingMtl` placeholders.

---

## Installation in 3ds Max (2020–2027)

1. Download **`LumionBridge.mzp`** from Releases (or build it via `python3 build_mzp.py`).
2. **Drag & drop `LumionBridge.mzp`** directly into your 3ds Max viewport — the dialog launches immediately and installs the custom toolbar icon automatically.
3. **Pin to your Toolbar:** Go to **Customize → Customize User Interface → Toolbars**, select Category **`LumionBridge`**, and drag **`LumionBridge`** onto any toolbar.

---

## Recommended Export Settings for Lumion 2024+

* **Static Models / Props / Architecture:** Format **`.GLB`** + Max Texture Size **`2048 px (2K)`** + **`Optimize File Size`** + **`Selected Model Pivot`**.
* **Animated Models (Fans, Doors, Vehicles):** Format **`.FBX`** + **`Export Animations (25 FPS for Lumion)`**.
* **Legacy Collada Workflow:** Format **`.DAE`** (automatically triangulated with single-matrix transforms and relative texture paths).

---

## Running the Automated Test Suite

```bash
python3 -m unittest discover -s tests -v
```

---

## Support & Contact

Questions, bug reports, or feature suggestions? Reach out at **folarinizhaq@gmail.com** (also accessible directly via the **Help** button inside the LumionBridge dialog).

## License

**All Rights Reserved** — Copyright © 2026 EasyArchi (EasyArchi Viz and Architecture). Free to install and use in 3ds Max for personal and commercial visualization projects; redistribution, modification, or resale of the plugin is prohibited without written permission. See [LICENSE](LICENSE) for full terms.
