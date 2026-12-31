"""3ds Max Qt Dialog (PySide6 / PySide2 compatible) for LumionBridge.

Zero external dependencies required — uses 3ds Max's built-in Qt QImage
automatically when Pillow is not installed!
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

try:
    from PySide6 import QtCore, QtGui, QtWidgets  # type: ignore
except ImportError:  # 3ds Max 2020-2024 uses PySide2
    from PySide2 import QtCore, QtGui, QtWidgets  # type: ignore

from .. import SUPPORT_EMAIL, __app_name__, __version__
from ..builders.exporter import LumionBridgeExporter, SceneAuditReport
from ..config import ExportFormat, ExportSettings, LumionTarget, PivotMode
from ..image_backend import active_backend_name
from ..max_bridge import MaxRuntimeBridge

# Module-level reference prevents Python GC from closing the modeless 3ds Max dialog
_ACTIVE_DIALOG: Optional["LumionBridgeDialog"] = None
_LOGO_PATH = Path(__file__).resolve().parent.parent / "assets" / "lumion_bridge_logo.png"


def _qt_window_flag(name: str):
    flag_enum = getattr(QtCore.Qt, "WindowType", QtCore.Qt)
    return getattr(flag_enum, name)


class LumionBridgeDialog(QtWidgets.QDialog):
    """Main dockable/floating 3ds Max dialog for inspecting and exporting to Lumion."""

    def __init__(
        self,
        bridge: Optional[MaxRuntimeBridge] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.bridge = bridge or MaxRuntimeBridge()
        self._last_report: Optional[SceneAuditReport] = None

        # Enable native Minimize, Maximize, and Close buttons on the dialog title bar
        self.setWindowFlags(
            _qt_window_flag("Window")
            | _qt_window_flag("WindowTitleHint")
            | _qt_window_flag("WindowSystemMenuHint")
            | _qt_window_flag("WindowMinimizeButtonHint")
            | _qt_window_flag("WindowMaximizeButtonHint")
            | _qt_window_flag("WindowCloseButtonHint")
        )

        self.setWindowTitle(f"{__app_name__} v{__version__} — 3ds Max to Lumion PBR Exporter")
        if _LOGO_PATH.is_file():
            self.setWindowIcon(QtGui.QIcon(str(_LOGO_PATH)))
        self.resize(1060, 700)
        self._build_ui()
        self._wire_signals()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setSpacing(10)

        # Top banner with custom LumionBridge logo + Inspect + Help buttons
        header = QtWidgets.QHBoxLayout()
        if _LOGO_PATH.is_file():
            logo_lbl = QtWidgets.QLabel()
            pix = QtGui.QPixmap(str(_LOGO_PATH))
            if not pix.isNull():
                keep_ar = getattr(
                    getattr(QtCore.Qt, "AspectRatioMode", QtCore.Qt),
                    "KeepAspectRatio",
                    QtCore.Qt.KeepAspectRatio,
                )
                smooth = getattr(
                    getattr(QtCore.Qt, "TransformationMode", QtCore.Qt),
                    "SmoothTransformation",
                    QtCore.Qt.SmoothTransformation,
                )
                logo_lbl.setPixmap(pix.scaled(32, 32, keep_ar, smooth))
                logo_lbl.setFixedSize(34, 34)
                header.addWidget(logo_lbl)

        title = QtWidgets.QLabel(f"<b>{__app_name__}</b> — Corona • V-Ray • FStorm → Lumion PBR")
        title.setStyleSheet("font-size: 15px;")
        header.addWidget(title)
        header.addStretch()

        backend_lbl = QtWidgets.QLabel(f"Image Engine: <b>{active_backend_name()}</b>")
        backend_lbl.setStyleSheet("color: #9ec5fe; margin-right: 10px;")
        header.addWidget(backend_lbl)

        self.btn_scan = QtWidgets.QPushButton("Inspect Scene (Pre-Flight Audit)")
        self.btn_scan.setMinimumHeight(32)
        header.addWidget(self.btn_scan)

        self.btn_help = QtWidgets.QPushButton("Help")
        self.btn_help.setMinimumHeight(32)
        self.btn_help.setMinimumWidth(68)
        self.btn_help.setToolTip(f"Support && feedback: {SUPPORT_EMAIL}")
        header.addWidget(self.btn_help)

        root.addLayout(header)

        # Main splitter: Left = Settings, Right = Inspector Tabs
        horiz = getattr(getattr(QtCore.Qt, "Orientation", QtCore.Qt), "Horizontal", QtCore.Qt.Horizontal)
        splitter = QtWidgets.QSplitter(horiz)

        # --- Left Settings Panel ---
        settings_widget = QtWidgets.QWidget()
        settings_widget.setMinimumWidth(400)
        settings_layout = QtWidgets.QVBoxLayout(settings_widget)
        settings_layout.setContentsMargins(0, 0, 8, 0)

        # Output group (escape '&' as '&&' so Qt renders '&' instead of an underline mnemonic)
        grp_out = QtWidgets.QGroupBox("Output && Format")
        form_out = QtWidgets.QFormLayout(grp_out)

        dir_row = QtWidgets.QHBoxLayout()
        self.edit_out_dir = QtWidgets.QLineEdit(str(Path.home() / "Documents" / "LumionBridge_Exports"))
        self.btn_browse = QtWidgets.QPushButton("...")
        self.btn_browse.setMaximumWidth(36)
        dir_row.addWidget(self.edit_out_dir)
        dir_row.addWidget(self.btn_browse)
        form_out.addRow("Export Folder:", dir_row)

        self.edit_scene_name = QtWidgets.QLineEdit("scene_lumion")
        form_out.addRow("File Name:", self.edit_scene_name)

        self.cmb_target = QtWidgets.QComboBox()
        self.cmb_target.addItem("Lumion 2023–2026+ (Full PBR Metal/Rough)", LumionTarget.LUMION_PBR)
        self.cmb_target.addItem("Lumion 12.5 && Earlier (Legacy Diffuse/Gloss)", LumionTarget.LUMION_LEGACY)
        form_out.addRow("Lumion Version:", self.cmb_target)

        self.cmb_format = QtWidgets.QComboBox()
        self.cmb_format.addItem(".GLB (Recommended — Full PBR for Lumion 2024+)", ExportFormat.GLB)
        self.cmb_format.addItem(".FBX (Universal Standard Maps + Animations)", ExportFormat.FBX)
        self.cmb_format.addItem(".glTF (PBR + External Maps)", ExportFormat.GLTF)
        self.cmb_format.addItem(".DAE (Collada)", ExportFormat.DAE)
        form_out.addRow("Format:", self.cmb_format)
        settings_layout.addWidget(grp_out)

        # Texture processing group
        grp_tex = QtWidgets.QGroupBox("Texture Engine")
        form_tex = QtWidgets.QFormLayout(grp_tex)

        self.cmb_max_res = QtWidgets.QComboBox()
        self.cmb_max_res.addItem("2048 px (2K — Recommended)", 2048)
        self.cmb_max_res.addItem("4096 px (4K — Hero Assets)", 4096)
        self.cmb_max_res.addItem("1024 px (1K — Lightweight)", 1024)
        self.cmb_max_res.addItem("Original (No Downscale)", 0)
        form_tex.addRow("Max Texture Size:", self.cmb_max_res)

        self.chk_optimize_size = QtWidgets.QCheckBox("Optimize File Size (Compact JPG Textures — ~5–10× smaller)")
        self.chk_optimize_size.setChecked(True)
        self.chk_optimize_size.setToolTip(
            "Encodes Albedo, Normal, and Roughness maps as high-quality JPG instead of huge 24-bit PNGs "
            "(dramatically smaller .GLB files with virtually identical visual quality in Lumion)."
        )
        form_tex.addRow(self.chk_optimize_size)

        self.chk_bump_to_normal = QtWidgets.QCheckBox("Convert grayscale Bump → DirectX Normal")
        self.chk_bump_to_normal.setChecked(True)
        form_tex.addRow(self.chk_bump_to_normal)

        self.chk_gloss_curve = QtWidgets.QCheckBox("Calibrate GGX Gloss → Lumion Roughness")
        self.chk_gloss_curve.setChecked(True)
        form_tex.addRow(self.chk_gloss_curve)

        self.chk_embed = QtWidgets.QCheckBox("Embed Textures in FBX / GLB")
        self.chk_embed.setChecked(True)
        form_tex.addRow(self.chk_embed)

        self.chk_clean_folder = QtWidgets.QCheckBox("Keep Export Folder Clean (Pocket logs && maps in subfolder)")
        self.chk_clean_folder.setChecked(True)
        self.chk_clean_folder.setToolTip(
            "Keeps only your exported .GLB/.FBX model visible in the export folder; "
            "pockets Maps, manifest, and .log files inside _LumionBridge_Data/<model>/."
        )
        form_tex.addRow(self.chk_clean_folder)
        settings_layout.addWidget(grp_tex)

        # Scene safety & hygiene group
        grp_safe = QtWidgets.QGroupBox("Safety && Lumion Hygiene")
        vbox_safe = QtWidgets.QVBoxLayout(grp_safe)

        pivot_row = QtWidgets.QHBoxLayout()
        pivot_row.addWidget(QtWidgets.QLabel("Lumion Pivot:"))
        self.cmb_pivot = QtWidgets.QComboBox()
        self.cmb_pivot.addItem("Selected Model Pivot (Recommended)", PivotMode.SELECTED_PIVOT)
        self.cmb_pivot.addItem("Bottom-Center of Model (Snap to Floor)", PivotMode.BOTTOM_CENTER)
        self.cmb_pivot.addItem("Keep 3ds Max World Origin (0,0,0)", PivotMode.WORLD_ORIGIN)
        self.cmb_pivot.setToolTip(
            "Lumion places its move/rotate handle at 3ds Max (0,0,0). "
            "'Selected Model Pivot' temporarily shifts your selected component's pivot to (0,0,0) for export, "
            "then restores your 3ds Max scene cleanly."
        )
        pivot_row.addWidget(self.cmb_pivot, stretch=1)
        vbox_safe.addLayout(pivot_row)

        self.chk_non_destructive = QtWidgets.QCheckBox("Non-Destructive (Hold && Restore Scene)")
        self.chk_non_destructive.setChecked(True)
        self.chk_non_destructive.setToolTip(
            "Snapshots your 3ds Max scene before conversion and restores it cleanly after export."
        )
        vbox_safe.addWidget(self.chk_non_destructive)

        self.chk_selected_only = QtWidgets.QCheckBox("Export Selected Objects Only")
        vbox_safe.addWidget(self.chk_selected_only)

        self.chk_fix_xform = QtWidgets.QCheckBox("Fix Negative-Scale Meshes (Reset XForm)")
        self.chk_fix_xform.setChecked(True)
        vbox_safe.addWidget(self.chk_fix_xform)

        self.chk_prefix_glass = QtWidgets.QCheckBox("Prefix Refractive Glass as 'Glass_*'")
        self.chk_prefix_glass.setChecked(True)
        vbox_safe.addWidget(self.chk_prefix_glass)

        self.chk_collapse_proxies = QtWidgets.QCheckBox("Convert Corona/V-Ray/FStorm Proxies to Mesh")
        vbox_safe.addWidget(self.chk_collapse_proxies)

        self.chk_animations = QtWidgets.QCheckBox("Export Animations (25 FPS for Lumion)")
        self.chk_animations.setChecked(True)
        vbox_safe.addWidget(self.chk_animations)

        settings_layout.addWidget(grp_safe)
        settings_layout.addStretch()
        splitter.addWidget(settings_widget)

        # --- Right Inspector Tabs ---
        self.tabs = QtWidgets.QTabWidget()

        # Tab 1: Materials table + Raw Property Inspector button
        mat_tab = QtWidgets.QWidget()
        mat_tab_layout = QtWidgets.QVBoxLayout(mat_tab)
        mat_tab_layout.setContentsMargins(4, 4, 4, 4)

        self.tbl_materials = QtWidgets.QTableWidget(0, 7)
        self.tbl_materials.setHorizontalHeaderLabels(
            ["Material", "Export Name", "Renderer", "Rough", "Metal", "Channels", "Status"]
        )
        self.tbl_materials.horizontalHeader().setStretchLastSection(True)
        no_edit = getattr(
            getattr(QtWidgets.QAbstractItemView, "EditTrigger", QtWidgets.QAbstractItemView),
            "NoEditTriggers",
            QtWidgets.QAbstractItemView.NoEditTriggers,
        )
        sel_rows = getattr(
            getattr(QtWidgets.QAbstractItemView, "SelectionBehavior", QtWidgets.QAbstractItemView),
            "SelectRows",
            QtWidgets.QAbstractItemView.SelectRows,
        )
        self.tbl_materials.setEditTriggers(no_edit)
        self.tbl_materials.setSelectionBehavior(sel_rows)
        mat_tab_layout.addWidget(self.tbl_materials, stretch=1)

        mat_actions = QtWidgets.QHBoxLayout()
        mat_actions.addStretch()
        self.btn_raw_props = QtWidgets.QPushButton("View Selected Material Raw 3ds Max Properties")
        mat_actions.addWidget(self.btn_raw_props)
        mat_tab_layout.addLayout(mat_actions)

        self.tabs.addTab(mat_tab, "Materials (0)")

        # Tab 2: Diagnostics & Warnings
        self.txt_diagnostics = QtWidgets.QTextEdit()
        self.txt_diagnostics.setReadOnly(True)
        self.tabs.addTab(self.txt_diagnostics, "Diagnostics (0)")

        splitter.addWidget(self.tabs)
        splitter.setSizes([410, 650])
        root.addWidget(splitter, stretch=1)

        # Progress bar & Export button
        bottom = QtWidgets.QHBoxLayout()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.lbl_status = QtWidgets.QLabel(
            f"Ready ({active_backend_name()}). Click 'Inspect Scene' to audit materials."
        )
        bottom.addWidget(self.progress, stretch=1)

        self.btn_export = QtWidgets.QPushButton("Export to Lumion")
        self.btn_export.setMinimumHeight(36)
        self.btn_export.setMinimumWidth(180)
        self.btn_export.setStyleSheet("font-weight: bold; font-size: 13px;")
        bottom.addWidget(self.btn_export)

        root.addWidget(self.lbl_status)
        root.addLayout(bottom)

    def _wire_signals(self) -> None:
        self.btn_browse.clicked.connect(self._on_browse)
        self.btn_scan.clicked.connect(self._on_inspect)
        self.btn_export.clicked.connect(self._on_export)
        self.btn_raw_props.clicked.connect(self._on_show_raw_props)
        self.btn_help.clicked.connect(self._on_help)

    def _on_help(self) -> None:
        """Open Help & Support dialog directing users to the author's support email."""
        mailto_url = f"mailto:{SUPPORT_EMAIL}?subject={__app_name__}%20v{__version__}%20Support"
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"{__app_name__} v{__version__} — Help && Support")
        if _LOGO_PATH.is_file():
            dlg.setWindowIcon(QtGui.QIcon(str(_LOGO_PATH)))
        dlg.resize(480, 290)

        lay = QtWidgets.QVBoxLayout(dlg)
        lay.setSpacing(12)

        top = QtWidgets.QHBoxLayout()
        if _LOGO_PATH.is_file():
            pix = QtGui.QPixmap(str(_LOGO_PATH))
            if not pix.isNull():
                keep_ar = getattr(
                    getattr(QtCore.Qt, "AspectRatioMode", QtCore.Qt),
                    "KeepAspectRatio",
                    QtCore.Qt.KeepAspectRatio,
                )
                smooth = getattr(
                    getattr(QtCore.Qt, "TransformationMode", QtCore.Qt),
                    "SmoothTransformation",
                    QtCore.Qt.SmoothTransformation,
                )
                ic = QtWidgets.QLabel()
                ic.setPixmap(pix.scaled(52, 52, keep_ar, smooth))
                top.addWidget(ic)

        heading = QtWidgets.QLabel(
            f"<b style='font-size:15px;'>{__app_name__} v{__version__}</b><br>"
            "Non-Destructive 3ds Max → Lumion PBR Exporter<br>"
            "<span style='color:#9ec5fe;'>Corona • V-Ray • FStorm → .GLB / .FBX / .DAE</span>"
        )
        top.addWidget(heading, stretch=1)
        lay.addLayout(top)

        info = QtWidgets.QLabel(
            "<b>Quick Tips:</b><br>"
            "• <b>.GLB</b> — Best full-PBR quality for Lumion 2024–2026+.<br>"
            "• <b>.FBX</b> — Best for 25 FPS animations and older Lumion versions.<br>"
            "• <b>.DAE</b> — Triangulated Collada with relative texture paths.<br><br>"
            "<b>Need help, found a bug, or have a feature request?</b><br>"
            f"Contact: <a href='{mailto_url}' style='color:#6ee7b7;'>{SUPPORT_EMAIL}</a>"
        )
        info.setWordWrap(True)
        info.setOpenExternalLinks(True)
        lay.addWidget(info)

        btn_row = QtWidgets.QHBoxLayout()
        btn_email = QtWidgets.QPushButton(f"Email {SUPPORT_EMAIL}")
        btn_email.setMinimumHeight(32)
        btn_copy = QtWidgets.QPushButton("Copy Email")
        btn_copy.setMinimumHeight(32)
        btn_close = QtWidgets.QPushButton("Close")
        btn_close.setMinimumHeight(32)

        def _open_mail() -> None:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(mailto_url))

        def _copy_mail() -> None:
            cb = QtWidgets.QApplication.clipboard()
            if cb is not None:
                cb.setText(SUPPORT_EMAIL)
            btn_copy.setText("Copied!")

        btn_email.clicked.connect(_open_mail)
        btn_copy.clicked.connect(_copy_mail)
        btn_close.clicked.connect(dlg.accept)

        btn_row.addWidget(btn_email)
        btn_row.addWidget(btn_copy)
        btn_row.addStretch()
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)

        dlg.exec_() if hasattr(dlg, "exec_") else dlg.exec()

    def _on_show_raw_props(self) -> None:
        if self._last_report is None or not self._last_report.materials:
            QtWidgets.QMessageBox.information(self, "Inspect Raw Properties", "Run 'Inspect Scene' first.")
            return
        row = self.tbl_materials.currentRow()
        if row < 0 or row >= len(self._last_report.materials):
            QtWidgets.QMessageBox.information(self, "Inspect Raw Properties", "Select a material row first.")
            return
        ir = self._last_report.materials[row]
        raw = ir.raw_material
        lines = [
            f"Material: {ir.name} -> {ir.sanitized_name}",
            f"Class: {self.bridge.class_name(raw)}",
            f"Parsed IR: Roughness={ir.roughness:.3f}, Metalness={ir.metalness:.3f} (inferred={ir.inferred_metal_from_ior}), IOR={ir.ior:.2f}, Clearcoat={ir.clearcoat_amount:.2f}",
            "-" * 60,
        ]
        for pname in self.bridge.get_prop_names(raw):
            try:
                val = self.bridge.get_prop(raw, pname)
                if val is not None:
                    lines.append(f"  .{pname} = {val!r} ({self.bridge.class_name(val)})")
            except Exception:
                continue

        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"Raw 3ds Max Properties — {ir.name}")
        dlg.resize(680, 520)
        lay = QtWidgets.QVBoxLayout(dlg)
        txt = QtWidgets.QPlainTextEdit()
        txt.setReadOnly(True)
        txt.setPlainText("\n".join(lines))
        lay.addWidget(txt)
        dlg.exec_() if hasattr(dlg, "exec_") else dlg.exec()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _build_settings(self) -> ExportSettings:
        return ExportSettings(
            output_dir=Path(self.edit_out_dir.text().strip() or "."),
            scene_name=self.edit_scene_name.text().strip() or "scene_lumion",
            lumion_target=self.cmb_target.currentData(),
            export_format=self.cmb_format.currentData(),
            max_texture_resolution=int(self.cmb_max_res.currentData()),
            optimize_file_size=self.chk_optimize_size.isChecked(),
            convert_bump_to_normal=self.chk_bump_to_normal.isChecked(),
            calibrate_gloss_to_rough_curve=self.chk_gloss_curve.isChecked(),
            embed_textures=self.chk_embed.isChecked(),
            organize_support_files=self.chk_clean_folder.isChecked(),
            non_destructive=self.chk_non_destructive.isChecked(),
            export_selected_only=self.chk_selected_only.isChecked(),
            pivot_mode=self.cmb_pivot.currentData(),
            fix_negative_scale_xform=self.chk_fix_xform.isChecked(),
            prefix_glass_materials=self.chk_prefix_glass.isChecked(),
            collapse_proxies=self.chk_collapse_proxies.isChecked(),
            include_animations=self.chk_animations.isChecked(),
        )

    def _on_browse(self) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Lumion Export Folder", self.edit_out_dir.text()
        )
        if chosen:
            self.edit_out_dir.setText(chosen)

    def _on_inspect(self) -> None:
        try:
            settings = self._build_settings()
            exporter = LumionBridgeExporter(self.bridge, settings)
            report = exporter.inspect_scene()
            self._last_report = report
            self._populate_report(report)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, f"{__app_name__} Audit Failed", str(exc))

    def _populate_report(self, report: SceneAuditReport) -> None:
        mats = report.materials
        self.tbl_materials.setRowCount(len(mats))
        self.tabs.setTabText(0, f"Materials ({len(mats)})")

        for row, m in enumerate(mats):
            channels = []
            if m.base_color_map:
                channels.append("Albedo")
            if m.roughness_map:
                channels.append("Rough")
            if m.metalness_map:
                channels.append("Metal")
            if m.normal_map:
                channels.append("Normal")
            elif m.bump_map:
                channels.append("Bump→Nrm")
            if m.opacity_map:
                channels.append("Opacity")
            if m.emissive_map or m.emissive_intensity > 0:
                channels.append("Emissive")
            if m.is_glass:
                channels.append("Glass")

            status = "OK"
            if m.error_count:
                status = f"{m.error_count} Error(s)"
            elif m.warning_count:
                status = f"{m.warning_count} Warn(s)"

            values = [
                m.name,
                m.sanitized_name,
                m.source_renderer.value,
                f"{m.roughness:.2f}",
                f"{m.metalness:.2f}" + ("*" if m.inferred_metal_from_ior else ""),
                ", ".join(channels) or "Scalar only",
                status,
            ]
            for col, text in enumerate(values):
                self.tbl_materials.setItem(row, col, QtWidgets.QTableWidgetItem(text))

        diags = report.all_diagnostics
        self.tabs.setTabText(1, f"Diagnostics ({len(diags)})")
        lines = []
        for d in diags:
            badge = d.severity.value.upper()
            mat_prefix = f"[{d.material_name}] " if d.material_name else ""
            lines.append(f"[{badge}] {d.code}: {mat_prefix}{d.message}")
            if d.suggestion:
                lines.append(f"    → {d.suggestion}")
        self.txt_diagnostics.setPlainText("\n".join(lines) if lines else "No warnings or errors detected.")

        breakdown = ", ".join(f"{k}: {v}" for k, v in report.renderer_breakdown.items())
        self.lbl_status.setText(
            f"Audit complete — {len(mats)} material(s) ({breakdown or 'none'}), "
            f"{report.geometry.total_nodes} node(s), {len(diags)} diagnostic(s)."
        )

    def _on_export(self) -> None:
        settings = self._build_settings()
        exporter = LumionBridgeExporter(self.bridge, settings)

        def _progress(pct: int, msg: str) -> None:
            self.progress.setValue(pct)
            self.lbl_status.setText(msg)
            QtWidgets.QApplication.processEvents()

        self.btn_export.setEnabled(False)
        try:
            result = exporter.export(progress_cb=_progress)
            size_mb = result.output_size_bytes / (1024.0 * 1024.0)
            size_str = f"{size_mb:.2f} MB" if size_mb >= 1.0 else f"{result.output_size_bytes / 1024.0:.1f} KB"
            QtWidgets.QMessageBox.information(
                self,
                f"{__app_name__} Export Complete",
                f"Exported successfully to:\n{result.output_file} ({size_str})\n\n"
                f"Support files & logs:\n{result.support_dir}\n\n"
                f"Materials converted: {result.materials_converted}\n"
                f"Textures processed: {result.textures_processed} "
                f"(cache hits: {result.textures_reused_from_cache})\n"
                f"Bump → Normal generated: {result.bump_maps_converted_to_normal}\n"
                f"Elapsed: {result.elapsed_seconds:.2f}s\n"
                f"Original scene restored: {'Yes' if result.scene_restored else 'No'}",
            )
        except Exception as exc:
            import traceback

            traceback.print_exc()
            QtWidgets.QMessageBox.critical(
                self,
                f"{__app_name__} Export Failed",
                f"{exc}\n\n(Full traceback printed to MAXScript Listener — press F11 to view.)",
            )
        finally:
            self.btn_export.setEnabled(True)


def show_dialog() -> LumionBridgeDialog:
    """Launch LumionBridge inside 3ds Max parented cleanly to the main Max window."""
    global _ACTIVE_DIALOG
    if _ACTIVE_DIALOG is not None:
        try:
            _ACTIVE_DIALOG.close()
        except Exception:
            pass

    parent = None
    try:
        import qtmax  # type: ignore

        parent = qtmax.GetQMaxMainWindow()
    except Exception:
        pass

    _ACTIVE_DIALOG = LumionBridgeDialog(parent=parent)
    _ACTIVE_DIALOG.show()
    _ACTIVE_DIALOG.raise_()
    _ACTIVE_DIALOG.activateWindow()
    return _ACTIVE_DIALOG
