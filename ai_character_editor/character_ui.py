"""
AI Character Editor — Krita Docker UI
Full ComfyUI integration with model selector, presets, ControlNet, and async generation.
"""
import os
import json
import time
import tempfile
import array

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QSlider, QTextEdit, QLineEdit, QPushButton,
    QCheckBox, QComboBox, QSpinBox, QDoubleSpinBox,
    QGroupBox, QTabWidget, QProgressBar, QMessageBox,
    QFileDialog, QSizePolicy,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QColor

from .prompt_builder import build_prompt, build_negative_prompt
from .comfyui_client import ComfyUIClient

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
WORKFLOWS_DIR = os.path.join(PLUGIN_DIR, "workflows")


def _hline():
    """A thin horizontal separator line."""
    from PyQt5.QtWidgets import QFrame
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setFrameShadow(QFrame.Sunken)
    return line


# ---------------------------------------------------------------------------
# Background generation thread (keeps the Krita UI responsive)
# ---------------------------------------------------------------------------

class GenerationThread(QThread):
    finished  = pyqtSignal(str)   # path to result PNG
    error     = pyqtSignal(str)
    progress  = pyqtSignal(str)

    def __init__(self, client, params: dict):
        super().__init__()
        self.client = client
        self.p = params

    def run(self):
        try:
            self.progress.emit("Starte Generierung…")
            out = self.client.generate_character(
                workflow_path      = self.p["workflow_path"],
                positive_prompt    = self.p["positive"],
                negative_prompt    = self.p["negative"],
                model_name         = self.p["model"],
                sketch_path        = self.p.get("sketch_path"),
                seed               = self.p["seed"],
                steps              = self.p["steps"],
                cfg                = self.p["cfg"],
                sampler            = self.p["sampler"],
                scheduler          = self.p["scheduler"],
                denoise            = self.p["denoise"],
                width              = self.p["width"],
                height             = self.p["height"],
                controlnet_name    = self.p.get("controlnet_name"),
                controlnet_strength= self.p.get("controlnet_strength", 0.9),
                progress_callback  = lambda msg: self.progress.emit(msg),
            )
            self.finished.emit(out)
        except Exception as exc:
            self.error.emit(str(exc))


# ---------------------------------------------------------------------------
# Main Docker widget
# ---------------------------------------------------------------------------

class CharacterEditorDock(QWidget):

    def __init__(self):
        super().__init__()
        self.client, self._ai_diffusion_active = ComfyUIClient.from_ai_diffusion()
        self.presets = self._load_presets()
        self.thread  = None
        self._build_ui()
        # Auto-connect if AI Diffusion was detected
        if self._ai_diffusion_active:
            self._apply_ai_diffusion_connection()

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    def _load_presets(self):
        path = os.path.join(PLUGIN_DIR, "presets.json")
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)["presets"]
        except Exception:
            return []

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        tabs = QTabWidget()
        tabs.addTab(self._tab_character(),   "Charakter")
        tabs.addTab(self._tab_generation(),  "Generierung")
        tabs.addTab(self._tab_controlnet(),  "ControlNet")
        tabs.addTab(self._tab_settings(),    "Einstellungen")
        root.addWidget(tabs)

        # Prompt preview
        prev_box = QGroupBox("Prompt-Vorschau")
        prev_layout = QVBoxLayout(prev_box)
        self.prompt_preview = QLabel("—")
        self.prompt_preview.setWordWrap(True)
        self.prompt_preview.setStyleSheet("color:#999; font-size:9px;")
        prev_layout.addWidget(self.prompt_preview)
        root.addWidget(prev_box)

        # Status
        self.status_label = QLabel("Bereit")
        self.status_label.setAlignment(Qt.AlignCenter)
        root.addWidget(self.status_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        root.addWidget(self.progress_bar)

        # Generate button
        self.generate_btn = QPushButton("▶  Charakter generieren")
        self.generate_btn.setMinimumHeight(38)
        self.generate_btn.setStyleSheet(
            "QPushButton{background:#2a5298;color:white;font-weight:bold;border-radius:4px;}"
            "QPushButton:hover{background:#3a67c8;}"
            "QPushButton:disabled{background:#555;}"
        )
        self.generate_btn.clicked.connect(self.generate)
        root.addWidget(self.generate_btn)

        # Wire up live prompt preview
        for w in (self.gender_slider, self.age_slider,
                  self.hair_slider, self.body_slider):
            w.valueChanged.connect(self._update_preview)
        self.outfit_edit.textChanged.connect(self._update_preview)
        self._update_preview()

    # --- Tab: Charakter ---

    def _tab_character(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(4)

        # Model selector
        model_box = QGroupBox("Checkpoint-Modell")
        ml = QHBoxLayout(model_box)
        self.model_combo = QComboBox()
        self.model_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.model_combo.setToolTip("Wird automatisch aus ComfyUI geladen")
        refresh_btn = QPushButton("⟳")
        refresh_btn.setMaximumWidth(28)
        refresh_btn.setToolTip("Modellliste neu laden")
        refresh_btn.clicked.connect(self.refresh_models)
        ml.addWidget(self.model_combo)
        ml.addWidget(refresh_btn)
        layout.addWidget(model_box)

        # Preset selector
        preset_box = QGroupBox("Preset")
        pl = QHBoxLayout(preset_box)
        self.preset_combo = QComboBox()
        for p in self.presets:
            self.preset_combo.addItem(p["name"])
        load_btn = QPushButton("Laden")
        load_btn.setMaximumWidth(60)
        load_btn.clicked.connect(self.load_preset)
        pl.addWidget(self.preset_combo)
        pl.addWidget(load_btn)
        layout.addWidget(preset_box)

        # Sliders
        sliders_box = QGroupBox("Charakter-Eigenschaften")
        fl = QFormLayout(sliders_box)

        self.gender_slider, self.gender_lbl = self._labeled_slider(-100, 100, 0)
        self.gender_slider.valueChanged.connect(self._on_gender_changed)
        fl.addRow("Geschlecht:", self._slider_row(self.gender_slider, self.gender_lbl))

        self.age_slider, self.age_lbl = self._labeled_slider(0, 100, 22)
        self.age_slider.valueChanged.connect(lambda v: self.age_lbl.setText(str(v)))
        fl.addRow("Alter:", self._slider_row(self.age_slider, self.age_lbl))

        self.hair_slider, self.hair_lbl = self._labeled_slider(0, 100, 50)
        self.hair_slider.valueChanged.connect(lambda v: self.hair_lbl.setText(str(v)))
        fl.addRow("Haarlänge:", self._slider_row(self.hair_slider, self.hair_lbl))

        self.body_slider, self.body_lbl = self._labeled_slider(0, 100, 50)
        self.body_slider.valueChanged.connect(lambda v: self.body_lbl.setText(str(v)))
        fl.addRow("Körpertyp:", self._slider_row(self.body_slider, self.body_lbl))

        layout.addWidget(sliders_box)

        # Outfit
        outfit_box = QGroupBox("Outfit / Stil")
        ol = QVBoxLayout(outfit_box)
        self.outfit_edit = QTextEdit()
        self.outfit_edit.setPlaceholderText(
            "fantasy kimono, transparent sleeves, gold ornaments"
        )
        self.outfit_edit.setMaximumHeight(58)
        ol.addWidget(self.outfit_edit)
        layout.addWidget(outfit_box)

        # Negative
        neg_box = QGroupBox("Negativ-Prompt (optional)")
        nl = QVBoxLayout(neg_box)
        self.neg_edit = QTextEdit()
        self.neg_edit.setMaximumHeight(48)
        self.neg_edit.setText(
            "low quality, worst quality, blurry, bad anatomy, extra fingers, deformed"
        )
        nl.addWidget(self.neg_edit)
        layout.addWidget(neg_box)

        layout.addStretch()
        return tab

    # --- Tab: Generierung ---

    def _tab_generation(self):
        tab = QWidget()
        fl = QFormLayout(tab)
        fl.setContentsMargins(6, 6, 6, 6)

        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(1, 150)
        self.steps_spin.setValue(28)
        fl.addRow("Steps:", self.steps_spin)

        self.cfg_spin = QDoubleSpinBox()
        self.cfg_spin.setRange(1.0, 30.0)
        self.cfg_spin.setSingleStep(0.5)
        self.cfg_spin.setValue(6.5)
        fl.addRow("CFG:", self.cfg_spin)

        self.denoise_spin = QDoubleSpinBox()
        self.denoise_spin.setRange(0.0, 1.0)
        self.denoise_spin.setSingleStep(0.05)
        self.denoise_spin.setValue(1.0)
        fl.addRow("Denoise:", self.denoise_spin)

        self.sampler_combo = QComboBox()
        self.sampler_combo.addItems([
            "dpmpp_2m", "euler", "euler_ancestral",
            "dpm_2", "dpm_2_ancestral", "lcm", "heun",
        ])
        fl.addRow("Sampler:", self.sampler_combo)

        self.scheduler_combo = QComboBox()
        self.scheduler_combo.addItems(["karras", "normal", "exponential", "sgm_uniform"])
        fl.addRow("Scheduler:", self.scheduler_combo)

        # Resolution
        res_w = QWidget()
        res_l = QHBoxLayout(res_w)
        res_l.setContentsMargins(0, 0, 0, 0)
        self.width_spin = QSpinBox()
        self.width_spin.setRange(64, 2048)
        self.width_spin.setSingleStep(64)
        self.width_spin.setValue(512)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(64, 2048)
        self.height_spin.setSingleStep(64)
        self.height_spin.setValue(768)
        self.auto_res_chk = QCheckBox("Auto")
        self.auto_res_chk.setChecked(True)
        self.auto_res_chk.setToolTip("SDXL/Illustrious → 1024×1024, SD1.5 → 512×768")
        res_l.addWidget(self.width_spin)
        res_l.addWidget(QLabel("×"))
        res_l.addWidget(self.height_spin)
        res_l.addWidget(self.auto_res_chk)
        fl.addRow("Auflösung:", res_w)

        # Seed
        seed_w = QWidget()
        seed_l = QHBoxLayout(seed_w)
        seed_l.setContentsMargins(0, 0, 0, 0)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2147483647)
        self.seed_spin.setValue(42)
        self.lock_seed_chk = QCheckBox("Lock")
        self.lock_seed_chk.setToolTip("Seed einfrieren für reproduzierbare Ergebnisse")
        seed_l.addWidget(self.seed_spin)
        seed_l.addWidget(self.lock_seed_chk)
        fl.addRow("Seed:", seed_w)

        # Workflow picker
        self.workflow_combo = QComboBox()
        if os.path.isdir(WORKFLOWS_DIR):
            for fn in sorted(os.listdir(WORKFLOWS_DIR)):
                if fn.endswith(".json"):
                    self.workflow_combo.addItem(fn)
        self.auto_workflow_chk = QCheckBox("Auto (nach Modell)")
        self.auto_workflow_chk.setChecked(True)
        wf_w = QWidget()
        wf_l = QHBoxLayout(wf_w)
        wf_l.setContentsMargins(0, 0, 0, 0)
        wf_l.addWidget(self.workflow_combo)
        wf_l.addWidget(self.auto_workflow_chk)
        fl.addRow("Workflow:", wf_w)

        return tab

    # --- Tab: ControlNet ---

    def _tab_controlnet(self):
        tab = QWidget()
        fl = QFormLayout(tab)
        fl.setContentsMargins(6, 6, 6, 6)

        self.use_cn_chk = QCheckBox("ControlNet aktivieren")
        self.use_cn_chk.setChecked(True)
        fl.addRow(self.use_cn_chk)

        self.cn_model_combo = QComboBox()
        self.cn_model_combo.setEditable(True)
        self.cn_model_combo.addItems([
            "control_v11p_sd15_scribble.pth",
            "control_v11p_sd15_lineart.pth",
            "control_v11p_sd15_softedge.pth",
            "xinsir-controlnet-scribble-sdxl-1.0.safetensors",
        ])
        fl.addRow("ControlNet-Modell:", self.cn_model_combo)

        self.cn_strength_spin = QDoubleSpinBox()
        self.cn_strength_spin.setRange(0.0, 2.0)
        self.cn_strength_spin.setSingleStep(0.05)
        self.cn_strength_spin.setValue(0.9)
        fl.addRow("Stärke:", self.cn_strength_spin)

        self.sketch_source_combo = QComboBox()
        self.sketch_source_combo.addItems([
            "Aktiver Krita-Layer",
            "Aktives Krita-Dokument",
            "Externe Datei…",
        ])
        self.sketch_source_combo.currentIndexChanged.connect(
            lambda i: self.sketch_file_edit.setEnabled(i == 2)
        )
        fl.addRow("Sketch-Quelle:", self.sketch_source_combo)

        file_w = QWidget()
        file_l = QHBoxLayout(file_w)
        file_l.setContentsMargins(0, 0, 0, 0)
        self.sketch_file_edit = QLineEdit()
        self.sketch_file_edit.setEnabled(False)
        self.sketch_file_edit.setPlaceholderText("/pfad/zu/sketch.png")
        browse_btn = QPushButton("…")
        browse_btn.setMaximumWidth(28)
        browse_btn.clicked.connect(self._browse_sketch)
        file_l.addWidget(self.sketch_file_edit)
        file_l.addWidget(browse_btn)
        fl.addRow("Datei:", file_w)

        return tab

    # --- Tab: Einstellungen ---

    def _tab_settings(self):
        tab = QWidget()
        fl = QFormLayout(tab)
        fl.setContentsMargins(6, 6, 6, 6)

        # AI Diffusion status banner
        self.ai_diff_label = QLabel("● AI Diffusion: wird geprüft…")
        self.ai_diff_label.setStyleSheet("color:#aaa;")
        fl.addRow(self.ai_diff_label)

        ai_diff_btn = QPushButton("⟳  AI Diffusion-Server verwenden")
        ai_diff_btn.setToolTip(
            "Verbindet automatisch mit dem ComfyUI-Server,\n"
            "den Krita AI Diffusion gerade benutzt."
        )
        ai_diff_btn.clicked.connect(self._auto_connect_ai_diffusion)
        fl.addRow(ai_diff_btn)

        fl.addRow(_hline())

        # Manual connection
        fl.addRow(QLabel("Manuelle Verbindung:"))
        url_w = QWidget()
        url_l = QHBoxLayout(url_w)
        url_l.setContentsMargins(0, 0, 0, 0)
        self.host_edit = QLineEdit("127.0.0.1")
        self.host_edit.setMaximumWidth(110)
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65535)
        self.port_spin.setValue(8188)
        self.port_spin.setMaximumWidth(70)
        connect_btn = QPushButton("Verbinden")
        connect_btn.clicked.connect(self.connect_to_comfyui)
        url_l.addWidget(self.host_edit)
        url_l.addWidget(QLabel(":"))
        url_l.addWidget(self.port_spin)
        url_l.addWidget(connect_btn)
        fl.addRow("ComfyUI:", url_w)

        self.conn_label = QLabel("● Nicht verbunden")
        self.conn_label.setStyleSheet("color:red;")
        fl.addRow(self.conn_label)

        fl.addRow(_hline())

        # Import mode
        self.import_mode_combo = QComboBox()
        self.import_mode_combo.addItems([
            "Krita — neuer Layer (direkt)",
            "Krita AI Diffusion — Layer-System",
            "Nur als Datei speichern",
        ])
        self.import_mode_combo.setToolTip(
            "Wie wird das Ergebnis in Krita importiert?\n"
            "AI Diffusion-Modus nutzt dessen eigenes Layer-Handling."
        )
        fl.addRow("Ergebnis importieren:", self.import_mode_combo)

        return tab

    # ------------------------------------------------------------------
    # Slider helpers
    # ------------------------------------------------------------------

    def _labeled_slider(self, lo, hi, val):
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        lbl = QLabel(str(val))
        lbl.setMinimumWidth(50)
        return s, lbl

    def _slider_row(self, slider, label):
        w = QWidget()
        l = QHBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        l.addWidget(slider)
        l.addWidget(label)
        return w

    def _on_gender_changed(self, v):
        if v > 20:
            txt = f"♀ ({v})"
        elif v < -20:
            txt = f"♂ ({v})"
        else:
            txt = f"⚧ ({v})"
        self.gender_lbl.setText(txt)

    # ------------------------------------------------------------------
    # Live prompt preview
    # ------------------------------------------------------------------

    def _update_preview(self):
        p = build_prompt(
            gender=self.gender_slider.value(),
            age=self.age_slider.value(),
            hair=self.hair_slider.value(),
            body=self.body_slider.value(),
            outfit=self.outfit_edit.toPlainText(),
        )
        self.prompt_preview.setText(p[:130] + ("…" if len(p) > 130 else ""))

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _browse_sketch(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Sketch-Datei wählen", "", "Bilder (*.png *.jpg *.jpeg *.bmp)"
        )
        if path:
            self.sketch_file_edit.setText(path)

    def _apply_ai_diffusion_connection(self):
        """Called on startup when AI Diffusion server was auto-detected."""
        url = self.client.base_url.replace("http://", "")
        host, _, port = url.partition(":")
        self.host_edit.setText(host)
        self.port_spin.setValue(int(port) if port else 8188)
        if self.client.is_connected():
            self.conn_label.setText("● Verbunden")
            self.conn_label.setStyleSheet("color:green;")
            self.ai_diff_label.setText("● AI Diffusion: Server erkannt ✓")
            self.ai_diff_label.setStyleSheet("color:#4caf50; font-weight:bold;")
            self.import_mode_combo.setCurrentIndex(1)  # prefer AI Diffusion import
            self.status_label.setText("AI Diffusion-Server verbunden!")
            self.refresh_models()
        else:
            self.ai_diff_label.setText("● AI Diffusion: erkannt, aber Server nicht erreichbar")
            self.ai_diff_label.setStyleSheet("color:orange;")

    def _auto_connect_ai_diffusion(self):
        from .comfyui_client import detect_ai_diffusion
        result = detect_ai_diffusion()
        if result:
            host, port = result
            self.client = ComfyUIClient(host=host, port=port)
            self._ai_diffusion_active = True
            self._apply_ai_diffusion_connection()
        else:
            self.ai_diff_label.setText("● AI Diffusion: nicht gefunden")
            self.ai_diff_label.setStyleSheet("color:orange;")
            QMessageBox.information(
                self, "AI Diffusion nicht gefunden",
                "Krita AI Diffusion wurde nicht erkannt.\n"
                "Bitte ComfyUI manuell verbinden oder zuerst\n"
                "AI Diffusion starten (es startet ComfyUI automatisch)."
            )

    def refresh_models(self):
        models = self.client.get_available_models()
        if models:
            self.model_combo.clear()
            for m in models:
                self.model_combo.addItem(m)
            self.status_label.setText(f"{len(models)} Modelle geladen")
        else:
            self.status_label.setText("Keine Modelle — ComfyUI verbunden?")

        cn_models = self.client.get_controlnet_models()
        if cn_models:
            self.cn_model_combo.clear()
            for m in cn_models:
                self.cn_model_combo.addItem(m)

    def connect_to_comfyui(self):
        host = self.host_edit.text().strip() or "127.0.0.1"
        port = self.port_spin.value()
        self.client = ComfyUIClient(host=host, port=port)
        if self.client.is_connected():
            self.conn_label.setText("● Verbunden")
            self.conn_label.setStyleSheet("color:green;")
            self.status_label.setText("Verbunden! Lade Modelle…")
            self.refresh_models()
        else:
            self.conn_label.setText("● Nicht verbunden")
            self.conn_label.setStyleSheet("color:red;")
            self.status_label.setText(
                f"Verbindung zu {host}:{port} fehlgeschlagen"
            )

    def _import_to_krita(self, image_path: str):
        mode = self.import_mode_combo.currentText()

        # --- AI Diffusion layer import ---
        if "AI Diffusion" in mode:
            try:
                self._import_via_ai_diffusion(image_path)
                return
            except Exception as exc:
                self.status_label.setText(f"AI Diffusion Import Fehler: {exc} — versuche direkt…")

        # --- Nur Datei speichern ---
        if "Datei" in mode:
            self.status_label.setText(f"✓ Gespeichert: {image_path}")
            return

        # --- Direkter Krita Layer Import ---
        try:
            from krita import Krita
            krita = Krita.instance()
            doc = krita.activeDocument()
            if doc is None:
                krita.openDocument(image_path)
                return

            img = QImage(image_path).convertToFormat(QImage.Format_RGBA8888)
            if img.isNull():
                raise RuntimeError("Ergebnis-PNG konnte nicht gelesen werden")

            layer = doc.createNode("AI Character", "paintlayer")
            root = doc.rootNode()
            root.addChildNode(layer, None)

            ptr = img.bits()
            ptr.setsize(img.byteCount())
            layer.setPixelData(bytes(ptr.asarray()), 0, 0, img.width(), img.height())
            doc.refreshProjection()
            self.status_label.setText("✓ Bild als neuer Layer importiert!")
        except Exception as exc:
            self.status_label.setText(f"Import-Fehler: {exc}")
            try:
                from krita import Krita
                Krita.instance().openDocument(image_path)
            except Exception:
                pass

    def _import_via_ai_diffusion(self, image_path: str):
        """
        Import the result image using Krita AI Diffusion's own layer system.
        AI Diffusion places images on a dedicated managed layer with metadata.
        """
        from krita import Krita
        from ai_diffusion import root as ai_root

        doc = Krita.instance().activeDocument()
        if doc is None:
            raise RuntimeError("Kein aktives Krita-Dokument")

        # Use AI Diffusion's model/document binding if available
        model = None
        try:
            model = ai_root.active_model
        except Exception:
            pass

        if model is None:
            # Fall back to direct layer import
            raise RuntimeError("AI Diffusion Modell nicht aktiv")

        # Load the image and apply it via the model's result handler
        img = QImage(image_path)
        if img.isNull():
            raise RuntimeError("Bild konnte nicht geladen werden")

        try:
            # AI Diffusion ≥ 1.x  exposes apply_result or similar
            model.apply_result(img)
        except AttributeError:
            # Older API: directly set the layer image
            from ai_diffusion.image import Image as AiImage
            ai_img = AiImage.from_qt(img)
            model.document.set_layer_image(ai_img)

        self.status_label.setText("✓ Bild über AI Diffusion-Layer importiert!")
        models = self.client.get_available_models()
        if models:
            self.model_combo.clear()
            for m in models:
                self.model_combo.addItem(m)
            self.status_label.setText(f"{len(models)} Modelle geladen")
        else:
            self.status_label.setText("Keine Modelle — ComfyUI verbunden?")

        cn_models = self.client.get_controlnet_models()
        if cn_models:
            self.cn_model_combo.clear()
            for m in cn_models:
                self.cn_model_combo.addItem(m)

    def load_preset(self):
        idx = self.preset_combo.currentIndex()
        if not (0 <= idx < len(self.presets)):
            return
        p = self.presets[idx]

        self.outfit_edit.setPlainText(p.get("positive", ""))
        self.neg_edit.setPlainText(p.get("negative", ""))
        self.steps_spin.setValue(p.get("steps", 28))
        self.cfg_spin.setValue(p.get("cfg", 6.5))
        self.denoise_spin.setValue(p.get("denoise", 1.0))

        sampler = p.get("sampler", "dpmpp_2m")
        idx_s = self.sampler_combo.findText(sampler)
        if idx_s >= 0:
            self.sampler_combo.setCurrentIndex(idx_s)

        scheduler = p.get("scheduler", "karras")
        idx_sc = self.scheduler_combo.findText(scheduler)
        if idx_sc >= 0:
            self.scheduler_combo.setCurrentIndex(idx_sc)

        # Width/height from preset
        if "width" in p:
            self.width_spin.setValue(p["width"])
        if "height" in p:
            self.height_spin.setValue(p["height"])

        # Auto-select model
        hint = p.get("base_model", "")
        if hint:
            for i in range(self.model_combo.count()):
                if self.model_combo.itemText(i) == hint:
                    self.model_combo.setCurrentIndex(i)
                    break

        # Auto-select workflow
        wf = p.get("workflow", "")
        if wf:
            for i in range(self.workflow_combo.count()):
                if self.workflow_combo.itemText(i) == wf:
                    self.workflow_combo.setCurrentIndex(i)
                    break

        # ControlNet hint
        cn = p.get("controlnet", "")
        if cn:
            for i in range(self.cn_model_combo.count()):
                item = self.cn_model_combo.itemText(i).lower()
                if cn.lower() in item:
                    self.cn_model_combo.setCurrentIndex(i)
                    break

        self.status_label.setText(f"Preset geladen: {p['name']}")

    # ------------------------------------------------------------------
    # Sketch export from Krita
    # ------------------------------------------------------------------

    def _get_sketch_path(self) -> str | None:
        source = self.sketch_source_combo.currentText()

        if "Externe" in source:
            return self.sketch_file_edit.text() or None

        try:
            from krita import Krita, InfoObject
        except ImportError:
            return None

        doc = Krita.instance().activeDocument()
        if not doc:
            return None

        tmp = os.path.join(tempfile.gettempdir(), "krita_sketch_export.png")

        if "Layer" in source:
            node = doc.activeNode()
            if node:
                b = node.bounds()
                px = node.projectionPixelData(b.x(), b.y(), b.width(), b.height())
                img = QImage(px, b.width(), b.height(), QImage.Format_RGBA8888)
                img.save(tmp)
                return tmp

        # Full document
        exp = InfoObject()
        exp.setProperty("alpha", True)
        doc.exportImage(tmp, exp)
        return tmp

    # ------------------------------------------------------------------
    # Import result back into Krita
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Main generate action
    # ------------------------------------------------------------------

    def _resolve_workflow(self, model_name: str) -> str:
        """Return workflow filename to use, auto-detecting model type."""
        if self.auto_workflow_chk.isChecked():
            low = model_name.lower()
            if any(k in low for k in ["flux"]):
                return "txt2img_sd15.json"   # no CN for Flux yet
            if any(k in low for k in ["xl", "sdxl", "pony", "illustrious",
                                       "noobai", "animapencil", "nova"]):
                if self.use_cn_chk.isChecked():
                    return "sdxl_scribble.json"
                return "sdxl_scribble.json"
            # SD1.5
            if self.use_cn_chk.isChecked():
                return "sd15_scribble.json"
            return "txt2img_sd15.json"

        return self.workflow_combo.currentText()

    def _resolve_resolution(self, model_name: str):
        if self.auto_res_chk.isChecked():
            low = model_name.lower()
            if any(k in low for k in ["xl", "sdxl", "pony", "illustrious",
                                       "noobai", "animapencil", "nova",
                                       "flux", "boleromix"]):
                return 1024, 1024
            return 512, 768
        return self.width_spin.value(), self.height_spin.value()

    def generate(self):
        if not self.client.is_connected():
            QMessageBox.warning(
                self, "Nicht verbunden",
                "Bitte zuerst mit ComfyUI verbinden\n(Tab 'Einstellungen' → Verbinden)"
            )
            return

        model = self.model_combo.currentText().strip()
        if not model:
            QMessageBox.warning(self, "Kein Modell", "Bitte ein Checkpoint-Modell wählen.")
            return

        # Workflow
        wf_name = self._resolve_workflow(model)
        wf_path = os.path.join(WORKFLOWS_DIR, wf_name)
        if not os.path.isfile(wf_path):
            QMessageBox.critical(
                self, "Workflow fehlt",
                f"Workflow-Datei nicht gefunden:\n{wf_path}"
            )
            return

        # Prompts
        positive = build_prompt(
            gender=self.gender_slider.value(),
            age=self.age_slider.value(),
            hair=self.hair_slider.value(),
            body=self.body_slider.value(),
            outfit=self.outfit_edit.toPlainText(),
        )
        negative = self.neg_edit.toPlainText() or build_negative_prompt()

        # Seed
        if self.lock_seed_chk.isChecked():
            seed = self.seed_spin.value()
        else:
            seed = int(time.time() * 1000) % (2 ** 31)
            self.seed_spin.setValue(seed)

        # Resolution
        width, height = self._resolve_resolution(model)
        self.width_spin.setValue(width)
        self.height_spin.setValue(height)

        # Sketch / ControlNet
        sketch_path     = None
        controlnet_name = None
        if self.use_cn_chk.isChecked():
            sketch_path     = self._get_sketch_path()
            controlnet_name = self.cn_model_combo.currentText().strip()

        params = dict(
            workflow_path      = wf_path,
            positive           = positive,
            negative           = negative,
            model              = model,
            sketch_path        = sketch_path,
            seed               = seed,
            steps              = self.steps_spin.value(),
            cfg                = self.cfg_spin.value(),
            sampler            = self.sampler_combo.currentText(),
            scheduler          = self.scheduler_combo.currentText(),
            denoise            = self.denoise_spin.value(),
            width              = width,
            height             = height,
            controlnet_name    = controlnet_name,
            controlnet_strength= self.cn_strength_spin.value(),
        )

        self.generate_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.status_label.setText("Generierung läuft…")

        self.thread = GenerationThread(self.client, params)
        self.thread.finished.connect(self._on_done)
        self.thread.error.connect(self._on_error)
        self.thread.progress.connect(self.status_label.setText)
        self.thread.start()

    def _on_done(self, image_path: str):
        self.generate_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Fertig! Importiere Bild…")
        self._import_to_krita(image_path)

    def _on_error(self, msg: str):
        self.generate_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_label.setText(f"Fehler: {msg[:80]}")
        QMessageBox.critical(self, "Generierungsfehler", msg)
