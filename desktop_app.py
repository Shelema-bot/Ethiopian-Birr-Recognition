"""
desktop_app.py  —  Ethiopian Birr Recognition System
======================================================
Professional PySide6 desktop application.

Launch:  python desktop_app.py   (or  .\\run  on Windows)
"""

import sys, os, pathlib, tempfile, threading, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import settings_store as _SS   # persistent settings

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QTableWidget, QTableWidgetItem,
    QHeaderView, QFrame, QScrollArea, QMessageBox,
    QProgressBar, QSplitter, QStackedWidget, QSizePolicy,
    QFileDialog, QAbstractItemView, QSlider,
)
from PySide6.QtGui  import QPixmap, QImage, QColor, QIcon, QFont, QPainter, QBrush
from PySide6.QtCore import Qt, QThread, Signal, QSize, QTimer

from PIL import Image

CLASS_NAMES = ["5", "10", "50", "100", "200"]
BOX_COLOURS = {"5":"#2ecc71","10":"#3498db","50":"#e67e22","100":"#e74c3c","200":"#9b59b6"}

# ── Colour palette ─────────────────────────────────────────────────────────
C = {
    "bg":       "#0d1117",
    "sidebar":  "#161b22",
    "card":     "#1c2128",
    "border":   "#30363d",
    "text":     "#c9d1d9",
    "muted":    "#8b949e",
    "yellow":   "#FCDD09",
    "green":    "#078930",
    "red":      "#DA121A",
    "blue":     "#1f6feb",
    "hover":    "#21262d",
    "selected": "#1f6feb22",
    "success":  "#238636",
    "error":    "#da3633",
    "warning":  "#d29922",
}

STYLE = f"""
QMainWindow, QWidget {{ background:{C['bg']}; color:{C['text']}; font-family:Segoe UI; font-size:13px; }}
QWidget#Sidebar {{
    background:{C['sidebar']};
    border-right:1px solid {C['border']};
    min-width:200px; max-width:200px;
}}
QWidget#Content {{ background:{C['bg']}; }}
QWidget#Card {{
    background:{C['card']};
    border:1px solid {C['border']};
    border-radius:8px;
}}

/* Nav buttons */
QPushButton#NavBtn {{
    background:transparent; color:{C['muted']};
    border:none; border-radius:6px;
    text-align:left; padding:10px 16px;
    font-size:13px; font-weight:500;
}}
QPushButton#NavBtn:hover {{ background:{C['hover']}; color:{C['text']}; }}
QPushButton#NavBtn[active="true"] {{
    background:{C['selected']};
    color:{C['yellow']};
    border-left:3px solid {C['yellow']};
}}

/* Primary button */
QPushButton#Primary {{
    background:{C['blue']}; color:white;
    border:none; border-radius:6px;
    padding:9px 20px; font-size:13px; font-weight:600;
    min-height:34px;
}}
QPushButton#Primary:hover {{ background:#388bfd; }}
QPushButton#Primary:pressed {{ background:#1158c7; }}
QPushButton#Primary:disabled {{ background:{C['border']}; color:{C['muted']}; }}

/* Success button */
QPushButton#Success {{
    background:{C['success']}; color:white;
    border:none; border-radius:6px;
    padding:9px 20px; font-size:13px; font-weight:600;
    min-height:34px;
}}
QPushButton#Success:hover {{ background:#2ea043; }}
QPushButton#Success:disabled {{ background:{C['border']}; color:{C['muted']}; }}

/* Danger button */
QPushButton#Danger {{
    background:{C['error']}; color:white;
    border:none; border-radius:6px;
    padding:9px 20px; font-size:13px; font-weight:600;
    min-height:34px;
}}
QPushButton#Danger:hover {{ background:#f85149; }}

/* Secondary button */
QPushButton#Secondary {{
    background:{C['card']}; color:{C['text']};
    border:1px solid {C['border']}; border-radius:6px;
    padding:9px 20px; font-size:13px; font-weight:500;
    min-height:34px;
}}
QPushButton#Secondary:hover {{ background:{C['hover']}; border-color:{C['muted']}; }}

/* Table */
QTableWidget {{
    background:{C['card']}; color:{C['text']};
    gridline-color:{C['border']};
    border:1px solid {C['border']}; border-radius:6px;
    selection-background-color:{C['selected']};
}}
QTableWidget::item {{ padding:6px 10px; border-bottom:1px solid {C['border']}; }}
QHeaderView::section {{
    background:{C['sidebar']}; color:{C['yellow']};
    font-weight:600; padding:8px 10px;
    border:none; border-bottom:2px solid {C['yellow']};
}}
QTableWidget::item:selected {{ background:{C['selected']}; }}

/* Progress bar */
QProgressBar {{
    border:none; border-radius:3px;
    background:{C['border']}; height:4px; text-align:center;
}}
QProgressBar::chunk {{ background:{C['blue']}; border-radius:3px; }}
QProgressBar[state="ok"]::chunk {{ background:{C['success']}; }}

/* Scroll */
QScrollArea {{ border:none; background:transparent; }}
QScrollBar:vertical {{ background:{C['card']}; width:8px; border-radius:4px; }}
QScrollBar::handle:vertical {{ background:{C['border']}; border-radius:4px; min-height:20px; }}
QScrollBar::handle:vertical:hover {{ background:{C['muted']}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}

/* Slider (settings confidence threshold) */
QSlider::groove:horizontal {{
    height:6px; background:{C['border']}; border-radius:3px;
}}
QSlider::handle:horizontal {{
    width:16px; height:16px; margin:-5px 0;
    background:{C['blue']}; border-radius:8px;
}}
QSlider::handle:horizontal:hover {{ background:#388bfd; }}
QSlider::sub-page:horizontal {{ background:{C['blue']}; border-radius:3px; }}

/* Labels */
QLabel#PageTitle {{
    font-size:22px; font-weight:700; color:{C['text']};
    padding:0; margin:0;
}}
QLabel#SectionTitle {{
    font-size:14px; font-weight:600; color:{C['text']};
}}
QLabel#Muted {{ color:{C['muted']}; font-size:12px; }}
QLabel#StatValue {{
    font-size:28px; font-weight:700; color:{C['yellow']};
}}
QLabel#StatLabel {{ font-size:11px; color:{C['muted']}; }}
QLabel#StatusOk {{ color:{C['success']}; font-size:12px; }}
QLabel#StatusErr {{ color:{C['error']}; font-size:12px; }}
QLabel#StatusWarn {{ color:{C['warning']}; font-size:12px; }}

/* Flag stripe */
QFrame#FlagStripe {{
    background:qlineargradient(x1:0,y1:0,x2:1,y2:0,
        stop:0.000 {C['green']},  stop:0.333 {C['green']},
        stop:0.333 {C['yellow']}, stop:0.666 {C['yellow']},
        stop:0.666 {C['red']},    stop:1.000 {C['red']});
    min-height:4px; max-height:4px;
}}

/* Image preview placeholder */
QLabel#PreviewArea {{
    background:{C['card']};
    border:2px dashed {C['border']};
    border-radius:8px;
    color:{C['muted']};
}}

/* Disclaimer */
QLabel#Disclaimer {{
    background:#1c2128; color:{C['warning']};
    border:1px solid {C['warning']}33;
    border-radius:6px; padding:8px 12px;
    font-size:11px;
}}
"""

# ── Light theme — same structure, different colours ─────────────────────────
_CL = {
    "bg":       "#f0f2f5",
    "sidebar":  "#e4e6ea",
    "card":     "#ffffff",
    "border":   "#c8cdd4",
    "text":     "#1c1e21",
    "muted":    "#606770",
    "yellow":   "#b8860b",
    "green":    "#078930",
    "red":      "#DA121A",
    "blue":     "#1877f2",
    "hover":    "#dce3ed",
    "selected": "#1877f222",
    "success":  "#2d7a3a",
    "error":    "#c0392b",
    "warning":  "#b7770d",
}

STYLE_LIGHT = f"""
QMainWindow, QWidget {{ background:{_CL['bg']}; color:{_CL['text']}; font-family:Segoe UI; font-size:13px; }}
QWidget#Sidebar {{
    background:{_CL['sidebar']};
    border-right:1px solid {_CL['border']};
    min-width:200px; max-width:200px;
}}
QWidget#Content {{ background:{_CL['bg']}; }}
QWidget#Card {{
    background:{_CL['card']};
    border:1px solid {_CL['border']};
    border-radius:8px;
}}
QPushButton#NavBtn {{
    background:transparent; color:{_CL['muted']};
    border:none; border-radius:6px;
    text-align:left; padding:10px 16px;
    font-size:13px; font-weight:500;
}}
QPushButton#NavBtn:hover {{ background:{_CL['hover']}; color:{_CL['text']}; }}
QPushButton#NavBtn[active="true"] {{
    background:{_CL['selected']};
    color:{_CL['blue']};
    border-left:3px solid {_CL['blue']};
}}
QPushButton#Primary {{
    background:{_CL['blue']}; color:white;
    border:none; border-radius:6px;
    padding:9px 20px; font-size:13px; font-weight:600; min-height:34px;
}}
QPushButton#Primary:hover {{ background:#3b93f7; }}
QPushButton#Primary:pressed {{ background:#1565c0; }}
QPushButton#Primary:disabled {{ background:{_CL['border']}; color:{_CL['muted']}; }}
QPushButton#Success {{
    background:{_CL['success']}; color:white;
    border:none; border-radius:6px;
    padding:9px 20px; font-size:13px; font-weight:600; min-height:34px;
}}
QPushButton#Success:hover {{ background:#359944; }}
QPushButton#Success:disabled {{ background:{_CL['border']}; color:{_CL['muted']}; }}
QPushButton#Danger {{
    background:{_CL['error']}; color:white;
    border:none; border-radius:6px;
    padding:9px 20px; font-size:13px; font-weight:600; min-height:34px;
}}
QPushButton#Danger:hover {{ background:#e74c3c; }}
QPushButton#Secondary {{
    background:{_CL['card']}; color:{_CL['text']};
    border:1px solid {_CL['border']}; border-radius:6px;
    padding:9px 20px; font-size:13px; font-weight:500; min-height:34px;
}}
QPushButton#Secondary:hover {{ background:{_CL['hover']}; border-color:{_CL['muted']}; }}
QTableWidget {{
    background:{_CL['card']}; color:{_CL['text']};
    gridline-color:{_CL['border']};
    border:1px solid {_CL['border']}; border-radius:6px;
    selection-background-color:{_CL['selected']};
}}
QTableWidget::item {{ padding:6px 10px; border-bottom:1px solid {_CL['border']}; }}
QHeaderView::section {{
    background:{_CL['sidebar']}; color:{_CL['blue']};
    font-weight:600; padding:8px 10px;
    border:none; border-bottom:2px solid {_CL['blue']};
}}
QProgressBar {{
    border:none; border-radius:3px;
    background:{_CL['border']}; height:4px;
}}
QProgressBar::chunk {{ background:{_CL['blue']}; border-radius:3px; }}
QScrollArea {{ border:none; background:transparent; }}
QScrollBar:vertical {{ background:{_CL['card']}; width:8px; border-radius:4px; }}
QScrollBar::handle:vertical {{ background:{_CL['border']}; border-radius:4px; min-height:20px; }}
QScrollBar::handle:vertical:hover {{ background:{_CL['muted']}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
QSlider::groove:horizontal {{
    height:6px; background:{_CL['border']}; border-radius:3px;
}}
QSlider::handle:horizontal {{
    width:16px; height:16px; margin:-5px 0;
    background:{_CL['blue']}; border-radius:8px;
}}
QSlider::handle:horizontal:hover {{ background:#3b93f7; }}
QSlider::sub-page:horizontal {{ background:{_CL['blue']}; border-radius:3px; }}
QLabel {{ color:{_CL['text']}; }}
QLabel#PageTitle {{ font-size:22px; font-weight:700; color:{_CL['text']}; }}
QLabel#SectionTitle {{ font-size:14px; font-weight:600; color:{_CL['text']}; }}
QLabel#Muted {{ color:{_CL['muted']}; font-size:12px; }}
QLabel#StatValue {{ font-size:28px; font-weight:700; color:{_CL['blue']}; }}
QLabel#StatLabel {{ font-size:11px; color:{_CL['muted']}; }}
QLabel#StatusOk {{ color:{_CL['success']}; font-size:12px; }}
QLabel#StatusErr {{ color:{_CL['error']}; font-size:12px; }}
QLabel#StatusWarn {{ color:{_CL['warning']}; font-size:12px; }}
QFrame#FlagStripe {{
    background:qlineargradient(x1:0,y1:0,x2:1,y2:0,
        stop:0.000 {_CL['green']}, stop:0.333 {_CL['green']},
        stop:0.333 {_CL['yellow']}, stop:0.666 {_CL['yellow']},
        stop:0.666 {_CL['red']},   stop:1.000 {_CL['red']});
    min-height:4px; max-height:4px;
}}

/* Image preview placeholder */
QLabel#PreviewArea {{
    background:{_CL['card']};
    border:2px dashed {_CL['border']};
    border-radius:8px;
    color:{_CL['muted']};
}}
QLabel#Disclaimer {{
    background:#fff8e1; color:{_CL['warning']};
    border:1px solid {_CL['warning']}55;
    border-radius:6px; padding:8px 12px; font-size:11px;
}}
"""


# ═══════════════════════════════════════════════════════════════════════════
# Worker threads
# ═══════════════════════════════════════════════════════════════════════════

class ModelLoadWorker(QThread):
    finished = Signal(str)   # "" = ok, else error text

    def run(self):
        try:
            import sys, pathlib, os
            root = pathlib.Path(__file__).resolve().parent
            src  = str(root / "src")
            if src not in sys.path:
                sys.path.insert(0, src)
            os.chdir(root)

            from multi_detect import _load_classifier, is_yolo_available, _load_yolo
            _load_classifier()

            if not is_yolo_available():
                self.finished.emit(
                    "YOLO model not found.\n"
                    "Single-note recognition still works.\n"
                    "For multi-note, run:  python src/train_yolo.py"
                )
                return

            _load_yolo()

            # JIT warmup — absorbs the slow first-call compile
            from PIL import Image as _I
            from multi_detect import detect_and_classify
            detect_and_classify(_I.new("RGB", (224, 224), (200, 200, 200)))
            self.finished.emit("")

        except Exception:
            import traceback
            self.finished.emit(traceback.format_exc())


class DetectWorker(QThread):
    finished = Signal(object, object)   # (DetectionResult | None, error_str | None)
    progress = Signal(str)

    def __init__(self, pil_images, source_names, parent=None):
        super().__init__(parent)
        self.pil_images   = pil_images
        self.source_names = source_names

    def run(self):
        try:
            from multi_detect import detect_and_classify, DetectionResult
            from collections import defaultdict

            combined_counts    = defaultdict(int)
            combined_subtotals = defaultdict(int)
            all_detections     = []
            last_annotated     = None

            for i, img in enumerate(self.pil_images):
                name = self.source_names[i] if i < len(self.source_names) else f"Image {i+1}"
                self.progress.emit(f"Processing {name}  ({i+1}/{len(self.pil_images)})…")
                res = detect_and_classify(img)
                if res.error:
                    self.finished.emit(None, res.error)
                    return
                all_detections.extend(res.detections)
                for k in CLASS_NAMES:
                    combined_counts[k]    += res.counts.get(k, 0)
                    combined_subtotals[k] += res.subtotals.get(k, 0)
                last_annotated = res.annotated_image

            combined = DetectionResult(
                detections      = all_detections,
                counts          = dict(combined_counts),
                subtotals       = dict(combined_subtotals),
                total_notes     = sum(combined_counts.values()),
                total_amount    = sum(combined_subtotals.values()),
                annotated_image = last_annotated,
            )
            self.finished.emit(combined, None)

        except Exception:
            import traceback
            self.finished.emit(None, traceback.format_exc())


class CameraWorker(QThread):
    frame_ready = Signal(object)
    error       = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._running = False

    def run(self):
        try:
            import cv2
            self._running = True
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                self.error.emit("Camera not found or access denied.")
                return
            while self._running:
                ret, frame = cap.read()
                if ret:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    from PIL import Image as _I
                    self.frame_ready.emit(_I.fromarray(rgb))
                self.msleep(33)
            cap.release()
        except Exception as exc:
            self.error.emit(str(exc))

    def stop(self):
        self._running = False


# ═══════════════════════════════════════════════════════════════════════════
# Reusable widgets
# ═══════════════════════════════════════════════════════════════════════════

def _card(layout=None):
    w = QWidget(objectName="Card")
    if layout:
        w.setLayout(layout)
    return w


def _hline():
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setStyleSheet(f"color:{C['border']};")
    return f


def _label(text, obj_name=None, align=Qt.AlignLeft):
    lb = QLabel(text)
    if obj_name:
        lb.setObjectName(obj_name)
    lb.setAlignment(align)
    return lb


def _btn(text, obj_name="Primary", icon=None):
    b = QPushButton(text)
    b.setObjectName(obj_name)
    if icon:
        b.setText(f"{icon}  {text}")
    return b


def pil_to_qpixmap(pil_image):
    rgb  = pil_image.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    qimg = QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg)


# ═══════════════════════════════════════════════════════════════════════════
# Individual pages
# ═══════════════════════════════════════════════════════════════════════════

class DashboardPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()

    def _build(self):
        from PySide6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        inner = QWidget()
        scroll.setWidget(inner)
        root = QVBoxLayout(inner)
        root.setContentsMargins(28, 24, 28, 28)
        root.setSpacing(18)

        # ── Title row ────────────────────────────────────────────────────
        title_row = QHBoxLayout()
        title_lbl = _label("Dashboard", "PageTitle")
        title_row.addWidget(title_lbl)
        title_row.addStretch()
        from datetime import datetime
        date_lbl = _label(datetime.now().strftime("%A, %d %B %Y"), "Muted")
        date_lbl.setStyleSheet("font-size:12px;")
        title_row.addWidget(date_lbl)
        root.addLayout(title_row)
        root.addWidget(QFrame(objectName="FlagStripe"))

        # ── Hero banner ───────────────────────────────────────────────────
        hero = QWidget(objectName="Card")
        hero.setStyleSheet(
            "QWidget#Card{"
            "background:qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            "stop:0 #0d2137,stop:0.5 #0f1f2e,stop:1 #0d1117);"
            "border:1px solid #30363d; border-radius:12px;}"
        )
        hero_lay = QHBoxLayout(hero)
        hero_lay.setContentsMargins(28, 22, 28, 22)
        hero_lay.setSpacing(20)

        hero_text = QVBoxLayout()
        hero_text.setSpacing(6)
        ht = QLabel("💵  Ethiopian Birr Recognition System")
        ht.setStyleSheet("font-size:18px; font-weight:700; color:#FCDD09;")
        hero_text.addWidget(ht)
        hs = _label(
            "AI-powered banknote detection · MobileNetV2 + YOLOv8-nano · "
            "5 · 10 · 50 · 100 · 200 Birr",
            "Muted"
        )
        hs.setWordWrap(True)
        hs.setStyleSheet("font-size:12px;")
        hero_text.addWidget(hs)
        hero_lay.addLayout(hero_text, stretch=1)

        # Accuracy badge
        badge_w = QWidget()
        badge_lay = QVBoxLayout(badge_w)
        badge_lay.setContentsMargins(16, 8, 16, 8)
        badge_lay.setSpacing(2)
        bv = QLabel("87.5 %")
        bv.setAlignment(Qt.AlignCenter)
        bv.setStyleSheet(
            "font-size:22px; font-weight:800; color:#2ecc71; "
            "background:#0d2a1a; border-radius:8px; padding:8px 14px;"
        )
        bl = _label("Denomination Accuracy", "Muted", Qt.AlignCenter)
        bl.setStyleSheet("font-size:10px;")
        badge_lay.addWidget(bv)
        badge_lay.addWidget(bl)
        hero_lay.addWidget(badge_w)
        root.addWidget(hero)

        # ── KPI stats row ─────────────────────────────────────────────────
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(14)
        self._stat_notes  = self._kpi_card("0",       "Notes Today",   "📝", "#3498db", kpi_row)
        self._stat_amount = self._kpi_card("0 Birr",  "Amount Today",  "💰", "#2ecc71", kpi_row)
        self._stat_runs   = self._kpi_card("0",       "Total Sessions","📊", "#9b59b6", kpi_row)
        self._stat_today  = self._kpi_card("0",       "Sessions Today","🕐", "#e67e22", kpi_row)
        root.addLayout(kpi_row)

        # ── Quick actions ─────────────────────────────────────────────────
        root.addWidget(_label("Quick Actions", "SectionTitle"))
        qa_row = QHBoxLayout()
        qa_row.setSpacing(12)

        def _action_card(icon, title, subtitle, btn_text, obj_name):
            w = QWidget(objectName="Card")
            wl = QVBoxLayout(w)
            wl.setContentsMargins(20, 18, 20, 18)
            wl.setSpacing(8)
            il = QLabel(icon)
            il.setStyleSheet("font-size:28px;")
            tl = QLabel(title)
            tl.setStyleSheet("font-size:13px; font-weight:700;")
            sl = _label(subtitle, "Muted")
            sl.setWordWrap(True)
            sl.setStyleSheet("font-size:11px;")
            btn = _btn(btn_text, obj_name)
            wl.addWidget(il)
            wl.addWidget(tl)
            wl.addWidget(sl)
            wl.addStretch()
            wl.addWidget(btn)
            return w, btn

        upload_card, self._btn_go_upload = _action_card(
            "📁", "Upload Images",
            "Upload one or more banknote images for recognition.",
            "Recognize Now", "Primary"
        )
        camera_card, self._btn_go_camera = _action_card(
            "📷", "Live Camera",
            "Open your webcam and capture banknotes in real time.",
            "Open Camera", "Success"
        )
        history_card, self._btn_go_history = _action_card(
            "📋", "Recognition History",
            "View all previous recognition sessions and export to CSV.",
            "View History", "Secondary"
        )
        qa_row.addWidget(upload_card)
        qa_row.addWidget(camera_card)
        qa_row.addWidget(history_card)
        root.addLayout(qa_row)

        # ── Recent activity ───────────────────────────────────────────────
        act_header = QHBoxLayout()
        act_header.addWidget(_label("Recent Activity", "SectionTitle"))
        act_header.addStretch()
        refresh_btn = _btn("Refresh", "Secondary")
        refresh_btn.setFixedWidth(90)
        refresh_btn.clicked.connect(self.refresh_stats)
        act_header.addWidget(refresh_btn)
        root.addLayout(act_header)

        activity_w = QWidget(objectName="Card")
        act_lay = QVBoxLayout(activity_w)
        act_lay.setContentsMargins(0, 0, 0, 0)
        act_lay.setSpacing(0)

        self._activity = QTableWidget(0, 4)
        self._activity.setHorizontalHeaderLabels(
            ["Time", "Source", "Notes Detected", "Total (Birr)"]
        )
        self._activity.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._activity.verticalHeader().setVisible(False)
        self._activity.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._activity.setSelectionMode(QAbstractItemView.NoSelection)
        self._activity.setAlternatingRowColors(True)
        self._activity.setStyleSheet(
            "QTableWidget{border:none; border-radius:8px;}"
            "QTableWidget::item:alternate{background:#161b22;}"
        )
        self._activity.setMinimumHeight(180)
        self._empty_lbl = _label(
            "No recognition sessions yet.\nClick 'Recognize Now' to get started.",
            "Muted", Qt.AlignCenter
        )
        self._empty_lbl.setStyleSheet("font-size:12px; padding:24px;")
        act_lay.addWidget(self._activity)
        act_lay.addWidget(self._empty_lbl)
        self._empty_lbl.setVisible(True)
        self._activity.setVisible(False)
        root.addWidget(activity_w)

        # ── Disclaimer ────────────────────────────────────────────────────
        disc = QLabel(
            "⚠️  <b>Disclaimer:</b> Experimental AI screening only. "
            "Not official authentication. Results may be incorrect. "
            "For verification, consult an authorised financial institution.",
            objectName="Disclaimer"
        )
        disc.setWordWrap(True)
        disc.setTextFormat(Qt.RichText)
        root.addWidget(disc)
        root.addStretch()

    # ── KPI card helper ───────────────────────────────────────────────────

    def _kpi_card(self, value, label, icon, colour, layout):
        w = QWidget(objectName="Card")
        wl = QVBoxLayout(w)
        wl.setContentsMargins(18, 16, 18, 16)
        wl.setSpacing(4)

        top = QHBoxLayout()
        il = QLabel(icon)
        il.setStyleSheet(
            f"font-size:20px; background:{colour}22; "
            f"border-radius:8px; padding:4px 8px;"
        )
        top.addWidget(il)
        top.addStretch()
        wl.addLayout(top)

        vl = QLabel(value)
        vl.setObjectName("StatValue")
        vl.setStyleSheet(f"font-size:24px; font-weight:800; color:{colour};")
        ll = _label(label, "StatLabel")
        ll.setStyleSheet("font-size:11px;")
        wl.addWidget(vl)
        wl.addWidget(ll)
        layout.addWidget(w)
        return vl

    # ── Refresh ───────────────────────────────────────────────────────────

    def refresh_stats(self):
        """Pull totals from history and update KPI cards + activity table."""
        try:
            import history as H
            records = H.get_all()

            from datetime import date
            today = date.today().strftime("%Y-%m-%d")
            today_recs = [r for r in records if r["timestamp"].startswith(today)]

            notes  = sum(r["total_notes"]  for r in today_recs)
            amount = sum(r["total_amount"] for r in today_recs)

            self._stat_notes.setText(str(notes))
            self._stat_amount.setText(f"{amount} Birr")
            self._stat_runs.setText(str(len(records)))
            self._stat_today.setText(str(len(today_recs)))

            # Activity table
            has_records = len(records) > 0
            self._activity.setVisible(has_records)
            self._empty_lbl.setVisible(not has_records)

            self._activity.setRowCount(0)
            for r in records[:10]:
                row = self._activity.rowCount()
                self._activity.insertRow(row)
                ts = r["timestamp"].split(" ")[1] if " " in r["timestamp"] else r["timestamp"]
                cells = [ts, r["source"],
                         str(r["total_notes"]), str(r["total_amount"])]
                for col, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(Qt.AlignCenter)
                    self._activity.setItem(row, col, item)
        except Exception:
            pass


class RecognitionPage(QWidget):
    """The main single/multi image recognition page."""
    result_saved = Signal()   # emitted after a result is stored in history

    def __init__(self, models_ready_ref, parent=None):
        super().__init__(parent)
        self._models_ready   = models_ready_ref
        self._pil_images     = []
        self._source_names   = []
        self._last_result    = None
        self._camera_worker  = None
        self._detect_worker  = None
        self._camera_frame   = None
        self._voice_enabled  = True   # controlled by Settings page
        self._build()

    # ── Build UI ─────────────────────────────────────────────────────────

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        # Title
        title_row = QHBoxLayout()
        title_row.addWidget(_label("Recognize Banknotes", "PageTitle"))
        title_row.addStretch()
        status_lbl = QLabel("Ready")
        status_lbl.setObjectName("StatusOk")
        title_row.addWidget(status_lbl)
        self._status_lbl = status_lbl
        root.addLayout(title_row)

        # Progress bar (hidden when idle)
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setFixedHeight(4)
        self._progress.setVisible(False)
        root.addWidget(self._progress)

        # Main splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter, stretch=1)

        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setSizes([560, 480])

    def _build_left(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 12, 0)
        lay.setSpacing(10)

        lay.addWidget(_label("Image Preview", "SectionTitle"))

        self._preview = QLabel()
        self._preview.setAlignment(Qt.AlignCenter)
        self._preview.setMinimumHeight(300)
        self._preview.setObjectName("PreviewArea")
        self._preview.setText("Upload images or use camera\nto get started")
        self._preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(self._preview, stretch=1)

        # Source buttons
        btn_row = QHBoxLayout()
        b_up = _btn("Upload Images", "Primary", "📁")
        b_up.clicked.connect(self._on_upload)
        btn_row.addWidget(b_up)

        self._btn_cam = _btn("Start Camera", "Secondary", "📷")
        self._btn_cam.clicked.connect(self._on_camera_toggle)
        btn_row.addWidget(self._btn_cam)

        self._btn_cap = _btn("Capture", "Secondary", "📸")
        self._btn_cap.setEnabled(False)
        self._btn_cap.clicked.connect(self._on_capture)
        btn_row.addWidget(self._btn_cap)
        lay.addLayout(btn_row)

        # Identify button
        self._btn_identify = _btn("Identify All Notes", "Success", "🔍")
        self._btn_identify.setEnabled(False)
        self._btn_identify.clicked.connect(self._on_identify)
        lay.addWidget(self._btn_identify)

        return w

    def _build_right(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 0, 0, 0)
        lay.setSpacing(10)

        lay.addWidget(_label("Detection Results", "SectionTitle"))

        # ── Results table: ALL 5 denominations always visible ─────────────
        self._table = QTableWidget(5, 3)
        self._table.setHorizontalHeaderLabels(["Denomination", "Count", "Subtotal"])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionMode(QAbstractItemView.NoSelection)
        # Fixed height so all 5 rows are always fully visible
        self._table.setMinimumHeight(220)
        self._table.setMaximumHeight(240)
        self._populate_table({}, {})
        lay.addWidget(self._table)

        # ── Totals card ───────────────────────────────────────────────────
        totals_lay = QHBoxLayout()
        totals_lay.setSpacing(12)

        notes_card = _card()
        nc_lay = QVBoxLayout(notes_card)
        nc_lay.setContentsMargins(16, 12, 16, 12)
        self._lbl_notes_val = _label("—", "StatValue", Qt.AlignCenter)
        nc_lay.addWidget(self._lbl_notes_val)
        nc_lay.addWidget(_label("Total Notes", "StatLabel", Qt.AlignCenter))
        totals_lay.addWidget(notes_card)

        amount_card = _card()
        ac_lay = QVBoxLayout(amount_card)
        ac_lay.setContentsMargins(16, 12, 16, 12)
        self._lbl_amount_val = _label("— Birr", "StatValue", Qt.AlignCenter)
        ac_lay.addWidget(self._lbl_amount_val)
        ac_lay.addWidget(_label("Total Amount", "StatLabel", Qt.AlignCenter))
        totals_lay.addWidget(amount_card)
        lay.addLayout(totals_lay)

        # ── Individual detections (scrollable) ────────────────────────────
        lay.addWidget(_label("Individual Detections", "SectionTitle"))
        self._detail_lbl = QLabel("No detections yet.")
        self._detail_lbl.setObjectName("Muted")
        self._detail_lbl.setWordWrap(True)
        self._detail_lbl.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._detail_lbl.setTextFormat(Qt.RichText)
        scroll = QScrollArea()
        scroll.setWidget(self._detail_lbl)
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(100)
        scroll.setMaximumHeight(160)
        lay.addWidget(scroll)

        # ── Action buttons ─────────────────────────────────────────────────
        action_row = QHBoxLayout()
        self._btn_voice = _btn("Announce", "Secondary", "🔊")
        self._btn_voice.setEnabled(False)
        self._btn_voice.clicked.connect(self._on_voice)
        action_row.addWidget(self._btn_voice)

        btn_clear = _btn("Clear", "Danger", "🗑")
        btn_clear.clicked.connect(self._on_clear)
        action_row.addWidget(btn_clear)
        lay.addLayout(action_row)

        # Disclaimer
        disc = QLabel(
            "⚠  Experimental AI screening only. Not official authentication. "
            "Results may be incorrect.",
            objectName="Disclaimer"
        )
        disc.setWordWrap(True)
        lay.addWidget(disc)

        return w

    # ── Upload ─────────────────────────────────────────────────────────────

    def _on_upload(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select image(s)", "",
            "Images (*.jpg *.jpeg *.png *.bmp *.tiff *.webp)"
        )
        if not paths:
            return
        self._pil_images   = []
        self._source_names = []
        for p in paths:
            try:
                self._pil_images.append(Image.open(p).convert("RGB"))
                self._source_names.append(pathlib.Path(p).name)
            except Exception as exc:
                QMessageBox.warning(self, "Load Error", f"Cannot open:\n{p}\n{exc}")
        if self._pil_images:
            self._show_pil(self._pil_images[-1])
            self._btn_identify.setEnabled(self._models_ready[0])
            n = len(self._pil_images)
            self._set_status(
                f"{n} image{'s' if n > 1 else ''} loaded — click Identify All Notes",
                "ok"
            )

    # ── Camera ─────────────────────────────────────────────────────────────

    def _on_camera_toggle(self):
        if self._camera_worker and self._camera_worker.isRunning():
            self._camera_worker.stop()
            self._camera_worker.wait()
            self._camera_worker = None
            self._btn_cam.setText("📷  Start Camera")
            self._btn_cap.setEnabled(False)
            self._set_status("Camera stopped.", "muted")
        else:
            self._camera_worker = CameraWorker(self)
            self._camera_worker.frame_ready.connect(self._on_frame)
            self._camera_worker.error.connect(self._on_camera_error)
            self._camera_worker.start()
            self._btn_cam.setText("⏹  Stop Camera")
            self._btn_cap.setEnabled(True)
            self._set_status("Camera running — click Capture to take a photo.", "ok")

    def _on_frame(self, pil_image):
        self._camera_frame = pil_image
        self._show_pil(pil_image)

    def _on_camera_error(self, msg):
        self._set_status(f"Camera error: {msg}", "err")
        self._btn_cam.setText("📷  Start Camera")
        self._btn_cap.setEnabled(False)

    def _on_capture(self):
        if self._camera_frame is None:
            return
        self._pil_images   = [self._camera_frame.copy()]
        self._source_names = ["Camera"]
        self._set_status("Photo captured — click Identify All Notes.", "ok")
        self._btn_identify.setEnabled(self._models_ready[0])

    # ── Identify ───────────────────────────────────────────────────────────

    def _on_identify(self):
        if not self._pil_images:
            return
        self._btn_identify.setEnabled(False)
        self._btn_voice.setEnabled(False)
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._set_status("Detecting banknotes…", "muted")

        self._detect_worker = DetectWorker(
            self._pil_images, self._source_names, self
        )
        self._detect_worker.progress.connect(self._set_status_text)
        self._detect_worker.finished.connect(self._on_detection_done)
        self._detect_worker.start()

    def _on_detection_done(self, result, error):
        self._progress.setVisible(False)
        self._btn_identify.setEnabled(True)

        if error:
            self._set_status("Detection error — see console.", "err")
            QMessageBox.critical(self, "Detection Error", str(error)[:600])
            return

        self._last_result = result
        self._populate_table(result.counts, result.subtotals)
        self._lbl_notes_val.setText(str(result.total_notes))
        self._lbl_amount_val.setText(f"{result.total_amount} Birr")

        if result.annotated_image:
            self._show_pil(result.annotated_image)

        # Build detection detail HTML
        rows = []
        for i, det in enumerate(result.detections, 1):
            colour = BOX_COLOURS.get(det.denomination, "#aaa")
            rows.append(
                f'<span style="color:{colour};font-weight:600;">[{i}]</span> '
                f'{det.denomination} Birr &nbsp; '
                f'<span style="color:{C["muted"]};">conf={det.confidence*100:.0f}%  '
                f'box=({det.box[0]},{det.box[1]})-({det.box[2]},{det.box[3]})</span>'
            )
        self._detail_lbl.setText("<br>".join(rows) if rows else "No notes detected.")

        n = result.total_notes
        self._set_status(
            f"Done — {n} note{'s' if n != 1 else ''} · {result.total_amount} Birr total",
            "ok"
        )
        self._btn_voice.setEnabled(n > 0)

        # Save to history
        try:
            import history as H
            source = ", ".join(self._source_names[:3])
            if len(self._source_names) > 3:
                source += f" +{len(self._source_names)-3} more"
            H.add(source, result.counts, result.total_notes, result.total_amount)
            self.result_saved.emit()
        except Exception:
            pass

    # ── Voice ──────────────────────────────────────────────────────────────

    def _on_voice(self):
        if self._last_result is None:
            return
        # Respect the voice_enabled setting (set by MainWindow via _voice_enabled)
        if not getattr(self, "_voice_enabled", True):
            self._set_status("Voice is disabled in Settings.", "muted")
            return
        res = self._last_result
        parts = [
            f"{c} {d} Birr note{'s' if c > 1 else ''}"
            for d in CLASS_NAMES
            for c in [res.counts.get(d, 0)]
            if c > 0
        ]
        text = (
            f"Detected {res.total_notes} banknote{'s' if res.total_notes != 1 else ''}: "
            f"{', '.join(parts) or 'none'}. "
            f"Total amount: {res.total_amount} Ethiopian Birr."
        )

        def _speak():
            try:
                from gtts import gTTS
                tts = gTTS(text=text, lang="en", slow=False)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
                    tmp = f.name
                tts.save(tmp)
                os.startfile(tmp)
            except Exception:
                pass

        threading.Thread(target=_speak, daemon=True).start()

    # ── Clear ──────────────────────────────────────────────────────────────

    def _on_clear(self):
        self._pil_images   = []
        self._source_names = []
        self._last_result  = None
        self._camera_frame = None
        self._preview.clear()
        self._preview.setText("Upload images or use camera\nto get started")
        self._populate_table({}, {})
        self._lbl_notes_val.setText("—")
        self._lbl_amount_val.setText("— Birr")
        self._detail_lbl.setText("No detections yet.")
        self._btn_identify.setEnabled(False)
        self._btn_voice.setEnabled(False)
        self._set_status("Cleared.", "muted")

    # ── Helpers ────────────────────────────────────────────────────────────

    def _show_pil(self, pil_image):
        pix = pil_to_qpixmap(pil_image)
        pix = pix.scaled(
            self._preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self._preview.setPixmap(pix)

    def _populate_table(self, counts, subtotals):
        """Always render all 5 denomination rows — none hidden."""
        for row, denom in enumerate(CLASS_NAMES):
            count = counts.get(denom, 0)
            sub   = subtotals.get(denom, 0)
            colour = BOX_COLOURS.get(denom, C["muted"])

            d_item = QTableWidgetItem(f"  {denom} Birr")
            d_item.setTextAlignment(Qt.AlignVCenter | Qt.AlignLeft)
            if count > 0:
                d_item.setForeground(QColor(colour))

            c_item = QTableWidgetItem(str(count) if count > 0 else "—")
            c_item.setTextAlignment(Qt.AlignCenter)
            if count > 0:
                c_item.setForeground(QColor(colour))

            s_item = QTableWidgetItem(f"{sub} Birr" if sub > 0 else "—")
            s_item.setTextAlignment(Qt.AlignCenter)

            self._table.setItem(row, 0, d_item)
            self._table.setItem(row, 1, c_item)
            self._table.setItem(row, 2, s_item)

        # Fit rows to content and ensure all 5 are visible
        self._table.resizeRowsToContents()

    def _set_status(self, text, state="ok"):
        obj = {"ok": "StatusOk", "err": "StatusErr", "muted": "Muted"}.get(state, "Muted")
        self._status_lbl.setObjectName(obj)
        self._status_lbl.setText(text)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _set_status_text(self, text):
        self._set_status(text, "muted")

    def closeEvent(self, event):
        if self._camera_worker:
            self._camera_worker.stop()
            self._camera_worker.wait()


class HistoryPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(16)

        title_row = QHBoxLayout()
        title_row.addWidget(_label("Recognition History", "PageTitle"))
        title_row.addStretch()

        btn_export = _btn("Export CSV", "Secondary", "📄")
        btn_export.clicked.connect(self._on_export)
        title_row.addWidget(btn_export)

        btn_clear = _btn("Clear All", "Danger", "🗑")
        btn_clear.clicked.connect(self._on_clear)
        title_row.addWidget(btn_clear)
        lay.addLayout(title_row)

        self._table = QTableWidget(0, 9)
        self._table.setHorizontalHeaderLabels(
            ["#", "Time", "Source", "5", "10", "50", "100", "200", "Total (Birr)"]
        )
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        for i in range(3, 9):
            self._table.horizontalHeader().setSectionResizeMode(i, QHeaderView.ResizeToContents)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        lay.addWidget(self._table, stretch=1)

        self._empty_lbl = _label("No recognition sessions yet. Run a detection first.", "Muted", Qt.AlignCenter)
        lay.addWidget(self._empty_lbl)

    def refresh(self):
        try:
            import history as H
            records = H.get_all()
            self._table.setRowCount(0)
            self._empty_lbl.setVisible(len(records) == 0)
            self._table.setVisible(len(records) > 0)
            for r in records:
                row = self._table.rowCount()
                self._table.insertRow(row)
                cells = [
                    str(r["id"]),
                    r["timestamp"],
                    r["source"],
                    str(r["counts"].get("5",   0)),
                    str(r["counts"].get("10",  0)),
                    str(r["counts"].get("50",  0)),
                    str(r["counts"].get("100", 0)),
                    str(r["counts"].get("200", 0)),
                    f"{r['total_amount']} Birr ({r['total_notes']} notes)",
                ]
                for col, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(Qt.AlignCenter)
                    self._table.setItem(row, col, item)
        except Exception:
            pass

    def _on_clear(self):
        reply = QMessageBox.question(
            self, "Clear History",
            "Delete all recognition history?\nThis cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            try:
                import history as H
                H.clear()
                self.refresh()
            except Exception:
                pass

    def _on_export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export History", "birr_history.csv", "CSV files (*.csv)"
        )
        if path:
            try:
                import history as H
                H.export_csv(path)
                QMessageBox.information(self, "Exported", f"History saved to:\n{path}")
            except Exception as exc:
                QMessageBox.critical(self, "Export Error", str(exc))


class SettingsPage(QWidget):
    """
    Settings page — theme, voice, confidence threshold, clear history.
    All changes are saved immediately to app_settings.json.
    """

    # Emitted when a setting changes so MainWindow can react
    theme_changed      = Signal(str)   # "dark" or "light"
    voice_changed      = Signal(bool)
    conf_changed       = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._settings = _SS.load()
        self._build()

    # ── Build UI ─────────────────────────────────────────────────────────

    def _build(self):
        # Wrap in scroll area so it never clips on small windows
        from PySide6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        inner = QWidget()
        scroll.setWidget(inner)
        root = QVBoxLayout(inner)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(14)

        root.addWidget(_label("Settings", "PageTitle"))
        root.addWidget(QFrame(objectName="FlagStripe"))

        # ── Appearance ───────────────────────────────────────────────────
        root.addWidget(_label("Appearance", "SectionTitle"))
        a_w = QWidget(objectName="Card")
        a_lay = QHBoxLayout(a_w)
        a_lay.setContentsMargins(20, 14, 20, 14)
        a_lay.setSpacing(10)
        a_lay.addWidget(_label("Theme", "Muted"))
        a_lay.addStretch()
        self._btn_dark = QPushButton("🌙  Dark")
        self._btn_dark.setObjectName("Primary" if self._settings["theme"] == "dark" else "Secondary")
        self._btn_dark.setFixedSize(110, 36)
        self._btn_dark.clicked.connect(lambda: self._set_theme("dark"))
        self._btn_light = QPushButton("☀️  Light")
        self._btn_light.setObjectName("Primary" if self._settings["theme"] == "light" else "Secondary")
        self._btn_light.setFixedSize(110, 36)
        self._btn_light.clicked.connect(lambda: self._set_theme("light"))
        a_lay.addWidget(self._btn_dark)
        a_lay.addWidget(self._btn_light)
        root.addWidget(a_w)

        # ── Voice ────────────────────────────────────────────────────────
        root.addWidget(_label("Voice Announcement", "SectionTitle"))
        v_w = QWidget(objectName="Card")
        v_lay = QVBoxLayout(v_w)
        v_lay.setContentsMargins(20, 14, 20, 14)
        v_lay.setSpacing(8)
        vt = QHBoxLayout()
        vt.setSpacing(12)
        vlbl = _label("Announce denomination after recognition", "Muted")
        vlbl.setWordWrap(True)
        vt.addWidget(vlbl, stretch=1)
        self._voice_btn = QPushButton()
        self._voice_btn.setFixedSize(80, 36)
        self._update_voice_btn()
        self._voice_btn.clicked.connect(self._toggle_voice)
        vt.addWidget(self._voice_btn)
        v_lay.addLayout(vt)
        vnote = _label("Requires an internet connection (gTTS).", "Muted")
        vnote.setStyleSheet("font-size:11px;")
        v_lay.addWidget(vnote)
        root.addWidget(v_w)

        # ── Detection confidence ─────────────────────────────────────────
        root.addWidget(_label("Detection Confidence", "SectionTitle"))
        c_w = QWidget(objectName="Card")
        c_lay = QVBoxLayout(c_w)
        c_lay.setContentsMargins(20, 14, 20, 14)
        c_lay.setSpacing(10)
        cdesc = _label(
            "Minimum YOLO confidence for a note to be reported.\n"
            "Lower → more detections (risk of false positives).   "
            "Higher → fewer detections (may miss notes).",
            "Muted"
        )
        cdesc.setWordWrap(True)
        cdesc.setStyleSheet("font-size:11px;")
        c_lay.addWidget(cdesc)
        sr = QHBoxLayout()
        sr.setSpacing(8)
        sr.addWidget(_label("0.10", "Muted"))
        self._conf_slider = QSlider(Qt.Horizontal)
        self._conf_slider.setRange(10, 60)
        self._conf_slider.setValue(int(self._settings["conf_threshold"] * 100))
        self._conf_slider.setTickInterval(5)
        self._conf_slider.setTickPosition(QSlider.TicksBelow)
        self._conf_slider.valueChanged.connect(self._on_conf_changed)
        sr.addWidget(self._conf_slider, stretch=1)
        sr.addWidget(_label("0.60", "Muted"))
        c_lay.addLayout(sr)
        self._conf_val_lbl = _label(
            f"Current: {self._settings['conf_threshold']:.2f}", "Muted", Qt.AlignCenter
        )
        self._conf_val_lbl.setStyleSheet("font-size:12px; font-weight:600; padding:4px 0;")
        c_lay.addWidget(self._conf_val_lbl)
        reset_btn = _btn("Reset to Default (0.22)", "Secondary")
        reset_btn.clicked.connect(self._reset_conf)
        c_lay.addWidget(reset_btn)
        root.addWidget(c_w)

        # ── History ──────────────────────────────────────────────────────
        root.addWidget(_label("Recognition History", "SectionTitle"))
        h_w = QWidget(objectName="Card")
        h_lay = QHBoxLayout(h_w)
        h_lay.setContentsMargins(20, 14, 20, 14)
        h_lay.setSpacing(12)
        hlbl = _label("Permanently delete all saved recognition sessions.", "Muted")
        hlbl.setWordWrap(True)
        h_lay.addWidget(hlbl, stretch=1)
        clear_btn = _btn("Clear History", "Danger", "🗑")
        clear_btn.clicked.connect(self._clear_history)
        h_lay.addWidget(clear_btn)
        root.addWidget(h_w)

        root.addStretch()

    # ── Handlers ─────────────────────────────────────────────────────────

    def _set_theme(self, theme: str):
        self._settings["theme"] = theme
        _SS.save(self._settings)
        # Update button styles
        self._btn_dark.setObjectName ("Primary"   if theme == "dark"  else "Secondary")
        self._btn_light.setObjectName("Primary"   if theme == "light" else "Secondary")
        for btn in (self._btn_dark, self._btn_light):
            btn.style().unpolish(btn); btn.style().polish(btn)
        self.theme_changed.emit(theme)

    def _toggle_voice(self):
        new_val = not self._settings["voice_enabled"]
        self._settings["voice_enabled"] = new_val
        _SS.save(self._settings)
        self._update_voice_btn()
        self.voice_changed.emit(new_val)

    def _update_voice_btn(self):
        on = self._settings["voice_enabled"]
        self._voice_btn.setText("ON  🔊" if on else "OFF 🔇")
        self._voice_btn.setObjectName("Success" if on else "Secondary")
        self._voice_btn.style().unpolish(self._voice_btn)
        self._voice_btn.style().polish(self._voice_btn)

    def _on_conf_changed(self, int_val: int):
        val = int_val / 100.0
        self._settings["conf_threshold"] = val
        _SS.save(self._settings)
        self._conf_val_lbl.setText(f"Current: {val:.2f}")
        self.conf_changed.emit(val)

    def _reset_conf(self):
        default = 0.22
        self._conf_slider.setValue(int(default * 100))   # triggers _on_conf_changed

    def _clear_history(self):
        reply = QMessageBox.question(
            self, "Clear History",
            "Delete all recognition history?\nThis cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            try:
                import history as H
                H.clear()
                QMessageBox.information(self, "Done", "Recognition history cleared.")
            except Exception as exc:
                QMessageBox.warning(self, "Error", str(exc))


class AboutPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        from PySide6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        inner = QWidget()
        scroll.setWidget(inner)
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(32, 28, 32, 28)
        lay.setSpacing(20)

        # ── Title ─────────────────────────────────────────────────────────
        lay.addWidget(_label("About the Project", "PageTitle"))
        lay.addWidget(QFrame(objectName="FlagStripe"))

        # ── Hero card ─────────────────────────────────────────────────────
        hero = QWidget(objectName="Card")
        hero_lay = QVBoxLayout(hero)
        hero_lay.setContentsMargins(28, 24, 28, 24)
        hero_lay.setSpacing(6)

        title_lbl = QLabel("💵  Ethiopian Birr Recognition System")
        title_lbl.setStyleSheet("font-size:20px; font-weight:700;")
        hero_lay.addWidget(title_lbl)

        sub_lbl = _label(
            "An AI-powered desktop application that detects, classifies and counts "
            "Ethiopian Birr banknotes in real time — supporting both single-note "
            "and multi-note recognition from camera or uploaded images.",
            "Muted"
        )
        sub_lbl.setWordWrap(True)
        sub_lbl.setStyleSheet("font-size:13px; line-height:1.6;")
        hero_lay.addWidget(sub_lbl)
        lay.addWidget(hero)

        # ── Stats row ─────────────────────────────────────────────────────
        stats_row = QHBoxLayout()
        stats_row.setSpacing(14)

        def _stat_card(value, label):
            w = QWidget(objectName="Card")
            sl = QVBoxLayout(w)
            sl.setContentsMargins(20, 16, 20, 16)
            sl.setSpacing(4)
            vl = QLabel(value)
            vl.setObjectName("StatValue")
            vl.setAlignment(Qt.AlignCenter)
            ll = _label(label, "StatLabel", Qt.AlignCenter)
            sl.addWidget(vl)
            sl.addWidget(ll)
            return w

        stats_row.addWidget(_stat_card("87.5 %",  "Denomination Accuracy"))
        stats_row.addWidget(_stat_card("0.967",   "YOLO mAP50"))
        stats_row.addWidget(_stat_card("5",       "Denominations Supported"))
        stats_row.addWidget(_stat_card("7 / 8",   "Multi-Note Test (best)"))
        lay.addLayout(stats_row)

        # ── Technologies ──────────────────────────────────────────────────
        lay.addWidget(_label("Technologies Used", "SectionTitle"))
        tech_w = QWidget(objectName="Card")
        tech_lay = QVBoxLayout(tech_w)
        tech_lay.setContentsMargins(24, 18, 24, 18)
        tech_lay.setSpacing(0)

        techs = [
            ("🧠", "MobileNetV2 (TensorFlow / Keras)",
             "Transfer-learned 5-class banknote denomination classifier — 87.5 % test accuracy"),
            ("🔍", "YOLOv8-nano (Ultralytics)",
             "Real-time multi-note object detection — mAP50 = 0.967 on 5,081 annotated images"),
            ("🖥️", "PySide6 (Qt 6)",
             "Native desktop GUI — no browser, full dark / light theme support"),
            ("📷", "OpenCV",
             "Live webcam capture for real-time banknote recognition"),
            ("🔊", "gTTS (Google Text-to-Speech)",
             "Voice announcement of detected denominations and total amount"),
            ("🗄️", "SQLite-free JSON history",
             "Persistent recognition history saved to app_settings.json"),
        ]

        for i, (icon, name, desc) in enumerate(techs):
            row_w = QWidget()
            row_w.setObjectName("TechRow")
            row_lay = QHBoxLayout(row_w)
            row_lay.setContentsMargins(0, 10, 0, 10)
            row_lay.setSpacing(16)

            icon_lbl = QLabel(icon)
            icon_lbl.setFixedSize(36, 36)
            icon_lbl.setAlignment(Qt.AlignCenter)
            icon_lbl.setStyleSheet("font-size:20px;")
            row_lay.addWidget(icon_lbl)

            text_w = QWidget()
            text_lay = QVBoxLayout(text_w)
            text_lay.setContentsMargins(0, 0, 0, 0)
            text_lay.setSpacing(2)
            name_lbl = QLabel(name)
            name_lbl.setStyleSheet("font-weight:600; font-size:13px;")
            desc_lbl = _label(desc, "Muted")
            desc_lbl.setWordWrap(True)
            desc_lbl.setStyleSheet("font-size:11px;")
            text_lay.addWidget(name_lbl)
            text_lay.addWidget(desc_lbl)
            row_lay.addWidget(text_w, stretch=1)
            tech_lay.addWidget(row_w)

            if i < len(techs) - 1:
                sep = QFrame()
                sep.setFrameShape(QFrame.HLine)
                sep.setStyleSheet("color:#30363d; margin:0 0;")
                tech_lay.addWidget(sep)

        lay.addWidget(tech_w)

        # ── Supported denominations ───────────────────────────────────────
        lay.addWidget(_label("Supported Denominations", "SectionTitle"))
        denom_w = QWidget(objectName="Card")
        denom_lay = QHBoxLayout(denom_w)
        denom_lay.setContentsMargins(20, 16, 20, 16)
        denom_lay.setSpacing(10)

        colours = {
            "5":   "#2ecc71", "10": "#3498db", "50": "#e67e22",
            "100": "#e74c3c", "200": "#9b59b6"
        }
        for d in ["5", "10", "50", "100", "200"]:
            dw = QWidget()
            dl = QVBoxLayout(dw)
            dl.setContentsMargins(0, 0, 0, 0)
            dl.setSpacing(4)
            badge = QLabel(f"{d}")
            badge.setAlignment(Qt.AlignCenter)
            badge.setFixedHeight(40)
            badge.setStyleSheet(
                f"background:{colours[d]}; color:white; font-size:16px; "
                f"font-weight:700; border-radius:8px;"
            )
            bl = _label("Birr", "Muted", Qt.AlignCenter)
            bl.setStyleSheet("font-size:11px;")
            dl.addWidget(badge)
            dl.addWidget(bl)
            denom_lay.addWidget(dw, stretch=1)

        lay.addWidget(denom_w)

        # ── Pipeline ──────────────────────────────────────────────────────
        lay.addWidget(_label("Recognition Pipeline", "SectionTitle"))
        pipe_w = QWidget(objectName="Card")
        pipe_lay = QHBoxLayout(pipe_w)
        pipe_lay.setContentsMargins(20, 18, 20, 18)
        pipe_lay.setSpacing(0)

        steps = [
            ("📥", "Input",    "Upload image\nor camera capture"),
            ("→",  "",         ""),
            ("🔍", "Detect",   "YOLOv8-nano\nlocates each note"),
            ("→",  "",         ""),
            ("🏷️", "Classify", "MobileNetV2\nidentifies denomination"),
            ("→",  "",         ""),
            ("📊", "Count",    "Per-denomination\ncounts + total"),
            ("→",  "",         ""),
            ("🔊", "Announce", "Voice output\nof results"),
        ]
        for icon, title, desc in steps:
            if icon == "→":
                arr = QLabel("→")
                arr.setAlignment(Qt.AlignCenter)
                arr.setStyleSheet("font-size:20px; color:#8b949e; padding:0 4px;")
                pipe_lay.addWidget(arr)
            else:
                sw = QWidget()
                sl2 = QVBoxLayout(sw)
                sl2.setContentsMargins(8, 0, 8, 0)
                sl2.setSpacing(4)
                il = QLabel(icon)
                il.setAlignment(Qt.AlignCenter)
                il.setStyleSheet("font-size:22px;")
                tl = QLabel(title)
                tl.setAlignment(Qt.AlignCenter)
                tl.setStyleSheet("font-size:12px; font-weight:700;")
                dl2 = _label(desc, "Muted", Qt.AlignCenter)
                dl2.setStyleSheet("font-size:10px;")
                dl2.setWordWrap(True)
                sl2.addWidget(il)
                sl2.addWidget(tl)
                sl2.addWidget(dl2)
                pipe_lay.addWidget(sw, stretch=1)

        lay.addWidget(pipe_w)

        # ── Model performance ─────────────────────────────────────────────
        lay.addWidget(_label("Model Performance", "SectionTitle"))
        perf_w = QWidget(objectName="Card")
        perf_lay = QVBoxLayout(perf_w)
        perf_lay.setContentsMargins(20, 16, 20, 16)
        perf_lay.setSpacing(0)

        perf_data = [
            ("5 Birr",   "99.4 %", "#2ecc71"),
            ("10 Birr",  "89.7 %", "#3498db"),
            ("50 Birr",  "84.1 %", "#e67e22"),
            ("100 Birr", "68.8 %", "#e74c3c"),
            ("200 Birr", "99.3 %", "#9b59b6"),
        ]

        from PySide6.QtWidgets import QProgressBar as _PB
        for dname, acc, colour in perf_data:
            pr = QHBoxLayout()
            pr.setContentsMargins(0, 6, 0, 6)
            pr.setSpacing(12)
            nl = QLabel(dname)
            nl.setFixedWidth(80)
            nl.setStyleSheet("font-size:12px;")
            pr.addWidget(nl)
            bar = _PB()
            bar.setRange(0, 100)
            bar.setValue(int(float(acc.rstrip(" %"))))
            bar.setFixedHeight(14)
            bar.setTextVisible(False)
            bar.setStyleSheet(
                f"QProgressBar{{border:none;border-radius:7px;background:#30363d;}}"
                f"QProgressBar::chunk{{background:{colour};border-radius:7px;}}"
            )
            pr.addWidget(bar, stretch=1)
            vl2 = QLabel(acc)
            vl2.setFixedWidth(50)
            vl2.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            vl2.setStyleSheet("font-size:12px; font-weight:600;")
            pr.addWidget(vl2)
            perf_lay.addLayout(pr)

        lay.addWidget(perf_w)

        # ── Disclaimer ───────────────────────────────────────────────────
        disc = QLabel(
            "⚠️  <b>Disclaimer:</b> This system provides experimental AI-based "
            "currency screening only. It does not officially authenticate Ethiopian Birr. "
            "Results may be incorrect. If a note is suspected to be counterfeit, "
            "seek verification from an authorised financial institution.",
            objectName="Disclaimer"
        )
        disc.setWordWrap(True)
        disc.setTextFormat(Qt.RichText)
        lay.addWidget(disc)
        lay.addStretch()


# ═══════════════════════════════════════════════════════════════════════════
# Main Window
# ═══════════════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):

    NAV_ITEMS = [
        ("🏠", "Dashboard",              0),
        ("🔍", "Recognize Banknotes",     1),
        ("📷", "Live Camera",             1),   # same page, opens camera
        ("📋", "Recognition History",     2),
        ("⚙️", "Settings",               3),
        ("ℹ️", "About the Project",       4),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ethiopian Birr Recognition System")
        self.setMinimumSize(1050, 680)
        self._models_ready = [False]   # mutable ref shared with pages
        self._build_ui()
        self._load_models_async()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main = QHBoxLayout(central)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)

        # ── Sidebar ───────────────────────────────────────────────────────
        sidebar = QWidget(objectName="Sidebar")
        sb_lay  = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(0, 0, 0, 0)
        sb_lay.setSpacing(0)

        # Brand block
        brand_w = QWidget()
        brand_w.setStyleSheet(f"background:{C['sidebar']}; padding:20px 16px 12px;")
        brand_lay = QVBoxLayout(brand_w)
        brand_lay.setContentsMargins(16, 20, 16, 12)
        brand_lay.setSpacing(2)
        brand_title = QLabel("💵 Birr Recognition")
        brand_title.setStyleSheet(f"font-size:15px; font-weight:700; color:{C['yellow']};")
        brand_sub = QLabel("AI Banking Assistant")
        brand_sub.setStyleSheet(f"font-size:11px; color:{C['muted']};")
        brand_lay.addWidget(brand_title)
        brand_lay.addWidget(brand_sub)
        sb_lay.addWidget(brand_w)

        # Flag stripe on sidebar
        sb_lay.addWidget(QFrame(objectName="FlagStripe"))

        sb_lay.addSpacing(8)

        # Nav buttons
        self._nav_btns = []
        for icon, label, page_idx in self.NAV_ITEMS:
            btn = QPushButton(f"  {icon}  {label}")
            btn.setObjectName("NavBtn")
            btn.setProperty("active", "false")
            btn.setProperty("page_idx", page_idx)
            btn.clicked.connect(lambda _, pi=page_idx, b=btn: self._navigate(pi, b))
            sb_lay.addWidget(btn)
            self._nav_btns.append(btn)

        sb_lay.addStretch()

        # Status indicator at bottom
        self._sidebar_status = QLabel("⟳  Loading models…")
        self._sidebar_status.setStyleSheet(
            f"color:{C['muted']}; font-size:11px; padding:12px 16px;"
        )
        self._sidebar_status.setWordWrap(True)
        sb_lay.addWidget(self._sidebar_status)
        main.addWidget(sidebar)

        # ── Content (stacked) ─────────────────────────────────────────────
        content = QWidget(objectName="Content")
        c_lay   = QVBoxLayout(content)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(0)

        self._stack = QStackedWidget()
        self._dash_page  = DashboardPage()
        self._recog_page = RecognitionPage(self._models_ready)
        self._recog_page.result_saved.connect(self._dash_page.refresh_stats)
        self._hist_page  = HistoryPage()
        self._set_page   = SettingsPage()

        # Wire dashboard quick-action buttons to navigate
        self._dash_page._btn_go_upload.clicked.connect(
            lambda: self._navigate(1, self._nav_btns[1]))
        self._dash_page._btn_go_camera.clicked.connect(
            lambda: self._navigate(1, self._nav_btns[2]))
        self._dash_page._btn_go_history.clicked.connect(
            lambda: self._navigate(2, self._nav_btns[3]))
        self._about_page = AboutPage()

        self._stack.addWidget(self._dash_page)    # 0
        self._stack.addWidget(self._recog_page)   # 1
        self._stack.addWidget(self._hist_page)    # 2
        self._stack.addWidget(self._set_page)     # 3
        self._stack.addWidget(self._about_page)   # 4

        # ── Wire settings signals ────────────────────────────────────────
        self._set_page.theme_changed.connect(self._on_theme_changed)
        self._set_page.voice_changed.connect(self._on_voice_changed)
        self._set_page.conf_changed.connect(self._on_conf_changed)

        # Apply saved settings on launch
        self._apply_saved_settings()

        c_lay.addWidget(self._stack, stretch=1)
        main.addWidget(content, stretch=1)

        # Activate Dashboard by default
        self._navigate(0, self._nav_btns[0])

    # ── Navigation ─────────────────────────────────────────────────────────

    def _navigate(self, page_idx, clicked_btn):
        # Update nav button states
        for b in self._nav_btns:
            b.setProperty("active", "true" if b is clicked_btn else "false")
            b.style().unpolish(b)
            b.style().polish(b)

        self._stack.setCurrentIndex(page_idx)

        # Side effects per page
        if page_idx == 0:
            self._dash_page.refresh_stats()
        elif page_idx == 2:
            self._hist_page.refresh()
        elif page_idx == 1 and clicked_btn.text().strip().startswith("📷"):
            # "Live Camera" nav item — go to RecognitionPage and start camera
            # Only start if camera isn't already running
            if not (self._recog_page._camera_worker and
                    self._recog_page._camera_worker.isRunning()):
                QTimer.singleShot(200, self._recog_page._on_camera_toggle)

    # ── Model loading ───────────────────────────────────────────────────────

    def _load_models_async(self):
        self._loader = ModelLoadWorker(self)
        self._loader.finished.connect(self._on_models_loaded)
        self._loader.start()

    def _on_models_loaded(self, error):
        if error:
            first_line = error.splitlines()[0]
            self._sidebar_status.setText(f"⚠  {first_line}")
            self._sidebar_status.setStyleSheet(
                f"color:{C['warning']}; font-size:11px; padding:12px 16px;"
            )
        else:
            self._models_ready[0] = True
            self._sidebar_status.setText("✅  Models ready")
            self._sidebar_status.setStyleSheet(
                f"color:{C['success']}; font-size:11px; padding:12px 16px;"
            )

    # ── Settings handlers ────────────────────────────────────────────────

    def _apply_saved_settings(self):
        """Apply all stored settings to the app on first launch."""
        s = _SS.load()
        self._on_theme_changed(s["theme"])
        self._on_voice_changed(s["voice_enabled"])
        self._on_conf_changed(s["conf_threshold"])

    def _on_theme_changed(self, theme: str):
        """Switch the application stylesheet between dark and light."""
        if theme == "light":
            QApplication.instance().setStyleSheet(STYLE_LIGHT)
        else:
            QApplication.instance().setStyleSheet(STYLE)

    def _on_voice_changed(self, enabled: bool):
        """Gate voice announcement on the RecognitionPage."""
        self._recog_page._voice_enabled = enabled

    def _on_conf_changed(self, value: float):
        """Update the YOLO detection threshold in multi_detect at runtime."""
        try:
            import multi_detect as _md
            _md.CONF_THRESHOLD = value
        except Exception:
            pass

    def closeEvent(self, event):
        self._recog_page.closeEvent(event)
        event.accept()


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Ethiopian Birr Recognition")
    app.setApplicationDisplayName("Ethiopian Birr Recognition System")
    # Apply saved theme on startup
    saved_theme = _SS.get("theme")
    app.setStyleSheet(STYLE_LIGHT if saved_theme == "light" else STYLE)

    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
