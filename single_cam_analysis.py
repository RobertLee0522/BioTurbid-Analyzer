import sys
import os
import csv
import collections
import numpy as np
import cv2
import time
import psutil
import logging
from datetime import datetime
import json
from typing import Optional
import NTUstandard

logging.basicConfig(level=logging.DEBUG,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    filename='camera_debug.log',
                    filemode='w',
                    encoding='utf-8')
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QGroupBox, QSpinBox, QMessageBox,
    QGridLayout, QFrame, QComboBox, QLineEdit, QButtonGroup, QRadioButton,
    QCheckBox, QTabWidget, QSizePolicy, QScrollArea, QTableWidget,
    QTableWidgetItem, QHeaderView
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer, QRect, QPoint
from PyQt5.QtGui import QImage, QPixmap, QFont, QPainter, QPen, QColor, QBrush

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

try:
    import scipy
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

# ─────────────────────  CameraThread  ──────────────────────────

class CameraThread(QThread):
    frame_ready = pyqtSignal(np.ndarray, dict)

    def __init__(self, cam_obj, parent=None):
        super().__init__(parent)
        self.cam = cam_obj
        self.running = True
        self.target_fps = 30

        self.roi_x = 0; self.roi_y = 0
        self.roi_w = 9999; self.roi_h = 9999
        self.apply_roi_flag = False

        self.excl_x = 0; self.excl_y = 0
        self.excl_w = 0; self.excl_h = 0
        self.apply_excl_flag = False

        self.output_w = None
        self.output_h = None

    def set_output_size(self, w, h):
        self.output_w = w
        self.output_h = h

    def set_roi(self, x, y, w, h, apply_flag):
        self.roi_x = x; self.roi_y = y
        self.roi_w = w; self.roi_h = h
        self.apply_roi_flag = apply_flag

    def set_excl(self, x, y, w, h, apply_flag):
        self.excl_x = x; self.excl_y = y
        self.excl_w = w; self.excl_h = h
        self.apply_excl_flag = apply_flag

    def set_fps(self, fps: int):
        self.target_fps = fps

    def run(self):
        logging.info("開始取像迴圈 (CameraThread)")
        fail_count = 0

        while self.running:
            t0 = time.time()

            ret, frame_bgr = self.cam.read()
            if not ret or frame_bgr is None:
                fail_count += 1
                if fail_count % 30 == 1:
                    logging.error(f"讀取影像失敗 (累積 {fail_count} 次)")
                time.sleep(0.03)
                continue

            fail_count = 0
            h_orig, w_orig = frame_bgr.shape[:2]

            if self.apply_roi_flag:
                x1 = max(0, min(self.roi_x, w_orig - 1))
                y1 = max(0, min(self.roi_y, h_orig - 1))
                x2 = max(0, min(x1 + self.roi_w, w_orig))
                y2 = max(0, min(y1 + self.roi_h, h_orig))
                proc_bgr = frame_bgr[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else frame_bgr
            else:
                proc_bgr = frame_bgr

            if self.apply_excl_flag and self.excl_w > 0 and self.excl_h > 0:
                ph, pw = proc_bgr.shape[:2]
                mask = np.ones((ph, pw), dtype=bool)
                ex1 = max(0, self.excl_x)
                ey1 = max(0, self.excl_y)
                ex2 = min(pw, self.excl_x + self.excl_w)
                ey2 = min(ph, self.excl_y + self.excl_h)
                mask[ey1:ey2, ex1:ex2] = False

                pixels = proc_bgr[mask]
                if len(pixels) == 0:
                    pixels = proc_bgr.reshape(-1, 3)

                b_mean = float(np.mean(pixels[:, 0]))
                g_mean = float(np.mean(pixels[:, 1]))
                r_mean = float(np.mean(pixels[:, 2]))

                frame_hls = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2HLS)
                hls_pixels = frame_hls[mask]
                h_mean = float(np.mean(hls_pixels[:, 0])) * 2.0
                l_raw  = float(np.mean(hls_pixels[:, 1]))
                l_mean = (l_raw / 255.0) * 100.0
                s_mean = (float(np.mean(hls_pixels[:, 2])) / 255.0) * 100.0
            else:
                b_mean = float(np.mean(proc_bgr[:, :, 0]))
                g_mean = float(np.mean(proc_bgr[:, :, 1]))
                r_mean = float(np.mean(proc_bgr[:, :, 2]))

                frame_hls = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2HLS)
                h_mean = float(np.mean(frame_hls[:, :, 0])) * 2.0
                l_raw  = float(np.mean(frame_hls[:, :, 1]))
                l_mean = (l_raw / 255.0) * 100.0
                s_mean = (float(np.mean(frame_hls[:, :, 2])) / 255.0) * 100.0

            h_disp, w_disp = proc_bgr.shape[:2]
            exp_val = self.cam.get(cv2.CAP_PROP_EXPOSURE)
            wb_val  = self.cam.get(cv2.CAP_PROP_WB_TEMPERATURE)

            out_frame = proc_bgr
            if self.output_w and self.output_h:
                out_frame = cv2.resize(proc_bgr, (self.output_w, self.output_h),
                                       interpolation=cv2.INTER_AREA)
                h_disp, w_disp = self.output_h, self.output_w

            stats = {
                "R": r_mean, "G": g_mean, "B": b_mean,
                "H": h_mean, "S": s_mean, "L": l_mean,
                "Intensity": l_raw,
                "Exposure": exp_val,
                "WB": wb_val,
                "Resolution": f"{w_disp} x {h_disp}"
            }

            self.frame_ready.emit(out_frame, stats)

            elapsed = time.time() - t0
            time.sleep(max(1.0 / max(1, self.target_fps) - elapsed, 0.001))

    def stop(self):
        self.running = False
        self.wait()


# ─────────────────────  ROIDrawLabel  ──────────────────────────

class ROIDrawLabel(QLabel):
    roi_selected = pyqtSignal(int, int, int, int, str)

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.drawing = False
        self.mode = "include"
        self.start_pt = QPoint()
        self.end_pt   = QPoint()
        self.image_width  = 0
        self.image_height = 0
        self.pixmap_size   = QSize(0, 0)
        self.pixmap_offset = QPoint(0, 0)
        self.active_include_rect = None
        self.active_exclude_rect = None
        self.orig_exclude_rect = None
        self.setMouseTracking(True)

    def set_mode(self, mode: str):
        self.mode = mode

    def setPixmapContext(self, pixmap, img_w, img_h):
        self.setPixmap(pixmap)
        self.image_width  = img_w
        self.image_height = img_h
        self._update_geometry()

    def _update_geometry(self):
        if not self.pixmap():
            return
        self.pixmap_size = self.pixmap().size()
        x_off = (self.width()  - self.pixmap_size.width())  // 2
        y_off = (self.height() - self.pixmap_size.height()) // 2
        self.pixmap_offset = QPoint(max(0, x_off), max(0, y_off))

        if getattr(self, 'orig_exclude_rect', None) is not None:
            ox, oy, ow, oh = self.orig_exclude_rect
            if self.image_width > 0 and self.image_height > 0:
                sx = self.pixmap_size.width() / self.image_width
                sy = self.pixmap_size.height() / self.image_height
                self.active_exclude_rect = QRect(
                    self.pixmap_offset.x() + int(ox * sx),
                    self.pixmap_offset.y() + int(oy * sy),
                    int(ow * sx), int(oh * sy)
                )

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._update_geometry()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing  = True
            self.start_pt = event.pos()
            self.end_pt   = event.pos()

    def mouseMoveEvent(self, event):
        if self.drawing:
            self.end_pt = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.drawing:
            self.drawing  = False
            self.end_pt   = event.pos()
            self.update()
            self._map_and_emit()

    def _map_and_emit(self):
        if self.image_width == 0 or self.pixmap_size.width() == 0:
            return

        rect = QRect(self.start_pt, self.end_pt).normalized()
        x1 = max(0, min(rect.left()   - self.pixmap_offset.x(), self.pixmap_size.width()))
        y1 = max(0, min(rect.top()    - self.pixmap_offset.y(), self.pixmap_size.height()))
        x2 = max(0, min(rect.right()  - self.pixmap_offset.x(), self.pixmap_size.width()))
        y2 = max(0, min(rect.bottom() - self.pixmap_offset.y(), self.pixmap_size.height()))

        if x2 - x1 < 10 or y2 - y1 < 10:
            return

        scale_x = self.image_width  / self.pixmap_size.width()
        scale_y = self.image_height / self.pixmap_size.height()

        orig_x = int(x1 * scale_x)
        orig_y = int(y1 * scale_y)
        orig_w = int((x2 - x1) * scale_x)
        orig_h = int((y2 - y1) * scale_y)

        label_rect = QRect(
            self.pixmap_offset.x() + x1,
            self.pixmap_offset.y() + y1,
            x2 - x1, y2 - y1
        )
        if self.mode == "include":
            self.active_include_rect = label_rect
        else:
            self.active_exclude_rect = label_rect
            self.orig_exclude_rect = (orig_x, orig_y, orig_w, orig_h)

        self.roi_selected.emit(orig_x, orig_y, orig_w, orig_h, self.mode)

    def clear_include_rect(self):
        self.active_include_rect = None
        self.update()

    def clear_exclude_rect(self):
        self.active_exclude_rect = None
        self.orig_exclude_rect = None
        self.update()

    def set_exclude_rect_orig(self, x, y, w, h):
        self.orig_exclude_rect = (x, y, w, h)
        self._update_geometry()
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)

        if self.active_include_rect:
            pen = QPen(QColor(0, 220, 0), 2, Qt.SolidLine)
            painter.setPen(pen)
            painter.setBrush(QBrush(QColor(0, 220, 0, 25)))
            painter.drawRect(self.active_include_rect)

        if self.active_exclude_rect:
            pen = QPen(QColor(255, 60, 60), 2, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(QBrush(QColor(255, 0, 0, 40)))
            painter.drawRect(self.active_exclude_rect)

        if self.drawing:
            color = QColor(0, 220, 0) if self.mode == "include" else QColor(255, 60, 60)
            style  = Qt.SolidLine    if self.mode == "include" else Qt.DashLine
            pen = QPen(color, 2, style)
            painter.setPen(pen)
            painter.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 30)))
            painter.drawRect(QRect(self.start_pt, self.end_pt).normalized())


# ─────────────────────  ChartPage  ─────────────────────────────

class ChartPage(QWidget):
    """即時折線圖頁面，同時顯示 Intensity / H / S / L 四條線。"""

    SERIES = {
        "Intensity": {"color": "#EF9F27", "ls": "-",  "stat_key": "Intensity"},
        "H (°)":     {"color": "#1D9E75", "ls": "--", "stat_key": "H"},
        "S (%)":     {"color": "#378ADD", "ls": ":",  "stat_key": "S"},
        "L (%)":     {"color": "#D85A30", "ls": "-.", "stat_key": "L"},
    }
    MAX_BUFFER = 2000  # 增加緩衝區
    def __init__(self, parent=None):
        super().__init__(parent)
        self._buf_size = 300   # 預設顯示更多點，讓圖表感覺沒那麼快
        self._paused   = False

        self._data = {k: collections.deque(maxlen=self.MAX_BUFFER)
                      for k in self.SERIES}

        self._setup_ui()
        self._init_chart()

    # ── UI 建立 ─────────────────────────────────────────────────

    def _setup_ui(self):
        self.setStyleSheet("background-color: #121212; color: #E0E0E0;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # 工具列
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("顯示最近:"))
        self.spin_buf = QSpinBox()
        self.spin_buf.setRange(20, self.MAX_BUFFER)
        self.spin_buf.setValue(self._buf_size)
        self.spin_buf.setSingleStep(20)
        self.spin_buf.setSuffix(" 幀")
        self.spin_buf.setFixedWidth(100)
        self.spin_buf.setStyleSheet(
            "QSpinBox { background:#1E1E1E; color:#E0E0E0; border:1px solid #444; padding:3px; }"
        )
        self.spin_buf.valueChanged.connect(lambda v: setattr(self, '_buf_size', v))
        ctrl.addWidget(self.spin_buf)
        ctrl.addStretch()

        btn_style = (
            "QPushButton { background:#1E1E1E; color:#E0E0E0; border:1px solid #444;"
            " border-radius:4px; padding:5px 14px; }"
            "QPushButton:hover { background:#2A2A2A; }"
            "QPushButton:pressed { background:#333; }"
        )

        self.btn_pause = QPushButton("⏸  暫停")
        self.btn_pause.setFixedWidth(100)
        self.btn_pause.setStyleSheet(btn_style)
        self.btn_pause.clicked.connect(self._toggle_pause)
        ctrl.addWidget(self.btn_pause)

        self.btn_clear = QPushButton("清空")
        self.btn_clear.setFixedWidth(70)
        self.btn_clear.setStyleSheet(btn_style)
        self.btn_clear.clicked.connect(self._clear_data)
        ctrl.addWidget(self.btn_clear)

        layout.addLayout(ctrl)

        # 數值卡片列
        card_row = QHBoxLayout()
        card_row.setSpacing(8)
        self._val_labels = {}
        for name, cfg in self.SERIES.items():
            color = cfg["color"]
            card = QFrame()
            card.setStyleSheet(
                f"QFrame {{ background:#1C1C1C; border:0.5px solid #333;"
                f" border-top: 3px solid {color}; border-radius:6px; }}"
            )
            cly = QVBoxLayout(card)
            cly.setContentsMargins(10, 8, 10, 8)
            cly.setSpacing(3)
            name_lbl = QLabel(name)
            name_lbl.setStyleSheet("color:#888; font-size:11px; border:none;")
            val_lbl = QLabel("--")
            val_lbl.setStyleSheet(
                f"color:{color}; font-size:22px; font-weight:bold; border:none;"
            )
            cly.addWidget(name_lbl)
            cly.addWidget(val_lbl)
            self._val_labels[name] = val_lbl
            card_row.addWidget(card)

        layout.addLayout(card_row)

        # matplotlib canvas
        self.figure = Figure(facecolor="#121212", tight_layout={"pad": 1.2})
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("background:#121212;")
        layout.addWidget(self.canvas, 1)

    def _init_chart(self):
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        ax = self.ax

        ax.set_facecolor("#1A1A1A")
        ax.tick_params(colors="#777", labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor("#2E2E2E")
        ax.set_xlabel("幀", color="#666", fontsize=9)
        ax.set_ylabel("數值", color="#666", fontsize=9)
        ax.grid(axis="y", color="#252525", linewidth=0.6, linestyle="--")
        ax.grid(axis="x", color="#1E1E1E", linewidth=0.4)

        self._lines = {}
        dummy = [0]
        for name, cfg in self.SERIES.items():
            line, = ax.plot(
                dummy, dummy,
                lw=1.5,
                color=cfg["color"],
                linestyle=cfg["ls"],
                marker='o',         # 增加點狀標記
                markersize=4,
                label=name,
                alpha=0.8
            )
            self._lines[name] = line

        legend = ax.legend(
            loc="upper left",
            facecolor="#1C1C1C",
            edgecolor="#3A3A3A",
            labelcolor="white",
            fontsize=9,
            framealpha=0.85
        )

        self.canvas.draw()

    # ── 控制方法 ─────────────────────────────────────────────────

    def _toggle_pause(self):
        self._paused = not self._paused
        if self._paused:
            self.btn_pause.setText("▶  繼續")
            self.btn_pause.setStyleSheet(
                "QPushButton { background:#1B3A1B; color:#66BB6A; border:1px solid #2E7D32;"
                " border-radius:4px; padding:5px 14px; }"
            )
        else:
            self.btn_pause.setText("⏸  暫停")
            self.btn_pause.setStyleSheet(
                "QPushButton { background:#1E1E1E; color:#E0E0E0; border:1px solid #444;"
                " border-radius:4px; padding:5px 14px; }"
                "QPushButton:hover { background:#2A2A2A; }"
            )

    def _clear_data(self):
        for dq in self._data.values():
            dq.clear()
        for lbl in self._val_labels.values():
            lbl.setText("--")
        self._redraw()

    # ── 資料推入（由主視窗呼叫） ─────────────────────────────────

    def push_stats(self, stats: dict):
        if self._paused:
            return
        for name, cfg in self.SERIES.items():
            val = stats.get(cfg["stat_key"], 0.0)
            self._data[name].append(float(val) if val is not None else 0.0)
        self._redraw()

    # ── 重繪 ─────────────────────────────────────────────────────

    def _redraw(self):
        n   = self._buf_size
        ax  = self.ax
        y_all = []

        for name, line in self._lines.items():
            buf    = list(self._data[name])
            recent = buf[-n:] if len(buf) > n else buf
            if not recent:
                line.set_data([], [])
                continue
            xs = list(range(len(recent)))
            line.set_data(xs, recent)
            y_all.extend(recent)

            # 更新數值卡片
            v   = recent[-1]
            key = self.SERIES[name]["stat_key"]
            if key == "H":
                txt = f"{v:.1f}°"
            elif key in ("S", "L"):
                txt = f"{v:.1f}%"
            else:
                txt = f"{v:.1f}"
            self._val_labels[name].setText(txt)

        # Y 軸自動範圍
        if y_all:
            ymin = min(y_all)
            ymax = max(y_all)
            pad  = max((ymax - ymin) * 0.12, 2.0)
            ax.set_ylim(ymin - pad, ymax + pad)

        # X 軸範圍
        total = max(len(list(self._data["Intensity"])), 1)
        ax.set_xlim(0, max(min(n, total) - 1, 1))

        self.canvas.draw_idle()


# ─────────────────────  NTUCurvePage  ─────────────────────────

class NTUCurvePage(QWidget):
    """
    NTU 標準曲線比對頁面
    - 上半部：7 個指標的標準曲線 + 容差帶，當前量測落點以紅點顯示
    - 下半部：各指標 PASS/FAIL 卡片
    呼叫 update_measurement(ntu, stats) 即可即時更新落點與卡片
    """

    METRICS = ["Intensity", "Luminance", "R", "G", "B", "H", "S"]
    NTU_VALS = [0, 20, 50, 100, 200]

    # 每個指標對應 stats dict 的 key
    STAT_KEY = {
        "Intensity": "Intensity",
        "Luminance": "L",
        "R": "R", "G": "G", "B": "B",
        "H": "H", "S": "S",
    }

    METRIC_COLORS = {
        "Intensity": "#EF9F27",
        "Luminance": "#D85A30",
        "R":         "#E24B4A",
        "G":         "#1D9E75",
        "B":         "#378ADD",
        "H":         "#A855F7",
        "S":         "#EC4899",
    }

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._current_metric = "Intensity"
        self._current_ntu    = None   # None = 未啟用
        self._current_stats  = {}
        self._tol_pct        = 10.0
        self._setup_ui()
        self._redraw_chart()

    # ── UI 建立 ─────────────────────────────────────────────────

    def _setup_ui(self):
        self.setStyleSheet("background-color: #121212; color: #E0E0E0;")
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # ── 工具列：指標切換 + 容差設定 ─────────────────────────
        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)

        self._metric_btns: Dict[str, QPushButton] = {}
        for m in self.METRICS:
            btn = QPushButton(m)
            btn.setCheckable(True)
            btn.setChecked(m == self._current_metric)
            btn.setFixedHeight(30)
            color = self.METRIC_COLORS[m]
            btn.setStyleSheet(
                f"QPushButton {{ background:#1E1E1E; color:#AAA; border:1px solid #444;"
                f" border-radius:4px; padding:0 10px; font-size:13px; }}"
                f"QPushButton:checked {{ background:{color}22; color:{color};"
                f" border:1.5px solid {color}; font-weight:bold; }}"
                f"QPushButton:hover {{ background:#2A2A2A; }}"
            )
            btn.clicked.connect(lambda _, mm=m: self._on_metric_click(mm))
            top_bar.addWidget(btn)
            self._metric_btns[m] = btn

        top_bar.addStretch()
        top_bar.addWidget(QLabel("容差 (%):"))
        self.spin_tol = QSpinBox()
        self.spin_tol.setRange(1, 50)
        self.spin_tol.setValue(10)
        self.spin_tol.setFixedWidth(70)
        self.spin_tol.setStyleSheet(
            "QSpinBox { background:#1E1E1E; color:#E0E0E0; border:1px solid #444; padding:3px; }"
        )
        self.spin_tol.valueChanged.connect(self._on_tol_changed)
        top_bar.addWidget(self.spin_tol)
        root.addLayout(top_bar)

        # ── 圖表區 ───────────────────────────────────────────────
        self.figure = Figure(facecolor="#121212", tight_layout={"pad": 1.5})
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("background:#121212;")
        self.canvas.setMinimumHeight(280)
        root.addWidget(self.canvas, 3)

        # ── PASS/FAIL 卡片列 ─────────────────────────────────────
        cards_container = QWidget()
        cards_container.setStyleSheet("background:#121212;")
        self._cards_layout = QHBoxLayout(cards_container)
        self._cards_layout.setSpacing(6)
        self._cards_layout.setContentsMargins(0, 0, 0, 0)
        self._result_cards: Dict[str, Dict] = {}

        for m in self.METRICS:
            card = QFrame()
            card.setStyleSheet(
                "QFrame { background:#1C1C1C; border:0.5px solid #333;"
                " border-radius:6px; }"
            )
            card_lay = QVBoxLayout(card)
            card_lay.setContentsMargins(8, 6, 8, 6)
            card_lay.setSpacing(2)

            name_lbl = QLabel(m)
            name_lbl.setAlignment(Qt.AlignCenter)
            name_lbl.setStyleSheet("color:#888; font-size:11px; border:none;")

            status_lbl = QLabel("--")
            status_lbl.setAlignment(Qt.AlignCenter)
            status_lbl.setStyleSheet("color:#555; font-size:15px; font-weight:bold; border:none;")

            dev_lbl = QLabel("")
            dev_lbl.setAlignment(Qt.AlignCenter)
            dev_lbl.setStyleSheet("color:#555; font-size:10px; border:none;")

            val_lbl = QLabel("")
            val_lbl.setAlignment(Qt.AlignCenter)
            val_lbl.setStyleSheet("color:#666; font-size:10px; border:none;")

            card_lay.addWidget(name_lbl)
            card_lay.addWidget(status_lbl)
            card_lay.addWidget(dev_lbl)
            card_lay.addWidget(val_lbl)

            self._cards_layout.addWidget(card)
            self._result_cards[m] = {
                "frame":  card,
                "status": status_lbl,
                "dev":    dev_lbl,
                "val":    val_lbl,
            }

        root.addWidget(cards_container, 0)

        # ── 整體結果列 ───────────────────────────────────────────
        overall_bar = QHBoxLayout()
        self.lbl_overall = QLabel("等待比對中…")
        self.lbl_overall.setAlignment(Qt.AlignCenter)
        self.lbl_overall.setStyleSheet(
            "font-size:15px; font-weight:bold; color:#666;"
            " padding:6px; border:1px solid #333; border-radius:6px;"
        )
        overall_bar.addWidget(self.lbl_overall)
        root.addLayout(overall_bar)

    # ── 事件處理 ─────────────────────────────────────────────────

    def _on_metric_click(self, metric: str):
        self._current_metric = metric
        for m, btn in self._metric_btns.items():
            btn.setChecked(m == metric)
        self._redraw_chart()

    def _on_tol_changed(self, val: int):
        self._tol_pct = float(val)
        self._redraw_chart()
        if self._current_ntu is not None and self._current_stats:
            self._update_cards()

    # ── 外部呼叫：主程式每幀推送 ────────────────────────────────

    def update_measurement(self, ntu: Optional[int], stats: dict):
        """主程式呼叫：ntu=None 表示未選定，仍能用插值顯示落點"""
        self._current_ntu   = ntu
        self._current_stats = stats
        self._update_dot()
        self._update_cards()

    def push_stats(self, stats: dict):
        """相容別名：不需指定 NTU 也能更新落點"""
        self.update_measurement(self._current_ntu, stats)

    # ── 建立靜態圖（切換指標/容差時呼叫）────────────────────────

    def _redraw_chart(self):
        m        = self._current_metric
        tol      = self._tol_pct
        db       = NTUstandard.STANDARD_DB
        ntu_x    = self.NTU_VALS
        std_vals = [db[n][m] for n in ntu_x]
        upper    = [v * (1 + tol / 100) for v in std_vals]
        lower    = [v * (1 - tol / 100) for v in std_vals]
        color    = self.METRIC_COLORS[m]

        # 插值平滑
        x_fine = np.linspace(ntu_x[0], ntu_x[-1], 400)
        if _HAS_SCIPY:
            from scipy.interpolate import CubicSpline
            cs     = CubicSpline(ntu_x, std_vals)
            y_fine = cs(x_fine)
            y_up   = CubicSpline(ntu_x, upper)(x_fine)
            y_lo   = CubicSpline(ntu_x, lower)(x_fine)
        else:
            y_fine = np.interp(x_fine, ntu_x, std_vals)
            y_up   = np.interp(x_fine, ntu_x, upper)
            y_lo   = np.interp(x_fine, ntu_x, lower)

        self._x_fine  = x_fine
        self._y_fine  = y_fine
        self._ntu_arr = np.array(ntu_x, dtype=float)

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        self.ax = ax
        ax.set_facecolor("#1A1A1A")
        ax.tick_params(colors="#666", labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor("#2E2E2E")
        ax.set_xlabel("NTU", color="#666", fontsize=9)
        ax.set_ylabel(m, color="#666", fontsize=9)
        ax.set_title(f"{m}  vs  NTU 標準曲線", color="#CCC", fontsize=11, pad=8)
        ax.grid(axis="y", color="#252525", linewidth=0.6, linestyle="--")
        ax.grid(axis="x", color="#252525", linewidth=0.4, linestyle="--")

        # 容差帶
        ax.fill_between(x_fine, y_lo, y_up, color=color, alpha=0.13, linewidth=0)
        ax.plot(x_fine, y_up, color=color, alpha=0.35, linewidth=1, linestyle="--")
        ax.plot(x_fine, y_lo, color=color, alpha=0.35, linewidth=1, linestyle="--")

        # 標準曲線 + 校準點
        ax.plot(x_fine, y_fine, color=color, linewidth=2.2, label=f"{m} 標準曲線")
        ax.scatter(ntu_x, std_vals, color=color, s=55, zorder=5,
                   edgecolors="white", linewidths=1.0)
        for nx, ny in zip(ntu_x, std_vals):
            ax.axvline(nx, color="#333", lw=0.8, ls=":")
            ax.annotate(f"{int(nx)}", xy=(nx, ny),
                        xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8, color="#888")

        # 可動落點元素（初始隱藏在畫面外）
        self._dot, = ax.plot([], [], 'o', color="#FFFFFF", ms=11, zorder=8,
                              markeredgecolor=color, markeredgewidth=2.5,
                              label="量測值")
        self._vline = ax.axvline(x=-9999, color="#FFFFFF", lw=1.0,
                                  ls="--", alpha=0.4, zorder=7)
        self._hline = ax.axhline(y=-9999, color="#FFFFFF", lw=1.0,
                                  ls="--", alpha=0.4, zorder=7)
        self._ann   = ax.text(-9999, -9999, "", color="#FFF", fontsize=9,
                               ha="left", va="bottom",
                               bbox=dict(boxstyle="round,pad=0.3",
                                         facecolor="#1E1E1E", edgecolor=color,
                                         alpha=0.88),
                               zorder=9)

        pad_x   = ntu_x[-1] * 0.08
        y_range = max(y_up) - min(y_lo)
        ax.set_xlim(-pad_x, ntu_x[-1] + pad_x)
        ax.set_ylim(min(y_lo) - y_range * 0.12, max(y_up) + y_range * 0.12)

        ax.legend(loc="upper left", facecolor="#1C1C1C", edgecolor="#3A3A3A",
                  labelcolor="white", fontsize=9, framealpha=0.85)
        self.canvas.draw()

        if self._current_stats:
            self._update_dot()

    # ── 輕量更新落點（每幀呼叫）─────────────────────────────────

    def _update_dot(self):
        if not self._current_stats or not hasattr(self, '_x_fine'):
            return
        m        = self._current_metric
        stat_key = self.STAT_KEY[m]
        meas     = self._current_stats.get(stat_key)
        if meas is None:
            return
        meas     = float(meas)
        tol      = self._tol_pct
        x_fine   = self._x_fine
        y_fine   = self._y_fine

        # 插值反推估計 NTU
        best_idx = int(np.argmin(np.abs(y_fine - meas)))
        est_ntu  = float(x_fine[best_idx])
        est_std  = float(y_fine[best_idx])

        if self._current_ntu is not None:
            ref_std  = float(NTUstandard.STANDARD_DB[self._current_ntu][m])
            plot_x   = float(self._current_ntu)
            ntu_lbl  = f"NTU {self._current_ntu}"
        else:
            ref_std  = est_std
            plot_x   = est_ntu
            ntu_lbl  = f"NTU ≈ {est_ntu:.1f}"

        margin   = abs(ref_std) * tol / 100
        in_band  = (ref_std - margin) <= meas <= (ref_std + margin)
        diff_pct = (meas - ref_std) / max(abs(ref_std), 1e-6) * 100

        if abs(diff_pct) < 3:   arrow = "≈ 與標準吻合"
        elif diff_pct > 0:      arrow = "↑ 偏高"
        else:                   arrow = "↓ 偏低"

        dot_c   = "#00DC00" if in_band else "#E24B4A"
        ann_txt = (
            f"量測值: {meas:.2f}\n"
            f"{ntu_lbl}\n"
            f"標準值: {ref_std:.2f}  ({diff_pct:+.1f}%)\n"
            f"{arrow}"
        )

        self._dot.set_data([plot_x], [meas])
        self._dot.set_markeredgecolor(dot_c)
        self._vline.set_xdata([plot_x])
        self._hline.set_ydata([meas])
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        self._ann.set_position((
            plot_x + (xlim[1] - xlim[0]) * 0.02,
            meas   + (ylim[1] - ylim[0]) * 0.03
        ))
        self._ann.set_text(ann_txt)
        self._ann.get_bbox_patch().set_edgecolor(dot_c)
        self.canvas.draw_idle()

        self.lbl_overall.setText(
            f"{'✅' if in_band else '⚠️'}  {ntu_lbl}  ｜  {meas:.2f}  ｜  {arrow}"
        )
        self.lbl_overall.setStyleSheet(
            f"font-size:14px; font-weight:bold; color:{dot_c};"
            f" padding:6px; border:1.5px solid {dot_c}; border-radius:6px;"
        )

    # ── 更新 PASS/FAIL 卡片 ──────────────────────────────────────

    def _update_cards(self):
        if not self._current_stats or not hasattr(self, '_x_fine'):
            return

        db  = NTUstandard.STANDARD_DB
        tol = self._tol_pct

        # 決定比對用的 NTU：若已選定則用選定值，否則插值找最近校準點
        if self._current_ntu is not None:
            ref_ntu = self._current_ntu
        else:
            m_key    = self.STAT_KEY[self._current_metric]
            meas_ref = float(self._current_stats.get(m_key, 0.0))
            best_idx = int(np.argmin(np.abs(self._y_fine - meas_ref)))
            est_ntu  = float(self._x_fine[best_idx])
            ref_ntu  = int(self._ntu_arr[int(np.argmin(np.abs(self._ntu_arr - est_ntu)))])

        all_pass = True
        for m in self.METRICS:
            stat_key = self.STAT_KEY[m]
            meas     = self._current_stats.get(stat_key)
            widgets  = self._result_cards[m]
            if meas is None:
                continue
            std_v  = db[ref_ntu][m]
            margin = abs(std_v) * tol / 100
            passed = (std_v - margin) <= meas <= (std_v + margin)
            dev    = (meas - std_v) / std_v * 100 if std_v != 0 else 0.0
            if not passed:
                all_pass = False
            bc = "#00DC00" if passed else "#E24B4A"
            widgets["frame"].setStyleSheet(
                f"QFrame {{ background:#1C1C1C; border:1.5px solid {bc};"
                f" border-top:3px solid {bc}; border-radius:6px; }}"
            )
            widgets["status"].setText("PASS" if passed else "FAIL")
            widgets["status"].setStyleSheet(
                f"color:{bc}; font-size:14px; font-weight:bold; border:none;"
            )
            widgets["dev"].setText(f"{dev:+.1f}%")
            widgets["dev"].setStyleSheet(f"color:{bc}; font-size:10px; border:none;")
            widgets["val"].setText(f"{meas:.2f} / {std_v:.2f}")
            widgets["val"].setStyleSheet("color:#888; font-size:10px; border:none;")


# ─────────────────────  MainApp  ──────────────────────────────

class SingleCamAnalysisApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("USB Camera Analysis - 電腦版相機分析")
        self.resize(1280, 820)
        self.setStyleSheet("background-color: #121212; color: #E0E0E0;")

        self.cam           = None
        self.is_streaming  = False
        self.stream_thread = None
        self._last_frame_time = 0.0
        self.roi_applied   = False
        self.excl_applied  = False
        self.excl_x = 0; self.excl_y = 0
        self.excl_w = 0; self.excl_h = 0

        self._output_w  = None
        self._output_h  = None
        self._native_w  = 0
        self._native_h  = 0

        self._recording      = False
        self._csv_file       = None
        self._csv_writer     = None
        self._record_count   = 0
        self._screenshot_dir = ""
        self._latest_frame   = None

        try:
            from cli_monitor import CLIMonitor
            import argparse
            _p = argparse.ArgumentParser(add_help=False)
            _p.add_argument("--verbose", "-v", action="store_true")
            _p.add_argument("--change-only", action="store_true")
            _args, _ = _p.parse_known_args()
            self._cli = CLIMonitor(verbose=_args.verbose, change_only=_args.change_only)
        except ImportError:
            self._cli = None

        self._setup_ui()
        self.timer_hw = QTimer(self)
        self.timer_hw.timeout.connect(self.update_hw_stats)
        self.timer_hw.start(1000)
        
        # 載入預設設定
        QTimer.singleShot(100, self.load_config)
        QTimer.singleShot(200, self.auto_connect)

    # ───────────────── UI 建立 ──────────────────────────────────

    def _setup_ui(self):
        # ── Tab 容器 ──────────────────────────────────────────
        self.tab_widget = QTabWidget()
        self.tab_widget.setStyleSheet("""
            QTabWidget::pane  { border: none; }
            QTabBar::tab {
                background: #1E1E1E;
                color: #888;
                padding: 10px 25px;
                border: none;
                border-bottom: 2px solid transparent;
                font-size: 15px;
                font-weight: bold;
                min-width: 120px;
            }
            QTabBar::tab:selected {
                color: #FFFFFF;
                border-bottom: 2px solid #378ADD;
                background: #121212;
            }
            QTabBar::tab:hover { color: #CCC; background: #252525; }
        """)
        self.setCentralWidget(self.tab_widget)

        # ── Tab 1：主畫面 ──────────────────────────────────────
        main_page   = QWidget()
        main_layout = QHBoxLayout(main_page)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(6)
        left_layout.addWidget(self._build_camera_group())
        left_layout.addWidget(self._build_stats_group())
        left_layout.addWidget(self._build_ctrl_group())
        left_layout.addWidget(self._build_roi_group())
        left_layout.addWidget(self._build_record_group())
        left_layout.addStretch()

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(440)
        left_scroll.setWidget(left_panel)
        left_scroll.setStyleSheet("QScrollArea { border: none; }")

        right_panel  = QWidget()
        right_layout = QVBoxLayout(right_panel)

        self.lbl_mode_hint = QLabel("🟢 模式：框選納入 (Include)")
        self.lbl_mode_hint.setStyleSheet(
            "color: #00DC00; font-size: 15px; font-weight: bold; padding: 4px 6px;"
        )
        right_layout.addWidget(self.lbl_mode_hint)

        self.image_label = ROIDrawLabel("無影像")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet(
            "background-color: #000; border: 2px solid #555;"
        )
        # QSizePolicy.Ignored：label 大小由 layout 決定，忽略 pixmap sizeHint
        # 防止每幀 scaled(label.size) -> label變大 -> 下幀更大的正回饋
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image_label.setMinimumSize(640, 480)
        self.image_label.roi_selected.connect(self.on_roi_dragged)
        right_layout.addWidget(self.image_label, 1)  # stretch=1 讓 label 充滿剩余空間

        main_layout.addWidget(left_scroll)
        main_layout.addWidget(right_panel, 1)

        # ── Tab 2：即時折線圖 ────────────────────────────────
        self.chart_page = ChartPage()

        self.ntu_curve_page = NTUCurvePage()

        self.tab_widget.addTab(main_page,           "📷  主畫面")
        self.tab_widget.addTab(self.chart_page,     "📈  即時折線圖")
        self.tab_widget.addTab(self.ntu_curve_page, "📊  NTU 曲線比對")




    def _grp(self, title):
        g = QGroupBox(title)
        g.setStyleSheet(
            "QGroupBox { border: 1px solid #444; margin-top: 15px; font-weight: bold; font-size: 16px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #90CAF9; }"
        )
        return g

    def _build_camera_group(self):
        grp = self._grp("相機連線")
        lay = QVBoxLayout(grp)

        row = QHBoxLayout()
        self.combo_cams = QComboBox()
        self.btn_scan = QPushButton("掃描相機")
        self.btn_scan.clicked.connect(self.scan_cameras)
        row.addWidget(self.combo_cams, 1)
        row.addWidget(self.btn_scan)

        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("解析度:"))
        self.combo_res = QComboBox()
        self.combo_res.setEnabled(False)
        self.combo_res.setToolTip("連線後自動填入相機支援的解析度")
        res_row.addWidget(self.combo_res, 1)
        self.btn_apply_res = QPushButton("套用")
        self.btn_apply_res.setFixedWidth(50)
        self.btn_apply_res.setEnabled(False)
        self.btn_apply_res.clicked.connect(self.apply_resolution)
        res_row.addWidget(self.btn_apply_res)

        self.btn_open  = QPushButton("連線選定相機")
        self.btn_open.clicked.connect(self.open_camera)
        self.btn_start = QPushButton("開始讀取")
        self.btn_start.setEnabled(False)
        self.btn_start.clicked.connect(self.toggle_stream)

        lay.addLayout(row)
        lay.addLayout(res_row)
        lay.addWidget(self.btn_open)
        lay.addWidget(self.btn_start)
        return grp

    def _build_stats_group(self):
        grp = self._grp("即時影像統計資料")
        lay = QGridLayout(grp)

        self.lbl_main = QLabel("顏色: --")
        self.lbl_main.setAlignment(Qt.AlignCenter)
        self.lbl_main.setWordWrap(True)
        self.lbl_main.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.lbl_main.setStyleSheet(
            "font-size: 13px; font-weight: bold; padding: 2px; border: 1px solid #444; border-radius: 4px;"
        )
        lay.addWidget(self.lbl_main, 0, 0, 1, 2)

        def lbl(t): return QLabel(t)

        self.lbl_r = lbl("R: --"); self.lbl_h = lbl("H: --°")
        self.lbl_g = lbl("G: --"); self.lbl_s = lbl("S: --%")
        self.lbl_b = lbl("B: --"); self.lbl_l = lbl("亮度: --")
        self.lbl_intensity = lbl("光強: --")
        self.lbl_intensity.setStyleSheet("color: #FFD700; font-weight: bold;")
        self.lbl_exposure = lbl("曝光: --")
        self.lbl_wb  = lbl("WB: --")
        self.lbl_res = lbl("解析度: --")
        self.lbl_fps = lbl("FPS: --")
        self.lbl_cpu = lbl("CPU: --%")
        self.lbl_ram = lbl("RAM: --%")
        self.lbl_roi_mode = lbl("分析模式: 全圖")
        self.lbl_roi_mode.setStyleSheet("color: #90CAF9;")
        self.lbl_ntu_status = lbl("NTU 比對: (未啟用)")
        self.lbl_ntu_status.setStyleSheet("color: #90CAF9; font-weight: bold;")

        widgets = [
            self.lbl_r,         self.lbl_h,
            self.lbl_g,         self.lbl_s,
            self.lbl_b,         self.lbl_l,
            self.lbl_intensity, None,
            self.lbl_exposure,  self.lbl_wb,
            self.lbl_res,       None,
            self.lbl_roi_mode,  None,
            self.lbl_ntu_status,None,
            self.lbl_fps,       None,
            self.lbl_cpu,       self.lbl_ram,
        ]
        row = 1
        for i in range(0, len(widgets), 2):
            left_w  = widgets[i]
            right_w = widgets[i+1] if i+1 < len(widgets) else None
            if left_w:
                lay.addWidget(left_w, row, 0, 1, 1 if right_w else 2)
            if right_w:
                lay.addWidget(right_w, row, 1)
            row += 1

        for i in range(lay.count()):
            w = lay.itemAt(i).widget()
            if isinstance(w, QLabel) and not w.styleSheet():
                w.setStyleSheet("font-size: 13px; padding: 3px;")

        return grp

    def _build_ctrl_group(self):
        grp = self._grp("影像控制")
        lay = QVBoxLayout(grp)

        def row_spin(label, lo, hi, step, val, slot):
            h = QHBoxLayout()
            h.addWidget(QLabel(label))
            sp = QSpinBox(); sp.setRange(lo, hi); sp.setSingleStep(step); sp.setValue(val)
            btn = QPushButton("設置"); btn.setFixedWidth(50); btn.clicked.connect(slot)
            h.addWidget(sp); h.addWidget(btn)
            lay.addLayout(h)
            return sp

        self.spin_exposure = row_spin("曝光 (-15~0):", -15, 0, 1, -6, self.set_exposure)
        self.spin_wb       = row_spin("白平衡 (K):",  2000, 10000, 100, 4600, self.set_white_balance)
        self.spin_fps      = row_spin("目標 FPS:",    1, 120, 1, 30, self.set_fps)
        
        ntu_lay = QHBoxLayout()
        ntu_lay.addWidget(QLabel("NTU 比對標準:"))
        self.combo_ntu = QComboBox()
        self.combo_ntu.addItems(["不比對", "0", "20", "50", "100", "200"])
        ntu_lay.addWidget(self.combo_ntu, 1)
        lay.addLayout(ntu_lay)
        
        # 參數保留按鈕
        self.btn_save_config = QPushButton("💾 參數保留")
        self.btn_save_config.setStyleSheet(
            "background-color: #378ADD; color: white; font-weight: bold; padding: 6px;"
        )
        self.btn_save_config.clicked.connect(self.manual_save_config)
        lay.addWidget(self.btn_save_config)
        
        return grp

    def _build_roi_group(self):
        grp = self._grp("ROI 設定（拖曳畫面選取）")
        lay = QVBoxLayout(grp)

        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("拖曳模式:"))
        self.radio_include = QRadioButton("納入 ▶ 只算框內")
        self.radio_exclude = QRadioButton("排除 ✕ 算框外")
        self.radio_include.setChecked(True)
        self.radio_include.setStyleSheet("color: #00DC00;")
        self.radio_exclude.setStyleSheet("color: #FF4040;")
        self.radio_include.toggled.connect(self._on_mode_change)
        mode_layout.addWidget(self.radio_include)
        mode_layout.addWidget(self.radio_exclude)
        lay.addLayout(mode_layout)

        sep = QFrame(); sep.setFrameShape(QFrame.HLine); sep.setStyleSheet("color:#333;")
        lay.addWidget(sep)

        grid = QGridLayout()
        grid.setSpacing(4)
        grid.addWidget(QLabel("Include ROI:"), 0, 0)
        self.lbl_inc_info = QLabel("全圖")
        self.lbl_inc_info.setStyleSheet("color: #00DC00;")
        grid.addWidget(self.lbl_inc_info, 0, 1)

        grid.addWidget(QLabel("Exclude ROI:"), 1, 0)
        self.lbl_exc_info = QLabel("無")
        self.lbl_exc_info.setStyleSheet("color: #FF6060;")
        grid.addWidget(self.lbl_exc_info, 1, 1)
        lay.addLayout(grid)

        btn_row = QHBoxLayout()
        self.btn_reset_inc = QPushButton("重置納入")
        self.btn_reset_exc = QPushButton("重置排除")
        self.btn_reset_inc.clicked.connect(self.reset_roi)
        self.btn_reset_exc.clicked.connect(self.reset_excl)
        btn_row.addWidget(self.btn_reset_inc)
        btn_row.addWidget(self.btn_reset_exc)
        lay.addLayout(btn_row)

        self.spin_roi_x = QSpinBox(); self.spin_roi_x.setRange(0, 9999); self.spin_roi_x.setVisible(False)
        self.spin_roi_y = QSpinBox(); self.spin_roi_y.setRange(0, 9999); self.spin_roi_y.setVisible(False)
        self.spin_roi_w = QSpinBox(); self.spin_roi_w.setRange(1, 9999); self.spin_roi_w.setValue(9999); self.spin_roi_w.setVisible(False)
        self.spin_roi_h = QSpinBox(); self.spin_roi_h.setRange(1, 9999); self.spin_roi_h.setValue(9999); self.spin_roi_h.setVisible(False)

        return grp

    def _build_record_group(self):
        grp = self._grp("數值記錄")
        lay = QVBoxLayout(grp)

        fn_row = QHBoxLayout()
        fn_row.addWidget(QLabel("檔名前綴:"))
        self.edit_filename = QLineEdit("measurement")
        self.edit_filename.setPlaceholderText("輸入檔案名稱前綴...")
        fn_row.addWidget(self.edit_filename)
        lay.addLayout(fn_row)

        shot_row = QHBoxLayout()
        self.chk_screenshot = QCheckBox("同時儲存截圖")
        self.chk_screenshot.setChecked(True)
        self.chk_screenshot.setStyleSheet("color: #80DEEA; font-size: 15px; font-weight: bold;")
        shot_row.addWidget(self.chk_screenshot)

        shot_row.addWidget(QLabel("每"))
        self.spin_shot_interval = QSpinBox()
        self.spin_shot_interval.setRange(1, 9999)
        self.spin_shot_interval.setValue(1)
        self.spin_shot_interval.setFixedWidth(60)
        self.spin_shot_interval.setToolTip("每隔幾筆資料截圖一次（1 = 每筆都截）")
        shot_row.addWidget(self.spin_shot_interval)
        shot_row.addWidget(QLabel("筆截一張"))
        lay.addLayout(shot_row)

        self.lbl_shot_dir = QLabel("截圖位置: —")
        self.lbl_shot_dir.setStyleSheet("color: #546E7A; font-size: 11px;")
        self.lbl_shot_dir.setWordWrap(True)
        lay.addWidget(self.lbl_shot_dir)

        sep = QFrame(); sep.setFrameShape(QFrame.HLine); sep.setStyleSheet("color:#333;")
        lay.addWidget(sep)

        self.lbl_record_status = QLabel("● 未記錄")
        self.lbl_record_status.setStyleSheet("color: #777; font-size: 13px;")
        lay.addWidget(self.lbl_record_status)

        self.lbl_record_count = QLabel("已記錄: 0 筆  |  截圖: 0 張")
        self.lbl_record_count.setStyleSheet("color: #aaa; font-size: 12px;")
        lay.addWidget(self.lbl_record_count)

        self.btn_record = QPushButton("▶ 開始記錄")
        self.btn_record.setStyleSheet(
            "background-color: #1B5E20; color: white; font-weight: bold; padding: 6px;"
        )
        self.btn_record.clicked.connect(self.toggle_record)
        lay.addWidget(self.btn_record)

        return grp

    # ───────────────── ROI 模式 ─────────────────────────────────

    def _on_mode_change(self, checked):
        if self.radio_include.isChecked():
            self.image_label.set_mode("include")
            self.lbl_mode_hint.setText("🟢 模式：框選納入 (Include) — 拖曳框出要計算的範圍")
            self.lbl_mode_hint.setStyleSheet("color: #00DC00; font-size: 13px; padding: 2px 6px;")
        else:
            self.image_label.set_mode("exclude")
            self.lbl_mode_hint.setText("🔴 模式：框選排除 (Exclude) — 拖曳框出要忽略的範圍")
            self.lbl_mode_hint.setStyleSheet("color: #FF4040; font-size: 13px; padding: 2px 6px;")

    def on_roi_dragged(self, x, y, w, h, mode):
        if mode == "include":
            self.spin_roi_x.setValue(x); self.spin_roi_y.setValue(y)
            self.spin_roi_w.setValue(w); self.spin_roi_h.setValue(h)
            self.roi_applied = True
            self.lbl_inc_info.setText(f"X{x} Y{y}  {w}×{h}")
            if self.stream_thread:
                self.stream_thread.set_roi(x, y, w, h, True)
            # ROI 已切入，移除畫面上的綠色框選取區
            self.image_label.clear_include_rect()
        else:
            self.excl_applied = True
            self.excl_x = x; self.excl_y = y
            self.excl_w = w; self.excl_h = h
            self.lbl_exc_info.setText(f"X{x} Y{y}  {w}×{h}")
            if self.stream_thread:
                self.stream_thread.set_excl(x, y, w, h, True)
            # 保留紅框：提醒使用者排除區域的位置
        self._update_roi_mode_label()

    def reset_roi(self):
        self.roi_applied = False
        self.spin_roi_x.setValue(0); self.spin_roi_y.setValue(0)
        if self.cam:
            cw = int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH))
            ch = int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.spin_roi_w.setValue(cw); self.spin_roi_h.setValue(ch)
        if self.stream_thread:
            self.stream_thread.set_roi(0, 0, 9999, 9999, False)
        self.image_label.clear_include_rect()
        self.lbl_inc_info.setText("全圖")
        self._update_roi_mode_label()

    def reset_excl(self):
        self.excl_applied = False
        if self.stream_thread:
            self.stream_thread.set_excl(0, 0, 0, 0, False)
        self.image_label.clear_exclude_rect()
        self.lbl_exc_info.setText("無")
        self._update_roi_mode_label()

    def _update_roi_mode_label(self):
        parts = []
        if self.roi_applied:  parts.append("Include ROI")
        if self.excl_applied: parts.append("Exclude ROI")
        self.lbl_roi_mode.setText("分析模式: " + ("、".join(parts) if parts else "全圖"))

    # ───────────────── 相機操作 ─────────────────────────────────

    def scan_cameras(self):
        if self.cam and self.cam.isOpened():
            QMessageBox.warning(self, "錯誤", "相機使用中，請先中斷連線再掃描。")
            return
        self.btn_scan.setEnabled(False)
        self.btn_scan.setText("掃描中...")
        QApplication.processEvents()

        logging.info("執行 USB 相機掃描...")
        self.combo_cams.clear()
        found = False
        for i in range(5):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if sys.platform == 'win32' else cv2.VideoCapture(i)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    self.combo_cams.addItem(f"USB Camera [{i}]")
                    found = True
                cap.release()
        if not found:
            self.combo_cams.addItem("未找到相機")
        self.btn_scan.setText("掃描相機")
        self.btn_scan.setEnabled(True)

    def open_camera(self):
        if self.cam is not None and self.cam.isOpened():
            if self.is_streaming:
                self.toggle_stream()
            self.cam.release(); self.cam = None
            self.btn_open.setText("連線選定相機")
            self.btn_start.setEnabled(False)
            self.btn_scan.setEnabled(True)
            self.combo_cams.setEnabled(True)
            self.combo_res.clear()
            self.combo_res.setEnabled(False)
            self.btn_apply_res.setEnabled(False)
            self._output_w = None
            self._output_h = None
            self._native_w = 0
            self._native_h = 0
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("無影像")
            logging.info("相機已中斷連線")
            return

        txt = self.combo_cams.currentText()
        if "未找到相機" in txt or txt == "":
            QMessageBox.warning(self, "錯誤", "未選定有效相機"); return

        import re
        m = re.search(r'\[(\d+)\]', txt)
        if not m: return
        idx = int(m.group(1))
        self.cam = (cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                    if sys.platform == 'win32' else cv2.VideoCapture(idx))
        if not self.cam.isOpened():
            QMessageBox.warning(self, "錯誤", "無法打開相機"); return

        cw = int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH))
        ch = int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._native_w = cw
        self._native_h = ch
        self.spin_roi_w.setValue(cw); self.spin_roi_h.setValue(ch)

        self.combo_res.blockSignals(True)
        self.combo_res.clear()
        divisors = [1, 2, 3, 4, 6, 8, 12, 16]
        for d in divisors:
            sw = cw // d
            sh = ch // d
            if sw < 160 or sh < 120:
                break
            label = f"{sw} × {sh}"
            if d == 1:
                label += "  ★ 原生"
            else:
                label += f"  (1/{d})"
            self.combo_res.addItem(label, (sw, sh))
        self.combo_res.setCurrentIndex(0)
        self.combo_res.blockSignals(False)
        self.combo_res.setEnabled(True)
        self.btn_apply_res.setEnabled(True)

        exp_val = self.cam.get(cv2.CAP_PROP_EXPOSURE)
        if exp_val and -15 <= exp_val <= 0:
            self.spin_exposure.setValue(int(exp_val))
        wb_val = self.cam.get(cv2.CAP_PROP_WB_TEMPERATURE)
        if wb_val and wb_val > 0:
            self.spin_wb.setValue(int(wb_val))
        fps_val = self.cam.get(cv2.CAP_PROP_FPS)
        if fps_val and fps_val > 0:
            self.spin_fps.setValue(int(fps_val))

        self.btn_start.setEnabled(True)
        self.btn_scan.setEnabled(False)
        self.combo_cams.setEnabled(False)
        self.btn_open.setText("中斷連線")
        logging.info(f"相機打開成功，原生解析度: {cw}x{ch}")

    def toggle_stream(self):
        if not self.is_streaming:
            self.stream_thread = CameraThread(self.cam)
            if self.roi_applied:
                self.stream_thread.set_roi(
                    self.spin_roi_x.value(), self.spin_roi_y.value(),
                    self.spin_roi_w.value(), self.spin_roi_h.value(), True)
            if self.excl_applied:
                self.stream_thread.set_excl(
                    self.excl_x, self.excl_y, self.excl_w, self.excl_h, True)
            self.stream_thread.set_fps(self.spin_fps.value())
            out_w = getattr(self, '_output_w', None)
            out_h = getattr(self, '_output_h', None)
            self.stream_thread.set_output_size(out_w, out_h)
            self.stream_thread.frame_ready.connect(self.update_ui)
            self.stream_thread.start()
            self.btn_start.setText("停止讀取")
            self.is_streaming = True
        else:
            if self.stream_thread:
                self.stream_thread.stop()
                self.stream_thread = None
            self.btn_start.setText("開始讀取")
            self.is_streaming = False

    def auto_connect(self):
        self.scan_cameras()
        if self.combo_cams.count() > 0 and "未找到" not in self.combo_cams.currentText():
            self.combo_cams.setCurrentIndex(0)
            self.open_camera()
            if self.cam is not None and self.cam.isOpened() and not self.is_streaming:
                self.toggle_stream()

    # ───────────────── 解析度套用 ────────────────────────────────

    def apply_resolution(self):
        if not self.cam or not self.cam.isOpened():
            return
        data = self.combo_res.currentData()
        if not data:
            return
        target_w, target_h = data
        native_w = getattr(self, '_native_w', target_w)
        native_h = getattr(self, '_native_h', target_h)

        was_streaming = self.is_streaming
        if was_streaming:
            self.toggle_stream()

        if target_w == native_w and target_h == native_h:
            self._output_w = None
            self._output_h = None
        else:
            self._output_w = target_w
            self._output_h = target_h

        self.spin_roi_w.setValue(target_w)
        self.spin_roi_h.setValue(target_h)
        logging.info(f"輸出解析度設定為 {target_w}×{target_h}（原生 {native_w}×{native_h}）")

        if was_streaming:
            self.toggle_stream()

    # ───────────────── 影像控制 ─────────────────────────────────

    def set_exposure(self):
        if self.cam:
            self.cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self.cam.set(cv2.CAP_PROP_EXPOSURE, float(self.spin_exposure.value()))

    def set_white_balance(self):
        if self.cam:
            self.cam.set(cv2.CAP_PROP_AUTO_WB, 0)
            self.cam.set(cv2.CAP_PROP_WB_TEMPERATURE, float(self.spin_wb.value()))

    def set_fps(self):
        if self.cam:
            val = self.spin_fps.value()
            self.cam.set(cv2.CAP_PROP_FPS, float(val))
            if self.stream_thread:
                self.stream_thread.set_fps(val)

    # ───────────────── 數值記錄 ─────────────────────────────────

    def toggle_record(self):
        if not self._recording:
            self._start_recording()
        else:
            self._stop_recording()

    def _start_recording(self):
        prefix = self.edit_filename.text().strip() or "measurement"
        result_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")

        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        basename = f"{prefix}_{ts}"

        self._session_dir = os.path.join(result_root, basename)
        os.makedirs(self._session_dir, exist_ok=True)

        csv_filename      = os.path.join(self._session_dir, f"{basename}.csv")
        self._summary_path = os.path.join(self._session_dir, f"{basename}_summary.txt")

        if self.chk_screenshot.isChecked():
            self._screenshot_dir = self._session_dir
            self.lbl_shot_dir.setText(f"儲存位置: result/{basename}/")
        else:
            self._screenshot_dir = ""
            self.lbl_shot_dir.setText(f"儲存位置: result/{basename}/ (僅數據)")

        try:
            self._csv_file   = open(csv_filename, "w", newline="", encoding="utf-8-sig")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow([
                "Timestamp", "R_mean", "G_mean", "B_mean",
                "H_deg", "S_pct", "L_pct", "Intensity",
                "Exposure", "WB_K", "Resolution", "Screenshot"
            ])

            self._recording    = True
            self._record_count = 0
            self._shot_count   = 0
            self._start_time   = datetime.now()

            self._sums = {
                "R": 0.0, "G": 0.0, "B": 0.0,
                "H": 0.0, "S": 0.0, "L": 0.0,
                "Intensity": 0.0, "Exposure": 0.0, "WB": 0.0
            }
            self._valid_counts = {k: 0 for k in self._sums.keys()}

            self.btn_record.setText("■ 停止記錄")
            self.btn_record.setStyleSheet(
                "background-color: #B71C1C; color: white; font-weight: bold; padding: 6px;"
            )
            self.lbl_record_status.setText(f"● 記錄中：{basename}")
            self.lbl_record_status.setStyleSheet("color: #EF5350; font-size: 12px;")
            logging.info(f"開始記錄到 {csv_filename}")
        except Exception as e:
            QMessageBox.warning(self, "記錄失敗", str(e))

    def _stop_recording(self):
        if not self._recording:
            return

        self._recording = False
        end_time = datetime.now()
        duration = (end_time - self._start_time).total_seconds()

        try:
            with open(self._summary_path, "w", encoding="utf-8") as f:
                f.write("==================================================\n")
                f.write("  Analysis Session Summary - 分析數據摘要\n")
                f.write("==================================================\n")
                f.write(f"Start Time:  {self._start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"End Time:    {end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Duration:    {duration:.1f} seconds\n")
                f.write(f"Total Records: {self._record_count} lines\n")
                f.write("--------------------------------------------------\n")
                f.write("  Average Values (從開始到結束之平均值):\n")
                f.write("--------------------------------------------------\n")

                for k in ["Intensity", "L", "R", "G", "B", "H", "S", "Exposure", "WB"]:
                    count = self._valid_counts.get(k, 0)
                    if count > 0:
                        avg  = self._sums[k] / count
                        unit = ""
                        if k in ("L", "S"): unit = "%"
                        elif k == "H":      unit = "°"
                        elif k == "WB":     unit = "K"
                        label = k
                        if k == "Intensity": label = "Intensity (光強)"
                        elif k == "L":       label = "Luminance (亮度)"
                        f.write(f"{label:<18}: {avg:>10.3f} {unit}\n")
                    else:
                        f.write(f"{k:<18}: {'N/A':>10}\n")

                f.write("==================================================\n")
            logging.info(f"摘要已儲存至 {self._summary_path}")
        except Exception as e:
            logging.error(f"寫入摘要 TXT 失敗: {e}")

        if self._csv_file:
            self._csv_file.close()
            self._csv_file   = None
            self._csv_writer = None

        self.btn_record.setText("▶ 開始記錄")
        self.btn_record.setStyleSheet(
            "background-color: #1B5E20; color: white; font-weight: bold; padding: 6px;"
        )
        self.lbl_record_status.setText("● 已停止記錄")
        self.lbl_record_status.setStyleSheet("color: #777; font-size: 13px;")
        self.lbl_shot_dir.setText("儲存位置: —")
        logging.info(f"停止記錄，共 {self._record_count} 筆，截圖 {getattr(self, '_shot_count', 0)} 張")

    def _write_record(self, stats: dict):
        if not self._recording or self._csv_writer is None:
            return

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        for k in self._sums.keys():
            val = stats.get(k)
            if val is not None:
                try:
                    self._sums[k] += float(val)
                    self._valid_counts[k] += 1
                except (ValueError, TypeError):
                    pass

        shot_filename = ""
        interval = self.spin_shot_interval.value()
        if (self.chk_screenshot.isChecked()
                and self._screenshot_dir
                and self._latest_frame is not None
                and (self._record_count % interval == 0)):
            shot_name = f"frame_{self._record_count:06d}_{ts.replace(':', '-').replace(' ', '_')}.png"
            shot_path = os.path.join(self._screenshot_dir, shot_name)
            try:
                cv2.imwrite(shot_path, self._latest_frame)
                shot_filename = shot_name
                self._shot_count += 1
            except Exception as e:
                logging.warning(f"截圖失敗: {e}")

        self._csv_writer.writerow([
            ts,
            f"{stats['R']:.3f}", f"{stats['G']:.3f}", f"{stats['B']:.3f}",
            f"{stats['H']:.2f}", f"{stats['S']:.2f}", f"{stats['L']:.2f}",
            f"{stats['Intensity']:.3f}",
            f"{stats['Exposure']:.1f}" if stats['Exposure'] else "",
            f"{stats['WB']:.0f}"       if stats['WB'] else "",
            stats["Resolution"],
            shot_filename
        ])
        self._record_count += 1
        self.lbl_record_count.setText(
            f"已記錄: {self._record_count} 筆  |  截圖: {getattr(self, '_shot_count', 0)} 張"
        )

    # ───────────────── 顏色語意分析 ─────────────────────────────

    def analyze_color(self, stats: dict):
        r, g, b = stats['R'], stats['G'], stats['B']
        h, s, l = stats['H'], stats['S'], stats['L']

        hex_color = "#{:02X}{:02X}{:02X}".format(int(r), int(g), int(b))

        if h < 30 or h >= 330:
            hue_zh, hue_en = "紅", "Red"
        elif h < 90:
            hue_zh, hue_en = "黃", "Yellow"
        elif h < 150:
            hue_zh, hue_en = "綠", "Green"
        elif h < 210:
            hue_zh, hue_en = "青", "Cyan"
        elif h < 270:
            hue_zh, hue_en = "藍", "Blue"
        else:
            hue_zh, hue_en = "紫", "Purple"

        if s < 8:
            sat_zh, sat_en = "無彩", "Gray"
        elif s < 25:
            sat_zh, sat_en = "低飽和", "Muted"
        elif s < 50:
            sat_zh, sat_en = "柔和", "Soft"
        else:
            sat_zh, sat_en = "鮮豔", "Vivid"

        if l < 20:
            light_zh, light_en = "極暗", "Very Dark"
        elif l < 40:
            light_zh, light_en = "偏暗", "Dark"
        elif l < 65:
            light_zh, light_en = "中等", "Medium"
        elif l < 80:
            light_zh, light_en = "偏亮", "Bright"
        else:
            light_zh, light_en = "極亮", "Very Bright"

        if s >= 8:
            desc_zh = f"{hue_zh} / {sat_zh} / {light_zh}"
            desc_en = f"{hue_en} / {sat_en} / {light_en}"
        else:
            desc_zh = f"{sat_zh} / {light_zh}"
            desc_en = f"{sat_en} / {light_en}"

        return hex_color, desc_zh, desc_en

    def make_bar(self, value: float, max_val: float = 100, width: int = 10) -> str:
        filled = max(0, min(width, int(value / max_val * width)))
        return "▓" * filled + "░" * (width - filled)

    # ───────────────── UI 更新 ───────────────────────────────────

    def update_ui(self, bgr_img: np.ndarray, stats: dict):
        h_img, w_img = bgr_img.shape[:2]
        overlay = bgr_img.copy()

        hex_color, desc_zh, desc_en = self.analyze_color(stats)
        ts_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]

        text_lines = [
            f"TIME: {ts_str}",
            f"INTENSITY: {stats['Intensity']:.1f}",
            f"RGB: ({int(stats['R'])}, {int(stats['G'])}, {int(stats['B'])})",
            f"HSL: ({stats['H']:.0f}, {stats['S']:.1f}%, {stats['L']:.1f}%)",
            f"DESC: {desc_en}"
        ]

        # NTU 比對
        ntu_val_str = self.combo_ntu.currentText()
        if ntu_val_str.isdigit():
            ntu_val = int(ntu_val_str)
            try:
                report = NTUstandard.check_ntu(
                    ntu=ntu_val,
                    intensity=stats['Intensity'],
                    luminance=stats['L'],
                    r=stats['R'],
                    g=stats['G'],
                    b=stats['B'],
                    h=stats['H'],
                    s=stats['S']
                )
                if report.overall_pass:
                    ntu_status_text = f"✅ NTU {ntu_val} 達標"
                    ntu_color = "#00DC00"
                    text_lines.append(f"NTU {ntu_val}: PASS")
                else:
                    failed_metrics = [r.metric for r in report.results if not r.passed]
                    ntu_status_text = f"❌ NTU {ntu_val} 未達標 ({','.join(failed_metrics)})"
                    ntu_color = "#FF4040"
                    text_lines.append(f"NTU {ntu_val}: FAIL")
            except Exception:
                ntu_status_text = "NTU 錯誤"
                ntu_color = "#FF4040"
                
            self.lbl_ntu_status.setText(ntu_status_text)
            self.lbl_ntu_status.setStyleSheet(f"color: {ntu_color}; font-weight: bold; font-size: 13px; padding: 3px;")
            # ── 推送到曲線比對頁 ──────────────────────────────────
            self.ntu_curve_page.update_measurement(ntu_val, stats)
        else:
            self.lbl_ntu_status.setText("NTU 比對: (未啟用)")
            self.lbl_ntu_status.setStyleSheet(f"color: #90CAF9; font-weight: bold; font-size: 13px; padding: 3px;")
            self.ntu_curve_page.update_measurement(None, stats)

        font_scale = max(0.3, w_img / 1600.0 - 0.2)
        thick      = 1 if w_img < 800 else 2

        # 依文字實際寬度自動計算背景框大小——截齊文字不多留空白
        pad_x, pad_y = 8, 6
        line_h_list  = []
        text_w_list  = []
        for ln in text_lines:
            (tw, th), baseline = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
            text_w_list.append(tw)
            line_h_list.append(th + baseline)

        max_text_w = max(text_w_list) if text_w_list else 100
        line_h     = max(line_h_list)  if line_h_list else 20
        rect_w     = max_text_w + pad_x * 2 + 15   # 15 = left margin
        rect_h     = len(text_lines) * (line_h + 5) + pad_y * 2

        cv2.rectangle(overlay, (0, 0), (rect_w, rect_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, bgr_img, 0.55, 0, bgr_img)

        for i, line in enumerate(text_lines):
            y_pos = pad_y + (i + 1) * (line_h + 5)
            cv2.putText(bgr_img, line, (pad_x + 7, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick, cv2.LINE_AA)

        self._latest_frame = bgr_img.copy()

        text_color = "#000000" if stats['L'] > 55 else "#FFFFFF"
        self.lbl_main.setText(f"{hex_color}   {desc_zh}")
        self.lbl_main.setStyleSheet(f"""
            font-size: 13px; font-weight: bold; padding: 2px;
            border: 1px solid #444;
            background-color: {hex_color};
            color: {text_color};
            border-radius: 4px;
        """)

        self.lbl_r.setText(f"R: {int(stats['R'])}")
        self.lbl_g.setText(f"G: {int(stats['G'])}")
        self.lbl_b.setText(f"B: {int(stats['B'])}")
        self.lbl_h.setText(f"H: {stats['H']:.0f}°")
        self.lbl_s.setText(f"S: {stats['S']:.1f}%")

        bar = self.make_bar(stats['L'])
        self.lbl_l.setText(f"亮度: {bar} {stats['L']:.1f}%")

        self.lbl_intensity.setText(f"光強: {stats['Intensity']:.1f}")

        exp = stats['Exposure']
        if exp:
            if exp <= -12:  exp_desc = "過暗 ⚠"
            elif exp <= -8: exp_desc = "偏暗"
            elif exp >= -1: exp_desc = "過亮 ⚠"
            else:           exp_desc = "正常 ✓"
            self.lbl_exposure.setText(f"曝光: {exp:.1f}  {exp_desc}")
        else:
            self.lbl_exposure.setText("曝光: --")

        wb = stats['WB']
        if wb:
            if   wb < 3200: wb_desc = "極冷"
            elif wb < 4500: wb_desc = "暖"
            elif wb < 5500: wb_desc = "中性"
            elif wb < 7000: wb_desc = "偏冷"
            else:           wb_desc = "冷"
            self.lbl_wb.setText(f"WB: {wb:.0f}K  {wb_desc}")
        else:
            self.lbl_wb.setText("WB: --")

        self.lbl_res.setText(f"解析度: {stats['Resolution']}")

        curr_time = time.time()
        if self._last_frame_time > 0:
            fps = 1.0 / max(curr_time - self._last_frame_time, 0.001)
            self.lbl_fps.setText(f"FPS: {fps:.1f}")
        self._last_frame_time = curr_time

        # ── 根據 FPS 控制推送到圖表與記錄的頻率 ────────────────
        now = time.time()
        # 判斷是否達到應有的時間間隔 (1/FPS)
        interval = 1.0 / max(1, self.spin_fps.value())
        
        # 使用一個內部變數記錄上次推送到圖表的點
        if not hasattr(self, "_last_chart_push_time"):
            self._last_chart_push_time = 0
            
        if (now - self._last_chart_push_time) >= (interval * 0.95):
            self.chart_page.push_stats(stats)
            self._write_record(stats)
            self._last_chart_push_time = now

        if self._cli is not None:
            self._cli.push(stats)

        h, w, ch = bgr_img.shape
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb_img.data, w, h, ch * w, QImage.Format_RGB888).copy()
        # 用 contentsRect() 取得 layout 分配給 label 的實際可用大小，
        # 不受 pixmap 的 sizeHint 影響，從根本悰斷放大迴圈
        cr   = self.image_label.contentsRect()
        pix  = QPixmap.fromImage(qimg).scaled(
            cr.width(), cr.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmapContext(pix, w, h)

    def update_hw_stats(self):
        try:
            self.lbl_cpu.setText(f"CPU: {psutil.cpu_percent():.1f}%")
            self.lbl_ram.setText(f"RAM: {psutil.virtual_memory().percent:.1f}%")
        except Exception:
            pass

    def closeEvent(self, event):
        if self._recording:
            self._stop_recording()
        if self.is_streaming and self.stream_thread:
            self.stream_thread.stop()
        if self.cam:
            self.cam.release()
        if self._cli is not None:
            self._cli.print_summary()
        event.accept()

    # ───────────────── 參數儲存與載入 ───────────────────────────

    def manual_save_config(self):
        self.save_config()
        QMessageBox.information(self, "成功", "目前的參數已保留，下次開啟將會自動載回。")

    def load_config(self):
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "default.json")
        if not os.path.exists(config_path):
            logging.info("未找到預設設定檔 default.json，將使用程式預設值。")
            return

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                conf = json.load(f)

            # 影像控制
            if "exposure" in conf: self.spin_exposure.setValue(conf["exposure"])
            if "wb" in conf:       self.spin_wb.setValue(conf["wb"])
            if "fps" in conf:      self.spin_fps.setValue(conf["fps"])
            if "ntu_std" in conf:  self.combo_ntu.setCurrentText(str(conf["ntu_std"]))

            # 記錄設定
            if "filename_prefix" in conf: self.edit_filename.setText(conf["filename_prefix"])
            if "screenshot_enabled" in conf: self.chk_screenshot.setChecked(conf["screenshot_enabled"])
            if "screenshot_interval" in conf: self.spin_shot_interval.setValue(conf["screenshot_interval"])

            # ROI 設定
            if "roi_include" in conf:
                ri = conf["roi_include"]
                self.spin_roi_x.setValue(ri.get("x", 0))
                self.spin_roi_y.setValue(ri.get("y", 0))
                self.spin_roi_w.setValue(ri.get("w", 9999))
                self.spin_roi_h.setValue(ri.get("h", 9999))
                self.roi_applied = ri.get("applied", False)
                if self.roi_applied:
                    self.lbl_inc_info.setText(f"X{ri['x']} Y{ri['y']}  {ri['w']}×{ri['h']}")

            if "roi_exclude" in conf:
                re = conf["roi_exclude"]
                self.excl_x = re.get("x", 0)
                self.excl_y = re.get("y", 0)
                self.excl_w = re.get("w", 0)
                self.excl_h = re.get("h", 0)
                self.excl_applied = re.get("applied", False)
                if self.excl_applied:
                    self.lbl_exc_info.setText(f"X{self.excl_x} Y{self.excl_y}  {self.excl_w}×{self.excl_h}")
                    self.image_label.set_exclude_rect_orig(self.excl_x, self.excl_y, self.excl_w, self.excl_h)

            self._update_roi_mode_label()
            logging.info("已載入設定檔 default.json")
        except Exception as e:
            logging.warning(f"載入設定檔失敗: {e}")

    def save_config(self):
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "default.json")
        conf = {
            "exposure": self.spin_exposure.value(),
            "wb":       self.spin_wb.value(),
            "fps":      self.spin_fps.value(),
            "ntu_std":  self.combo_ntu.currentText(),
            "filename_prefix":     self.edit_filename.text(),
            "screenshot_enabled":  self.chk_screenshot.isChecked(),
            "screenshot_interval": self.spin_shot_interval.value(),
            "roi_include": {
                "x": self.spin_roi_x.value(),
                "y": self.spin_roi_y.value(),
                "w": self.spin_roi_w.value(),
                "h": self.spin_roi_h.value(),
                "applied": self.roi_applied
            },
            "roi_exclude": {
                "x": self.excl_x,
                "y": self.excl_y,
                "w": self.excl_w,
                "h": self.excl_h,
                "applied": self.excl_applied
            }
        }
        try:
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(conf, f, indent=4, ensure_ascii=False)
            logging.info("設定已自動儲存至 default.json")
        except Exception as e:
            logging.warning(f"儲存設定檔失敗: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # 全域字體加大 (微軟正黑體或預設)
    font = app.font()
    font.setPointSize(11)
    app.setFont(font)
    
    window = SingleCamAnalysisApp()
    window.show()
    sys.exit(app.exec_())