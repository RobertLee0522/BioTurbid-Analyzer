import sys
import os
import csv
import collections
import numpy as np
# MSMF backend 預設會啟用硬體轉換（HW transforms），實測每台相機光是
# VideoCapture() 開啟就要 1.0~1.6 秒；關掉後降到 0.06~0.5 秒，讀取影格
# 的速度不變。必須在 import cv2 之前設定才會生效。
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2
# 色溫屬性：MSMF backend 不認 CAP_PROP_WB_TEMPERATURE / CAP_PROP_AUTO_WB（set 直接
# 回傳 False、get 回傳 -1），只認 CAP_PROP_TEMPERATURE，而且寫入時就會同時切成手動
# 白平衡。其他平台（V4L2）則是 CAP_PROP_WB_TEMPERATURE。
WB_PROP = cv2.CAP_PROP_TEMPERATURE if sys.platform == 'win32' else cv2.CAP_PROP_WB_TEMPERATURE
import time
import psutil
import logging
from datetime import datetime
import json
from typing import Optional, Dict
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
    QTableWidgetItem, QHeaderView, QDoubleSpinBox, QFileDialog, QDialog,
    QAbstractSpinBox, QMenu
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer, QRect, QPoint, QUrl
from PyQt5.QtGui import QImage, QPixmap, QFont, QPainter, QPen, QColor, QBrush, QDesktopServices

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib
matplotlib.rcParams['font.sans-serif'] = [
    'PingFang TC', 'PingFang HK', 'PingFang SC', 
    'Heiti TC', 'Heiti SC', 'Microsoft JhengHei', 
    'SimHei', 'Arial'
]
matplotlib.rcParams['axes.unicode_minus'] = False

try:
    import scipy
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

def imwrite_unicode(path: str, img: np.ndarray) -> None:
    """存圖檔，支援中文等非 ASCII 路徑（cv2.imwrite 遇到這種路徑會直接回傳
    False、不丟例外，檔案就靜靜地沒存到）。失敗時丟出例外。"""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"影像編碼失敗：{path}")
    buf.tofile(path)


# ─────────────────────  CameraThread  ──────────────────────────

class CameraThread(QThread):
    frame_ready = pyqtSignal(np.ndarray, dict)

    def __init__(self, cam_obj, parent=None, station_id=None):
        super().__init__(parent)
        self.cam = cam_obj
        self.station_id = station_id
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

        # 曝光/白平衡屬性的快取（見 run() 內的說明）
        self._prop_read_ts = 0.0
        self._exp_val = 0.0
        self._wb_val = 0.0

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
        tag = f"[Station {self.station_id}] " if self.station_id is not None else ""
        logging.info(f"{tag}開始取像迴圈 (CameraThread)")
        fail_count = 0

        while self.running:
            try:
                ok = self._run_once(tag)
            except Exception:
                # 這個迴圈跑在背景執行緒，任何未攔截的例外都會讓「這個」
                # QThread 直接中止（PyQt5 在某些版本下甚至會連整個 App 一起
                # 中止，且不一定會印出可見的 traceback），導致某一站的畫面
                # 無聲無息消失、或整支程式無故關閉。攔下來記錄，讓這一站
                # 頂多這一幀讀取失敗，不會拖垮其他站或整個程式。
                logging.error(f"{tag}取像迴圈發生未預期例外", exc_info=True)
                ok = False

            if ok:
                fail_count = 0
            else:
                fail_count += 1
                if fail_count % 30 == 1:
                    logging.error(f"{tag}讀取影像失敗 (累積 {fail_count} 次)")
                time.sleep(0.03)

    def _run_once(self, tag):
            t0 = time.time()

            ret, frame_bgr = self.cam.read()
            if not ret or frame_bgr is None:
                return False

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

            # 曝光/白平衡只用來顯示，但 MSMF 的屬性讀取很慢而且會和主執行緒的
            # cam.set()（按「設置」時）搶同一把相機鎖，每幀都讀會讓按鈕卡住，
            # 因此改成每秒讀一次、其餘時間沿用上次的值。
            if t0 - self._prop_read_ts >= 1.0:
                self._exp_val = self.cam.get(cv2.CAP_PROP_EXPOSURE)
                self._wb_val  = self.cam.get(WB_PROP)
                self._prop_read_ts = t0
            exp_val = self._exp_val
            wb_val  = self._wb_val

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
            return True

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


# ─────────────────────  圖表重繪節流  ───────────────────────────

class ThrottledRedrawMixin:
    """把高頻的 matplotlib 重繪合併成固定頻率，並在分頁隱藏時完全不畫。

    matplotlib 的 canvas.draw_idle() 只是設旗標就返回，真正的 Agg 算圖是稍後
    在主執行緒的事件迴圈裡做的（單張圖約 40~50ms），所以每一幀都呼叫的話，
    3 站 × 多張圖會把主執行緒吃滿，按鈕要等好幾秒才有反應。
    改成資料照常更新、但重繪最多每 REDRAW_INTERVAL_MS 一次。
    """

    REDRAW_INTERVAL_MS = 250

    def _init_redraw_throttle(self):
        self._redraw_pending = False
        self._redraw_timer = QTimer(self)
        self._redraw_timer.timeout.connect(self._flush_redraw)
        self._redraw_timer.start(self.REDRAW_INTERVAL_MS)

    def set_redraw_interval(self, ms: int):
        """同時有多張圖並排顯示時（例如 NTU 總覽），可放慢重繪頻率。"""
        self._redraw_timer.setInterval(ms)

    def request_redraw(self):
        """標記「圖需要重畫」，實際重畫交給節流計時器。"""
        self._redraw_pending = True

    def redraw_now_if_visible(self):
        """整張圖重建後使用：分頁看得到就馬上畫，看不到就交給節流計時器等
        切回該分頁時再畫。原本這裡是同步的 canvas.draw()，啟動時 3 站 +
        NTU 總覽共 12 張圖全部在隱藏分頁裡先算一次（實測約 1.7 秒）。"""
        if self.canvas.isVisible():
            self._redraw_pending = False
            self.canvas.draw_idle()
        else:
            self.request_redraw()

    def _flush_redraw(self):
        if not self._redraw_pending:
            return
        # 分頁沒被選到時不必算圖；等切回來時計時器會自動補畫。
        if not self.canvas.isVisible():
            return
        self._redraw_pending = False
        self.canvas.draw_idle()


# ─────────────────────  ChartPage  ─────────────────────────────

class ChartPage(ThrottledRedrawMixin, QWidget):
    """即時折線圖頁面，同時顯示 Intensity / H / S / L 四條線。"""

    SERIES = {
        "Intensity": {"color": "#EF9F27", "ls": "-",  "stat_key": "Intensity"},
        "H (°)":     {"color": "#1D9E75", "ls": "--", "stat_key": "H"},
        "S (%)":     {"color": "#378ADD", "ls": ":",  "stat_key": "S"},
        "L (%)":     {"color": "#D85A30", "ls": "-.", "stat_key": "L"},
    }
    MAX_BUFFER = 2000 
    def __init__(self, parent=None):
        super().__init__(parent)
        self._buf_size = 300
        self._paused   = False
        self._data = {k: collections.deque(maxlen=self.MAX_BUFFER) for k in self.SERIES}
        self._setup_ui()
        self._init_chart()

    def _setup_ui(self):
        self.setStyleSheet("background-color: #121212; color: #E0E0E0;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("顯示最近:"))
        self.spin_buf = QSpinBox()
        self.spin_buf.setRange(20, self.MAX_BUFFER)
        self.spin_buf.setValue(self._buf_size)
        self.spin_buf.setSingleStep(20)
        self.spin_buf.setSuffix(" 幀")
        self.spin_buf.setFixedWidth(100)
        self.spin_buf.setStyleSheet("QSpinBox { background:#1E1E1E; color:#E0E0E0; border:1px solid #444; padding:3px; }")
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
            val_lbl.setStyleSheet(f"color:{color}; font-size:22px; font-weight:bold; border:none;")
            cly.addWidget(name_lbl)
            cly.addWidget(val_lbl)
            self._val_labels[name] = val_lbl
            card_row.addWidget(card)

        layout.addLayout(card_row)

        self.figure = Figure(facecolor="#121212", tight_layout={"pad": 1.2})
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("background:#121212;")
        layout.addWidget(self.canvas, 1)
        self._init_redraw_throttle()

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
                dummy, dummy, lw=1.5, color=cfg["color"], linestyle=cfg["ls"],
                marker='o', markersize=4, label=name, alpha=0.8
            )
            self._lines[name] = line

        ax.legend(loc="upper left", facecolor="#1C1C1C", edgecolor="#3A3A3A", labelcolor="white", fontsize=9, framealpha=0.85)
        self.redraw_now_if_visible()

    def _toggle_pause(self):
        self._paused = not self._paused
        if self._paused:
            self.btn_pause.setText("▶  繼續")
            self.btn_pause.setStyleSheet("QPushButton { background:#1B3A1B; color:#66BB6A; border:1px solid #2E7D32; border-radius:4px; padding:5px 14px; }")
        else:
            self.btn_pause.setText("⏸  暫停")
            self.btn_pause.setStyleSheet("QPushButton { background:#1E1E1E; color:#E0E0E0; border:1px solid #444; border-radius:4px; padding:5px 14px; }QPushButton:hover { background:#2A2A2A; }")

    def _clear_data(self):
        for dq in self._data.values(): dq.clear()
        for lbl in self._val_labels.values(): lbl.setText("--")
        self._redraw()

    def push_stats(self, stats: dict):
        if self._paused: return
        for name, cfg in self.SERIES.items():
            val = stats.get(cfg["stat_key"], 0.0)
            self._data[name].append(float(val) if val is not None else 0.0)
        self._redraw()

    def _redraw(self):
        n = self._buf_size
        ax = self.ax
        y_all = []

        for name, line in self._lines.items():
            buf = list(self._data[name])
            recent = buf[-n:] if len(buf) > n else buf
            if not recent:
                line.set_data([], [])
                continue
            xs = list(range(len(recent)))
            line.set_data(xs, recent)
            y_all.extend(recent)

            v = recent[-1]
            key = self.SERIES[name]["stat_key"]
            if key == "H": txt = f"{v:.1f}°"
            elif key in ("S", "L"): txt = f"{v:.1f}%"
            else: txt = f"{v:.1f}"
            self._val_labels[name].setText(txt)

        if y_all:
            ymin, ymax = min(y_all), max(y_all)
            pad = max((ymax - ymin) * 0.12, 2.0)
            ax.set_ylim(ymin - pad, ymax + pad)

        total = max(len(list(self._data["Intensity"])), 1)
        ax.set_xlim(0, max(min(n, total) - 1, 1))
        self.request_redraw()


# ─────────────────────  NTUCurvePage  ─────────────────────────

class NTUCurvePage(ThrottledRedrawMixin, QWidget):
    """單一指標的 NTU 標準曲線比對頁面"""

    METRICS = ["Intensity", "Luminance", "R", "G", "B", "H", "S"]
    NTU_VALS = sorted(NTUstandard.STANDARD_DB.keys())

    STAT_KEY = {
        "Intensity": "Intensity", "Luminance": "L",
        "R": "R", "G": "G", "B": "B", "H": "H", "S": "S",
    }

    METRIC_COLORS = {
        "Intensity": "#EF9F27", "Luminance": "#D85A30",
        "R": "#E24B4A", "G": "#1D9E75", "B": "#378ADD",
        "H": "#A855F7", "S": "#EC4899",
    }

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._current_metric = "Intensity"
        self._current_ntu    = None
        self._current_stats  = {}
        self._tol_pct        = 10.0
        self._setup_ui()
        self._redraw_chart()

    def _setup_ui(self):
        self.setStyleSheet("background-color: #121212; color: #E0E0E0;")
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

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
                f"QPushButton {{ background:#1E1E1E; color:#AAA; border:1px solid #444; border-radius:4px; padding:0 10px; font-size:13px; }}"
                f"QPushButton:checked {{ background:{color}22; color:{color}; border:1.5px solid {color}; font-weight:bold; }}"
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
        self.spin_tol.setStyleSheet("QSpinBox { background:#1E1E1E; color:#E0E0E0; border:1px solid #444; padding:3px; }")
        self.spin_tol.valueChanged.connect(self._on_tol_changed)
        top_bar.addWidget(self.spin_tol)
        root.addLayout(top_bar)

        self.figure = Figure(facecolor="#121212", tight_layout={"pad": 1.5})
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("background:#121212;")
        self.canvas.setMinimumHeight(280)
        self._init_redraw_throttle()
        root.addWidget(self.canvas, 3)

        overall_bar = QHBoxLayout()
        self.lbl_overall = QLabel("等待比對中…")
        self.lbl_overall.setAlignment(Qt.AlignCenter)
        self.lbl_overall.setStyleSheet("font-size:15px; font-weight:bold; color:#666; padding:6px; border:1px solid #333; border-radius:6px;")
        overall_bar.addWidget(self.lbl_overall)
        root.addLayout(overall_bar)

    def _on_metric_click(self, metric: str):
        self._current_metric = metric
        for m, btn in self._metric_btns.items():
            btn.setChecked(m == metric)
        self._redraw_chart()

    def _on_tol_changed(self, val: int):
        self._tol_pct = float(val)
        self._redraw_chart()

    def update_measurement(self, ntu: Optional[int], stats: dict):
        self._current_ntu   = ntu
        self._current_stats = stats
        self._update_dot()

    def _redraw_chart(self):
        m        = self._current_metric
        tol      = self._tol_pct
        db       = NTUstandard.STANDARD_DB
        ntu_x    = self.NTU_VALS
        std_vals = [db[n][m] for n in ntu_x]
        upper    = [v * (1 + tol / 100) for v in std_vals]
        lower    = [v * (1 - tol / 100) for v in std_vals]
        color    = self.METRIC_COLORS[m]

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

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        self.ax = ax
        ax.set_facecolor("#1A1A1A")
        ax.tick_params(colors="#666", labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor("#2E2E2E")
        ax.set_xlabel("WBC", color="#666", fontsize=9)
        ax.set_ylabel(m, color="#666", fontsize=9)
        ax.set_title(f"{m}  vs  WBC 標準曲線", color="#CCC", fontsize=11, pad=8)
        ax.grid(axis="y", color="#252525", linewidth=0.6, linestyle="--")
        ax.grid(axis="x", color="#252525", linewidth=0.4, linestyle="--")

        ax.fill_between(x_fine, y_lo, y_up, color=color, alpha=0.13, linewidth=0)
        ax.plot(x_fine, y_up, color=color, alpha=0.35, linewidth=1, linestyle="--")
        ax.plot(x_fine, y_lo, color=color, alpha=0.35, linewidth=1, linestyle="--")

        ax.plot(x_fine, y_fine, color=color, linewidth=2.2, label=f"{m} 標準曲線")
        ax.scatter(ntu_x, std_vals, color=color, s=55, zorder=5, edgecolors="white", linewidths=1.0)
        for nx, ny in zip(ntu_x, std_vals):
            ax.axvline(nx, color="#333", lw=0.8, ls=":")
            ax.annotate(f"{int(nx)}", xy=(nx, ny), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color="#888")

        self._dot, = ax.plot([], [], 'o', color="#FFFFFF", ms=11, zorder=8, markeredgecolor=color, markeredgewidth=2.5, label="量測值")
        self._vline = ax.axvline(x=-9999, color="#FFFFFF", lw=1.0, ls="--", alpha=0.4, zorder=7)
        self._hline = ax.axhline(y=-9999, color="#FFFFFF", lw=1.0, ls="--", alpha=0.4, zorder=7)
        self._ann   = ax.text(-9999, -9999, "", color="#FFF", fontsize=9, ha="left", va="bottom", bbox=dict(boxstyle="round,pad=0.3", facecolor="#1E1E1E", edgecolor=color, alpha=0.88), zorder=9)

        pad_x   = ntu_x[-1] * 0.08
        y_range = max(y_up) - min(y_lo)
        ax.set_xlim(-pad_x, ntu_x[-1] + pad_x)
        ax.set_ylim(min(y_lo) - y_range * 0.12, max(y_up) + y_range * 0.12)

        ax.legend(loc="upper left", facecolor="#1C1C1C", edgecolor="#3A3A3A", labelcolor="white", fontsize=9, framealpha=0.85)
        self.redraw_now_if_visible()

        if self._current_stats:
            self._update_dot()

    def _update_dot(self):
        if not self._current_stats or not hasattr(self, '_x_fine'): return
        m        = self._current_metric
        stat_key = self.STAT_KEY[m]
        meas     = self._current_stats.get(stat_key)
        if meas is None: return
        meas     = float(meas)

        best_idx = int(np.argmin(np.abs(self._y_fine - meas)))
        est_ntu  = float(self._x_fine[best_idx])

        if self._current_ntu is not None:
            plot_x   = float(self._current_ntu)
            ntu_lbl  = f"WBC {self._current_ntu}"
        else:
            plot_x   = est_ntu
            ntu_lbl  = f"WBC ≈ {est_ntu:.1f}"

        if plot_x <= 10: severity = "正常"
        elif plot_x <= 100: severity = "偏高"
        else: severity = "過高"

        ntu_lbl += f" 【{severity}】"
        dot_c = "#00DC00" if plot_x <= 10 else ("#FFFF00" if plot_x <= 100 else "#FF4040")

        self._dot.set_data([plot_x], [meas])
        self._dot.set_markeredgecolor(dot_c)
        self._vline.set_xdata([plot_x])
        self._hline.set_ydata([meas])
        
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        self._ann.set_position((plot_x + (xlim[1] - xlim[0]) * 0.02, meas + (ylim[1] - ylim[0]) * 0.03))
        self._ann.set_text(f"量測值: {meas:.2f}\n{ntu_lbl}")
        self._ann.get_bbox_patch().set_edgecolor(dot_c)
        self.request_redraw()

        icon = "🟢" if plot_x <= 10 else ("🟡" if plot_x <= 100 else "🔴")
        self.lbl_overall.setText(f"{icon}  {ntu_lbl}  ｜  量測值: {meas:.2f}")
        self.lbl_overall.setStyleSheet(f"font-size:15px; font-weight:bold; color:{dot_c}; padding:8px; border:2px solid {dot_c}; border-radius:6px;")

# ─────────────────────  ComprehensiveAnalysisPage  ─────────────────────────

class ComprehensiveAnalysisPage(ThrottledRedrawMixin, QWidget):
    """
    綜合預測分析頁面
    結合 Intensity, Luminance, R, G, B, H, S 的自訂權重，進行正規化預測
    """
    
    METRICS = ["Intensity", "Luminance", "R", "G", "B", "H", "S"]
    STAT_KEY = {
        "Intensity": "Intensity", "Luminance": "L",
        "R": "R", "G": "G", "B": "B", "H": "H", "S": "S"
    }
    NTU_VALS = sorted(NTUstandard.STANDARD_DB.keys())

    def __init__(self, parent=None):
        super().__init__(parent)
        self.weights = {
            "Intensity": 0.30, "G": 0.20, "B": 0.20,
            "Luminance": 0.15, "R": 0.05, "H": 0.05, "S": 0.05
        }
        self._current_stats = {}
        # 最近一次的預測結果 (預測值, 嚴重程度, 顏色)，給監看欄顯示精簡版
        self.last_estimate = None
        self._setup_ui()
        self._redraw_chart()

    def _setup_ui(self):
        self.setStyleSheet("background-color: #121212; color: #E0E0E0;")
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(12, 10, 12, 10)
        main_layout.setSpacing(10)

        left_panel = QFrame()
        left_panel.setFixedWidth(280)
        left_panel.setStyleSheet("QFrame { background: #1C1C1C; border: 1px solid #333; border-radius: 6px; }")
        left_layout = QVBoxLayout(left_panel)
        
        title_lbl = QLabel("🧪 綜合預測權重設定")
        title_lbl.setStyleSheet("font-size: 16px; font-weight: bold; color: #378ADD; border: none;")
        title_lbl.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(title_lbl)
        
        desc_lbl = QLabel("為每個特徵設定 0.0 ~ 1.0 的權重\n系統將自動進行正規化並畫出綜合曲線。")
        desc_lbl.setStyleSheet("color: #888; font-size: 12px; border: none;")
        desc_lbl.setWordWrap(True)
        left_layout.addWidget(desc_lbl)
        left_layout.addSpacing(10)
        
        self.spinboxes = {}
        grid = QGridLayout()
        grid.setSpacing(8)
        for i, m in enumerate(self.METRICS):
            lbl = QLabel(m)
            lbl.setStyleSheet("font-weight: bold; color: #CCC; border: none;")
            sp = QDoubleSpinBox()
            sp.setRange(0.0, 1.0)
            sp.setSingleStep(0.05)
            sp.setValue(self.weights[m])
            sp.setStyleSheet("QDoubleSpinBox { background: #2A2A2A; color: #FFF; border: 1px solid #555; padding: 4px; }")
            sp.valueChanged.connect(self._on_weight_changed)
            grid.addWidget(lbl, i, 0)
            grid.addWidget(sp, i, 1)
            self.spinboxes[m] = sp
            
        left_layout.addLayout(grid)
        
        self.lbl_sum = QLabel("目前總權重: 1.00")
        self.lbl_sum.setStyleSheet("color: #00DC00; font-weight: bold; border: none; padding-top: 10px;")
        left_layout.addWidget(self.lbl_sum)
        left_layout.addStretch()

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.figure = Figure(facecolor="#121212", tight_layout={"pad": 1.5})
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("background:#121212;")
        right_layout.addWidget(self.canvas, 1)
        self._init_redraw_throttle()

        self.lbl_pred_result = QLabel("等待綜合預測中...")
        self.lbl_pred_result.setAlignment(Qt.AlignCenter)
        self.lbl_pred_result.setStyleSheet("font-size: 18px; font-weight: bold; color: #FFF; background-color: #222; padding: 12px; border: 1px solid #444; border-radius: 8px;")
        right_layout.addWidget(self.lbl_pred_result, 0)

        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, 1)

    def _on_weight_changed(self):
        total = sum(sp.value() for sp in self.spinboxes.values())
        for m, sp in self.spinboxes.items(): self.weights[m] = sp.value()
            
        if total > 0:
            self.lbl_sum.setText(f"目前總權重: {total:.2f}")
            self.lbl_sum.setStyleSheet("color: #00DC00; font-weight: bold; border: none; padding-top: 10px;")
        else:
            self.lbl_sum.setText("總權重不能為 0！")
            self.lbl_sum.setStyleSheet("color: #FF4040; font-weight: bold; border: none; padding-top: 10px;")
        self._redraw_chart()

    def get_weights(self) -> dict: return self.weights.copy()
    def set_weights(self, new_weights: dict):
        # 逐一 setValue() 時每個 spinbox 都會發出 valueChanged，觸發一次
        # 整張圖重建；載入設定時 3 站合計會多重建 9 次。先擋住訊號，全部
        # 設定完再統一重建一次。
        for m, val in new_weights.items():
            if m in self.spinboxes:
                sp = self.spinboxes[m]
                sp.blockSignals(True)
                sp.setValue(val)
                sp.blockSignals(False)
        self._on_weight_changed()

    def _normalize_value(self, m: str, val: float) -> float:
        db = NTUstandard.STANDARD_DB
        keys = sorted(db.keys())
        v0   = db[keys[0]][m]
        vmax = db[keys[-1]][m]
        diff = vmax - v0
        if abs(diff) < 1e-4: diff = 1e-4 if diff >= 0 else -1e-4
        return (val - v0) / diff * 100.0

    def _calculate_comprehensive_score(self, source_dict) -> float:
        total_weight = sum(self.weights.values())
        if total_weight <= 0: return 0.0
            
        score = 0.0
        for m in self.METRICS:
            w = self.weights[m]
            if w == 0: continue
            val = source_dict.get(self.STAT_KEY[m])
            if val is not None:
                score += w * self._normalize_value(m, float(val))
        return score / total_weight

    def _redraw_chart(self):
        db = NTUstandard.STANDARD_DB
        ntu_x = self.NTU_VALS
        
        self.std_scores = []
        for nx in ntu_x:
            mock_stats = {self.STAT_KEY[m]: db[nx][m] for m in self.METRICS}
            self.std_scores.append(self._calculate_comprehensive_score(mock_stats))

        x_fine = np.linspace(ntu_x[0], ntu_x[-1], 400)
        if _HAS_SCIPY:
            from scipy.interpolate import CubicSpline
            cs = CubicSpline(ntu_x, self.std_scores)
            y_fine = cs(x_fine)
        else:
            y_fine = np.interp(x_fine, ntu_x, self.std_scores)

        self._x_fine = x_fine
        self._y_fine = y_fine

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        self.ax = ax
        ax.set_facecolor("#1A1A1A")
        ax.tick_params(colors="#666", labelsize=9)
        for sp in ax.spines.values(): sp.set_edgecolor("#2E2E2E")
        
        ax.set_xlabel("WBC", color="#CCC", fontsize=10)
        ax.set_ylabel("綜合預測分數 (0~100 基準)", color="#CCC", fontsize=10)
        ax.set_title("加權預測模型曲線 (WBC)", color="#378ADD", fontsize=12, pad=10)
        ax.grid(axis="y", color="#252525", linewidth=0.6, linestyle="--")
        ax.grid(axis="x", color="#252525", linewidth=0.4, linestyle="--")

        ax.plot(x_fine, y_fine, color="#378ADD", linewidth=2.5, label="綜合標準曲線")
        ax.scatter(ntu_x, self.std_scores, color="#378ADD", s=60, zorder=5, edgecolors="white", linewidths=1.5)
        
        for nx, ny in zip(ntu_x, self.std_scores):
            ax.axvline(nx, color="#333", lw=0.8, ls=":")
            ax.annotate(f"{int(nx)}", xy=(nx, ny), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9, color="#AAA")

        self._dot, = ax.plot([], [], 'o', color="#FFFFFF", ms=12, zorder=8, markeredgecolor="#FF4040", markeredgewidth=2.5)
        self._vline = ax.axvline(x=-9999, color="#FF4040", lw=1.5, ls="--", alpha=0.6, zorder=7)
        self._hline = ax.axhline(y=-9999, color="#FF4040", lw=1.5, ls="--", alpha=0.6, zorder=7)
        
        y_range = max(self.std_scores) - min(self.std_scores) if self.std_scores else 100
        pad_y = max(y_range * 0.15, 10)
        ax.set_xlim(-15, ntu_x[-1] + 20)
        ax.set_ylim(min(self.std_scores) - pad_y, max(self.std_scores) + pad_y)

        ax.legend(loc="upper left", facecolor="#1C1C1C", edgecolor="#3A3A3A", labelcolor="white")
        self.redraw_now_if_visible()

        if self._current_stats: self.update_measurement(self._current_stats)

    def update_measurement(self, stats: dict):
        if sum(self.weights.values()) <= 0 or not stats: return
        self._current_stats = stats
        live_score = self._calculate_comprehensive_score(stats)

        best_idx = int(np.argmin(np.abs(self._y_fine - live_score)))
        est_ntu = float(self._x_fine[best_idx])

        self._dot.set_data([est_ntu], [live_score])
        self._vline.set_xdata([est_ntu])
        self._hline.set_ydata([live_score])
        self.request_redraw()

        if est_ntu <= 10: severity, c = "正常", "#00DC00"
        elif est_ntu <= 100: severity, c = "偏高", "#FFFF00"
        else: severity, c = "過高", "#FF4040"
        self.last_estimate = (est_ntu, severity, c)

        self.lbl_pred_result.setText(f"當前綜合分數: {live_score:.1f}  ➤  預測 WBC: {est_ntu:.1f} 【{severity}】")
        self.lbl_pred_result.setStyleSheet(f"font-size: 18px; font-weight: bold; color: {c}; background-color: #1A1A1A; padding: 12px; border: 2px solid {c}; border-radius: 8px;")

# ─────────────────────  CameraStationWidget（單一偵測站）───────

# 第二層分頁（分析圖表內的站台/圖表分頁）共用樣式
SUB_TAB_STYLE = """
    QTabWidget::pane  { border: none; background: #121212; }
    QTabBar::tab {
        background: #1E1E1E; color: #888;
        padding: 8px 18px; border: none;
        border-bottom: 2px solid transparent; font-size: 14px; font-weight: bold;
    }
    QTabBar::tab:selected {
        color: #FFFFFF; border-bottom: 2px solid #378ADD; background: #121212;
    }
    QTabBar::tab:hover { color: #CCC; background: #252525; }
"""

class CameraStationWidget(QWidget):
    """一個獨立的相機偵測站：連線／ROI／即時統計／NTU比對／綜合預測／記錄。
    由 MainWindow 建立 3 個實例（station_id=1/2/3），彼此完全獨立。"""

    # 相機連線狀態變化通知（station_id, 狀態文字）。給啟動器（launcher.py）
    # 的載入畫面訂閱用，讓「載入相機」這段實際耗時也能顯示在載入 UI 上，
    # 而不是使用者看著一個已經關閉進度條的視窗發呆等相機連上。
    camera_status_changed = pyqtSignal(int, str)

    # class-level（跨站共用）：是否有站正在自動連線流程（掃描/開關相機）中。
    # 真正的根因在這裡——scan_cameras()/open_camera() 裡都會呼叫
    # QApplication.processEvents() 保持畫面回應，但這會讓「其他站已經到期
    # 的自動連線計時器」重入（re-entrant）插隊執行：於是 3 站的自動連線
    # 實際上會互相疊在一起搶著開關同一批相機，而不是預期中的依序執行，
    # 每次執行結果哪一站會失敗完全看時序運氣。用這把鎖把自動連線流程
    # （掃描＋冷卻＋開啟）序列化：同一時間只允許一站在動相機，其餘站的
    # 計時器就算被重入插隊也只會看到鎖已被佔用、稍後重試，不會真的去
    # 動相機。
    _auto_connect_busy: bool = False

    # 等待其他站讓出 _auto_connect_busy 的重試上限（每次間隔 300ms，
    # 約 30 秒）。有上限才不會在鎖卡住時變成永不停止的計時器迴圈。
    _AUTO_CONNECT_MAX_RETRIES: int = 100

    # class-level（跨站共用）：記錄目前哪些相機裝置編號已被某一站連線佔用，
    # 讓其他站掃描/自動連線時直接跳過，避免對已被獨佔的裝置重複開啟造成
    # DirectShow 底層不穩定（曾實測導致其他站讀取影像持續失敗）。
    _claimed_indices: set = set()

    # class-level（跨站共用）：掃描結果快取。3 站各自 auto_connect() 時若都
    # 重新探測全部裝置編號，等於同一組開啟/讀取/釋放的動作在啟動時被重複
    # 做了 3 次——實測發現這種頻繁開關 MSMF 攝影機的行為會伴隨系統執行緒數
    # 持續飆高（曾觀察到高達 90 個），懷疑是 MSMF 內部非同步管線的執行緒
    # 沒有隨著每次開關正確回收。啟動時的自動掃描改成只做一次、3 站共用結果；
    # 使用者手動按「掃描相機」時才強制重新探測（例如剛插上新相機的情況）。
    _scan_cache: Optional[list] = None

    def __init__(self, station_id: int, parent=None):
        super().__init__(parent)
        self.station_id = station_id
        self.setStyleSheet("background-color: #121212; color: #E0E0E0;")

        self.cam           = None
        self._connected_idx = None  # 目前連線的實體裝置編號（用於跨站佔用登記）
        self.is_streaming  = False
        self.stream_thread = None
        self._last_frame_time = 0.0
        # 由 MainWindow 於建立「NTU 總覽」分頁後接上：讓本站的即時量測同步
        # 推播到總覽頁對應的 NTUCurvePage，讓使用者不用切分頁就能同時看 3 站。
        self._overview_ntu_page = None

        # ── 效能診斷（暫時加入，用於排查多站同時運作時介面延遲的問題）──
        # 每隔約 2 秒把本站 update_ui() 的實際呼叫頻率與平均/最長耗時印到
        # 終端機，方便判斷卡頓是不是圖表重繪佔用主執行緒造成的。
        self._perf_call_count = 0
        self._perf_total_ms   = 0.0
        self._perf_max_ms     = 0.0
        self._perf_last_report = time.time()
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
        self._save_dir       = ""  # 自訂儲存路徑

        # 錄製 session 狀態（原本只在 _start_recording() 才第一次賦值，
        # 這裡先初始化避免潛在的 AttributeError）
        self._session_dir    = None
        self._summary_path   = None
        self._shot_count     = 0
        self._shot_error_logged = False
        self._start_time     = None
        self._sums           = {}
        self._valid_counts   = {}

        self._auto_connect_retries = 0

        self._setup_ui()
        self.camera_status_changed.connect(lambda _sid, status: self._update_conn_badge(status))

        QTimer.singleShot(100, self.load_config)
        # 3 站的自動連線稍微錯開時間；真正保證「同一時間只有一站在動相機」
        # 的是 _auto_connect_busy 這把鎖（後到的站會每 300ms 重試），所以
        # 這裡不需要再刻意拉長間隔，否則相機連得再快也得空等計時器到期。
        QTimer.singleShot(300 + (self.station_id - 1) * 300, self.auto_connect)

    def _config_path(self) -> str:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f"default_station{self.station_id}.json")

    def _setup_ui(self):
        """本站在主視窗「即時監看」頁裡佔一欄：標題列、即時畫面、曝光/白平衡、
        光強與預測值。開始前才調的設定（連線、解析度、ROI、記錄…）收進
        ⚙ 設定視窗；分析圖表放在 analysis_tabs，由 MainWindow 放進「分析圖表」分頁。"""
        # ── 分析圖表（不放在本欄裡，交給 MainWindow 擺放）──
        self.chart_page = ChartPage()
        self.ntu_curve_page = NTUCurvePage()
        self.comp_analysis_page = ComprehensiveAnalysisPage()
        self.analysis_tabs = QTabWidget()
        self.analysis_tabs.setStyleSheet(SUB_TAB_STYLE)
        self.analysis_tabs.addTab(self.comp_analysis_page, "🧪  綜合預測分析")
        self.analysis_tabs.addTab(self.ntu_curve_page, "📊  單一 NTU 曲線")
        self.analysis_tabs.addTab(self.chart_page,     "📈  即時折線圖")

        # ── ⚙ 設定視窗：非模態，開著也能繼續看畫面、拖曳 ROI ──
        self.settings_dialog = QDialog(self)
        self.settings_dialog.setWindowTitle(f"站台 {self.station_id} 設定")
        self.settings_dialog.setModal(False)
        self.settings_dialog.resize(460, 820)
        settings_panel = QWidget()
        settings_layout = QVBoxLayout(settings_panel)
        settings_layout.setSpacing(6)
        settings_layout.addWidget(self._build_camera_group())
        settings_layout.addWidget(self._build_stats_group())
        settings_layout.addWidget(self._build_ctrl_group())
        settings_layout.addWidget(self._build_roi_group())
        settings_layout.addWidget(self._build_record_group())
        settings_layout.addStretch()
        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setWidget(settings_panel)
        settings_scroll.setStyleSheet("QScrollArea { border: none; }")
        dlg_layout = QVBoxLayout(self.settings_dialog)
        dlg_layout.setContentsMargins(0, 0, 0, 0)
        dlg_layout.addWidget(settings_scroll)

        # ── 監看欄 ──
        self.setObjectName("stationColumn")
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        header = QHBoxLayout()
        lbl_title = QLabel(f"站台 {self.station_id}")
        lbl_title.setStyleSheet("color: #90CAF9; font-size: 18px; font-weight: bold;")
        header.addWidget(lbl_title)
        self.lbl_conn = QLabel()
        header.addWidget(self.lbl_conn)
        header.addStretch()
        self.lbl_rec_badge = QLabel()
        self.lbl_rec_badge.setStyleSheet("color: #FF5252; font-weight: bold;")
        header.addWidget(self.lbl_rec_badge)
        self.lbl_mode_hint = QLabel()
        header.addWidget(self.lbl_mode_hint)
        self.btn_settings = QPushButton("⚙ 設定")
        self.btn_settings.setStyleSheet("padding: 4px 10px;")
        self.btn_settings.clicked.connect(self.open_settings)
        header.addWidget(self.btn_settings)
        root_layout.addLayout(header)

        self.image_label = ROIDrawLabel("無影像")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: #000; border: 2px solid #555;")
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image_label.setMinimumSize(320, 240)
        self.image_label.roi_selected.connect(self.on_roi_dragged)
        root_layout.addWidget(self.image_label, 1)

        # 曝光/白平衡：改值就直接套用到相機（不用再按「設置」）。連按
        # 「+」「−」時用計時器合併成最後一次再送，避免一直對相機下指令。
        self._exposure_timer = QTimer(self, singleShot=True, interval=200)
        self._exposure_timer.timeout.connect(self.set_exposure)
        self._wb_timer = QTimer(self, singleShot=True, interval=200)
        self._wb_timer.timeout.connect(self.set_white_balance)

        ctrl_row = QHBoxLayout()
        self.spin_exposure = self._stepper(ctrl_row, "曝光", -15, 0, 1, -4, self._exposure_timer)
        ctrl_row.addSpacing(12)
        self.spin_wb = self._stepper(ctrl_row, "白平衡", 2000, 10000, 100, 4600, self._wb_timer, suffix=" K")
        ctrl_row.addStretch()
        root_layout.addLayout(ctrl_row)

        readout = QHBoxLayout()
        self.lbl_intensity = QLabel("光強: --")
        self.lbl_intensity.setStyleSheet("color: #FFD700; font-size: 16px; font-weight: bold;")
        readout.addWidget(self.lbl_intensity)
        readout.addStretch()
        self.lbl_pred_brief = QLabel("預測 WBC: --")
        self.lbl_pred_brief.setStyleSheet("color: #AAA; font-size: 16px; font-weight: bold;")
        readout.addWidget(self.lbl_pred_brief)
        root_layout.addLayout(readout)

        # 檔名前綴放在監看欄最下方，三站一眼看得到、直接改，不用逐站開 ⚙ 設定
        fn_row = QHBoxLayout()
        fn_row.addWidget(QLabel("檔名"))
        self.edit_filename = QLineEdit("measurement")
        self.edit_filename.setPlaceholderText("measurement")
        self.edit_filename.setToolTip("記錄檔名前綴，開始記錄時套用（檔名 = 前綴_日期_時間）")
        self.edit_filename.setStyleSheet("font-size: 14px; padding: 3px;")
        fn_row.addWidget(self.edit_filename, 1)
        root_layout.addLayout(fn_row)
        # 檔名改完自動存檔（只動 filename_prefix，其他參數仍要按「💾 參數保留」）。
        # 連續打字用計時器合併，停 0.5 秒才寫；textEdited 只在使用者輸入時觸發，
        # load_config() 的 setText() 不會又寫回去。
        self._filename_save_timer = QTimer(self, singleShot=True, interval=500)
        self._filename_save_timer.timeout.connect(self._save_filename_prefix)
        self.edit_filename.textEdited.connect(lambda _t: self._filename_save_timer.start())
        self.edit_filename.editingFinished.connect(self._save_filename_prefix)

        self._on_mode_change(True)
        self._update_conn_badge()

    def _stepper(self, layout, label, lo, hi, step, val, apply_timer, suffix=""):
        """「標籤 − [數值] +」一組；回傳中間的 QSpinBox。"""
        layout.addWidget(QLabel(label))
        sp = QSpinBox()
        sp.setRange(lo, hi); sp.setSingleStep(step); sp.setValue(val); sp.setSuffix(suffix)
        sp.setButtonSymbols(QAbstractSpinBox.NoButtons)
        sp.setAlignment(Qt.AlignCenter)
        sp.setKeyboardTracking(False)  # 手動輸入時按 Enter 才算數
        sp.setMinimumWidth(70)
        sp.setStyleSheet("font-size: 15px; font-weight: bold; padding: 3px;")
        sp.valueChanged.connect(lambda _v: apply_timer.start())
        # stepBy() 會把數字反白選取，按完 −/+ 後取消選取，畫面比較乾淨
        btn_minus = QPushButton("−"); btn_minus.clicked.connect(lambda: (sp.stepDown(), sp.lineEdit().deselect()))
        btn_plus  = QPushButton("+"); btn_plus.clicked.connect(lambda: (sp.stepUp(), sp.lineEdit().deselect()))
        for b in (btn_minus, btn_plus):
            b.setFixedSize(30, 30)
            b.setStyleSheet("font-size: 16px; font-weight: bold;")
        layout.addWidget(btn_minus); layout.addWidget(sp); layout.addWidget(btn_plus)
        return sp

    def open_settings(self):
        self.settings_dialog.show()
        self.settings_dialog.raise_()
        self.settings_dialog.activateWindow()

    def _update_conn_badge(self, status: str = ""):
        """標題列的連線狀態。status 是 camera_status_changed 的過程訊息
        （連接中、自動連線失敗），其餘情況依目前相機/讀取狀態決定。"""
        if self.cam is not None and self.cam.isOpened():
            text, color = ("● 讀取中", "#4CAF50") if self.is_streaming else ("● 已連線（未讀取）", "#FFA726")
        elif status and status != "已連線":
            text, color = f"○ {status}", ("#FF5252" if "失敗" in status else "#FFA726")
        else:
            text, color = "○ 未連線", "#888"
        self.lbl_conn.setText(text)
        self.lbl_conn.setStyleSheet(f"color: {color}; font-weight: bold; padding-left: 8px;")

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
        self.btn_scan.clicked.connect(self._on_scan_button_clicked)
        row.addWidget(self.combo_cams, 1)
        row.addWidget(self.btn_scan)

        self.btn_hw_settings = QPushButton("⚙️ 硬體設定")
        self.btn_hw_settings.setEnabled(False)
        self.btn_hw_settings.clicked.connect(self.open_hw_settings)
        row.addWidget(self.btn_hw_settings)

        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("解析度:"))
        self.combo_res = QComboBox()
        self.combo_res.setEnabled(False)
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
        self.lbl_main.setStyleSheet("font-size: 13px; font-weight: bold; padding: 2px; border: 1px solid #444; border-radius: 4px;")
        lay.addWidget(self.lbl_main, 0, 0, 1, 2)

        def lbl(t): return QLabel(t)

        self.lbl_r = lbl("R: --"); self.lbl_h = lbl("H: --°")
        self.lbl_g = lbl("G: --"); self.lbl_s = lbl("S: --%")
        self.lbl_b = lbl("B: --"); self.lbl_l = lbl("亮度: --")
        # 光強顯示在監看欄畫面下方（見 _setup_ui）
        self.lbl_exposure = lbl("曝光: --")
        self.lbl_wb  = lbl("WB: --")
        self.lbl_res = lbl("解析度: --")
        self.lbl_fps = lbl("FPS: --")
        self.lbl_roi_mode = lbl("分析模式: 全圖")
        self.lbl_roi_mode.setStyleSheet("color: #90CAF9;")
        self.lbl_ntu_status = lbl("NTU 比對: (未啟用)")
        self.lbl_ntu_status.setStyleSheet("color: #90CAF9; font-weight: bold;")

        widgets = [
            self.lbl_r, self.lbl_h, self.lbl_g, self.lbl_s, self.lbl_b, self.lbl_l,
            self.lbl_exposure, self.lbl_wb,
            self.lbl_res, None, self.lbl_roi_mode, None,
            self.lbl_ntu_status, None, self.lbl_fps, None,
        ]
        row = 1
        for i in range(0, len(widgets), 2):
            left_w  = widgets[i]
            right_w = widgets[i+1] if i+1 < len(widgets) else None
            if left_w: lay.addWidget(left_w, row, 0, 1, 1 if right_w else 2)
            if right_w: lay.addWidget(right_w, row, 1)
            row += 1

        for i in range(lay.count()):
            w = lay.itemAt(i).widget()
            if isinstance(w, QLabel) and not w.styleSheet(): w.setStyleSheet("font-size: 13px; padding: 3px;")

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

        # 曝光/白平衡在監看欄畫面下方調整（見 _setup_ui），這裡只留 FPS。
        self.spin_fps      = row_spin("目標 FPS:",    1, 120, 1, 5, self.set_fps)
        
        ntu_lay = QHBoxLayout()
        ntu_lay.addWidget(QLabel("NTU 比對標準:"))
        self.combo_ntu = QComboBox()
        self.combo_ntu.addItems(["不比對", "0", "20", "50", "100", "200"])
        ntu_lay.addWidget(self.combo_ntu, 1)
        lay.addLayout(ntu_lay)

        # 診斷用：暫停分析運算（NTU曲線/綜合預測/總覽的圖表重繪），
        # 只保留取像＋畫面顯示，用來排查卡頓是「取像」還是「運算」造成的。
        self.chk_pause_analysis = QCheckBox("⏸ 暫停分析運算（只保留取像+畫面顯示，排查卡頓用）")
        self.chk_pause_analysis.setStyleSheet("color: #FFA726;")
        lay.addWidget(self.chk_pause_analysis)

        self.btn_save_config = QPushButton("💾 參數保留")
        self.btn_save_config.setStyleSheet("background-color: #378ADD; color: white; font-weight: bold; padding: 6px;")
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

        grid = QGridLayout()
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

        # 儲存路徑選擇
        path_row = QHBoxLayout()
        path_row.addWidget(QLabel("儲存路徑:"))
        self.lbl_save_path = QLabel("(預設) 程式目錄/result")
        self.lbl_save_path.setStyleSheet("color: #AAA; font-size: 12px;")
        self.lbl_save_path.setWordWrap(True)
        path_row.addWidget(self.lbl_save_path, 1)
        self.btn_browse = QPushButton("瀏覽...")
        self.btn_browse.setFixedWidth(60)
        self.btn_browse.clicked.connect(self._browse_save_path)
        path_row.addWidget(self.btn_browse)
        lay.addLayout(path_row)

        lbl_fn_hint = QLabel("檔名前綴：在監看畫面各站最下方直接修改")
        lbl_fn_hint.setStyleSheet("color: #888; font-size: 12px;")
        lay.addWidget(lbl_fn_hint)

        shot_row = QHBoxLayout()
        self.chk_screenshot = QCheckBox("同時儲存截圖")
        self.chk_screenshot.setChecked(True)
        shot_row.addWidget(self.chk_screenshot)
        shot_row.addWidget(QLabel("每"))
        self.spin_shot_interval = QSpinBox(); self.spin_shot_interval.setRange(1, 9999); self.spin_shot_interval.setValue(1)
        shot_row.addWidget(self.spin_shot_interval)
        shot_row.addWidget(QLabel("筆截一張"))
        lay.addLayout(shot_row)

        self.lbl_shot_dir = QLabel("截圖位置: —")
        self.lbl_shot_dir.setStyleSheet("color: #546E7A; font-size: 11px;")
        lay.addWidget(self.lbl_shot_dir)

        self.lbl_record_status = QLabel("● 未記錄")
        self.lbl_record_status.setStyleSheet("color: #777; font-size: 13px;")
        lay.addWidget(self.lbl_record_status)

        self.lbl_record_count = QLabel("已記錄: 0 筆  |  截圖: 0 張")
        self.lbl_record_count.setStyleSheet("color: #aaa; font-size: 12px;")
        lay.addWidget(self.lbl_record_count)

        self.btn_record = QPushButton("▶ 開始記錄")
        self.btn_record.setStyleSheet("background-color: #1B5E20; color: white; font-weight: bold; padding: 6px;")
        self.btn_record.clicked.connect(self.toggle_record)
        lay.addWidget(self.btn_record)
        return grp

    def _on_mode_change(self, checked):
        # 監看欄標題列空間有限，只放簡短標示；完整說明放在 tooltip。
        if self.radio_include.isChecked():
            self.image_label.set_mode("include")
            self.lbl_mode_hint.setText("🟢 拖曳=納入")
            self.lbl_mode_hint.setToolTip("在畫面上拖曳，框出要計算的範圍（可在 ⚙ 設定切換）")
            self.lbl_mode_hint.setStyleSheet("color: #00DC00; font-size: 13px; padding: 2px 6px;")
        else:
            self.image_label.set_mode("exclude")
            self.lbl_mode_hint.setText("🔴 拖曳=排除")
            self.lbl_mode_hint.setToolTip("在畫面上拖曳，框出要忽略的範圍（可在 ⚙ 設定切換）")
            self.lbl_mode_hint.setStyleSheet("color: #FF4040; font-size: 13px; padding: 2px 6px;")

    def on_roi_dragged(self, x, y, w, h, mode):
        if mode == "include":
            self.spin_roi_x.setValue(x); self.spin_roi_y.setValue(y)
            self.spin_roi_w.setValue(w); self.spin_roi_h.setValue(h)
            self.roi_applied = True
            self.lbl_inc_info.setText(f"X{x} Y{y}  {w}×{h}")
            if self.stream_thread: self.stream_thread.set_roi(x, y, w, h, True)
            self.image_label.clear_include_rect()
        else:
            self.excl_applied = True
            self.excl_x = x; self.excl_y = y
            self.excl_w = w; self.excl_h = h
            self.lbl_exc_info.setText(f"X{x} Y{y}  {w}×{h}")
            if self.stream_thread: self.stream_thread.set_excl(x, y, w, h, True)
        self._update_roi_mode_label()

    def reset_roi(self):
        self.roi_applied = False
        self.spin_roi_x.setValue(0); self.spin_roi_y.setValue(0)
        if self.cam:
            cw, ch = int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.spin_roi_w.setValue(cw); self.spin_roi_h.setValue(ch)
        if self.stream_thread: self.stream_thread.set_roi(0, 0, 9999, 9999, False)
        self.image_label.clear_include_rect()
        self.lbl_inc_info.setText("全圖")
        self._update_roi_mode_label()

    def reset_excl(self):
        self.excl_applied = False
        if self.stream_thread: self.stream_thread.set_excl(0, 0, 0, 0, False)
        self.image_label.clear_exclude_rect()
        self.lbl_exc_info.setText("無")
        self._update_roi_mode_label()

    def _update_roi_mode_label(self):
        parts = []
        if self.roi_applied: parts.append("Include ROI")
        if self.excl_applied: parts.append("Exclude ROI")
        self.lbl_roi_mode.setText("分析模式: " + ("、".join(parts) if parts else "全圖"))

    def _on_scan_button_clicked(self, checked=False):
        """使用者手動點「掃描相機」：一定強制重新探測（例如剛插上新相機）。"""
        self.scan_cameras(force_rescan=True)

    def scan_cameras(self, force_rescan: bool = False):
        if self.cam and self.cam.isOpened():
            QMessageBox.warning(self, "錯誤", "相機使用中，請先中斷連線再掃描。")
            return

        if not force_rescan and CameraStationWidget._scan_cache is not None:
            # 沿用其他站已經探測過的結果，避免 3 站啟動時各自重複開關
            # MSMF 攝影機（實測頻繁開關會伴隨系統執行緒數持續飆高）。
            self._populate_combo_from_cache()
            return

        self.btn_scan.setEnabled(False)
        self.btn_scan.setText("掃描中...")
        QApplication.processEvents()

        logging.info(f"[Station {self.station_id}] scan_cameras() 開始 (force_rescan={force_rescan})")
        found_indices = []
        for i in range(5):
            # 已被其他站佔用的裝置編號直接跳過，不再重複開啟探測——對已被
            # 獨佔的裝置重複用編號開啟，實測會讓底層不穩定，連帶影響其他
            # 站的讀取。
            if i in CameraStationWidget._claimed_indices and i != self._connected_idx:
                continue
            # 改用 MSMF backend：DSHOW 用編號開多台相機時有已知的不可靠問題
            # （OpenCV 官方警告「can't be used to capture by index」），實測會
            # 導致多站連到同一台實體相機、畫面完全同步重複。MSMF 對「用編號
            # 開多台」的支援明顯較可靠。
            cap = cv2.VideoCapture(i, cv2.CAP_MSMF) if sys.platform == 'win32' else cv2.VideoCapture(i)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    found_indices.append(i)
                cap.release()

        CameraStationWidget._scan_cache = found_indices
        logging.info(f"[Station {self.station_id}] scan_cameras() 結束，找到裝置: {found_indices}")
        self._populate_combo_from_cache()
        self.btn_scan.setText("掃描相機")
        self.btn_scan.setEnabled(True)

    def _populate_combo_from_cache(self):
        cached = CameraStationWidget._scan_cache or []
        self.combo_cams.clear()
        # 快取裡已被其他站佔用的編號同樣要跳過（自己目前連的那個除外）。
        usable = [i for i in cached
                  if i not in CameraStationWidget._claimed_indices or i == self._connected_idx]
        for i in usable:
            self.combo_cams.addItem(f"USB Camera [{i}]")
        if not usable:
            self.combo_cams.addItem("未找到相機")

    def open_hw_settings(self):
        if self.cam and self.cam.isOpened():
            self.cam.set(cv2.CAP_PROP_SETTINGS, 1)

    def open_camera(self, silent=False):
        """silent=True 供 auto_connect() 自動連線流程使用：失敗時絕不彈出
        QMessageBox——那是模態視窗，啟動當下沒有人會去按「確定」，一旦跳出
        就會把整個單執行緒的 Qt App 卡死，其他站也會跟著動不了。自動流程
        失敗時只更新 image_label 文字與 camera_status_changed 訊號，讓使用者
        自己從下拉選單手動選相機（原本的設計意圖就是如此，只是舊版沒把
        這個路徑跟手動按鈕觸發的路徑分開）。"""
        if self.cam is not None and self.cam.isOpened():
            if self.is_streaming: self.toggle_stream()
            self.cam.release(); self.cam = None
            if self._connected_idx is not None:
                CameraStationWidget._claimed_indices.discard(self._connected_idx)
                self._connected_idx = None
            self.btn_open.setText("連線選定相機")
            self.btn_start.setEnabled(False)
            self.btn_hw_settings.setEnabled(False)
            self.btn_scan.setEnabled(True)
            self.combo_cams.setEnabled(True)
            self.combo_res.clear()
            self.combo_res.setEnabled(False)
            self.btn_apply_res.setEnabled(False)
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("無影像")
            self._update_conn_badge()
            return

        txt = self.combo_cams.currentText()
        if "未找到相機" in txt or txt == "": return

        import re
        m = re.search(r'\[(\d+)\]', txt)
        if not m: return
        idx = int(m.group(1))

        if idx in CameraStationWidget._claimed_indices:
            if not silent:
                QMessageBox.warning(self, "錯誤", f"裝置 [{idx}] 已被其他站台連線中，請改選其他相機。")
            return

        # 改用 MSMF backend（理由同 scan_cameras）。
        self.cam = (cv2.VideoCapture(idx, cv2.CAP_MSMF) if sys.platform == 'win32' else cv2.VideoCapture(idx))

        if not self.cam.isOpened():
            if not silent:
                QMessageBox.warning(self, "錯誤", "無法打開相機")
            self.cam = None
            return

        # 先切成手動曝光/白平衡（跟原本單站版本順序一致）——部分攝影機驅動
        # 若在「自動曝光/白平衡還開著」時就先讀好幾張畫面，之後才切手動模式，
        # 切換當下的色彩/曝光會劇烈跳動（實測甚至出現負片般的畫面），
        # 所以務必先設定好手動模式，再進行下面的讀取驗證。
        # 直接寫入介面上的曝光/色溫值就會切成手動（MSMF 的細節見 set_exposure()）。
        self.set_exposure()
        self.set_white_balance()
        self.cam.set(cv2.CAP_PROP_AUTOFOCUS, 0)

        # 開啟成功不代表真的能讀到畫面（DirectShow/MSMF 有時仍會回報已開啟但
        # 實際讀取持續失敗）——實際嘗試讀幾張，確認真的能拿到影格再算成功。
        # 這段迴圈在主執行緒上跑，途中持續 processEvents() 讓視窗保持回應，
        # 並顯示連線中狀態，避免使用者感覺整個程式卡住。
        self.btn_open.setEnabled(False)
        self.btn_open.setText("連線中...")
        QApplication.processEvents()
        read_ok = False
        for _ in range(10):
            ret, _frame = self.cam.read()
            if ret:
                read_ok = True
                break
            QApplication.processEvents()
            time.sleep(0.1)
            QApplication.processEvents()
        self.btn_open.setEnabled(True)
        if not read_ok:
            self.btn_open.setText("連線選定相機")
            if not silent:
                QMessageBox.warning(self, "錯誤", f"裝置 [{idx}] 已開啟但無法讀取畫面，請確認相機未被其他程式占用後重新掃描。")
            self.cam.release()
            self.cam = None
            return

        self._connected_idx = idx
        CameraStationWidget._claimed_indices.add(idx)

        cw, ch = int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._native_w, self._native_h = cw, ch
        self.spin_roi_w.setValue(cw); self.spin_roi_h.setValue(ch)

        self.combo_res.blockSignals(True)
        self.combo_res.clear()
        divisors = [1, 2, 3, 4, 6, 8, 12, 16]
        for d in divisors:
            sw, sh = cw // d, ch // d
            if sw < 160 or sh < 120: break
            label = f"{sw} × {sh}" + ("  ★ 原生" if d == 1 else f"  (1/{d})")
            self.combo_res.addItem(label, (sw, sh))
        self.combo_res.blockSignals(False)
        self.combo_res.setEnabled(True)
        self.btn_apply_res.setEnabled(True)

        # 把目前介面上的曝光/白平衡/FPS（載入自 default_station{N}.json，
        # 或使用者手動調整過的值）實際套用到攝影機——原本這裡漏掉這一步，
        # 導致載入的設定值從未真正送進攝影機。
        self.set_exposure()
        self.set_white_balance()
        self.set_fps()

        # 注意：這裡刻意不再「讀回攝影機目前數值來覆蓋介面」。實測發現
        # 部分攝影機驅動（尤其 MSMF backend）的 CAP_PROP_EXPOSURE / WB /
        # FPS 讀回功能不可靠，即使剛才的 set() 已經正確套用（畫面表現
        # 正常），get() 回傳的卻還是舊的/預設值，反而會誤導使用者以為
        # 設定沒生效。介面上顯示的就是剛剛實際送出去的值，不再被讀回覆蓋。

        self.btn_start.setEnabled(True)
        self.btn_hw_settings.setEnabled(True)
        self.btn_scan.setEnabled(False)
        self.combo_cams.setEnabled(False)
        self.btn_open.setText("中斷連線")
        self.camera_status_changed.emit(self.station_id, "已連線")

    def toggle_stream(self):
        if not self.is_streaming:
            self.stream_thread = CameraThread(self.cam, station_id=self.station_id)
            if self.roi_applied:
                self.stream_thread.set_roi(self.spin_roi_x.value(), self.spin_roi_y.value(), self.spin_roi_w.value(), self.spin_roi_h.value(), True)
            if self.excl_applied:
                self.stream_thread.set_excl(self.excl_x, self.excl_y, self.excl_w, self.excl_h, True)
            self.stream_thread.set_fps(self.spin_fps.value())
            self.stream_thread.set_output_size(getattr(self, '_output_w', None), getattr(self, '_output_h', None))
            self.stream_thread.frame_ready.connect(self.update_ui)
            self.stream_thread.start()
            self.btn_start.setText("停止讀取")
            self.is_streaming = True
        else:
            if self.stream_thread: self.stream_thread.stop(); self.stream_thread = None
            self.btn_start.setText("開始讀取")
            self.is_streaming = False
        self._update_conn_badge()

    def auto_connect(self):
        """各站優先自動連線到對應的相機編號（站台1→優先裝置0、站台2→優先裝置1、
        站台3→優先裝置2），避免多站搶同一台相機。找不到對應編號時該站保持
        未連線，由使用者手動從下拉選單挑選。

        全程不彈出對話框（見 open_camera(silent=True) 的說明），只透過
        camera_status_changed 訊號與 image_label 文字回報進度，讓啟動器
        的載入畫面、以及畫面本身都看得到「正在連相機」這段實際耗時，
        不會像之前那樣載入動畫結束後畫面卻莫名其妙又空等一段時間。

        另外，open_camera() 內會呼叫 QApplication.processEvents() 保持畫面
        回應，這會讓「其他站已經到期的 auto_connect 計時器」重入插隊執行——
        3 站的自動連線实際上會疊在一起搶著開關相機，而不是預期中的依序執行。
        用 _auto_connect_busy 把整段開啟流程序列化，避免這種情況。"""
        # 使用者可能在自動連線計時器到期前，就自己從下拉選單把這一站連好了
        # （被 _auto_connect_busy 擋住而重試時，計時器還會更晚到期）。這種
        # 情況下不但沒必要再自動連一次，open_camera() 對已開啟的相機還會
        # 變成「中斷連線」，等於把使用者剛連好的相機關掉。直接視為已完成。
        if self.cam is not None and self.cam.isOpened():
            logging.info(f"[Station {self.station_id}] auto_connect() 略過（已手動連線）")
            self.camera_status_changed.emit(self.station_id, "已連線")
            return

        if CameraStationWidget._auto_connect_busy:
            # 重試必須有上限：萬一鎖因為任何理由沒被放掉，沒有上限的
            # singleShot 會變成一個永遠停不下來的計時器迴圈（而且這一站
            # 永遠不會回報終局狀態，啟動器的載入畫面也只能靠逾時收場）。
            self._auto_connect_retries += 1
            if self._auto_connect_retries > self._AUTO_CONNECT_MAX_RETRIES:
                logging.error(f"[Station {self.station_id}] auto_connect() 等待其他站逾時"
                              f"（重試 {self._auto_connect_retries} 次），放棄自動連線")
                self.image_label.setText("自動連線逾時，請手動選擇相機")
                self.camera_status_changed.emit(self.station_id, "自動連線失敗")
                return
            logging.info(f"[Station {self.station_id}] auto_connect() 延後（其他站正在連線中）")
            QTimer.singleShot(300, self.auto_connect)
            return

        CameraStationWidget._auto_connect_busy = True
        try:
            logging.info(f"[Station {self.station_id}] auto_connect() 開始")
            self.image_label.setText("連接相機中…")
            # 啟動時不再先 scan_cameras() 探測裝置 0~4：那會把每一台相機都
            # 開啟/讀取/釋放一次（3 台實測約 7.6 秒），各站接著又要再重開
            # 自己那台，等於做兩次；剛釋放就重開還得額外等一段冷卻時間。
            # 每站要連的編號本來就固定（站 N → 裝置 N-1），直接開就好；
            # 完整的裝置清單留給使用者手動按「掃描相機」時再探測。
            self._auto_connect_open()
        except Exception:
            # 鎖原本是在 _auto_connect_open() 的 finally 裡放掉的；萬一在
            # 進入它之前就丟出例外，那個 finally 不會執行，鎖會永久卡住，
            # 其他站會一路重試到上面的次數上限都連不上。這裡自己收尾。
            logging.error(f"[Station {self.station_id}] auto_connect() 發生未預期例外", exc_info=True)
            CameraStationWidget._auto_connect_busy = False
            self.image_label.setText("自動連線失敗，請手動選擇相機")
            self.camera_status_changed.emit(self.station_id, "自動連線失敗")

    def _auto_connect_open(self):
        try:
            preferred_idx = self.station_id - 1
            logging.info(f"[Station {self.station_id}] _auto_connect_open() 開始，目標裝置=[{preferred_idx}]")
            self.camera_status_changed.emit(self.station_id, "連接相機中…")
            # 沒有先掃描，選單是空的；open_camera() 是從選單文字取裝置編號，
            # 這裡直接放入目標裝置讓它去開。裝置不存在時 VideoCapture 很快
            # 就會回報開啟失敗（實測 0.1~0.2 秒），不會拖慢啟動。
            self.combo_cams.clear()
            self.combo_cams.addItem(f"USB Camera [{preferred_idx}]")
            self.open_camera(silent=True)
            if self.cam is not None and self.cam.isOpened():
                logging.info(f"[Station {self.station_id}] 自動連線成功，裝置=[{preferred_idx}]")
                if not self.is_streaming:
                    self.toggle_stream()
            else:
                logging.warning(f"[Station {self.station_id}] 自動連線失敗，裝置=[{preferred_idx}]，"
                                 f"cam={self.cam}")
                self.combo_cams.clear()
                self.combo_cams.addItem("未找到相機")
                self.image_label.setText(f"裝置 [{preferred_idx}] 自動連線失敗，請按「掃描相機」後手動選擇")
                self.camera_status_changed.emit(self.station_id, "自動連線失敗")
        finally:
            # 不管成功、失敗、還是中途找不到裝置，都要把鎖放掉，讓下一站
            # 的自動連線（可能因為搶不到鎖而正在重試中）可以繼續。
            CameraStationWidget._auto_connect_busy = False

    def apply_resolution(self):
        if not self.cam or not self.cam.isOpened(): return
        data = self.combo_res.currentData()
        if not data: return
        target_w, target_h = data
        was_streaming = self.is_streaming
        if was_streaming: self.toggle_stream()

        if target_w == self._native_w and target_h == self._native_h: self._output_w, self._output_h = None, None
        else: self._output_w, self._output_h = target_w, target_h

        # 注意：spin_roi_w/h 代表的是「攝影機原生畫面」座標系底下的 ROI 大小
        # （CameraThread 的裁切一律套用在原生解析度的畫面上，輸出解析度只是
        # 裁切完之後才做的縮放），不應該被輸出解析度覆蓋——否則 ROI 大小會
        # 變成用「輸出解析度」的數值去裁切「原生解析度」的畫面，兩個座標系
        # 對不上，導致畫面整個跑掉或只剩一小塊。這裡故意不動 spin_roi_w/h。

        if was_streaming: self.toggle_stream()

    def set_exposure(self):
        if self.cam:
            # MSMF 沒有獨立的「自動曝光開關」：set(CAP_PROP_AUTO_EXPOSURE, v) 實際上
            # 是把曝光「數值」寫成 v。原本每次調曝光都先寫 0（= 2^0 秒，最亮），
            # 畫面會瞬間過曝、色彩跟著跳一下，才換成真正的值。CAP_PROP_EXPOSURE
            # 本身就以手動模式寫入，所以 Windows 下只寫數值。
            if sys.platform != 'win32': self.cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
            self.cam.set(cv2.CAP_PROP_EXPOSURE, float(self.spin_exposure.value()))

    def set_white_balance(self):
        if self.cam:
            # Windows 寫 CAP_PROP_TEMPERATURE 就會切成手動白平衡（見 WB_PROP）。
            # 原本寫的 AUTO_WB / WB_TEMPERATURE 在 MSMF 下都沒有作用，相機一直是
            # 自動白平衡，曝光一改變色溫就跟著重新收斂。
            if sys.platform != 'win32': self.cam.set(cv2.CAP_PROP_AUTO_WB, 0)
            self.cam.set(WB_PROP, float(self.spin_wb.value()))

    def set_fps(self):
        if self.cam:
            val = self.spin_fps.value()
            self.cam.set(cv2.CAP_PROP_FPS, float(val))
            if self.stream_thread: self.stream_thread.set_fps(val)

    def _browse_save_path(self):
        """開啟資料夾選擇對話框"""
        dir_path = QFileDialog.getExistingDirectory(self, "選擇儲存資料夾", self._save_dir or os.path.expanduser("~"))
        if dir_path:
            self._save_dir = dir_path
            # 顯示縮短的路徑
            display_path = dir_path
            if len(display_path) > 40:
                display_path = "..." + display_path[-37:]
            self.lbl_save_path.setText(display_path)
            self.lbl_save_path.setStyleSheet("color: #00DC00; font-size: 12px;")

    def toggle_record(self):
        if not self._recording: self._start_recording()
        else: self._stop_recording()

    def _start_recording(self):
        prefix = self.edit_filename.text().strip() or "measurement"
        # 使用自訂路徑或預設路徑；無論何者都再包一層站台子資料夾，
        # 確保多站同時錄製時（即使指到同一個自訂路徑、同樣的檔名前綴）也不會互相覆蓋
        if self._save_dir and os.path.isdir(self._save_dir):
            result_root = self._save_dir
        else:
            result_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        basename = f"{prefix}_{ts}"
        self._session_dir = os.path.join(result_root, f"station{self.station_id}", basename)
        os.makedirs(self._session_dir, exist_ok=True)
        csv_filename = os.path.join(self._session_dir, f"{basename}.csv")
        
        self._summary_path = os.path.join(self._session_dir, f"{basename}_summary.txt")
        self._screenshot_dir = self._session_dir if self.chk_screenshot.isChecked() else ""
        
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
            self._shot_error_logged = False
            self._start_time   = datetime.now()

            self._sums = { "R": 0.0, "G": 0.0, "B": 0.0, "H": 0.0, "S": 0.0, "L": 0.0, "Intensity": 0.0, "Exposure": 0.0, "WB": 0.0 }
            self._valid_counts = {k: 0 for k in self._sums.keys()}

            self.btn_record.setText("■ 停止記錄")
            self.edit_filename.setReadOnly(True)
            self.edit_filename.setStyleSheet("font-size: 14px; padding: 3px; color: #888;")
            self.btn_record.setStyleSheet("background-color: #B71C1C; color: white; font-weight: bold; padding: 6px;")
            self.lbl_rec_badge.setText("● 記錄中 0 筆")
            self.lbl_rec_badge.setToolTip(f"儲存位置：{self._session_dir}")
        except Exception as e:
            QMessageBox.warning(self, "記錄失敗", str(e))

    def _stop_recording(self):
        if not self._recording: return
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
                        unit = "%" if k in ("L", "S") else ("°" if k == "H" else ("K" if k == "WB" else ""))
                        label = "Intensity (光強)" if k == "Intensity" else ("Luminance (亮度)" if k == "L" else k)
                        f.write(f"{label:<18}: {avg:>10.3f} {unit}\n")
                    else:
                        f.write(f"{k:<18}: {'N/A':>10}\n")
                f.write("==================================================\n")
            logging.info(f"摘要已儲存至 {self._summary_path}")
        except Exception as e:
            logging.error(f"寫入摘要 TXT 失敗: {e}")

        if self._csv_file:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
            
        self.btn_record.setText("▶ 開始記錄")
        self.btn_record.setStyleSheet("background-color: #1B5E20; color: white; font-weight: bold; padding: 6px;")
        self.lbl_record_status.setText("● 已停止記錄")
        self.edit_filename.setReadOnly(False)
        self.edit_filename.setStyleSheet("font-size: 14px; padding: 3px;")
        self.lbl_rec_badge.setText("")

    def _write_record(self, stats: dict):
        if not self._recording or self._csv_writer is None: return
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        
        for k in self._sums.keys():
            val = stats.get(k)
            if val is not None:
                try:
                    self._sums[k] += float(val)
                    self._valid_counts[k] += 1
                except (ValueError, TypeError): pass
                    
        shot_filename = ""
        if (self.chk_screenshot.isChecked() and self._screenshot_dir and self._latest_frame is not None
                and (self._record_count % self.spin_shot_interval.value() == 0)):
            shot_name = f"frame_{self._record_count:06d}_{ts.replace(':', '-').replace(' ', '_')}.png"
            shot_path = os.path.join(self._screenshot_dir, shot_name)
            try:
                imwrite_unicode(shot_path, self._latest_frame)
                shot_filename = shot_name
                self._shot_count += 1
            except Exception:
                # 每一筆都可能失敗（例如磁碟滿），只在本次記錄第一次失敗時寫 log
                if not self._shot_error_logged:
                    logging.error(f"[Station {self.station_id}] 記錄截圖存檔失敗：{shot_path}", exc_info=True)
                    self._shot_error_logged = True

        self._csv_writer.writerow([
            ts, f"{stats['R']:.3f}", f"{stats['G']:.3f}", f"{stats['B']:.3f}",
            f"{stats['H']:.2f}", f"{stats['S']:.2f}", f"{stats['L']:.2f}",
            f"{stats['Intensity']:.3f}", f"{stats['Exposure']:.1f}" if stats['Exposure'] else "",
            f"{stats['WB']:.0f}" if stats['WB'] else "", stats["Resolution"], shot_filename
        ])
        self._record_count += 1
        self.lbl_record_count.setText(f"已記錄: {self._record_count} 筆  |  截圖: {getattr(self, '_shot_count', 0)} 張")
        self.lbl_rec_badge.setText(f"● 記錄中 {self._record_count} 筆")

    def save_snapshot(self, folder: str, ts: str) -> bool:
        """把目前最新一幀存成 folder/station{N}_{ts}.png，供主視窗「一鍵儲存」使用。"""
        if self._latest_frame is None:
            return False
        try:
            path = os.path.join(folder, f"station{self.station_id}_{ts}.png")
            imwrite_unicode(path, self._latest_frame)
            return True
        except Exception:
            logging.error(f"[Station {self.station_id}] 一鍵儲存失敗", exc_info=True)
            return False

    def make_bar(self, value: float, max_val: float = 100, width: int = 10) -> str:
        filled = max(0, min(width, int(value / max_val * width)))
        return "▓" * filled + "░" * (width - filled)

    def update_ui(self, bgr_img: np.ndarray, stats: dict):
        _perf_t0 = time.perf_counter()  # 效能診斷：本次 update_ui 起始時間
        h_img, w_img = bgr_img.shape[:2]
        self._latest_frame = bgr_img.copy()

        ntu_val_str = self.combo_ntu.currentText()
        ntu_val = int(ntu_val_str) if ntu_val_str.isdigit() else None
        analysis_paused = self.chk_pause_analysis.isChecked()

        if ntu_val is not None:
            self.lbl_ntu_status.setText(f"NTU 比對: {ntu_val}")
            self.lbl_ntu_status.setStyleSheet("color: #FFFF00; font-weight: bold; font-size: 13px; padding: 3px;")
        else:
            self.lbl_ntu_status.setText("NTU 比對: (未啟用)")
            self.lbl_ntu_status.setStyleSheet("color: #90CAF9; font-weight: bold; font-size: 13px; padding: 3px;")

        # 暫停分析運算時，略過會觸發圖表重繪的呼叫（NTU曲線/總覽/綜合預測），
        # 但取像、畫面顯示、即時數值標籤都照常運作，用來排查卡頓來源。
        if not analysis_paused:
            self.ntu_curve_page.update_measurement(ntu_val, stats)
            if self._overview_ntu_page is not None:
                self._overview_ntu_page.update_measurement(ntu_val, stats)
            self.comp_analysis_page.update_measurement(stats)
        est = self.comp_analysis_page.last_estimate
        if est is not None and not analysis_paused:
            est_val, severity, color = est
            self.lbl_pred_brief.setText(f"預測 WBC: {est_val:.1f}【{severity}】")
            self.lbl_pred_brief.setStyleSheet(f"color: {color}; font-size: 16px; font-weight: bold;")
        else:
            self.lbl_pred_brief.setText("預測 WBC: --")
            self.lbl_pred_brief.setStyleSheet("color: #AAA; font-size: 16px; font-weight: bold;")

        hex_color = "#{:02X}{:02X}{:02X}".format(int(stats['R']), int(stats['G']), int(stats['B']))
        self.lbl_main.setText(f"當前平均顏色: {hex_color}")
        self.lbl_main.setStyleSheet(f"font-size: 14px; font-weight: bold; padding: 4px; background-color: {hex_color}; color: {'#000' if stats['L']>55 else '#FFF'}; border-radius: 4px;")

        self.lbl_r.setText(f"R: {int(stats['R'])}")
        self.lbl_g.setText(f"G: {int(stats['G'])}")
        self.lbl_b.setText(f"B: {int(stats['B'])}")
        self.lbl_h.setText(f"H: {stats['H']:.0f}°")
        self.lbl_s.setText(f"S: {stats['S']:.1f}%")
        self.lbl_l.setText(f"亮度: {self.make_bar(stats['L'])} {stats['L']:.1f}%")
        self.lbl_intensity.setText(f"光強: {stats['Intensity']:.1f}")

        exp = stats['Exposure']
        self.lbl_exposure.setText(f"曝光: {exp:.1f}" if exp else "曝光: --")
        wb = stats['WB']
        self.lbl_wb.setText(f"WB: {wb:.0f}K" if wb else "WB: --")
        self.lbl_res.setText(f"解析度: {stats['Resolution']}")

        curr_time = time.time()
        if self._last_frame_time > 0: self.lbl_fps.setText(f"FPS: {1.0 / max(curr_time - self._last_frame_time, 0.001):.1f}")
        self._last_frame_time = curr_time

        now = time.time()
        interval = 1.0 / max(1, self.spin_fps.value())
        if not hasattr(self, "_last_chart_push_time"): self._last_chart_push_time = 0
        if (now - self._last_chart_push_time) >= (interval * 0.95):
            self.chart_page.push_stats(stats)
            self._write_record(stats)
            self._last_chart_push_time = now

        h, w, ch = bgr_img.shape
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb_img.data, w, h, ch * w, QImage.Format_RGB888).copy()
        cr = self.image_label.contentsRect()
        pix = QPixmap.fromImage(qimg).scaled(cr.width(), cr.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmapContext(pix, w, h)

        # ── 效能診斷收尾：累積本次耗時，每約 2 秒印一次統計到終端機 ──
        # 注意：這個 print() 含中文字，用 pythonw.exe（桌面捷徑啟動、沒有
        # 主控台）執行時 sys.stdout 是 None、用一般主控台執行時也可能因為
        # 非 UTF-8 codepage 而丟 UnicodeEncodeError——之前這裡完全沒有防護，
        # 導致每次觸發都例外，而且例外發生在下面重置計時器「之前」，
        # 造成往後每一影格都會再炸一次、永遠卡在這個壞掉的狀態，最終拖垮
        # 整個 Qt App（這正是「跑一陣子後整支程式自己關掉」的根因）。
        # 印不出來就算了，但計時器一定要照樣重置。
        elapsed_ms = (time.perf_counter() - _perf_t0) * 1000.0
        self._perf_call_count += 1
        self._perf_total_ms += elapsed_ms
        if elapsed_ms > self._perf_max_ms: self._perf_max_ms = elapsed_ms
        now_perf = time.time()
        if now_perf - self._perf_last_report >= 2.0:
            span = now_perf - self._perf_last_report
            avg_ms = self._perf_total_ms / self._perf_call_count if self._perf_call_count else 0.0
            rate = self._perf_call_count / span if span > 0 else 0.0
            try:
                print(f"[PERF][Station {self.station_id}] update_ui: "
                      f"{rate:.1f} 次/秒  平均耗時 {avg_ms:.1f}ms  最長 {self._perf_max_ms:.1f}ms")
            except Exception:
                pass
            self._perf_call_count = 0
            self._perf_total_ms = 0.0
            self._perf_max_ms = 0.0
            self._perf_last_report = now_perf

    def shutdown_station(self):
        """由 MainWindow.closeEvent 呼叫，關閉整個視窗時逐站清理。"""
        if self._filename_save_timer.isActive(): self._save_filename_prefix()
        if self._recording: self._stop_recording()
        if self.is_streaming and self.stream_thread: self.stream_thread.stop()
        if self.cam: self.cam.release()
        if self._connected_idx is not None:
            CameraStationWidget._claimed_indices.discard(self._connected_idx)
            self._connected_idx = None

    def manual_save_config(self):
        self.save_config()
        QMessageBox.information(self, "成功", "目前的參數與【權重設定】已保留，下次開啟將會自動載回。")

    def load_config(self):
        config_path = self._config_path()
        if not os.path.exists(config_path): return
        try:
            with open(config_path, "r", encoding="utf-8") as f: conf = json.load(f)
            if "exposure" in conf: self.spin_exposure.setValue(conf["exposure"])
            if "wb" in conf:       self.spin_wb.setValue(conf["wb"])
            if "fps" in conf:      self.spin_fps.setValue(conf["fps"])
            if "ntu_std" in conf:  self.combo_ntu.setCurrentText(str(conf["ntu_std"]))
            if "filename_prefix" in conf: self.edit_filename.setText(conf["filename_prefix"])
            if "screenshot_enabled" in conf: self.chk_screenshot.setChecked(conf["screenshot_enabled"])
            if "save_dir" in conf:
                self._save_dir = conf["save_dir"]
                if os.path.isdir(self._save_dir):
                    display_path = self._save_dir
                    if len(display_path) > 40:
                        display_path = "..." + display_path[-37:]
                    self.lbl_save_path.setText(display_path)
                    self.lbl_save_path.setStyleSheet("color: #00DC00; font-size: 12px;")
            
            if "comp_weights" in conf: self.comp_analysis_page.set_weights(conf["comp_weights"])

            if "roi_include" in conf:
                ri = conf["roi_include"]
                self.spin_roi_x.setValue(ri.get("x", 0))
                self.spin_roi_y.setValue(ri.get("y", 0))
                self.spin_roi_w.setValue(ri.get("w", 9999))
                self.spin_roi_h.setValue(ri.get("h", 9999))
                self.roi_applied = ri.get("applied", False)
                if self.roi_applied: self.lbl_inc_info.setText(f"X{ri['x']} Y{ri['y']}  {ri['w']}×{ri['h']}")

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

        except Exception as e: logging.warning(f"載入設定檔失敗: {e}")

    def _save_filename_prefix(self):
        """只把檔名前綴寫進設定檔，其他欄位保留檔案裡原本的值。"""
        self._filename_save_timer.stop()
        config_path = self._config_path()
        conf = {}
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f: conf = json.load(f)
            except Exception:
                # 讀不懂就不寫，避免把其他參數蓋掉
                logging.error(f"[Station {self.station_id}] 讀取 {config_path} 失敗，檔名前綴未自動儲存", exc_info=True)
                return
        prefix = self.edit_filename.text()
        if conf.get("filename_prefix") == prefix: return
        conf["filename_prefix"] = prefix
        try:
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(conf, f, indent=4, ensure_ascii=False)
        except Exception:
            logging.error(f"[Station {self.station_id}] 檔名前綴自動儲存失敗", exc_info=True)

    def save_config(self):
        config_path = self._config_path()
        conf = {
            "exposure": self.spin_exposure.value(),
            "wb":       self.spin_wb.value(),
            "fps":      self.spin_fps.value(),
            "ntu_std":  self.combo_ntu.currentText(),
            "filename_prefix":     self.edit_filename.text(),
            "screenshot_enabled":  self.chk_screenshot.isChecked(),
            "save_dir":            self._save_dir,
            "comp_weights": self.comp_analysis_page.get_weights(),
            "roi_include": {
                "x": self.spin_roi_x.value(), "y": self.spin_roi_y.value(),
                "w": self.spin_roi_w.value(), "h": self.spin_roi_h.value(),
                "applied": self.roi_applied
            },
            "roi_exclude": {
                "x": self.excl_x, "y": self.excl_y,
                "w": self.excl_w, "h": self.excl_h,
                "applied": self.excl_applied
            }
        }
        try:
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(conf, f, indent=4, ensure_ascii=False)
        except Exception: pass


# ─────────────────────  NTUOverviewWidget（3站NTU曲線總覽）─────

class NTUOverviewWidget(QWidget):
    """並排顯示 3 個站台各自的 NTU 標準曲線 + 即時量測點，不用切分頁
    就能同時比較 3 站。內部直接各自建立一份全新的 NTUCurvePage
    （NTUCurvePage 本身完全不用改，MainWindow 會把各站的即時資料
    同步推播進來，跟站台自己分頁裡的那份互不影響、各自獨立）。"""

    def __init__(self, station_count: int, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background-color: #121212; color: #E0E0E0;")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)

        hint = QLabel("同時檢視 3 站的 NTU 標準曲線與即時量測點（唯讀，資料與各站分頁同步）")
        hint.setStyleSheet("color: #90CAF9; font-size: 13px; padding: 4px;")
        outer.addWidget(hint)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; }")
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setSpacing(8)

        self.station_pages = []
        for i in range(1, station_count + 1):
            box = self._grp(f"站台 {i}")
            box_layout = QVBoxLayout(box)
            page = NTUCurvePage()
            # 總覽頁 3 張圖同時可見，重繪放慢一點以免佔滿主執行緒
            page.set_redraw_interval(500)
            box_layout.addWidget(page)
            row_layout.addWidget(box, 1)
            self.station_pages.append(page)

        scroll.setWidget(row_widget)
        outer.addWidget(scroll, 1)

    def _grp(self, title):
        g = QGroupBox(title)
        g.setStyleSheet(
            "QGroupBox { border: 1px solid #444; margin-top: 15px; font-weight: bold; font-size: 15px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #90CAF9; }"
        )
        return g


# ─────────────────────  MainWindow（3 站台頂層視窗）─────────────

class MainWindow(QMainWindow):
    """頂層視窗：「即時監看」頁三站並排（每站一欄）、「分析圖表」頁放 NTU 總覽與
    各站圖表，底部狀態列放三站共用的操作與 CPU/RAM。"""

    STATION_COUNT = 3

    def __init__(self):
        super().__init__()
        self.setWindowTitle("USB Camera Analysis - 電腦版相機分析（3 站）")
        self.resize(1600, 900)
        self.setStyleSheet("QMainWindow { background-color: #121212; }")

        self.tab_widget = QTabWidget()
        self.tab_widget.setStyleSheet("""
            QTabWidget::pane { border: none; background: #121212; }
            QTabBar::tab {
                background: #1E1E1E; color: #AAA;
                padding: 8px 24px; border: none; font-size: 14px; font-weight: bold;
            }
            QTabBar::tab:selected { color: #FFFFFF; background: #121212; border-bottom: 2px solid #378ADD; }
            QTabBar::tab:hover { color: #CCC; background: #252525; }
        """)
        self.setCentralWidget(self.tab_widget)

        # ── 即時監看：三站並排，每站一欄 ──
        monitor_page = QWidget()
        monitor_page.setStyleSheet("background-color: #121212;")
        monitor_layout = QHBoxLayout(monitor_page)
        monitor_layout.setContentsMargins(6, 6, 6, 6)
        monitor_layout.setSpacing(6)

        self.stations = []
        for i in range(1, self.STATION_COUNT + 1):
            station = CameraStationWidget(station_id=i)
            if i > 1:
                sep = QFrame()
                sep.setFrameShape(QFrame.VLine)
                sep.setStyleSheet("color: #333;")
                monitor_layout.addWidget(sep)
            monitor_layout.addWidget(station, 1)
            self.stations.append(station)
        self.tab_widget.addTab(monitor_page, "📷 即時監看")

        # ── 分析圖表：NTU 總覽（3 站並排的 NTU 曲線，接上各站的即時資料）+ 各站圖表 ──
        analysis_tabs = QTabWidget()
        analysis_tabs.setStyleSheet(SUB_TAB_STYLE)
        self.ntu_overview = NTUOverviewWidget(self.STATION_COUNT)
        analysis_tabs.addTab(self.ntu_overview, "📊 NTU 總覽（3站同步）")
        for i, station in enumerate(self.stations):
            station._overview_ntu_page = self.ntu_overview.station_pages[i]
            analysis_tabs.addTab(station.analysis_tabs, f"站台 {station.station_id}")
        self.tab_widget.addTab(analysis_tabs, "📈 分析圖表")

        # ── 一鍵儲存／全部記錄：不用一站一站按 ──
        self.btn_save_all = QPushButton("📸 一鍵儲存（3站）")
        self.btn_save_all.setStyleSheet("background-color: #378ADD; color: white; font-weight: bold; padding: 4px 14px;")
        self.btn_save_all.clicked.connect(self.save_all_snapshots)
        self.statusBar().addWidget(self.btn_save_all)

        self.btn_record_all = QPushButton()
        self.btn_record_all.clicked.connect(self.toggle_record_all)
        self.statusBar().addWidget(self.btn_record_all)
        self._refresh_record_all_button()

        # 訊息裡有儲存位置時才出現：點了用檔案總管開啟該資料夾
        self.btn_open_dir = QPushButton("📂 開啟資料夾")
        self.btn_open_dir.setStyleSheet("background-color: #2A2A2A; color: #E0E0E0; border: 1px solid #555; padding: 4px 10px;")
        self.btn_open_dir.clicked.connect(self._open_status_dir)
        self.btn_open_dir.hide()
        self.statusBar().addWidget(self.btn_open_dir)
        self._open_dirs = []  # [(選單文字, 路徑), ...]

        # 狀態列的 showMessage() 會暫時蓋掉左邊的按鈕，改用自己的訊息標籤
        self.lbl_status_msg = QLabel()
        self.lbl_status_msg.setStyleSheet("color: #90CAF9; padding-left: 10px;")
        self.lbl_status_msg.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.statusBar().addWidget(self.lbl_status_msg, 1)
        self._status_msg_timer = QTimer(self, singleShot=True)
        self._status_msg_timer.timeout.connect(lambda: self._show_status(""))

        # ── 共用 CPU/RAM 狀態列（避免 3 站各自重複讀取） ──
        self.lbl_cpu = QLabel("CPU: --%")
        self.lbl_ram = QLabel("RAM: --%")
        for lbl in (self.lbl_cpu, self.lbl_ram):
            lbl.setStyleSheet("color: #90CAF9; font-size: 12px; padding: 0 10px;")
        self.statusBar().addPermanentWidget(self.lbl_cpu)
        self.statusBar().addPermanentWidget(self.lbl_ram)
        self.statusBar().setStyleSheet("background-color: #1A1A1A; color: #90CAF9;")

        self.timer_hw = QTimer(self)
        self.timer_hw.timeout.connect(self.update_hw_stats)
        self.timer_hw.start(1000)

    def save_all_snapshots(self):
        """同時儲存 3 站目前畫面到 <儲存路徑>/snapshots/<時間>/ 同一個資料夾。"""
        root = next((s._save_dir for s in self.stations
                     if s._save_dir and os.path.isdir(s._save_dir)), "")
        if not root:
            root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = os.path.join(root, "snapshots", ts)
        try:
            os.makedirs(folder, exist_ok=True)
        except Exception as e:
            QMessageBox.warning(self, "儲存失敗", str(e))
            return
        saved = [s.station_id for s in self.stations if s.save_snapshot(folder, ts)]
        missed = [s.station_id for s in self.stations if s.station_id not in saved]
        if saved:
            msg = f"已儲存 站{'、'.join(map(str, saved))} → {folder}"
            if missed:
                msg += f"（站{'、'.join(map(str, missed))} 無影像，略過）"
            self._show_status(msg, tooltip=folder, open_dirs=[("", folder)])
        else:
            msg = "沒有任何站台有影像可儲存"
            try:
                os.rmdir(folder)
            except OSError:
                pass
            self._show_status(msg)
        logging.info(f"[一鍵儲存] {msg}")

    def toggle_record_all(self):
        """有任何一站在記錄 → 全部停止；否則讓所有正在讀取影像的站開始記錄。"""
        recording = [s for s in self.stations if s._recording]
        if recording:
            for s in recording:
                s._stop_recording()
            self._show_status("已停止記錄，檔案位置 — " + self._session_dirs_text(recording),
                              tooltip=self._session_dirs_text(recording, "\n"),
                              open_dirs=self._session_open_dirs(recording))
        else:
            streaming = [s for s in self.stations if s.is_streaming]
            for s in streaming:
                s._start_recording()
            started = [s for s in streaming if s._recording]
            if started:
                # 記錄期間一直顯示儲存位置（不自動消失），停止記錄時才換掉
                self._show_status("記錄中，儲存位置 — " + self._session_dirs_text(started),
                                  tooltip=self._session_dirs_text(started, "\n"),
                                  open_dirs=self._session_open_dirs(started))
            else:
                self._show_status("沒有任何站台正在讀取影像，無法記錄")
        self._refresh_record_all_button()

    @staticmethod
    def _session_dirs_text(stations, sep="　｜　"):
        """狀態列空間有限：各站存在同一個儲存路徑底下時（各站只差 stationN
        子資料夾），只列一次共同路徑；否則逐站列出。sep 為換行時一律逐站列出完整路徑（給 tooltip 用）。"""
        roots = {os.path.dirname(os.path.dirname(s._session_dir)) for s in stations}
        if sep != "\n" and len(roots) == 1:
            ids = "、".join(str(s.station_id) for s in stations)
            return f"{roots.pop()}（站{ids} 各自在 stationN 子資料夾）"
        return sep.join(f"站{s.station_id}：{s._session_dir}" for s in stations)

    @staticmethod
    def _session_open_dirs(stations):
        """「開啟資料夾」要開哪裡：只有一站 → 該站這次記錄的資料夾；多站存在
        同一個儲存路徑 → 開共同路徑（裡面就是 stationN 子資料夾）；各站路徑
        不同 → 逐站列成選單。"""
        if len(stations) == 1:
            return [("", stations[0]._session_dir)]
        roots = {os.path.dirname(os.path.dirname(s._session_dir)) for s in stations}
        if len(roots) == 1:
            return [("", roots.pop())]
        return [(f"站{s.station_id}：{s._session_dir}", s._session_dir) for s in stations]

    def _show_status(self, msg: str, ms: int = 8000, tooltip: str = "", open_dirs=None):
        """在狀態列顯示訊息。帶有 open_dirs（儲存位置）的訊息會一直顯示並出現
        「📂 開啟資料夾」，直到下一則訊息取代；其餘訊息 ms 毫秒後消失。
        路徑太長被截斷時，滑鼠停在訊息上可從 tooltip 看完整內容；文字也可以用滑鼠選取複製。"""
        self.lbl_status_msg.setText(msg)
        self.lbl_status_msg.setToolTip(tooltip)
        self._open_dirs = open_dirs or []
        self.btn_open_dir.setVisible(bool(self._open_dirs))
        if len(self._open_dirs) > 1:
            menu = QMenu(self.btn_open_dir)
            for label, path in self._open_dirs:
                menu.addAction(label, lambda p=path: self._open_dir(p))
            self.btn_open_dir.setMenu(menu)
        else:
            self.btn_open_dir.setMenu(None)
        self._status_msg_timer.stop()
        if ms > 0 and msg and not self._open_dirs:
            self._status_msg_timer.start(ms)

    def _open_status_dir(self):
        # 多個資料夾時按鈕帶有選單，點擊會直接展開選單，不會走到這裡
        if len(self._open_dirs) == 1:
            self._open_dir(self._open_dirs[0][1])

    def _open_dir(self, path: str):
        if not os.path.isdir(path):
            QMessageBox.warning(self, "找不到資料夾", f"資料夾不存在（可能已被移動或刪除）：\n{path}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _refresh_record_all_button(self):
        recording = any(s._recording for s in self.stations)
        # 每秒都會被呼叫，狀態沒變就不重設樣式（setStyleSheet 會觸發重新排版）
        if recording == getattr(self, "_record_all_shown", None):
            return
        self._record_all_shown = recording
        if recording:
            self.btn_record_all.setText("■ 全部停止記錄")
            self.btn_record_all.setStyleSheet("background-color: #B71C1C; color: white; font-weight: bold; padding: 4px 14px;")
        else:
            self.btn_record_all.setText("▶ 全部開始記錄")
            self.btn_record_all.setStyleSheet("background-color: #1B5E20; color: white; font-weight: bold; padding: 4px 14px;")

    def update_hw_stats(self):
        # 各站也能在自己的 ⚙ 設定裡單獨開始/停止記錄，順便每秒同步按鈕狀態
        self._refresh_record_all_button()
        try:
            cpu = psutil.cpu_percent()
            ram = psutil.virtual_memory().percent
            self.lbl_cpu.setText(f"CPU: {cpu:.1f}%")
            self.lbl_ram.setText(f"RAM: {ram:.1f}%")

            # 效能診斷：每 2 秒印一次整體 CPU/RAM/執行緒數到終端機，
            # 搭配各站的 [PERF] 訊息一起排查多站同時運作時的延遲問題。
            self._hw_tick = getattr(self, "_hw_tick", 0) + 1
            if self._hw_tick % 2 == 0:
                try:
                    proc = psutil.Process(os.getpid())
                    n_threads_os = proc.num_threads()
                except Exception:
                    n_threads_os = -1
                import threading
                n_threads_py = threading.active_count()
                print(f"[PERF][MainWindow] CPU {cpu:.1f}%  RAM {ram:.1f}%  "
                      f"系統執行緒數 {n_threads_os}（Python執行緒數 {n_threads_py}）")
        except Exception:
            pass

    def closeEvent(self, event):
        for station in self.stations:
            station.shutdown_station()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    font = app.font()
    font.setPointSize(11)
    app.setFont(font)
    window = MainWindow()
    window.showMaximized()
    sys.exit(app.exec_())