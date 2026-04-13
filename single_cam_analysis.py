import sys
import os
import csv
import numpy as np
import cv2
import time
import psutil
import logging
from datetime import datetime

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
    QCheckBox                                          # ← 新增
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer, QRect, QPoint
from PyQt5.QtGui import QImage, QPixmap, QFont, QPainter, QPen, QColor, QBrush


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

        # 輸出縮放尺寸（None = 不縮放，保持原生）
        self.output_w = None
        self.output_h = None

    def set_output_size(self, w, h):
        """設定輸出縮放尺寸。w/h 為 None 表示不縮放。"""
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

            # ── 等比例縮放輸出（統計已算完，縮放只影響顯示與截圖） ──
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

        self.roi_selected.emit(orig_x, orig_y, orig_w, orig_h, self.mode)

    def clear_include_rect(self):
        self.active_include_rect = None
        self.update()

    def clear_exclude_rect(self):
        self.active_exclude_rect = None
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

        # 輸出縮放（None = 原生不縮放）
        self._output_w  = None
        self._output_h  = None
        self._native_w  = 0
        self._native_h  = 0

        # 記錄狀態
        self._recording      = False
        self._csv_file       = None
        self._csv_writer     = None
        self._record_count   = 0
        self._screenshot_dir = ""          # ← 截圖子資料夾路徑
        self._latest_frame   = None        # ← 保存最新一幀（供截圖用）

        self._setup_ui()

        self.timer_hw = QTimer(self)
        self.timer_hw.timeout.connect(self.update_hw_stats)
        self.timer_hw.start(1000)

        QTimer.singleShot(200, self.auto_connect)

    # ───────────────── UI 建立 ──────────────────────────────────

    def _setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        left_panel = QWidget()
        left_panel.setFixedWidth(360)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(6)

        left_layout.addWidget(self._build_camera_group())
        left_layout.addWidget(self._build_stats_group())
        left_layout.addWidget(self._build_ctrl_group())
        left_layout.addWidget(self._build_roi_group())
        left_layout.addWidget(self._build_record_group())
        left_layout.addStretch()

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        self.lbl_mode_hint = QLabel("🟢 模式：框選納入 (Include)")
        self.lbl_mode_hint.setStyleSheet("color: #00DC00; font-size: 13px; padding: 2px 6px;")
        right_layout.addWidget(self.lbl_mode_hint)

        self.image_label = ROIDrawLabel("無影像")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: #000; border: 2px solid #555;")
        self.image_label.setMinimumSize(640, 480)
        self.image_label.roi_selected.connect(self.on_roi_dragged)
        right_layout.addWidget(self.image_label)

        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, 1)

    def _grp(self, title):
        g = QGroupBox(title)
        g.setStyleSheet("QGroupBox { border: 1px solid #333; margin-top: 10px; font-weight: bold; }"
                        "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }")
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

        # 解析度選單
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

        def lbl(t): return QLabel(t)

        self.lbl_r = lbl("R 平均: --"); self.lbl_h = lbl("色調 (H): --°")
        self.lbl_g = lbl("G 平均: --"); self.lbl_s = lbl("飽和度 (S): --%")
        self.lbl_b = lbl("B 平均: --"); self.lbl_l = lbl("亮度 (L): --%")
        self.lbl_intensity = lbl("平均光強: --")
        self.lbl_intensity.setStyleSheet("color: #FFD700; font-weight: bold;")
        self.lbl_exposure = lbl("曝光值: --")
        self.lbl_wb  = lbl("白平衡(K): --")
        self.lbl_res = lbl("當前解析度: --")
        self.lbl_fps = lbl("FPS: --")
        self.lbl_cpu = lbl("CPU: --%")
        self.lbl_ram = lbl("RAM: --%")
        self.lbl_roi_mode = lbl("分析模式: 全圖")
        self.lbl_roi_mode.setStyleSheet("color: #90CAF9;")

        widgets = [
            self.lbl_r, self.lbl_h,
            self.lbl_g, self.lbl_s,
            self.lbl_b, self.lbl_l,
            self.lbl_intensity, None,
            self.lbl_exposure,  self.lbl_wb,
            self.lbl_res,       None,
            self.lbl_roi_mode,  None,
            self.lbl_fps,       None,
            self.lbl_cpu,       self.lbl_ram,
        ]
        row = 0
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

        # 檔名前綴
        fn_row = QHBoxLayout()
        fn_row.addWidget(QLabel("檔名前綴:"))
        self.edit_filename = QLineEdit("measurement")
        self.edit_filename.setPlaceholderText("輸入檔案名稱前綴...")
        fn_row.addWidget(self.edit_filename)
        lay.addLayout(fn_row)

        # ── 截圖選項 ──────────────────────────────────────────
        shot_row = QHBoxLayout()
        self.chk_screenshot = QCheckBox("同時儲存截圖")
        self.chk_screenshot.setChecked(True)
        self.chk_screenshot.setStyleSheet("color: #80DEEA; font-size: 13px;")
        shot_row.addWidget(self.chk_screenshot)

        # 截圖間隔
        shot_row.addWidget(QLabel("每"))
        self.spin_shot_interval = QSpinBox()
        self.spin_shot_interval.setRange(1, 9999)
        self.spin_shot_interval.setValue(1)
        self.spin_shot_interval.setFixedWidth(60)
        self.spin_shot_interval.setToolTip("每隔幾筆資料截圖一次（1 = 每筆都截）")
        shot_row.addWidget(self.spin_shot_interval)
        shot_row.addWidget(QLabel("筆截一張"))
        lay.addLayout(shot_row)

        # 截圖資料夾提示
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
        self.btn_record.setStyleSheet("background-color: #1B5E20; color: white; font-weight: bold; padding: 6px;")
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
        else:
            self.excl_applied = True
            self.excl_x = x; self.excl_y = y
            self.excl_w = w; self.excl_h = h
            self.lbl_exc_info.setText(f"X{x} Y{y}  {w}×{h}")
            if self.stream_thread:
                self.stream_thread.set_excl(x, y, w, h, True)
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
        self.cam = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if sys.platform == 'win32' else cv2.VideoCapture(idx)
        if not self.cam.isOpened():
            QMessageBox.warning(self, "錯誤", "無法打開相機"); return

        # ── 讀取相機原生解析度（不強制設定） ──
        cw = int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH))
        ch = int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._native_w = cw   # 記住原生，供縮放計算用
        self._native_h = ch
        self.spin_roi_w.setValue(cw); self.spin_roi_h.setValue(ch)

        # ── 從原生解析度等比例縮放產生選單 ──
        # 縮放分母：1(原生), 2, 3, 4, 6, 8 ...，只要縮放後寬 >= 160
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
            # 傳入輸出縮放尺寸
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
            # open_camera 成功後才啟動串流，且確認尚未串流中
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

        # 通知 thread 要縮放到的尺寸（None = 不縮放，用原生）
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
        result_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
        os.makedirs(result_dir, exist_ok=True)

        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        basename = f"{prefix}_{ts}"
        filename = os.path.join(result_dir, f"{basename}.csv")

        # ── 截圖子資料夾（與 CSV 同名） ──────────────────────
        if self.chk_screenshot.isChecked():
            self._screenshot_dir = os.path.join(result_dir, basename)
            os.makedirs(self._screenshot_dir, exist_ok=True)
            self.lbl_shot_dir.setText(f"截圖位置: result/{basename}/")
        else:
            self._screenshot_dir = ""
            self.lbl_shot_dir.setText("截圖位置: —（已停用）")

        try:
            self._csv_file   = open(filename, "w", newline="", encoding="utf-8-sig")
            self._csv_writer = csv.writer(self._csv_file)
            # 標題列（新增 Screenshot 欄）
            self._csv_writer.writerow([
                "Timestamp", "R_mean", "G_mean", "B_mean",
                "H_deg", "S_pct", "L_pct", "Intensity",
                "Exposure", "WB_K", "Resolution", "Screenshot"
            ])
            self._recording    = True
            self._record_count = 0
            self._shot_count   = 0               # ← 截圖計數

            self.btn_record.setText("■ 停止記錄")
            self.btn_record.setStyleSheet("background-color: #B71C1C; color: white; font-weight: bold; padding: 6px;")
            self.lbl_record_status.setText(f"● 記錄中：{os.path.basename(filename)}")
            self.lbl_record_status.setStyleSheet("color: #EF5350; font-size: 12px;")
            logging.info(f"開始記錄到 {filename}")
        except Exception as e:
            QMessageBox.warning(self, "記錄失敗", str(e))

    def _stop_recording(self):
        self._recording = False
        if self._csv_file:
            self._csv_file.close()
            self._csv_file   = None
            self._csv_writer = None
        self.btn_record.setText("▶ 開始記錄")
        self.btn_record.setStyleSheet("background-color: #1B5E20; color: white; font-weight: bold; padding: 6px;")
        self.lbl_record_status.setText("● 已停止記錄")
        self.lbl_record_status.setStyleSheet("color: #777; font-size: 13px;")
        self.lbl_shot_dir.setText("截圖位置: —")
        logging.info(f"停止記錄，共 {self._record_count} 筆，截圖 {getattr(self, '_shot_count', 0)} 張")

    def _write_record(self, stats: dict):
        if not self._recording or self._csv_writer is None:
            return

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        # ── 截圖 ──────────────────────────────────────────────
        shot_filename = ""
        interval = self.spin_shot_interval.value()
        if (self.chk_screenshot.isChecked()
                and self._screenshot_dir
                and self._latest_frame is not None
                and (self._record_count % interval == 0)):          # ← 依間隔截圖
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
            shot_filename              # ← 截圖檔名（無截圖時為空字串）
        ])
        self._record_count += 1
        self.lbl_record_count.setText(
            f"已記錄: {self._record_count} 筆  |  截圖: {getattr(self, '_shot_count', 0)} 張"
        )

    # ───────────────── UI 更新 ───────────────────────────────────

    def update_ui(self, bgr_img: np.ndarray, stats: dict):
        # 保存最新幀（截圖用，BGR 原始尺寸）
        self._latest_frame = bgr_img.copy()

        self.lbl_r.setText(f"R 平均: {stats['R']:.1f}")
        self.lbl_g.setText(f"G 平均: {stats['G']:.1f}")
        self.lbl_b.setText(f"B 平均: {stats['B']:.1f}")
        self.lbl_h.setText(f"色調 (H): {stats['H']:.1f}°")
        self.lbl_s.setText(f"飽和度 (S): {stats['S']:.1f}%")
        self.lbl_l.setText(f"亮度 (L): {stats['L']:.1f}%")
        self.lbl_intensity.setText(f"平均光強: {stats['Intensity']:.2f}")

        exp = stats['Exposure']
        self.lbl_exposure.setText(f"曝光值: {exp:.1f}" if exp else "曝光值: --")
        wb = stats['WB']
        self.lbl_wb.setText(f"白平衡(K): {wb:.0f}" if wb else "白平衡(K): --")
        self.lbl_res.setText(f"當前解析度: {stats['Resolution']}")

        curr_time = time.time()
        if self._last_frame_time > 0:
            fps = 1.0 / max(curr_time - self._last_frame_time, 0.001)
            self.lbl_fps.setText(f"FPS: {fps:.1f}")
        self._last_frame_time = curr_time

        self._write_record(stats)

        h, w, ch = bgr_img.shape
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb_img.data, w, h, ch * w, QImage.Format_RGB888).copy()
        pix  = QPixmap.fromImage(qimg).scaled(
            self.image_label.width(), self.image_label.height(),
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
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SingleCamAnalysisApp()
    window.show()
    sys.exit(app.exec_())