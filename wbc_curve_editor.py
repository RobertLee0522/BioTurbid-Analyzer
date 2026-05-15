"""
wbc_curve_editor.py  — WBC 標準曲線互動編輯器
功能：
  1. 掃描量測資料夾，保留每筆原始資料點（不取平均）
  2. 首頁支援儲存/載入 WBC 設定檔，免重複輸入
  3. 各指標 vs WBC 散點圖 + 趨勢線 + R²（暗色主題）
  4. 點擊圖上的點 → 軟刪除 + 表格標亮對應行
  5. 點擊表格行 → 圖上標亮對應點
  6. 雙擊表格行 → 切換 使用中 / 暫存刪除
  7. 最終匯出 STANDARD_DB
"""

import sys
import re
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QTableWidget, QTableWidgetItem, QHeaderView,
    QDialog, QDialogButtonBox, QScrollArea, QFrame, QMessageBox,
    QFileDialog, QSpinBox, QDoubleSpinBox, QAbstractItemView, QTextEdit,
    QSizePolicy, QGridLayout, QStackedWidget, QTabWidget,
    QProgressBar, QCheckBox, QListWidget, QListWidgetItem,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QRect, QPoint
from PyQt5.QtGui import QColor, QBrush, QFont, QPixmap, QPainter, QPen

try:
    import cv2 as _cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

# ─────────────────────────── 常數 ────────────────────────────────
METRICS = ["Intensity", "Luminance", "R", "G", "B", "H", "S"]
DATA_DIR   = Path(r"C:\Users\54-0461100-01\Downloads\drive-download-20260512T030445Z-3-001")
CACHE_FILE = Path(__file__).parent / "raw_points.json"

METRIC_COLORS = {
    "Intensity": "#FF6B6B",
    "Luminance": "#FFD93D",
    "R":         "#FF5555",
    "G":         "#44FF88",
    "B":         "#5599FF",
    "H":         "#CC88FF",
    "S":         "#FF88CC",
}

DARK_BG    = "#121212"
PANEL_BG   = "#1C1C1C"
ROW_SEL    = "#1E4080"          # 選中的行
POINT_SEL  = "#FFFFFF"          # 選中點的邊框顏色


# ─────────────────────────── 資料工具 ────────────────────────────
def parse_summary(txt_path: Path):
    fields = {
        "Intensity": r"Intensity[^:]*:\s*([\d.]+)",
        "Luminance": r"Luminance[^:]*:\s*([\d.]+)",
        "R":         r"^R\s*:\s*([\d.]+)",
        "G":         r"^G\s*:\s*([\d.]+)",
        "B":         r"^B\s*:\s*([\d.]+)",
        "H":         r"^H\s*:\s*([\d.]+)",
        "S":         r"^S\s*:\s*([\d.]+)",
    }
    try:
        text = txt_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    result = {}
    for key, pattern in fields.items():
        m = re.search(pattern, text, re.MULTILINE)
        if not m:
            return None
        result[key] = float(m.group(1))
    return result


def scan_folder(data_dir: Path):
    samples = []
    for folder in sorted(data_dir.iterdir()):
        if not folder.is_dir():
            continue
        txt = folder / f"{folder.name}_summary.txt"
        if not txt.exists():
            continue
        params = parse_summary(txt)
        if params:
            entry = {"name": folder.name}
            entry.update(params)
            samples.append(entry)
    return samples


def get_representative_png(folder_name: str):
    """回傳資料夾中間那張 frame PNG，找不到回傳 None。"""
    folder = DATA_DIR / folder_name
    pngs = sorted(folder.glob("frame_*.png"))
    return pngs[len(pngs) // 2] if pngs else None


def measure_folder(folder_path: Path, roi=None) -> dict:
    """
    讀取資料夾內所有 frame PNG，套用 ROI，回傳各指標的平均值。
    roi: (x, y, w, h) 以原始圖片像素為單位，None = 全圖。
    """
    if not _HAS_CV2:
        return None
    pngs = sorted(folder_path.glob("frame_*.png"))
    if not pngs:
        return None

    accum = {k: [] for k in ("R", "G", "B", "Intensity", "Luminance", "H", "S")}
    for png in pngs:
        img = _cv2.imread(str(png))
        if img is None:
            continue
        if roi:
            x, y, w, h = roi
            img = img[y:y + h, x:x + w]
            if img.size == 0:
                continue

        rgb = _cv2.cvtColor(img, _cv2.COLOR_BGR2RGB).astype(float)
        r = float(rgb[:, :, 0].mean())
        g = float(rgb[:, :, 1].mean())
        b = float(rgb[:, :, 2].mean())
        intensity = (r + g + b) / 3.0
        luminance = intensity / 255.0 * 100.0

        hsv = _cv2.cvtColor(img, _cv2.COLOR_BGR2HSV).astype(float)
        h_val = float(hsv[:, :, 0].mean()) * 2.0          # 0–360°
        s_val = float(hsv[:, :, 1].mean()) / 255.0 * 100.0  # 0–100%

        accum["R"].append(r);   accum["G"].append(g);   accum["B"].append(b)
        accum["Intensity"].append(intensity)
        accum["Luminance"].append(luminance)
        accum["H"].append(h_val);  accum["S"].append(s_val)

    if not accum["R"]:
        return None
    return {k: sum(v) / len(v) for k, v in accum.items()}


def save_cache(points):
    CACHE_FILE.write_text(json.dumps(points, ensure_ascii=False, indent=2), encoding="utf-8")


def load_cache():
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return None


# ─────────────────────────── WBC 輸入對話框 ──────────────────────
class WBCInputDialog(QDialog):
    """首頁：顯示所有樣本，讓使用者輸入 WBC；支援儲存/載入設定。"""

    def __init__(self, samples, parent=None):
        super().__init__(parent)
        self.setWindowTitle("WBC 標準曲線編輯器 — 輸入 WBC 設定")
        self.resize(950, 620)
        self.setStyleSheet(f"background:{DARK_BG}; color:#E0E0E0;")
        self.samples   = samples
        self.spin_map  = {}      # name → QSpinBox

        root = QVBoxLayout(self)
        root.setSpacing(8)

        # ── 標題 ──
        title = QLabel("📋  各樣本 WBC 值設定")
        title.setStyleSheet("font-size:18px; font-weight:bold; color:#378ADD; padding:6px;")
        title.setAlignment(Qt.AlignCenter)
        root.addWidget(title)

        hint = QLabel(
            "為每個樣本填入 WBC 值（整數；0 = 跳過）。"
            "同一 WBC 可多筆，圖上各自顯示點位。"
            "  ➜  設定完成後按「確定」進入曲線編輯器。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#888; font-size:12px; padding:4px 8px;")
        root.addWidget(hint)

        # ── 儲存 / 載入 按鈕列 ──
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        btn_save_cfg = QPushButton("💾  儲存 WBC 設定")
        btn_load_cfg = QPushButton("📂  載入 WBC 設定")
        btn_clear    = QPushButton("🗑  全部清零")

        for btn, color in [
            (btn_save_cfg, "#378ADD"),
            (btn_load_cfg, "#44BB88"),
            (btn_clear,    "#AA4444"),
        ]:
            btn.setStyleSheet(f"""
                QPushButton {{
                    background:#2A2A2A; color:{color};
                    border:1px solid {color}; padding:7px 18px;
                    border-radius:4px; font-size:12px; font-weight:bold;
                }}
                QPushButton:hover {{ background:#353535; }}
            """)
        btn_row.addWidget(btn_save_cfg)
        btn_row.addWidget(btn_load_cfg)
        btn_row.addWidget(btn_clear)
        btn_row.addStretch()
        root.addLayout(btn_row)

        btn_save_cfg.clicked.connect(self._save_config)
        btn_load_cfg.clicked.connect(self._load_config)
        btn_clear.clicked.connect(self._clear_all)

        # ── 表格（含各項參數預覽）──
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border:1px solid #333; border-radius:4px; }")
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        inner = QWidget()
        inner.setStyleSheet(f"background:{PANEL_BG};")
        grid = QGridLayout(inner)
        grid.setSpacing(3)
        grid.setContentsMargins(6, 6, 6, 6)

        # Header
        headers = ["樣本名稱", "WBC"] + METRICS
        for col, hdr in enumerate(headers):
            lbl = QLabel(hdr)
            lbl.setAlignment(Qt.AlignCenter)
            color = METRIC_COLORS.get(hdr, "#AAA")
            lbl.setStyleSheet(
                f"color:{color}; font-size:10px; font-weight:bold;"
                f" padding:4px; background:#252525; border-radius:2px;"
            )
            grid.addWidget(lbl, 0, col)

        for row_idx, s in enumerate(samples, 1):
            # 樣本名稱
            name_lbl = QLabel(s["name"])
            name_lbl.setStyleSheet("font-size:11px; color:#CCC; padding:2px 4px;")
            grid.addWidget(name_lbl, row_idx, 0)

            # WBC 輸入框
            spin = QSpinBox()
            spin.setRange(0, 99999)
            spin.setValue(0)
            spin.setAlignment(Qt.AlignCenter)
            spin.setStyleSheet(
                "QSpinBox { background:#2A2A2A; color:#FFF; border:1px solid #555;"
                " padding:3px; font-size:12px; }"
                " QSpinBox:focus { border-color:#378ADD; }"
            )
            grid.addWidget(spin, row_idx, 1)
            self.spin_map[s["name"]] = spin

            # 各項數值
            for col_idx, m in enumerate(METRICS, 2):
                val_lbl = QLabel(f"{s[m]:.1f}")
                val_lbl.setAlignment(Qt.AlignCenter)
                val_lbl.setStyleSheet(
                    f"font-size:10px; color:{METRIC_COLORS[m]};"
                    f" padding:2px; background:#222; border-radius:2px;"
                )
                grid.addWidget(val_lbl, row_idx, col_idx)

        scroll.setWidget(inner)
        root.addWidget(scroll)

        # ── 確定 / 取消 ──
        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.setStyleSheet(
            "QPushButton { background:#378ADD; color:#FFF; border:none;"
            " padding:8px 24px; border-radius:4px; font-size:13px; font-weight:bold; }"
            " QPushButton:hover { background:#4A9AEE; }"
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        root.addWidget(btn_box)

        # 嘗試自動載入快取設定
        self._auto_load_from_cache()

    # ── 自動從 raw_points.json 回填 WBC ──
    def _auto_load_from_cache(self):
        cached = load_cache()
        if not cached:
            return
        wbc_map = {p["name"]: p["wbc"] for p in cached}
        for name, spin in self.spin_map.items():
            if name in wbc_map:
                spin.setValue(wbc_map[name])

    # ── 儲存設定（只存 name→wbc 的對應）──
    def _save_config(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "儲存 WBC 設定", "wbc_config.json", "JSON Files (*.json)"
        )
        if not path:
            return
        cfg = {name: spin.value() for name, spin in self.spin_map.items()}
        Path(path).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        QMessageBox.information(self, "完成", f"已儲存至\n{path}")

    # ── 載入設定 ──
    def _load_config(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "載入 WBC 設定", "", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as e:
            QMessageBox.warning(self, "錯誤", f"讀取失敗：{e}")
            return
        for name, spin in self.spin_map.items():
            if name in cfg:
                spin.setValue(int(cfg[name]))
        QMessageBox.information(self, "完成", "設定已載入。")

    def _clear_all(self):
        for spin in self.spin_map.values():
            spin.setValue(0)

    def get_points(self):
        points = []
        for s in self.samples:
            wbc = self.spin_map[s["name"]].value()
            if wbc == 0:
                continue
            pt = {"name": s["name"], "wbc": wbc, "active": True}
            for m in METRICS:
                pt[m] = s[m]
            points.append(pt)
        return points


# ─────────────────────────── 匯出對話框 ──────────────────────────
class ExportDialog(QDialog):
    def __init__(self, text, parent=None):
        super().__init__(parent)
        self.setWindowTitle("匯出 STANDARD_DB")
        self.resize(640, 560)
        self.setStyleSheet(f"background:{PANEL_BG}; color:#E0E0E0;")
        layout = QVBoxLayout(self)

        lbl = QLabel("複製以下內容，貼入 NTUstandard.py 中取代 STANDARD_DB：")
        lbl.setStyleSheet("color:#AAA; font-size:12px; padding:4px;")
        layout.addWidget(lbl)

        te = QTextEdit()
        te.setPlainText(text)
        te.setReadOnly(True)
        te.setStyleSheet(
            "background:#0D0D0D; color:#00FF88;"
            " font-family:Consolas,monospace; font-size:12px;"
            " border:1px solid #333; border-radius:4px;"
        )
        layout.addWidget(te)

        row = QHBoxLayout()
        btn_copy = QPushButton("📋  複製到剪貼簿")
        btn_copy.setStyleSheet(
            "QPushButton { background:#252525; color:#CCC; border:1px solid #555;"
            " padding:8px 18px; border-radius:4px; }"
            " QPushButton:hover { background:#353535; }"
        )
        btn_copy.clicked.connect(lambda: QApplication.clipboard().setText(text))

        btn_save = QPushButton("💾  另存新檔")
        btn_save.setStyleSheet(
            "QPushButton { background:#1A4A1A; color:#00DC00; border:1px solid #00DC00;"
            " padding:8px 18px; border-radius:4px; font-weight:bold; }"
            " QPushButton:hover { background:#1E6A1E; }"
        )
        btn_save.clicked.connect(lambda: self._save(text))

        row.addWidget(btn_copy)
        row.addWidget(btn_save)
        layout.addLayout(row)

    def _save(self, text):
        path, _ = QFileDialog.getSaveFileName(
            self, "儲存", "standard_db_output.txt", "Text Files (*.txt)"
        )
        if path:
            Path(path).write_text(text, encoding="utf-8")
            QMessageBox.information(self, "完成", f"已儲存至\n{path}")


# ─────────────────────────── 綜合預測頁面 ────────────────────────
class ComprehensiveWidget(QWidget):
    """
    根據目前 active 資料點計算加權綜合分數，
    畫出 WBC vs 綜合分數 的散點 + 趨勢線，
    並支援即時調整各指標權重。
    """

    DEFAULT_WEIGHTS = {
        "Intensity": 0.30, "G": 0.20, "B": 0.20,
        "Luminance": 0.15, "R": 0.05, "H": 0.05, "S": 0.05,
    }

    def __init__(self, points: list, parent=None):
        super().__init__(parent)
        self.points  = points
        self.weights = {m: self.DEFAULT_WEIGHTS.get(m, 0.10) for m in METRICS}
        self.setStyleSheet(f"background:{DARK_BG}; color:#E0E0E0;")
        self._setup_ui()
        self._redraw()

    def update_points(self, points: list):
        self.points = points
        self._redraw()

    # ── UI ──────────────────────────────────────────────────────
    def _setup_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # 左：權重面板
        left = QFrame()
        left.setFixedWidth(220)
        left.setStyleSheet(
            f"QFrame {{ background:{PANEL_BG}; border:1px solid #333; border-radius:6px; }}"
        )
        ll = QVBoxLayout(left)
        ll.setContentsMargins(10, 10, 10, 10)
        ll.setSpacing(8)

        title = QLabel("🧪 綜合預測權重")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size:14px; font-weight:bold; color:#378ADD; border:none;"
        )
        ll.addWidget(title)

        desc = QLabel("調整各指標的貢獻比重\n（系統自動正規化後計算分數）")
        desc.setWordWrap(True)
        desc.setStyleSheet("color:#777; font-size:11px; border:none;")
        ll.addWidget(desc)

        self.spinboxes: dict = {}
        grid = QGridLayout()
        grid.setSpacing(6)
        for i, m in enumerate(METRICS):
            lbl = QLabel(m)
            lbl.setStyleSheet(
                f"font-weight:bold; color:{METRIC_COLORS[m]}; border:none;"
            )
            sp = QDoubleSpinBox()
            sp.setRange(0.0, 1.0)
            sp.setSingleStep(0.05)
            sp.setValue(self.weights[m])
            sp.setStyleSheet(
                "QDoubleSpinBox { background:#2A2A2A; color:#FFF;"
                " border:1px solid #555; padding:4px; }"
            )
            sp.valueChanged.connect(self._on_weight_changed)
            grid.addWidget(lbl, i, 0)
            grid.addWidget(sp,  i, 1)
            self.spinboxes[m] = sp
        ll.addLayout(grid)

        self.lbl_sum = QLabel("總權重: 1.00")
        self.lbl_sum.setAlignment(Qt.AlignCenter)
        self.lbl_sum.setStyleSheet(
            "color:#00DC00; font-weight:bold; border:none; padding-top:8px;"
        )
        ll.addWidget(self.lbl_sum)
        ll.addStretch()

        # Reset 按鈕
        btn_reset = QPushButton("↺ 重設為預設值")
        btn_reset.setStyleSheet(
            "QPushButton { background:#252525; color:#AAA; border:1px solid #444;"
            " padding:6px; border-radius:4px; }"
            " QPushButton:hover { background:#333; }"
        )
        btn_reset.clicked.connect(self._reset_weights)
        ll.addWidget(btn_reset)

        root.addWidget(left)

        # 右：圖表
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(4)

        self.figure = Figure(facecolor=DARK_BG)
        self.figure.subplots_adjust(left=0.10, right=0.97, top=0.92, bottom=0.10)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet(f"background:{DARK_BG};")
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        rl.addWidget(self.canvas, 1)

        self.lbl_result = QLabel("—")
        self.lbl_result.setAlignment(Qt.AlignCenter)
        self.lbl_result.setStyleSheet(
            "font-size:14px; font-weight:bold; color:#AAA;"
            f" background:{PANEL_BG}; padding:10px;"
            " border:1px solid #333; border-radius:6px;"
        )
        rl.addWidget(self.lbl_result)

        root.addWidget(right, 1)

    # ── 內部邏輯 ─────────────────────────────────────────────────
    def _on_weight_changed(self):
        for m, sp in self.spinboxes.items():
            self.weights[m] = sp.value()
        total = sum(self.weights.values())
        if total > 0:
            self.lbl_sum.setText(f"總權重: {total:.2f}")
            self.lbl_sum.setStyleSheet(
                "color:#00DC00; font-weight:bold; border:none; padding-top:8px;"
            )
        else:
            self.lbl_sum.setText("總權重不能為 0！")
            self.lbl_sum.setStyleSheet(
                "color:#FF4040; font-weight:bold; border:none; padding-top:8px;"
            )
        self._redraw()

    def _reset_weights(self):
        for m, sp in self.spinboxes.items():
            sp.blockSignals(True)
            sp.setValue(self.DEFAULT_WEIGHTS.get(m, 0.10))
            sp.blockSignals(False)
        self._on_weight_changed()

    def _norm_params(self, active: list) -> dict:
        """計算每個 metric 的 (min, max)，用於正規化。"""
        params = {}
        for m in METRICS:
            vals = [p[m] for p in active]
            v_min, v_max = min(vals), max(vals)
            if abs(v_max - v_min) < 1e-4:
                v_max = v_min + 1.0
            params[m] = (v_min, v_max)
        return params

    def _score(self, pt: dict, norm: dict) -> float:
        total_w = sum(self.weights.values())
        if total_w <= 0:
            return 0.0
        s = 0.0
        for m in METRICS:
            w = self.weights[m]
            if w == 0:
                continue
            v_min, v_max = norm[m]
            normalized = (pt[m] - v_min) / (v_max - v_min) * 100.0
            s += w * normalized
        return s / total_w

    def _redraw(self):
        active = [p for p in self.points if p["active"]]

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor("#1A1A1A")
        ax.figure.set_facecolor(DARK_BG)
        ax.tick_params(colors="#888", labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor("#333")
        ax.set_xlabel("WBC", color="#AAAAAA", fontsize=11)
        ax.set_ylabel("綜合分數 (0–100)", color="#AAAAAA", fontsize=11)
        ax.set_title("加權綜合預測曲線  (WBC)", color="#DDDDDD", fontsize=13, pad=10)
        ax.grid(color="#2A2A2A", linewidth=0.5, linestyle="--")

        if len(active) < 2:
            ax.text(
                0.5, 0.5, "使用中資料點不足（至少需 2 筆）",
                transform=ax.transAxes,
                ha="center", va="center", color="#555", fontsize=12,
            )
            self.canvas.draw()
            self.lbl_result.setText("資料不足，無法計算")
            return

        norm   = self._norm_params(active)
        wbc_a  = np.array([p["wbc"]          for p in active], dtype=float)
        score_a = np.array([self._score(p, norm) for p in active], dtype=float)

        # 趨勢線
        r2_text = "--"
        try:
            deg    = min(2, len(np.unique(wbc_a)) - 1)
            coeffs = np.polyfit(wbc_a, score_a, deg)
            poly   = np.poly1d(coeffs)
            x_fine = np.linspace(wbc_a.min(), wbc_a.max(), 400)
            y_fine = poly(x_fine)

            y_pred = poly(wbc_a)
            ss_res = np.sum((score_a - y_pred) ** 2)
            ss_tot = np.sum((score_a - score_a.mean()) ** 2)
            r2     = 1.0 - ss_res / ss_tot if ss_tot > 1e-10 else 0.0
            r2_text = f"{r2:.4f}"

            ax.plot(x_fine, y_fine, color="#378ADD", linewidth=2.2,
                    alpha=0.7, zorder=2, linestyle="--", label="趨勢線")
        except Exception:
            pass

        # 各指標顏色的散點（依 WBC 塗色）
        ax.scatter(
            wbc_a, score_a,
            color="#378ADD", s=75, zorder=5,
            edgecolors="white", linewidths=0.8,
            label="使用中資料點",
        )
        # WBC 標注
        for wx, sy in zip(wbc_a, score_a):
            ax.annotate(
                f"{int(wx)}",
                xy=(wx, sy), xytext=(0, 7),
                textcoords="offset points",
                ha="center", fontsize=8, color="#666",
            )

        ax.legend(
            facecolor="#1C1C1C", edgecolor="#3A3A3A",
            labelcolor="#DDD", fontsize=9,
        )
        self.canvas.draw()

        # 結果標籤
        r2_val = float(r2_text) if r2_text != "--" else None
        if r2_val is not None:
            if r2_val >= 0.85:
                c, verdict = "#00DC00", "正相關良好 ✅"
            elif r2_val >= 0.50:
                c, verdict = "#FFD93D", "相關中等 ⚠️"
            else:
                c, verdict = "#FF6B6B", "相關性低 ❌"
        else:
            c, verdict = "#888", "--"

        self.lbl_result.setText(
            f"R² = {r2_text}　　{verdict}　　"
            f"使用中: {len(active)} 筆　　WBC 範圍: {int(wbc_a.min())} – {int(wbc_a.max())}"
        )
        self.lbl_result.setStyleSheet(
            f"font-size:13px; font-weight:bold; color:{c};"
            f" background:{PANEL_BG}; padding:10px;"
            f" border:2px solid {c}; border-radius:6px;"
        )


# ─────────────────────────── ROI 選取元件 ────────────────────────
class ROIImageWidget(QWidget):
    """顯示圖片並讓使用者拖曳框選 ROI 的元件。"""
    roi_updated = pyqtSignal(tuple)   # (x, y, w, h) 圖片座標，或 () 表示清除

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pm      = None
        self._im_w = self._im_h = 1
        self._roi     = None   # QRect（widget 座標）
        self._drawing = False
        self._p0      = None
        self.setMinimumSize(520, 390)
        self.setCursor(Qt.CrossCursor)
        self.setStyleSheet("background:#0A0A0A;")

    def load(self, path):
        self._pm  = QPixmap(str(path))
        self._im_w = self._pm.width()
        self._im_h = self._pm.height()
        self._roi  = None
        self.update()

    def clear_roi(self):
        self._roi = None
        self.update()
        self.roi_updated.emit(())

    def _layout(self):
        """回傳 (x_off, y_off, scaled_w, scaled_h)。"""
        if not self._pm:
            return 0, 0, self.width(), self.height()
        ratio = min(self.width() / self._im_w, self.height() / self._im_h)
        sw = int(self._im_w * ratio)
        sh = int(self._im_h * ratio)
        return (self.width() - sw) // 2, (self.height() - sh) // 2, sw, sh

    def _to_img(self, pt: QPoint):
        xo, yo, sw, sh = self._layout()
        return (
            int((pt.x() - xo) / sw * self._im_w),
            int((pt.y() - yo) / sh * self._im_h),
        )

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._drawing = True
            self._p0 = e.pos()
            self._roi = QRect(e.pos(), e.pos())

    def mouseMoveEvent(self, e):
        if self._drawing:
            self._roi = QRect(self._p0, e.pos()).normalized()
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._drawing:
            self._drawing = False
            self._roi = QRect(self._p0, e.pos()).normalized()
            self.update()
            x0, y0 = self._to_img(self._roi.topLeft())
            x1, y1 = self._to_img(self._roi.bottomRight())
            x0 = max(0, min(x0, self._im_w - 1))
            y0 = max(0, min(y0, self._im_h - 1))
            x1 = max(x0 + 1, min(x1, self._im_w))
            y1 = max(y0 + 1, min(y1, self._im_h))
            self.roi_updated.emit((x0, y0, x1 - x0, y1 - y0))

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0A0A0A"))
        if self._pm:
            xo, yo, sw, sh = self._layout()
            p.drawPixmap(xo, yo, sw, sh, self._pm)
        if self._roi and not self._roi.isEmpty():
            p.setPen(QPen(QColor("#FF4444"), 2, Qt.DashLine))
            p.setBrush(QBrush(QColor(255, 68, 68, 30)))
            p.drawRect(self._roi)


# ─────────────────────────── 重新量測對話框 ──────────────────────
class RemeasureDialog(QDialog):
    """選取 ROI → 對選取的樣本資料夾重新跑數值量測。"""

    def __init__(self, points: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("重新量測 — 選取偵測範圍 ROI")
        self.resize(1150, 700)
        self.setStyleSheet(f"background:{DARK_BG}; color:#E0E0E0;")
        self.points   = points
        self._roi     = None    # (x, y, w, h) or None
        self._results = {}      # name → new stats

        self._build_ui()
        if self.lst.count() > 0:
            self.lst.setCurrentRow(0)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(8)

        hdr = QLabel("🔬  在右側圖片上拖曳滑鼠框選偵測範圍，然後點「開始量測」")
        hdr.setStyleSheet("font-size:14px; font-weight:bold; color:#378ADD; padding:6px;")
        root.addWidget(hdr)

        body = QHBoxLayout()
        body.setSpacing(8)

        # ── 左：樣本清單 ──
        lf = QFrame()
        lf.setFixedWidth(250)
        lf.setStyleSheet(
            f"QFrame {{ background:{PANEL_BG}; border:1px solid #333; border-radius:5px; }}"
        )
        ll = QVBoxLayout(lf)
        ll.setContentsMargins(8, 8, 8, 8)
        ll.setSpacing(6)

        ll.addWidget(self._sec("選擇要重新量測的樣本"))

        self.chk_all = QCheckBox("全選 / 全不選")
        self.chk_all.setChecked(True)
        self.chk_all.setStyleSheet("color:#CCC; font-size:12px; border:none;")
        self.chk_all.stateChanged.connect(self._toggle_all)
        ll.addWidget(self.chk_all)

        self.lst = QListWidget()
        self.lst.setStyleSheet(f"""
            QListWidget {{ background:#181818; color:#DDD;
                           border:none; font-size:11px; }}
            QListWidget::item {{ padding:5px; }}
            QListWidget::item:selected {{ background:{ROW_SEL}; }}
        """)
        self.lst.currentRowChanged.connect(self._on_row_changed)

        for p in sorted(self.points, key=lambda x: (x["wbc"], x["name"])):
            item = QListWidgetItem(f"WBC:{p['wbc']}  {p['name']}")
            item.setData(Qt.UserRole, p["name"])
            item.setCheckState(Qt.Checked)
            self.lst.addItem(item)

        ll.addWidget(self.lst)
        body.addWidget(lf)

        # ── 右：圖片 + ROI ──
        rf = QWidget()
        rl = QVBoxLayout(rf)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)

        self.roi_wgt = ROIImageWidget()
        self.roi_wgt.roi_updated.connect(self._on_roi)
        rl.addWidget(self.roi_wgt, 1)

        bar = QHBoxLayout()
        self.lbl_roi = QLabel("ROI: 未設定（量測全圖）")
        self.lbl_roi.setStyleSheet("color:#FFD93D; font-size:12px; border:none;")
        btn_clr = QPushButton("清除 ROI")
        btn_clr.setStyleSheet(
            "QPushButton { background:#2A2A2A; color:#CCC; border:1px solid #444;"
            " padding:5px 12px; border-radius:3px; }"
            " QPushButton:hover { background:#333; }"
        )
        btn_clr.clicked.connect(self._clear_roi)
        bar.addWidget(self.lbl_roi)
        bar.addStretch()
        bar.addWidget(btn_clr)
        rl.addLayout(bar)

        body.addWidget(rf, 1)
        root.addLayout(body)

        # ── 進度條 ──
        self.prog = QProgressBar()
        self.prog.setVisible(False)
        self.prog.setStyleSheet(
            "QProgressBar { background:#1C1C1C; color:#FFF; border:1px solid #333;"
            " border-radius:4px; text-align:center; }"
            " QProgressBar::chunk { background:#378ADD; border-radius:3px; }"
        )
        root.addWidget(self.prog)

        # ── 底部按鈕 ──
        btn_row = QHBoxLayout()
        self.btn_go = QPushButton("▶  開始量測")
        btn_cancel  = QPushButton("取消")
        self.btn_go.setStyleSheet(
            "QPushButton { background:#1A4A1A; color:#00DC00; border:1px solid #00DC00;"
            " padding:10px 28px; border-radius:4px; font-weight:bold; font-size:13px; }"
            " QPushButton:hover { background:#1E6A1E; }"
        )
        btn_cancel.setStyleSheet(
            "QPushButton { background:#2A2A2A; color:#CCC; border:1px solid #444;"
            " padding:10px 20px; border-radius:4px; }"
            " QPushButton:hover { background:#333; }"
        )
        self.btn_go.clicked.connect(self._run)
        btn_cancel.clicked.connect(self.reject)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_go)
        btn_row.addWidget(btn_cancel)
        root.addLayout(btn_row)

    def _sec(self, text):
        lbl = QLabel(text)
        lbl.setStyleSheet("color:#888; font-size:11px; border:none;")
        return lbl

    def _toggle_all(self, state):
        for i in range(self.lst.count()):
            self.lst.item(i).setCheckState(
                Qt.Checked if state == Qt.Checked else Qt.Unchecked
            )

    def _on_row_changed(self, row):
        if row < 0:
            return
        name = self.lst.item(row).data(Qt.UserRole)
        png  = get_representative_png(name)
        if png and png.exists():
            self.roi_wgt.load(png)

    def _on_roi(self, roi):
        self._roi = roi if roi else None
        if roi:
            x, y, w, h = roi
            self.lbl_roi.setText(f"ROI: x={x}  y={y}  w={w}  h={h}")
        else:
            self.lbl_roi.setText("ROI: 未設定（量測全圖）")

    def _clear_roi(self):
        self._roi = None
        self.roi_wgt.clear_roi()
        self.lbl_roi.setText("ROI: 未設定（量測全圖）")

    def _selected_names(self):
        return [
            self.lst.item(i).data(Qt.UserRole)
            for i in range(self.lst.count())
            if self.lst.item(i).checkState() == Qt.Checked
        ]

    def _run(self):
        if not _HAS_CV2:
            QMessageBox.warning(self, "缺少套件",
                "請先安裝 OpenCV：\npip install opencv-python")
            return
        names = self._selected_names()
        if not names:
            QMessageBox.warning(self, "警告", "請至少勾選一個樣本。")
            return

        self.btn_go.setEnabled(False)
        self.prog.setMaximum(len(names))
        self.prog.setValue(0)
        self.prog.setVisible(True)
        self._results = {}

        for i, name in enumerate(names):
            stats = measure_folder(DATA_DIR / name, self._roi)
            if stats:
                self._results[name] = stats
            self.prog.setValue(i + 1)
            QApplication.processEvents()

        self.btn_go.setEnabled(True)

        ok   = len(self._results)
        fail = len(names) - ok
        msg  = f"量測完成！\n✅ 成功更新：{ok} 筆"
        if fail:
            msg += f"\n⚠️ 找不到圖片：{fail} 筆"
        QMessageBox.information(self, "完成", msg)
        self.accept()

    def get_results(self):
        return self._results


# ─────────────────────────── 圖片全覽對話框 ──────────────────────
class ImageGalleryDialog(QDialog):
    """以格狀排列顯示一組樣本的代表縮圖。"""

    THUMB_W, THUMB_H = 200, 150
    COLS = 5

    def __init__(self, points: list, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1200, 820)
        self.setStyleSheet(f"background:{DARK_BG}; color:#E0E0E0;")

        root = QVBoxLayout(self)
        root.setSpacing(8)

        hdr = QLabel(f"{title}  —  共 {len(points)} 個樣本")
        hdr.setStyleSheet(
            "font-size:16px; font-weight:bold; color:#378ADD; padding:8px 12px;"
        )
        root.addWidget(hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border:none; }")
        inner = QWidget()
        inner.setStyleSheet(f"background:{DARK_BG};")
        grid = QGridLayout(inner)
        grid.setSpacing(10)
        grid.setContentsMargins(10, 10, 10, 10)

        sorted_pts = sorted(points, key=lambda p: (p["wbc"], p["name"]))
        for i, p in enumerate(sorted_pts):
            row_g = i // self.COLS
            col_g = i % self.COLS

            cell = QFrame()
            cell.setStyleSheet(
                f"QFrame {{ background:{PANEL_BG}; border:1px solid #333;"
                f" border-radius:6px; }}"
            )
            cl = QVBoxLayout(cell)
            cl.setContentsMargins(6, 6, 6, 6)
            cl.setSpacing(4)

            img_lbl = QLabel()
            img_lbl.setFixedSize(self.THUMB_W, self.THUMB_H)
            img_lbl.setAlignment(Qt.AlignCenter)
            img_lbl.setStyleSheet("background:#0A0A0A; border:none; border-radius:3px;")

            png = get_representative_png(p["name"])
            if png and png.exists():
                pm = QPixmap(str(png)).scaled(
                    self.THUMB_W, self.THUMB_H,
                    Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                img_lbl.setPixmap(pm)
            else:
                img_lbl.setText("無圖片")
                img_lbl.setStyleSheet(
                    "background:#111; color:#444; border:none; font-size:12px;"
                )

            info = QLabel(f"WBC: {p['wbc']}\n{p['name']}")
            info.setAlignment(Qt.AlignCenter)
            info.setWordWrap(True)
            info.setStyleSheet("color:#AAA; font-size:10px; border:none;")

            cl.addWidget(img_lbl)
            cl.addWidget(info)
            grid.addWidget(cell, row_g, col_g)

        scroll.setWidget(inner)
        root.addWidget(scroll)

        btn_close = QPushButton("關閉")
        btn_close.setStyleSheet(
            "QPushButton { background:#2A2A2A; color:#CCC; border:1px solid #555;"
            " padding:8px 24px; border-radius:4px; }"
            " QPushButton:hover { background:#383838; }"
        )
        btn_close.clicked.connect(self.close)
        root.addWidget(btn_close, 0, Qt.AlignRight)


# ─────────────────────────── 主視窗 ──────────────────────────────
class CurveEditorWindow(QMainWindow):
    def __init__(self, points):
        super().__init__()
        self.setWindowTitle("WBC 標準曲線編輯器")
        self.resize(1500, 900)
        self.setStyleSheet(f"background:{DARK_BG}; color:#E0E0E0;")

        self.points               = points
        self._current_metric      = "Intensity"
        self._pick_cid            = None
        self._scatter_artist      = None
        self._active_snapshot     = []     # 與 scatter 點順序一致
        self._selected_name       = None   # 目前標亮的樣本名稱
        self._suppress_row_signal = False  # 抑制程式內部觸發 currentCellChanged
        self._img_cache: dict     = {}     # name → QPixmap（代表縮圖）

        self._setup_ui()
        self._refresh()

    # ─────────────────────── UI 建構 ─────────────────────────────
    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ── 左側面板 ──────────────────────────────────────────────
        left = QFrame()
        left.setFixedWidth(175)
        left.setStyleSheet(
            f"QFrame {{ background:{PANEL_BG}; border:1px solid #333; border-radius:6px; }}"
        )
        ll = QVBoxLayout(left)
        ll.setContentsMargins(8, 10, 8, 10)
        ll.setSpacing(6)

        t = QLabel("📊 指標選擇")
        t.setStyleSheet("font-size:14px; font-weight:bold; color:#378ADD; border:none;")
        t.setAlignment(Qt.AlignCenter)
        ll.addWidget(t)

        self._metric_btns = {}
        for m in METRICS:
            btn = QPushButton(m)
            c = METRIC_COLORS[m]
            btn.setStyleSheet(f"""
                QPushButton {{
                    background:#2A2A2A; color:{c};
                    border:2px solid #333; border-radius:4px;
                    padding:7px; font-weight:bold; font-size:12px;
                }}
                QPushButton:checked {{ background:#1E2E40; border-color:{c}; }}
                QPushButton:hover   {{ background:#353535; }}
            """)
            btn.setCheckable(True)
            btn.setChecked(m == self._current_metric)
            btn.clicked.connect(lambda _, mm=m: self._select_metric(mm))
            ll.addWidget(btn)
            self._metric_btns[m] = btn

        ll.addSpacing(6)

        self.lbl_r2 = QLabel("R² = --")
        self.lbl_r2.setAlignment(Qt.AlignCenter)
        self.lbl_r2.setStyleSheet(
            "font-size:18px; font-weight:bold; color:#FFD93D; border:none; padding:6px;"
        )
        ll.addWidget(self.lbl_r2)

        self.lbl_pts = QLabel("使用中: 0 / 總計: 0")
        self.lbl_pts.setAlignment(Qt.AlignCenter)
        self.lbl_pts.setStyleSheet("font-size:11px; color:#777; border:none;")
        ll.addWidget(self.lbl_pts)

        ll.addStretch()

        btn_reload  = QPushButton("📂 重新輸入資料")
        btn_restore = QPushButton("🔄 全部還原")
        btn_gal_act = QPushButton("🖼 使用中 全覽")
        btn_gal_del = QPushButton("🖼 已刪除 全覽")
        btn_export  = QPushButton("💾 匯出 STANDARD_DB")

        btn_reload.setStyleSheet(self._btn_style("#777"))
        btn_restore.setStyleSheet(self._btn_style("#FFD93D"))
        btn_gal_act.setStyleSheet(self._btn_style("#44FF88"))
        btn_gal_del.setStyleSheet(self._btn_style("#FF6B6B"))
        btn_export.setStyleSheet(self._btn_style("#00DC00", bold=True, border=True))

        btn_remeasure = QPushButton("🔬 重新量測")
        btn_remeasure.setStyleSheet(self._btn_style("#5599FF"))

        btn_reload.clicked.connect(self._reload_data)
        btn_restore.clicked.connect(self._restore_all)
        btn_gal_act.clicked.connect(lambda: self._show_gallery(active=True))
        btn_gal_del.clicked.connect(lambda: self._show_gallery(active=False))
        btn_export.clicked.connect(self._export)
        btn_remeasure.clicked.connect(self._remeasure)

        ll.addWidget(btn_reload)
        ll.addWidget(btn_restore)
        ll.addWidget(btn_gal_act)
        ll.addWidget(btn_gal_del)
        ll.addWidget(btn_remeasure)
        ll.addWidget(btn_export)

        root.addWidget(left)

        # ── 中間：Tab（個別指標 / 綜合預測）────────────────────────
        self.center_tabs = QTabWidget()
        self.center_tabs.setStyleSheet(f"""
            QTabWidget::pane  {{ border:1px solid #2A2A2A; background:{DARK_BG}; border-radius:6px; }}
            QTabBar::tab {{
                background:#1E1E1E; color:#888;
                padding:8px 18px; border:none;
                border-bottom:2px solid transparent; font-size:13px; font-weight:bold;
            }}
            QTabBar::tab:selected  {{ color:#FFF; border-bottom:2px solid #378ADD; background:{DARK_BG}; }}
            QTabBar::tab:hover     {{ color:#CCC; background:#252525; }}
        """)

        # Tab 1 — 個別指標散點圖
        tab1 = QFrame()
        tab1.setStyleSheet(f"QFrame {{ background:{DARK_BG}; border:none; }}")
        t1l = QVBoxLayout(tab1)
        t1l.setContentsMargins(4, 4, 4, 4)
        t1l.setSpacing(4)

        hint = QLabel(
            "💡 點擊圖上的 ● → 軟刪除  ｜  點擊/鍵盤移動表格行 → 標亮  ｜  雙擊 / Enter → 切換狀態"
        )
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet(f"color:#555; font-size:11px; background:{DARK_BG}; border:none;")
        t1l.addWidget(hint)

        self.figure = Figure(facecolor=DARK_BG)
        self.figure.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.10)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet(f"background:{DARK_BG};")
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        t1l.addWidget(self.canvas, 1)

        self.center_tabs.addTab(tab1, "📈  個別指標")

        # Tab 2 — 綜合預測
        self.comp_widget = ComprehensiveWidget(self.points)
        self.center_tabs.addTab(self.comp_widget, "🧪  綜合預測")

        root.addWidget(self.center_tabs, 1)

        # ── 右側：表格 ────────────────────────────────────────────
        right = QFrame()
        right.setFixedWidth(450)
        right.setStyleSheet(
            f"QFrame {{ background:{PANEL_BG}; border:1px solid #333; border-radius:6px; }}"
        )
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 8, 8, 8)
        rl.setSpacing(6)

        # Active table
        self._add_section_header(rl, "✅  使用中的資料點", "#00DC00")
        self.tbl_active = self._make_table()
        self.tbl_active.currentCellChanged.connect(self._on_active_row_changed)
        self.tbl_active.itemDoubleClicked.connect(self._active_double_click)
        self.tbl_active.installEventFilter(self)
        rl.addWidget(self.tbl_active, 3)
        rl.addWidget(self._hint_label("點擊 → 標亮  ｜  雙擊 → 移至暫存刪除"))

        div = QFrame()
        div.setFrameShape(QFrame.HLine)
        div.setStyleSheet("background:#333; max-height:1px; border:none;")
        rl.addWidget(div)

        # Deleted table
        self._add_section_header(rl, "🗑️  暫存刪除的資料點", "#FF6B6B")
        self.tbl_deleted = self._make_table()
        self.tbl_deleted.currentCellChanged.connect(self._on_deleted_row_changed)
        self.tbl_deleted.itemDoubleClicked.connect(self._deleted_double_click)
        self.tbl_deleted.installEventFilter(self)
        rl.addWidget(self.tbl_deleted, 2)
        rl.addWidget(self._hint_label("點擊 → 標亮  ｜  雙擊 → 還原至使用中"))

        # ── 縮圖預覽區 ──
        div2 = QFrame()
        div2.setFrameShape(QFrame.HLine)
        div2.setStyleSheet("background:#333; max-height:1px; border:none;")
        rl.addWidget(div2)

        thumb_row = QHBoxLayout()
        thumb_row.setSpacing(8)

        self.lbl_thumb = QLabel()
        self.lbl_thumb.setFixedSize(160, 120)
        self.lbl_thumb.setAlignment(Qt.AlignCenter)
        self.lbl_thumb.setStyleSheet(
            "background:#0A0A0A; border:1px solid #333; border-radius:4px;"
        )
        self.lbl_thumb.setText("選取資料點\n預覽圖片")
        self.lbl_thumb.setStyleSheet(
            "background:#0A0A0A; color:#444; border:1px solid #2A2A2A;"
            " border-radius:4px; font-size:11px;"
        )

        self.lbl_thumb_info = QLabel("")
        self.lbl_thumb_info.setWordWrap(True)
        self.lbl_thumb_info.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.lbl_thumb_info.setStyleSheet(
            "color:#AAA; font-size:11px; border:none; padding:2px;"
        )

        thumb_row.addWidget(self.lbl_thumb)
        thumb_row.addWidget(self.lbl_thumb_info, 1)
        rl.addLayout(thumb_row)

        root.addWidget(right)

    # ─────────────────────── 鍵盤事件攔截 ───────────────────────
    def eventFilter(self, source, event):
        from PyQt5.QtCore import QEvent
        if event.type() == QEvent.KeyPress:
            key = event.key()
            if key in (Qt.Key_Return, Qt.Key_Enter):
                if source is self.tbl_active:
                    row = self.tbl_active.currentRow()
                    if row >= 0:
                        self._active_double_click(self.tbl_active.item(row, 0))
                    return True
                if source is self.tbl_deleted:
                    row = self.tbl_deleted.currentRow()
                    if row >= 0:
                        self._deleted_double_click(self.tbl_deleted.item(row, 0))
                    return True
        return super().eventFilter(source, event)

    # ─────────────────────── 小工具 ──────────────────────────────
    def _btn_style(self, color, bold=False, border=False):
        fw = "bold" if bold else "normal"
        bd = f"border:1px solid {color};" if border else "border:1px solid #444;"
        return (
            f"QPushButton {{ background:#222; color:{color}; {bd}"
            f" padding:8px; border-radius:4px; font-weight:{fw}; font-size:12px; }}"
            f" QPushButton:hover {{ background:#2E2E2E; }}"
        )

    def _add_section_header(self, layout, text, color):
        lbl = QLabel(text)
        lbl.setStyleSheet(
            f"font-size:13px; font-weight:bold; color:{color}; border:none; padding:2px;"
        )
        layout.addWidget(lbl)

    def _hint_label(self, text):
        lbl = QLabel(text)
        lbl.setStyleSheet("color:#444; font-size:10px; border:none;")
        return lbl

    def _make_table(self):
        tbl = QTableWidget()
        tbl.setColumnCount(4)
        tbl.setHorizontalHeaderLabels(["樣本名稱", "WBC", "指標", "數值"])
        tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2, 3):
            tbl.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tbl.setAlternatingRowColors(True)
        tbl.verticalHeader().setVisible(False)
        tbl.setStyleSheet(f"""
            QTableWidget {{
                background:#181818; color:#DDD;
                border:none; gridline-color:#2A2A2A; font-size:11px;
            }}
            QTableWidget::item {{ padding:4px; background:#181818; }}
            QTableWidget::item:alternate {{ background:#1E1E1E; }}
            QTableWidget::item:selected {{ background:{ROW_SEL}; color:#FFF; }}
            QHeaderView::section {{
                background:#252525; color:#AAA; padding:5px;
                border:none; border-bottom:1px solid #333; font-size:11px;
            }}
        """)
        return tbl

    # ─────────────────────── Refresh ─────────────────────────────
    def _refresh(self):
        self._draw_chart()
        self._update_tables()
        self.comp_widget.update_points(self.points)

    # ─────────────────────── 圖表 ────────────────────────────────
    def _draw_chart(self):
        m     = self._current_metric
        color = METRIC_COLORS[m]

        active  = [p for p in self.points if p["active"]]
        deleted = [p for p in self.points if not p["active"]]

        wbc_a = np.array([p["wbc"] for p in active],  dtype=float)
        val_a = np.array([p[m]    for p in active],   dtype=float)
        wbc_d = np.array([p["wbc"] for p in deleted], dtype=float)
        val_d = np.array([p[m]    for p in deleted],  dtype=float)

        # 斷開舊 pick callback
        if self._pick_cid is not None:
            try:
                self.canvas.mpl_disconnect(self._pick_cid)
            except Exception:
                pass
            self._pick_cid = None

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor("#1A1A1A")
        ax.figure.set_facecolor(DARK_BG)
        ax.tick_params(colors="#888", labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor("#333")
        ax.set_xlabel("WBC", color="#AAAAAA", fontsize=11)
        ax.set_ylabel(m,    color="#AAAAAA", fontsize=11)
        ax.set_title(f"{m}  vs  WBC", color="#DDDDDD", fontsize=13, pad=10)
        ax.grid(color="#2A2A2A", linewidth=0.6, linestyle="--")
        ax.xaxis.label.set_color("#AAAAAA")
        ax.yaxis.label.set_color("#AAAAAA")

        r2_val   = None
        r2_text  = "--"
        sel_name = self._selected_name

        # 趨勢線（僅用 active 點）
        if len(wbc_a) >= 2:
            try:
                deg    = min(2, len(np.unique(wbc_a)) - 1)
                coeffs = np.polyfit(wbc_a, val_a, deg)
                poly   = np.poly1d(coeffs)
                x_fine = np.linspace(wbc_a.min(), wbc_a.max(), 400)
                y_fine = poly(x_fine)

                y_pred = poly(wbc_a)
                ss_res = np.sum((val_a - y_pred) ** 2)
                ss_tot = np.sum((val_a - val_a.mean()) ** 2)
                r2_val  = 1.0 - ss_res / ss_tot if ss_tot > 1e-10 else 0.0
                r2_text = f"{r2_val:.4f}"

                ax.plot(x_fine, y_fine, color=color, linewidth=2,
                        alpha=0.6, zorder=2, label="趨勢線", linestyle="--")
            except Exception:
                pass

        # 刪除點：分「選中」與「一般」兩組
        if len(deleted):
            idx_d_nor = [i for i, p in enumerate(deleted) if p["name"] != sel_name]
            idx_d_sel = [i for i, p in enumerate(deleted) if p["name"] == sel_name]

            if idx_d_nor:
                ax.scatter(
                    wbc_d[idx_d_nor], val_d[idx_d_nor],
                    color="#555555", s=50, zorder=3,
                    alpha=0.55, marker="x", linewidths=1.5, label="已刪除"
                )
            if idx_d_sel:
                ax.scatter(
                    wbc_d[idx_d_sel], val_d[idx_d_sel],
                    color="#FF6B6B", s=130, zorder=4,
                    alpha=1.0, marker="x", linewidths=2.8, label="▶ 選中(刪除)"
                )

        # ── Active 點：分「選中」與「一般」兩組 ──
        self._scatter_artist  = None
        self._active_snapshot = active

        if len(wbc_a):
            # 分組：一般點 / 選中點
            idx_sel = [i for i, p in enumerate(active) if p["name"] == sel_name]
            idx_nor = [i for i, p in enumerate(active) if p["name"] != sel_name]

            if idx_nor:
                ax.scatter(
                    wbc_a[idx_nor], val_a[idx_nor],
                    color=color, s=70, zorder=5,
                    edgecolors="#444444", linewidths=0.8,
                    picker=8, label="使用中"
                )
            if idx_sel:
                ax.scatter(
                    wbc_a[idx_sel], val_a[idx_sel],
                    color=color, s=140, zorder=6,
                    edgecolors=POINT_SEL, linewidths=2.5,
                    picker=8, label="▶ 選中"
                )

            # 畫一個用來接 pick 的主 scatter（含全部 active 點）
            sc = ax.scatter(
                wbc_a, val_a,
                color="none", s=70, zorder=7,
                picker=8
            )
            self._scatter_artist = sc

        ax.legend(
            loc="upper left",
            facecolor="#1C1C1C", edgecolor="#3A3A3A",
            labelcolor="#DDDDDD", fontsize=9,
        )

        self.canvas.draw()
        self._pick_cid = self.canvas.mpl_connect("pick_event", self._on_pick)

        # stat labels
        n_act = len(active)
        n_all = len(self.points)
        self.lbl_pts.setText(f"使用中: {n_act} / 總計: {n_all}")

        if r2_val is not None:
            if r2_val >= 0.85:
                rc = "#00DC00"
            elif r2_val >= 0.50:
                rc = "#FFD93D"
            else:
                rc = "#FF6B6B"
        else:
            rc = "#777"
        self.lbl_r2.setText(f"R² = {r2_text}")
        self.lbl_r2.setStyleSheet(
            f"font-size:18px; font-weight:bold; color:{rc}; border:none; padding:6px;"
        )

    # ─────────────────────── Pick（圖上點擊）────────────────────
    def _on_pick(self, event):
        if event.artist is not self._scatter_artist:
            return
        ind = event.ind
        if not len(ind):
            return
        pt = self._active_snapshot[ind[0]]

        # 軟刪除
        for p in self.points:
            if p is pt:
                p["active"] = False
                self._selected_name = pt["name"]   # 標亮剛刪的點
                break

        self._refresh()
        self._show_thumb(self._selected_name)

        # 在「已刪除」表格中標亮剛移入的行
        deleted_sorted = sorted(
            [p for p in self.points if not p["active"]],
            key=lambda p: (p["wbc"], p["name"])
        )
        for row, p in enumerate(deleted_sorted):
            if p is pt:
                self.tbl_deleted.selectRow(row)
                self.tbl_deleted.scrollToItem(self.tbl_deleted.item(row, 0))
                break

    # ─────────────────────── 表格選擇變動（滑鼠/鍵盤共用）─────
    def _on_active_row_changed(self, row, col, prev_row, prev_col):
        if getattr(self, "_suppress_row_signal", False):
            return
        if row < 0:
            return
        active_sorted = sorted(
            [p for p in self.points if p["active"]],
            key=lambda p: (p["wbc"], p["name"])
        )
        if 0 <= row < len(active_sorted):
            self._selected_name = active_sorted[row]["name"]
            self._draw_chart()
            self._sync_other_table(self.tbl_deleted, is_active=False)
            self._repaint_row_bg()
            self._show_thumb(self._selected_name)

    def _on_deleted_row_changed(self, row, col, prev_row, prev_col):
        if getattr(self, "_suppress_row_signal", False):
            return
        if row < 0:
            return
        deleted_sorted = sorted(
            [p for p in self.points if not p["active"]],
            key=lambda p: (p["wbc"], p["name"])
        )
        if 0 <= row < len(deleted_sorted):
            self._selected_name = deleted_sorted[row]["name"]
            self._draw_chart()
            self._sync_other_table(self.tbl_active, is_active=True)
            self._repaint_row_bg()
            self._show_thumb(self._selected_name)

    def _sync_other_table(self, tbl, is_active: bool):
        """在另一個表格清除選取，避免兩邊同時亮藍底造成混淆。"""
        self._suppress_row_signal = True
        try:
            tbl.clearSelection()
            tbl.setCurrentCell(-1, -1)
        finally:
            self._suppress_row_signal = False

    def _repaint_row_bg(self):
        """重畫兩個表格的格底色（讓選中列出現淡藍底）。"""
        self._suppress_row_signal = True
        try:
            m = self._current_metric
            active_sorted = sorted(
                [p for p in self.points if p["active"]],
                key=lambda p: (p["wbc"], p["name"])
            )
            deleted_sorted = sorted(
                [p for p in self.points if not p["active"]],
                key=lambda p: (p["wbc"], p["name"])
            )
            self._fill_table(self.tbl_active,  active_sorted,  m)
            self._fill_table(self.tbl_deleted, deleted_sorted, m)

            # 重新把 currentCell 設回對應行（不觸發 callback）
            for row, p in enumerate(active_sorted):
                if p["name"] == self._selected_name:
                    self.tbl_active.setCurrentCell(row, 0)
                    self.tbl_active.scrollToItem(self.tbl_active.item(row, 0))
                    break
            for row, p in enumerate(deleted_sorted):
                if p["name"] == self._selected_name:
                    self.tbl_deleted.setCurrentCell(row, 0)
                    self.tbl_deleted.scrollToItem(self.tbl_deleted.item(row, 0))
                    break
        finally:
            self._suppress_row_signal = False

    # ─────────────────────── 表格雙擊（切換狀態）────────────────
    def _active_double_click(self, item):
        row = item.row()
        active_sorted = sorted(
            [p for p in self.points if p["active"]],
            key=lambda p: (p["wbc"], p["name"])
        )
        if 0 <= row < len(active_sorted):
            active_sorted[row]["active"] = False
            if self._selected_name == active_sorted[row]["name"]:
                self._selected_name = None
            self._refresh()

    def _deleted_double_click(self, item):
        row = item.row()
        deleted_sorted = sorted(
            [p for p in self.points if not p["active"]],
            key=lambda p: (p["wbc"], p["name"])
        )
        if 0 <= row < len(deleted_sorted):
            deleted_sorted[row]["active"] = True
            self._refresh()

    # ─────────────────────── 更新表格 ────────────────────────────
    def _update_tables(self):
        m = self._current_metric
        active_sorted = sorted(
            [p for p in self.points if p["active"]],
            key=lambda p: (p["wbc"], p["name"])
        )
        deleted_sorted = sorted(
            [p for p in self.points if not p["active"]],
            key=lambda p: (p["wbc"], p["name"])
        )
        self._suppress_row_signal = True
        try:
            self._fill_table(self.tbl_active,  active_sorted,  m)
            self._fill_table(self.tbl_deleted, deleted_sorted, m)

            if self._selected_name:
                for row, p in enumerate(active_sorted):
                    if p["name"] == self._selected_name:
                        self.tbl_active.setCurrentCell(row, 0)
                        self.tbl_active.scrollToItem(self.tbl_active.item(row, 0))
                        break
                for row, p in enumerate(deleted_sorted):
                    if p["name"] == self._selected_name:
                        self.tbl_deleted.setCurrentCell(row, 0)
                        self.tbl_deleted.scrollToItem(self.tbl_deleted.item(row, 0))
                        break
        finally:
            self._suppress_row_signal = False

    def _fill_table(self, tbl: QTableWidget, pts: list, metric: str):
        tbl.blockSignals(True)
        tbl.setRowCount(len(pts))
        for row, p in enumerate(pts):
            items = [
                QTableWidgetItem(p["name"]),
                QTableWidgetItem(str(p["wbc"])),
                QTableWidgetItem(metric),
                QTableWidgetItem(f"{p[metric]:.3f}"),
            ]
            items[1].setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)
            items[2].setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)
            items[3].setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)
            items[3].setForeground(QColor(METRIC_COLORS[metric]))

            is_sel = (p["name"] == self._selected_name)
            for col, it in enumerate(items):
                if is_sel:
                    it.setBackground(QColor(ROW_SEL))
                tbl.setItem(row, col, it)
        tbl.blockSignals(False)

    # ─────────────────────── 按鈕動作 ────────────────────────────
    def _select_metric(self, metric: str):
        self._current_metric = metric
        for m, btn in self._metric_btns.items():
            btn.setChecked(m == metric)
        self._refresh()

    def _restore_all(self):
        for p in self.points:
            p["active"] = True
        self._selected_name = None
        self._refresh()

    def _reload_data(self):
        samples = scan_folder(DATA_DIR)
        if not samples:
            QMessageBox.warning(self, "錯誤", f"找不到資料夾：\n{DATA_DIR}")
            return
        dlg = WBCInputDialog(samples, self)
        if dlg.exec_() == QDialog.Accepted:
            new_pts = dlg.get_points()
            if new_pts:
                self.points = new_pts
                save_cache(new_pts)
                self._selected_name = None
                self._refresh()

    def _remeasure(self):
        """開啟重新量測對話框，讓使用者框選 ROI 後重新計算各指標。"""
        if not _HAS_CV2:
            QMessageBox.warning(
                self, "缺少套件",
                "請先安裝 OpenCV：\npip install opencv-python"
            )
            return
        if not self.points:
            QMessageBox.warning(self, "警告", "目前沒有任何資料點。")
            return

        dlg = RemeasureDialog(self.points, self)
        if dlg.exec_() == QDialog.Accepted:
            results = dlg.get_results()
            if not results:
                return
            for p in self.points:
                if p["name"] in results:
                    new_stats = results[p["name"]]
                    for metric in METRICS:
                        if metric in new_stats:
                            p[metric] = new_stats[metric]
            save_cache(self.points)
            self._img_cache.clear()
            self._refresh()
            QMessageBox.information(
                self, "完成",
                f"已更新 {len(results)} 筆資料點的量測數值。"
            )

    # ─────────────────────── 縮圖 ────────────────────────────────
    def _get_thumb(self, name: str, w: int = 160, h: int = 120):
        key = (name, w, h)
        if key not in self._img_cache:
            png = get_representative_png(name)
            if png and png.exists():
                pm = QPixmap(str(png)).scaled(
                    w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                self._img_cache[key] = pm
            else:
                self._img_cache[key] = None
        return self._img_cache[key]

    def _show_thumb(self, name: str):
        """更新右下角縮圖預覽。"""
        if not name:
            self.lbl_thumb.clear()
            self.lbl_thumb.setText("選取資料點\n預覽圖片")
            self.lbl_thumb_info.setText("")
            return

        pm = self._get_thumb(name)
        if pm:
            self.lbl_thumb.setPixmap(pm)
            self.lbl_thumb.setText("")
        else:
            self.lbl_thumb.clear()
            self.lbl_thumb.setText("無圖片")

        pt = next((p for p in self.points if p["name"] == name), None)
        if pt:
            status = "✅ 使用中" if pt["active"] else "🗑️ 已刪除"
            self.lbl_thumb_info.setText(
                f"<b>{name}</b><br>"
                f"WBC: <span style='color:#FFD93D'>{pt['wbc']}</span><br>"
                f"{status}"
            )

    def _show_gallery(self, active: bool):
        pts = [p for p in self.points if p["active"] == active]
        if not pts:
            QMessageBox.information(
                self, "提示",
                "使用中" if active else "已刪除" + " 的資料點為空。"
            )
            return
        title = "✅ 使用中樣本全覽" if active else "🗑️ 已刪除樣本全覽"
        dlg = ImageGalleryDialog(pts, title, self)
        dlg.exec_()

    def _export(self):
        active = [p for p in self.points if p["active"]]
        if not active:
            QMessageBox.warning(self, "警告", "沒有使用中的資料點！")
            return
        bucket: dict = defaultdict(list)
        for p in active:
            bucket[p["wbc"]].append(p)

        lines = ["STANDARD_DB: Dict[int, Dict[str, float]] = {"]
        for wbc in sorted(bucket):
            grp = bucket[wbc]
            lines.append(f"    {wbc}: {{")
            for metric in METRICS:
                avg = sum(p[metric] for p in grp) / len(grp)
                lines.append(f'        "{metric}":{avg:>12.3f},')
            lines.append("    },")
        lines.append("}")
        ExportDialog("\n".join(lines) + "\n", self).exec_()


# ─────────────────────────── Entry Point ─────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # 統一整個 app 的 palette 為暗色
    from PyQt5.QtGui import QPalette
    pal = app.palette()
    pal.setColor(QPalette.Window,          QColor(DARK_BG))
    pal.setColor(QPalette.WindowText,      QColor("#E0E0E0"))
    pal.setColor(QPalette.Base,            QColor("#1C1C1C"))
    pal.setColor(QPalette.AlternateBase,   QColor("#222222"))
    pal.setColor(QPalette.Text,            QColor("#E0E0E0"))
    pal.setColor(QPalette.Button,          QColor("#2A2A2A"))
    pal.setColor(QPalette.ButtonText,      QColor("#E0E0E0"))
    pal.setColor(QPalette.Highlight,       QColor(ROW_SEL))
    pal.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
    app.setPalette(pal)

    points = load_cache()

    if not points:
        samples = scan_folder(DATA_DIR)
        if not samples:
            QMessageBox.critical(None, "錯誤", f"找不到資料夾：\n{DATA_DIR}")
            sys.exit(1)
        dlg = WBCInputDialog(samples)
        if dlg.exec_() != QDialog.Accepted:
            sys.exit(0)
        points = dlg.get_points()
        if not points:
            QMessageBox.warning(None, "警告", "未輸入任何 WBC 值。")
            sys.exit(0)
        save_cache(points)

    win = CurveEditorWindow(points)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
