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
from datetime import datetime

import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QTableWidget, QTableWidgetItem, QHeaderView,
    QDialog, QDialogButtonBox, QScrollArea, QFrame, QMessageBox,
    QFileDialog, QSpinBox, QDoubleSpinBox, QAbstractItemView, QTextEdit,
    QSizePolicy, QGridLayout, QStackedWidget, QTabWidget,
    QProgressBar, QCheckBox, QListWidget, QListWidgetItem,
    QSplitter, QComboBox,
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
import matplotlib.patches
matplotlib.rcParams['font.sans-serif'] = [
    'PingFang TC', 'PingFang HK', 'PingFang SC', 
    'Heiti TC', 'Heiti SC', 'Microsoft JhengHei', 
    'SimHei', 'Arial'
]
matplotlib.rcParams['axes.unicode_minus'] = False


# ─────────────────────────── 模型分析後端 (Orange / scikit-learn) ──────────
# 「加入 orange package 讓使用者選擇分析模型」：
#   優先使用 Orange 的 learner；若環境未安裝 Orange，
#   自動退回 scikit-learn（提供相同的模型比較功能），App 仍可正常運作。
import math

_HAS_ORANGE = False
_HAS_SKLEARN = False

try:
    from Orange.data import Domain, ContinuousVariable, Table as _OrangeTable
    from Orange.regression import (
        LinearRegressionLearner, RidgeRegressionLearner,
        RandomForestRegressionLearner, TreeLearner,
        KNNRegressionLearner, SVRLearner,
    )
    from Orange.evaluation import CrossValidation as _OrangeCV, RMSE as _OrangeRMSE, R2 as _OrangeR2
    _HAS_ORANGE = True
except Exception:
    _HAS_ORANGE = False

if not _HAS_ORANGE:
    try:
        from sklearn.linear_model import LinearRegression, Ridge
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.tree import DecisionTreeRegressor
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.svm import SVR
        from sklearn.model_selection import cross_val_predict, KFold
        from sklearn.metrics import r2_score, mean_squared_error
        _HAS_SKLEARN = True
    except Exception:
        _HAS_SKLEARN = False


# 模型名稱（兩種後端共用同一組顯示名稱，方便切換）
MODEL_NAMES = [
    "線性迴歸 (Linear)",
    "Ridge 迴歸",
    "隨機森林 (RF)",
    "決策樹 (Tree)",
    "k-近鄰 (kNN)",
    "支援向量 (SVR)",
]


class ModelEngine:
    """統一的模型比較引擎：對外提供相同 API，內部依後端切換。"""

    def __init__(self):
        if _HAS_ORANGE:
            self.backend = "Orange"
        elif _HAS_SKLEARN:
            self.backend = "scikit-learn"
        else:
            self.backend = None

    @property
    def available(self) -> bool:
        return self.backend is not None

    # ── Orange learner 工廠 ───────────────────────────────────────
    def _orange_learner(self, name, n):
        if name.startswith("線性"):
            return LinearRegressionLearner()
        if name.startswith("Ridge"):
            return RidgeRegressionLearner()
        if name.startswith("隨機森林"):
            return RandomForestRegressionLearner(n_estimators=120, random_state=0)
        if name.startswith("決策樹"):
            return TreeLearner()
        if name.startswith("k-近鄰"):
            return KNNRegressionLearner(n_neighbors=min(3, max(1, n - 1)))
        if name.startswith("支援向量"):
            return SVRLearner()
        return LinearRegressionLearner()

    def _sklearn_estimator(self, name, n):
        if name.startswith("線性"):
            return LinearRegression()
        if name.startswith("Ridge"):
            return Ridge(alpha=1.0)
        if name.startswith("隨機森林"):
            return RandomForestRegressor(n_estimators=120, random_state=0)
        if name.startswith("決策樹"):
            return DecisionTreeRegressor(random_state=0)
        if name.startswith("k-近鄰"):
            return KNeighborsRegressor(n_neighbors=min(3, max(1, n - 1)))
        if name.startswith("支援向量"):
            return SVR()
        return LinearRegression()

    def _orange_table(self, X, y):
        attrs = [ContinuousVariable(m) for m in METRICS]
        domain = Domain(attrs, ContinuousVariable("target"))
        return _OrangeTable.from_numpy(domain, X, y)

    def evaluate(self, X, y, names, k):
        """交叉驗證，回傳 [{name, r2, rmse}, ...]（依 R² 由高到低排序）。"""
        n = len(y)
        k = max(2, min(k, n))
        out = []
        if self.backend == "Orange":
            table = self._orange_table(X, y)
            learners = [self._orange_learner(nm, n) for nm in names]
            res = _OrangeCV(k=k)(table, learners)
            r2_arr = _OrangeR2(res)
            rmse_arr = _OrangeRMSE(res)
            for nm, r2v, rm in zip(names, r2_arr, rmse_arr):
                out.append({"name": nm, "r2": float(r2v), "rmse": float(rm)})
        else:
            cv = KFold(n_splits=k, shuffle=True, random_state=0)
            for nm in names:
                est = self._sklearn_estimator(nm, n)
                try:
                    yp = cross_val_predict(est, X, y, cv=cv)
                    r2v = float(r2_score(y, yp))
                    rm = float(math.sqrt(mean_squared_error(y, yp)))
                except Exception:
                    r2v, rm = float("nan"), float("nan")
                out.append({"name": nm, "r2": r2v, "rmse": rm})
        out.sort(key=lambda d: (d["r2"] if not math.isnan(d["r2"]) else -1e9), reverse=True)
        return out

    def _fitted_predictor(self, name, X, y):
        """以全部資料訓練指定模型，回傳 (predict 函式, 已訓練的模型物件)。"""
        n = len(y)
        if self.backend == "Orange":
            table = self._orange_table(X, y)
            learner = self._orange_learner(name, n)
            model = learner(table)
            attrs = [ContinuousVariable(m) for m in METRICS]
            domain = Domain(attrs, ContinuousVariable("target"))

            def predict(Xq):
                qt = _OrangeTable.from_numpy(domain, Xq, np.zeros(len(Xq)))
                return np.asarray(model(qt), dtype=float)

            return predict, model
        else:
            est = self._sklearn_estimator(name, n)
            est.fit(X, y)
            return (lambda Xq: np.asarray(est.predict(Xq), dtype=float)), est

    def fit_predict(self, name, X, y, X_query):
        """以全部資料訓練指定模型，回傳對 X_query 的預測值。"""
        predict, _ = self._fitted_predictor(name, X, y)
        return predict(X_query)

    @staticmethod
    def _perm_importance(predict, X, y, n_repeats=12):
        """模型無關的排列重要度：打亂某欄後 MSE 的增加量（越大越重要）。"""
        rng = np.random.default_rng(0)
        base = float(np.mean((y - predict(X)) ** 2))
        imp = np.zeros(X.shape[1])
        for j in range(X.shape[1]):
            scores = []
            for _ in range(n_repeats):
                Xp = X.copy()
                rng.shuffle(Xp[:, j])
                scores.append(float(np.mean((y - predict(Xp)) ** 2)))
            imp[j] = np.mean(scores) - base
        return imp

    def feature_importance(self, name, X, y):
        """
        回傳 (values, kind)：
          - 線性 / Ridge → 標準化係數         kind="coef"
          - 隨機森林 / 決策樹 → 內建重要度     kind="importance"
          - kNN / SVR（或無法取得時）→ 排列重要度 kind="permutation"
        values 長度 = len(METRICS)，順序與 METRICS 一致。
        """
        predict, model = self._fitted_predictor(name, X, y)

        if self.backend == "Orange":
            skl = getattr(model, "skl_model", None)
            if skl is not None:
                if hasattr(skl, "feature_importances_"):
                    return np.asarray(skl.feature_importances_, dtype=float), "importance"
                if hasattr(skl, "coef_"):
                    coef = np.ravel(np.asarray(skl.coef_, dtype=float))
                    return self._standardize_coef(coef, X), "coef"
            return self._perm_importance(predict, X, y), "permutation"

        # scikit-learn 後端
        if name.startswith("線性") or name.startswith("Ridge"):
            coef = np.ravel(np.asarray(model.coef_, dtype=float))
            return self._standardize_coef(coef, X), "coef"
        if name.startswith("隨機森林") or name.startswith("決策樹"):
            return np.asarray(model.feature_importances_, dtype=float), "importance"
        return self._perm_importance(predict, X, y), "permutation"

    @staticmethod
    def _standardize_coef(coef, X):
        """把原始係數換算成『標準化係數』(乘上各欄標準差)，讓不同單位的指標可比較。"""
        sd = X.std(axis=0)
        return coef * sd

# ─────────────────────────── 常數 ────────────────────────────────
METRICS = ["Intensity", "Luminance", "R", "G", "B", "H", "S"]
CACHE_FILE       = Path(__file__).parent / "raw_points.json"
ROI_HISTORY_FILE = Path(__file__).parent / "roi_history.json"
# 本機記住上次選的量測資料夾（列在 .gitignore，路徑不會進版控）
DATA_DIR_FILE    = Path(__file__).parent / "data_dir.json"

METRIC_COLORS = {
    "Intensity": "#CC2222",
    "Luminance": "#AA7700",
    "R":         "#DD1111",
    "G":         "#117733",
    "B":         "#1144CC",
    "H":         "#7722AA",
    "S":         "#CC1177",
}

DARK_BG   = "#FFFFFF"           # 主背景（白）
PANEL_BG  = "#F4F4F4"           # 面板背景（淺灰）
ROW_SEL   = "#C8DCFF"           # 選中行（淺藍）
POINT_SEL = "#222222"           # 選中點邊框

# ── 圖表配色（白底適用）──────────────────────────────────────────
CH_BG    = "#FFFFFF"    # 圖表背景
CH_GRID  = "#E0E0E0"    # 格線
CH_TICK  = "#333333"    # 刻度文字
CH_SPINE = "#AAAAAA"    # 坐標軸框
CH_LABEL = "#333333"    # 軸標籤
CH_TITLE = "#111111"    # 標題
CH_LINE  = "#1144BB"    # 趨勢線（深藍）


def _ax_style(ax, title="", xlabel="", ylabel="", fontsize_title=13, fontsize_label=11):
    """統一套用白底圖表樣式。"""
    ax.set_facecolor(CH_BG)
    ax.tick_params(colors=CH_TICK, labelsize=10)
    for sp in ax.spines.values():
        sp.set_edgecolor(CH_SPINE)
    ax.grid(color=CH_GRID, linewidth=0.7, linestyle="--")
    if title:  ax.set_title(title,  color=CH_TITLE, fontsize=fontsize_title, pad=8)
    if xlabel: ax.set_xlabel(xlabel, color=CH_LABEL, fontsize=fontsize_label)
    if ylabel: ax.set_ylabel(ylabel, color=CH_LABEL, fontsize=fontsize_label)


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


def scan_folder(data_dir: Path, progress_cb=None):
    """
    掃描 data_dir 下的每個子資料夾。
    優先使用 OpenCV 讀取所有圖片並平均；若無 OpenCV 則 fallback 讀 summary.txt。
    progress_cb(current, total, folder_name, img_count) 可選，用於更新進度條。
    """
    subfolders = [f for f in sorted(data_dir.iterdir()) if f.is_dir()]
    total = len(subfolders)
    samples = []

    for idx, folder in enumerate(subfolders):
        if _HAS_CV2:
            img_count = len(list(folder.glob("frame_*.png")))
            if progress_cb:
                progress_cb(idx, total, folder.name, img_count)
            params = measure_folder(folder)
        else:
            if progress_cb:
                progress_cb(idx, total, folder.name, 0)
            txt = folder / f"{folder.name}_summary.txt"
            params = parse_summary(txt) if txt.exists() else None

        if params:
            entry = {"name": folder.name}
            entry.update(params)
            samples.append(entry)

    if progress_cb:
        progress_cb(total, total, "", 0)
    return samples


def _load_saved_data_dir():
    try:
        p = Path(json.loads(DATA_DIR_FILE.read_text(encoding="utf-8"))["data_dir"])
    except Exception:
        return None
    return p if p.is_dir() else None


# 量測資料夾：命令列參數（python wbc_curve_editor.py <資料夾>）> 上次選的 > 需要時跳視窗選
DATA_DIR = _load_saved_data_dir()


def choose_data_dir(parent=None):
    """跳出視窗讓使用者選量測資料夾並記住；取消回傳 None。"""
    global DATA_DIR
    start = str(DATA_DIR) if DATA_DIR else str(Path.home())
    path = QFileDialog.getExistingDirectory(parent, "選擇量測資料夾", start)
    if not path:
        return None
    DATA_DIR = Path(path)
    try:
        DATA_DIR_FILE.write_text(json.dumps({"data_dir": path}, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return DATA_DIR


def require_data_dir(parent=None):
    """需要量測資料夾的操作呼叫：已指定就直接用，否則請使用者選；取消回傳 None。"""
    return DATA_DIR if DATA_DIR is not None else choose_data_dir(parent)


def get_representative_png(folder_name: str):
    """回傳資料夾中間那張 frame PNG，找不到（或還沒指定資料夾）回傳 None。"""
    if DATA_DIR is None:
        return None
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
        try:
            # cv2.imread 遇到中文等非 ASCII 路徑會直接回傳 None（樣本會被默默略過），改用 imdecode
            img = _cv2.imdecode(np.fromfile(str(png), dtype=np.uint8), _cv2.IMREAD_COLOR)
        except OSError:
            img = None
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
        pts = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        for p in pts:
            p.setdefault("rbc", 0)
            p.setdefault("neu", 0)
        return pts
    return None


# ─────────────────────────── WBC 輸入對話框 ──────────────────────
class WBCInputDialog(QDialog):
    """首頁：顯示所有樣本，讓使用者輸入 WBC；支援儲存/載入設定。"""

    def __init__(self, samples, parent=None):
        super().__init__(parent)
        self.setWindowTitle("WBC 標準曲線編輯器 — 輸入 WBC 設定")
        self.resize(950, 620)
        self.setStyleSheet(f"background:{DARK_BG}; color:#E0E0E0;")
        self.samples      = samples
        self.spin_map     = {}   # name → QSpinBox  (WBC)
        self.rbc_spin_map = {}   # name → QSpinBox  (RBC)
        self.neu_spin_map = {}   # name → QSpinBox  (Neu)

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
        headers = ["樣本名稱", "WBC", "RBC", "Neu"] + METRICS
        hdr_colors = {"WBC": "#378ADD", "RBC": "#FF6B6B", "Neu": "#44BB44"}
        for col, hdr in enumerate(headers):
            lbl = QLabel(hdr)
            lbl.setAlignment(Qt.AlignCenter)
            color = hdr_colors.get(hdr, METRIC_COLORS.get(hdr, "#AAA"))
            lbl.setStyleSheet(
                f"color:{color}; font-size:10px; font-weight:bold;"
                f" padding:4px; background:#252525; border-radius:2px;"
            )
            grid.addWidget(lbl, 0, col)

        def _make_spin():
            sp = QSpinBox()
            sp.setRange(0, 9999999)
            sp.setValue(0)
            sp.setAlignment(Qt.AlignCenter)
            sp.setStyleSheet(
                "QSpinBox { background:#2A2A2A; color:#FFF; border:1px solid #555;"
                " padding:3px; font-size:12px; }"
                " QSpinBox:focus { border-color:#378ADD; }"
            )
            return sp

        for row_idx, s in enumerate(samples, 1):
            # 樣本名稱
            name_lbl = QLabel(s["name"])
            name_lbl.setStyleSheet("font-size:11px; color:#CCC; padding:2px 4px;")
            grid.addWidget(name_lbl, row_idx, 0)

            # WBC 輸入框
            spin = _make_spin()
            grid.addWidget(spin, row_idx, 1)
            self.spin_map[s["name"]] = spin

            # RBC 輸入框
            rbc_spin = _make_spin()
            grid.addWidget(rbc_spin, row_idx, 2)
            self.rbc_spin_map[s["name"]] = rbc_spin

            # Neu 輸入框
            neu_spin = _make_spin()
            grid.addWidget(neu_spin, row_idx, 3)
            self.neu_spin_map[s["name"]] = neu_spin

            # 各項數值
            for col_idx, m in enumerate(METRICS, 4):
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

    # ── 自動從 raw_points.json 回填 WBC / RBC / Neu ──
    def _auto_load_from_cache(self):
        cached = load_cache()
        if not cached:
            return
        for p in cached:
            name = p["name"]
            if name in self.spin_map:
                self.spin_map[name].setValue(p.get("wbc", 0))
            if name in self.rbc_spin_map:
                self.rbc_spin_map[name].setValue(p.get("rbc", 0))
            if name in self.neu_spin_map:
                self.neu_spin_map[name].setValue(p.get("neu", 0))

    # ── 儲存設定（存 name → {wbc, rbc, neu}）──
    def _save_config(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "儲存細胞數設定", "cell_config.json", "JSON Files (*.json)"
        )
        if not path:
            return
        cfg = {
            name: {
                "wbc": self.spin_map[name].value(),
                "rbc": self.rbc_spin_map[name].value(),
                "neu": self.neu_spin_map[name].value(),
            }
            for name in self.spin_map
        }
        Path(path).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        QMessageBox.information(self, "完成", f"已儲存至\n{path}")

    # ── 載入設定 ──
    def _load_config(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "載入 WBC/RBC 設定", "", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as e:
            QMessageBox.warning(self, "錯誤", f"讀取失敗：{e}")
            return
        for name in self.spin_map:
            if name in cfg:
                v = cfg[name]
                # 相容舊格式（純數字）與新格式（dict）
                if isinstance(v, dict):
                    self.spin_map[name].setValue(int(v.get("wbc", 0)))
                    self.rbc_spin_map[name].setValue(int(v.get("rbc", 0)))
                    self.neu_spin_map[name].setValue(int(v.get("neu", 0)))
                else:
                    self.spin_map[name].setValue(int(v))
        QMessageBox.information(self, "完成", "設定已載入。")

    def _clear_all(self):
        for spin in self.spin_map.values():
            spin.setValue(0)
        for spin in self.rbc_spin_map.values():
            spin.setValue(0)
        for spin in self.neu_spin_map.values():
            spin.setValue(0)

    def get_points(self):
        points = []
        for s in self.samples:
            wbc = self.spin_map[s["name"]].value()
            rbc = self.rbc_spin_map[s["name"]].value()
            neu = self.neu_spin_map[s["name"]].value()
            if wbc == 0 and rbc == 0 and neu == 0:
                continue
            pt = {"name": s["name"], "wbc": wbc, "rbc": rbc, "neu": neu, "active": True}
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

    weights_changed = pyqtSignal(dict)   # 權重變動時向外廣播

    DEFAULT_WEIGHTS = {
        "Intensity": 0.30, "G": 0.20, "B": 0.20,
        "Luminance": 0.15, "R": 0.05, "H": 0.05, "S": 0.05,
    }

    def __init__(self, points: list, parent=None):
        super().__init__(parent)
        self.points  = points
        self.target  = "wbc"
        self.weights = {m: self.DEFAULT_WEIGHTS.get(m, 0.10) for m in METRICS}
        self.setStyleSheet(f"background:{DARK_BG}; color:#E0E0E0;")
        self._setup_ui()
        self._redraw()

    def update_points(self, points: list):
        self.points = points
        self._redraw()

    def update_target(self, target: str):
        self.target = target
        self._redraw()

    # ── UI ──────────────────────────────────────────────────────
    def _setup_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(6)
        splitter.setStyleSheet(
            "QSplitter::handle { background:#CCCCCC; }"
            " QSplitter::handle:hover { background:#378ADD; }"
        )

        # 左：權重面板
        left = QFrame()
        left.setMinimumWidth(190)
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

        btn_save_w = QPushButton("💾 儲存權重")
        btn_load_w = QPushButton("📂 載入權重")
        btn_reset  = QPushButton("↺ 重設為預設值")

        for btn, color in [
            (btn_save_w, "#378ADD"),
            (btn_load_w, "#44BB88"),
            (btn_reset,  "#AAA"),
        ]:
            btn.setStyleSheet(
                f"QPushButton {{ background:#252525; color:{color};"
                f" border:1px solid #444; padding:6px; border-radius:4px; }}"
                f" QPushButton:hover {{ background:#333; }}"
            )

        btn_save_w.clicked.connect(self._save_weights)
        btn_load_w.clicked.connect(self._load_weights)
        btn_reset.clicked.connect(self._reset_weights)

        ll.addWidget(btn_save_w)
        ll.addWidget(btn_load_w)
        ll.addWidget(btn_reset)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left)
        left_scroll.setMinimumWidth(200)
        left_scroll.setStyleSheet("QScrollArea { border:none; background:transparent; }")
        splitter.addWidget(left_scroll)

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

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([230, 900])
        root.addWidget(splitter)

    def current_weights(self) -> dict:
        """回傳目前各指標的歸一化權重（供外部讀取）。"""
        return dict(self.weights)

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
        self.weights_changed.emit(dict(self.weights))

    def _reset_weights(self):
        for m, sp in self.spinboxes.items():
            sp.blockSignals(True)
            sp.setValue(self.DEFAULT_WEIGHTS.get(m, 0.10))
            sp.blockSignals(False)
        self._on_weight_changed()

    def apply_weights(self, weights: dict):
        """由外部（模型診斷）套用一組權重，未列出的指標權重歸 0。"""
        for m, sp in self.spinboxes.items():
            sp.blockSignals(True)
            sp.setValue(float(weights.get(m, 0.0)))
            sp.blockSignals(False)
        self._on_weight_changed()

    def last_r2_text(self) -> str:
        """回傳最近一次重畫的綜合預測 R²（字串），供外部顯示。"""
        return getattr(self, "_last_r2_text", "--")

    def _save_weights(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "儲存權重設定", "weights_config.json", "JSON Files (*.json)"
        )
        if not path:
            return
        cfg = {m: sp.value() for m, sp in self.spinboxes.items()}
        Path(path).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        QMessageBox.information(self, "完成", f"權重已儲存至\n{path}")

    def _load_weights(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "載入權重設定", "", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as e:
            QMessageBox.warning(self, "錯誤", f"讀取失敗：{e}")
            return
        for m, sp in self.spinboxes.items():
            if m in cfg:
                sp.blockSignals(True)
                sp.setValue(float(cfg[m]))
                sp.blockSignals(False)
        self._on_weight_changed()
        QMessageBox.information(self, "完成", "權重設定已載入。")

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
        active = [p for p in self.points if p["active"] and p.get(self.target, 0) > 0]

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(CH_BG)
        ax.figure.set_facecolor(CH_BG)
        ax.tick_params(colors=CH_TICK, labelsize=10)
        for sp in ax.spines.values():
            sp.set_edgecolor(CH_SPINE)
        ax.grid(color=CH_GRID, linewidth=0.7, linestyle="--")

        if len(active) < 2:
            ax.text(
                0.5, 0.5, "使用中資料點不足（至少需 2 筆）",
                transform=ax.transAxes,
                ha="center", va="center", color="#555", fontsize=12,
            )
            self.canvas.draw()
            self.lbl_result.setText("資料不足，無法計算")
            return

        tgt_label = self.target.upper()
        norm    = self._norm_params(active)
        tgt_a   = np.array([p.get(self.target, 0) for p in active], dtype=float)
        score_a = np.array([self._score(p, norm)   for p in active], dtype=float)

        ax.set_xlabel(tgt_label, color=CH_LABEL, fontsize=11)
        ax.set_ylabel("綜合分數 (0-100)", color=CH_LABEL, fontsize=11)
        ax.set_title(f"加權綜合預測曲線  ({tgt_label})", color=CH_TITLE, fontsize=13, pad=10)

        # 趨勢線
        r2_text = "--"
        try:
            deg    = min(2, len(np.unique(tgt_a)) - 1)
            coeffs = np.polyfit(tgt_a, score_a, deg)
            poly   = np.poly1d(coeffs)
            x_fine = np.linspace(tgt_a.min(), tgt_a.max(), 400)

            y_pred = poly(tgt_a)
            ss_res = np.sum((score_a - y_pred) ** 2)
            ss_tot = np.sum((score_a - score_a.mean()) ** 2)
            r2     = 1.0 - ss_res / ss_tot if ss_tot > 1e-10 else 0.0
            r2_text = f"{r2:.4f}"
            self._last_r2_text = r2_text

            ax.plot(x_fine, poly(x_fine), color=CH_LINE, linewidth=2.2,
                    alpha=0.7, zorder=2, linestyle="--", label="趨勢線")
        except Exception:
            pass

        ax.scatter(tgt_a, score_a, color=CH_LINE, s=75, zorder=5,
                   edgecolors="white", linewidths=0.8, label="使用中資料點")
        for tx, sy in zip(tgt_a, score_a):
            ax.annotate(f"{int(tx)}", xy=(tx, sy), xytext=(0, 7),
                        textcoords="offset points",
                        ha="center", fontsize=8, color="#666")

        ax.legend(facecolor="#FFFFFF", edgecolor="#AAAAAA",
                  labelcolor="#333333", fontsize=9)
        self.canvas.draw()

        # 結果標籤
        r2_val = float(r2_text) if r2_text != "--" else None
        if r2_val is not None:
            if r2_val >= 0.85:
                c, verdict = "#117733", "正相關良好"
            elif r2_val >= 0.50:
                c, verdict = "#AA7700", "相關中等"
            else:
                c, verdict = "#CC2222", "相關性低"
        else:
            c, verdict = "#888", "--"

        self.lbl_result.setText(
            f"R² = {r2_text}　　{verdict}　　"
            f"使用中: {len(active)} 筆　　{tgt_label} 範圍: {int(tgt_a.min())} – {int(tgt_a.max())}"
        )
        self.lbl_result.setStyleSheet(
            f"font-size:17px; font-weight:bold; color:{c};"
            f" background:{PANEL_BG}; padding:10px;"
            f" border:2px solid {c}; border-radius:6px;"
        )


# ─────────────────────────── ROI 選取元件 ────────────────────────
class ROIImageWidget(QWidget):
    """顯示圖片並讓使用者拖曳框選 ROI 的元件。"""
    roi_updated = pyqtSignal(tuple)   # (x, y, w, h) 圖片座標，或 () 表示清除

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pm       = None
        self._im_w = self._im_h = 1
        self._img_roi  = None   # (x, y, w, h) 圖片像素座標（唯一儲存格式）
        self._drawing  = False
        self._drag_p0  = None   # 拖曳起點（widget 座標，僅拖曳中使用）
        self._drag_p1  = None   # 拖曳終點（widget 座標，僅拖曳中使用）
        self.setMinimumSize(520, 390)
        self.setCursor(Qt.CrossCursor)
        self.setStyleSheet("background:#0A0A0A;")

    def load(self, path):
        self._pm    = QPixmap(str(path))
        self._im_w  = self._pm.width()
        self._im_h  = self._pm.height()
        self._img_roi = None
        self.update()

    def clear_roi(self):
        self._img_roi = None
        self.update()
        self.roi_updated.emit(())

    def set_roi_from_data(self, x, y, w, h):
        """從圖片像素座標直接設定 ROI（用於載入歷史記錄）。"""
        self._img_roi = (x, y, w, h)
        self.update()
        self.roi_updated.emit(self._img_roi)

    def _layout(self):
        """回傳 (x_off, y_off, scaled_w, scaled_h)。"""
        if not self._pm:
            return 0, 0, self.width(), self.height()
        ratio = min(self.width() / self._im_w, self.height() / self._im_h)
        sw = int(self._im_w * ratio)
        sh = int(self._im_h * ratio)
        return (self.width() - sw) // 2, (self.height() - sh) // 2, sw, sh

    def _to_img(self, pt: QPoint):
        """widget 座標 → 圖片像素座標。"""
        xo, yo, sw, sh = self._layout()
        return (
            int((pt.x() - xo) / sw * self._im_w),
            int((pt.y() - yo) / sh * self._im_h),
        )

    def _img_to_widget_rect(self, x, y, w, h) -> QRect:
        """圖片像素座標 → widget 座標 QRect（供 paintEvent 使用）。"""
        xo, yo, sw, sh = self._layout()
        wx0 = int(x       / self._im_w * sw) + xo
        wy0 = int(y       / self._im_h * sh) + yo
        wx1 = int((x + w) / self._im_w * sw) + xo
        wy1 = int((y + h) / self._im_h * sh) + yo
        return QRect(QPoint(wx0, wy0), QPoint(wx1, wy1))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._drawing = True
            self._drag_p0 = e.pos()
            self._drag_p1 = e.pos()
            self._img_roi = None
            self.update()

    def mouseMoveEvent(self, e):
        if self._drawing:
            self._drag_p1 = e.pos()
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._drawing:
            self._drawing = False
            rect = QRect(self._drag_p0, e.pos()).normalized()
            x0, y0 = self._to_img(rect.topLeft())
            x1, y1 = self._to_img(rect.bottomRight())
            x0 = max(0, min(x0, self._im_w - 1))
            y0 = max(0, min(y0, self._im_h - 1))
            x1 = max(x0 + 1, min(x1, self._im_w))
            y1 = max(y0 + 1, min(y1, self._im_h))
            self._img_roi = (x0, y0, x1 - x0, y1 - y0)
            self._drag_p0 = self._drag_p1 = None
            self.update()
            self.roi_updated.emit(self._img_roi)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0A0A0A"))
        if self._pm:
            xo, yo, sw, sh = self._layout()
            p.drawPixmap(xo, yo, sw, sh, self._pm)

        p.setPen(QPen(QColor("#FF4444"), 2, Qt.DashLine))
        p.setBrush(QBrush(QColor(255, 68, 68, 30)))

        if self._drawing and self._drag_p0 and self._drag_p1:
            # 拖曳中：直接用 widget 座標畫即時預覽
            p.drawRect(QRect(self._drag_p0, self._drag_p1).normalized())
        elif self._img_roi:
            # 確定後：從圖片座標反算回 widget 座標，widget 縮放也不會跑掉
            p.drawRect(self._img_to_widget_rect(*self._img_roi))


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

        # ── 上次 ROI 記錄列 ──
        hist_bar = QHBoxLayout()
        self.lbl_last_roi = QLabel(self._last_roi_summary())
        self.lbl_last_roi.setStyleSheet("color:#88BBFF; font-size:11px; border:none;")
        btn_load_last = QPushButton("📌 載入上次 ROI")
        btn_load_last.setStyleSheet(
            "QPushButton { background:#2A2A2A; color:#88BBFF; border:1px solid #4466BB;"
            " padding:5px 12px; border-radius:3px; font-size:11px; }"
            " QPushButton:hover { background:#333; }"
        )
        btn_load_last.clicked.connect(self._load_last_roi)
        hist_bar.addWidget(self.lbl_last_roi)
        hist_bar.addStretch()
        hist_bar.addWidget(btn_load_last)
        rl.addLayout(hist_bar)

        body.addWidget(rf, 1)
        root.addLayout(body)

        # ── 進度條 ──
        self.lbl_progress = QLabel("")
        self.lbl_progress.setVisible(False)
        self.lbl_progress.setStyleSheet("color:#FFD93D; font-size:11px; border:none;")
        root.addWidget(self.lbl_progress)

        self.prog = QProgressBar()
        self.prog.setVisible(False)
        self.prog.setStyleSheet(
            "QProgressBar { background:#1C1C1C; color:#FFF; border:1px solid #333;"
            " border-radius:4px; text-align:center; }"
            " QProgressBar::chunk { background:#378ADD; border-radius:3px; }"
        )
        root.addWidget(self.prog)

        self.lbl_run_result = QLabel("")
        self.lbl_run_result.setAlignment(Qt.AlignCenter)
        self.lbl_run_result.setStyleSheet(
            "font-size:14px; font-weight:bold; color:#117733; border:none; padding:4px;"
        )
        self.lbl_run_result.setVisible(False)
        root.addWidget(self.lbl_run_result)

        # ── 底部按鈕 ──
        btn_row = QHBoxLayout()
        self.btn_go = QPushButton("▶  開始量測")
        btn_cancel = QPushButton("關閉")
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
        btn_cancel.clicked.connect(self.accept)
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

    # ── ROI 歷史紀錄 ─────────────────────────────────────────────
    def _load_roi_history(self):
        if ROI_HISTORY_FILE.exists():
            try:
                return json.loads(ROI_HISTORY_FILE.read_text(encoding="utf-8"))
            except Exception:
                pass
        return []

    def _save_roi_to_history(self):
        history = self._load_roi_history()
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "roi": list(self._roi) if self._roi else None,
            "samples": self._selected_names(),
        }
        history.append(entry)
        ROI_HISTORY_FILE.write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _last_roi_summary(self):
        history = self._load_roi_history()
        if not history:
            return "上次 ROI: 無記錄"
        last = history[-1]
        ts  = last.get("timestamp", "")
        roi = last.get("roi")
        if roi:
            x, y, w, h = roi
            return f"上次 ROI ({ts}): x={x}  y={y}  w={w}  h={h}"
        return f"上次 ROI ({ts}): 全圖"

    def _load_last_roi(self):
        history = self._load_roi_history()
        if not history:
            QMessageBox.information(self, "提示", "尚無 ROI 歷史記錄。")
            return
        last = history[-1]
        roi = last.get("roi")
        if not roi:
            QMessageBox.information(self, "提示", "上次量測使用全圖（無 ROI 框選）。")
            return
        x, y, w, h = roi
        self._roi = (x, y, w, h)
        self.roi_wgt.set_roi_from_data(x, y, w, h)
        self.lbl_roi.setText(f"ROI: x={x}  y={y}  w={w}  h={h}")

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
        self.lbl_progress.setVisible(True)
        self._results = {}

        for i, name in enumerate(names):
            img_count = len(list((DATA_DIR / name).glob("frame_*.png")))
            self.lbl_progress.setText(
                f"[{i + 1}/{len(names)}]  {name}　—　共 {img_count} 張圖片，分析中..."
            )
            QApplication.processEvents()
            stats = measure_folder(DATA_DIR / name, self._roi)
            if stats:
                self._results[name] = stats
            self.prog.setValue(i + 1)
            QApplication.processEvents()

        self.btn_go.setEnabled(True)
        self.btn_go.setText("🔄  重新量測")

        ok   = len(self._results)
        fail = len(names) - ok
        msg  = f"✅ 量測完成！成功：{ok} 筆"
        if fail:
            msg += f"　⚠️ 找不到圖片：{fail} 筆"
        self.lbl_run_result.setText(msg)
        self.lbl_run_result.setVisible(True)
        self.prog.setVisible(False)
        self.lbl_progress.setVisible(False)

        self._save_roi_to_history()
        self.lbl_last_roi.setText(self._last_roi_summary())

    def get_results(self):
        return self._results


# ─────────────────────────── 圖片全覽對話框 ──────────────────────
class ImageGalleryDialog(QDialog):
    """以格狀排列顯示一組樣本的代表縮圖。"""

    THUMB_W, THUMB_H = 200, 150
    COLS = 5

    def __init__(self, points: list, title: str, parent=None, target: str = "wbc"):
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

        sorted_pts = sorted(points, key=lambda p: (p.get(target, 0), p["name"]))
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

            info = QLabel(f"{target.upper()}: {p.get(target, 0)}\n{p['name']}")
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


# ─────────────────────────── PCA 分析元件 ────────────────────────
class PCAWidget(QWidget):
    """
    對所有使用中資料點做 PCA（主成分分析）：
      - 上左：PC1 vs PC2 散點圖（以 WBC 著色）
      - 上右：各指標在 PC1 / PC2 的負荷量 (loadings)
      - 下  ：PC1 vs WBC 迴歸曲線 + R²
    """

    def __init__(self, points: list, parent=None):
        super().__init__(parent)
        self.points  = points
        self.target  = "wbc"
        self.weights = {m: 1.0 for m in METRICS}   # 預設全等權重
        self.setStyleSheet(f"background:{DARK_BG}; color:#E0E0E0;")
        self._setup_ui()
        self._redraw()

    def update_points(self, points: list):
        self.points = points
        self._redraw()

    def update_target(self, target: str):
        self.target = target
        self._redraw()

    def update_weights(self, weights: dict):
        self.weights = weights
        top_m = max(weights, key=lambda m: weights[m])
        self.lbl_weight_hint.setText(
            f"權重來源：綜合預測  |  最高權重：{top_m} ({weights[top_m]:.2f})"
        )
        self.lbl_weight_hint.setStyleSheet("color:#378ADD; font-size:11px; border:none;")
        self._redraw()

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        # ── 工具列 ──────────────────────────────────────────────
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        self.lbl_weight_hint = QLabel("權重來源：綜合預測（等權重）")
        self.lbl_weight_hint.setStyleSheet("color:#555; font-size:11px; border:none;")
        toolbar.addWidget(self.lbl_weight_hint)

        toolbar.addStretch()

        btn_rerun = QPushButton("🔄  重新分析")
        btn_rerun.setStyleSheet(
            "QPushButton { background:#1A3A1A; color:#00DC00; border:1px solid #00DC00;"
            " padding:5px 16px; border-radius:4px; font-weight:bold; font-size:12px; }"
            " QPushButton:hover { background:#1E5A1E; }"
        )
        btn_rerun.clicked.connect(self._redraw)
        toolbar.addWidget(btn_rerun)

        root.addLayout(toolbar)

        self.figure = Figure(facecolor=DARK_BG)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet(f"background:{DARK_BG};")
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(self.canvas, 1)

        self.lbl_result = QLabel("—")
        self.lbl_result.setAlignment(Qt.AlignCenter)
        self.lbl_result.setStyleSheet(
            f"font-size:12px; font-weight:bold; color:#AAA;"
            f" background:{PANEL_BG}; padding:8px;"
            f" border:1px solid #333; border-radius:6px;"
        )
        root.addWidget(self.lbl_result)

    # ── 工具：設定白底 ax ─────────────────────────────────────────
    @staticmethod
    def _style_ax(ax, title, xlabel, ylabel):
        ax.set_facecolor(CH_BG)
        ax.tick_params(colors=CH_TICK, labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor(CH_SPINE)
        ax.grid(color=CH_GRID, linewidth=0.6, linestyle="--")
        ax.set_title(title,  color=CH_TITLE, fontsize=11, pad=6)
        ax.set_xlabel(xlabel, color=CH_LABEL, fontsize=9)
        ax.set_ylabel(ylabel, color=CH_LABEL, fontsize=9)

    # ── PCA (numpy SVD，不需 sklearn) ────────────────────────────
    @staticmethod
    def _pca(X):
        """回傳 (scores, loadings, explained_ratio)，X 已標準化。"""
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        explained = S ** 2 / np.sum(S ** 2)
        scores    = X @ Vt.T          # (n, n_components)
        return scores, Vt, explained  # loadings = Vt rows

    def _redraw(self, *_):
        """重新執行 PCA 並刷新圖表。*_ 吸收 clicked(bool) 的多餘參數。"""
        try:
            self._do_redraw()
        except Exception as exc:
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.set_facecolor(CH_BG)
            self.figure.set_facecolor(CH_BG)
            ax.text(0.5, 0.5, f"PCA 計算錯誤：\n{exc}",
                    transform=ax.transAxes, ha="center", va="center",
                    color="#FF6B6B", fontsize=11, wrap=True)
            self.canvas.draw()
            self.canvas.update()
            self.lbl_result.setText(f"錯誤：{exc}")

    def _do_redraw(self):
        tgt_label = self.target.upper()
        active = [p for p in self.points if p["active"] and p.get(self.target, 0) > 0]
        self.figure.clear()

        if len(active) < 3:
            ax = self.figure.add_subplot(111)
            ax.set_facecolor(CH_BG)
            self.figure.set_facecolor(CH_BG)
            ax.text(0.5, 0.5, f"PCA 需要至少 3 筆 {tgt_label} > 0 的使用中資料點",
                    transform=ax.transAxes, ha="center", va="center",
                    color="#555", fontsize=13)
            self.canvas.draw()
            self.canvas.update()
            self.lbl_result.setText("資料不足，無法執行 PCA")
            return

        # ── 建立特徵矩陣、標準化，再套用權重 ─────────────────────
        X   = np.array([[p[m] for m in METRICS] for p in active], dtype=float)
        wbc = np.array([p[self.target] for p in active], dtype=float)

        mu    = X.mean(axis=0)
        sigma = X.std(axis=0)
        sigma[sigma < 1e-8] = 1.0
        X_std = (X - mu) / sigma

        # 套用來自「綜合預測」的指標權重（各欄乘以對應權重）
        # 權重越高 → 該欄縮放越大 → 在 PCA 中佔越多變異
        w_vec = np.array([self.weights.get(m, 1.0) for m in METRICS], dtype=float)
        total_w = w_vec.sum()
        if total_w > 1e-8:
            w_vec = w_vec / total_w * len(METRICS)
        X_weighted = X_std * w_vec

        scores, loadings, explained = self._pca(X_weighted)
        pc1 = scores[:, 0]
        pc2 = scores[:, 1]

        # ── 子圖佈局 ─────────────────────────────────────────────
        gs = self.figure.add_gridspec(
            2, 2, hspace=0.45, wspace=0.32,
            left=0.07, right=0.96, top=0.93, bottom=0.09
        )
        ax_sc  = self.figure.add_subplot(gs[0, 0])
        ax_ld  = self.figure.add_subplot(gs[0, 1])
        ax_wbc = self.figure.add_subplot(gs[1, :])
        self.figure.set_facecolor(CH_BG)

        pct1 = explained[0] * 100
        pct2 = explained[1] * 100

        # ── 1. PC1 vs PC2 散點圖 ─────────────────────────────────
        self._style_ax(ax_sc,
                       "PCA 散點圖",
                       f"PC1  ({pct1:.1f}% 變異)",
                       f"PC2  ({pct2:.1f}% 變異)")

        sc = ax_sc.scatter(pc1, pc2, c=wbc, cmap="plasma",
                           s=80, edgecolors="#555", linewidths=0.8, zorder=5)
        cbar = self.figure.colorbar(sc, ax=ax_sc, pad=0.02)
        cbar.ax.tick_params(colors=CH_TICK, labelsize=7)
        cbar.set_label(tgt_label, color=CH_LABEL, fontsize=8)

        for i, p in enumerate(active):
            ax_sc.annotate(str(p.get(self.target, 0)), (pc1[i], pc2[i]),
                           xytext=(4, 3), textcoords="offset points",
                           fontsize=7, color="#888")

        # ── 2. 負荷量長條圖（PC1 / PC2）─────────────────────────
        self._style_ax(ax_ld, "主成分負荷量 (Loadings)", "指標", "Loading")
        x_pos = np.arange(len(METRICS))
        w = 0.35
        ax_ld.bar(x_pos - w / 2, loadings[0], w,
                  color="#1144BB", alpha=0.85, label=f"PC1 ({pct1:.1f}%)", zorder=3)
        ax_ld.bar(x_pos + w / 2, loadings[1], w,
                  color="#CC2222", alpha=0.85, label=f"PC2 ({pct2:.1f}%)", zorder=3)
        ax_ld.set_xticks(x_pos)
        ax_ld.set_xticklabels(METRICS, fontsize=8, color=CH_LABEL)
        ax_ld.axhline(0, color="#555", linewidth=0.8)
        ax_ld.legend(facecolor="#FFFFFF", edgecolor="#AAAAAA",
                     labelcolor="#333333", fontsize=8)

        # ── 3. PC1 vs WBC 迴歸 ──────────────────────────────────
        self._style_ax(ax_wbc,
                       f"PC1  vs  {tgt_label}  相關性",
                       tgt_label,
                       f"PC1  ({pct1:.1f}% 變異)")

        r2_val  = None
        r2_text = "--"
        deg = min(2, len(np.unique(wbc)) - 1)
        coeffs = np.polyfit(wbc, pc1, deg)
        poly   = np.poly1d(coeffs)
        x_fine = np.linspace(wbc.min(), wbc.max(), 400)

        y_pred = poly(wbc)
        ss_res = np.sum((pc1 - y_pred) ** 2)
        ss_tot = np.sum((pc1 - pc1.mean()) ** 2)
        r2_val  = 1.0 - ss_res / ss_tot if ss_tot > 1e-10 else 0.0
        r2_text = f"{r2_val:.4f}"

        ax_wbc.plot(x_fine, poly(x_fine), color=CH_LINE,
                    linewidth=2, alpha=0.7, linestyle="--",
                    label=f"趨勢線  R²={r2_text}", zorder=2)

        ax_wbc.scatter(wbc, pc1, c=wbc, cmap="plasma",
                       s=75, edgecolors="#444", linewidths=0.8, zorder=5)
        for wx, sy in zip(wbc, pc1):
            ax_wbc.annotate(f"{int(wx)}", (wx, sy),
                            xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=7, color="#666")
        ax_wbc.legend(facecolor="#FFFFFF", edgecolor="#AAAAAA",
                      labelcolor="#333333", fontsize=9)

        self.canvas.draw()
        self.canvas.update()       # 強制 Qt 刷新顯示

        # ── 結果標籤 ─────────────────────────────────────────────
        cum2 = (explained[0] + explained[1]) * 100
        if r2_val >= 0.85:
            c, verdict = "#117733", f"PC1 與 {tgt_label} 高度相關"
        elif r2_val >= 0.50:
            c, verdict = "#AA7700", f"PC1 與 {tgt_label} 中度相關"
        else:
            c, verdict = "#CC2222", f"PC1 與 {tgt_label} 相關性低"

        top_idx  = int(np.argmax(np.abs(loadings[0])))
        top_sign = "+" if loadings[0][top_idx] > 0 else "-"
        top_m    = METRICS[top_idx]

        self.lbl_result.setText(
            f"PC1 解釋 {pct1:.1f}%  |  PC2 解釋 {pct2:.1f}%  |  "
            f"前兩主成分累計 {cum2:.1f}%  |  "
            f"PC1 主要指標：{top_m}({top_sign})  |  "
            f"R²(PC1 vs {tgt_label}) = {r2_text}  |  {verdict}"
        )
        self.lbl_result.setStyleSheet(
            f"font-size:16px; font-weight:bold; color:{c};"
            f" background:{PANEL_BG}; padding:8px;"
            f" border:2px solid {c}; border-radius:6px;"
        )


# ─────────────────────────── 相關性總覽元件 ──────────────────────
class CorrelationWidget(QWidget):
    """
    顯示所有光學指標與 WBC / RBC / NEU 的 Pearson 相關係數：
      - 左：熱圖（指標 × 目標）
      - 右：|r| 長條圖排行
    任一目標值全為 0 時自動隱藏該目標欄。
    """

    def __init__(self, points: list, parent=None):
        super().__init__(parent)
        self.points = points
        self.target = "wbc"          # 目前游標（僅供高亮用，不過濾）
        self.setStyleSheet(f"background:{DARK_BG}; color:#111;")
        self._setup_ui()
        self._redraw()

    def update_points(self, points: list):
        self.points = points
        self._redraw()

    def update_target(self, target: str):
        self.target = target
        self._redraw()

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        self.figure = Figure(facecolor=CH_BG)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet(f"background:{CH_BG};")
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(self.canvas, 1)

        self.lbl_result = QLabel("—")
        self.lbl_result.setAlignment(Qt.AlignCenter)
        self.lbl_result.setWordWrap(True)
        self.lbl_result.setStyleSheet(
            f"font-size:16px; font-weight:bold; color:#111;"
            f" background:{PANEL_BG}; padding:10px;"
            f" border:1px solid #BBBBBB; border-radius:6px;"
        )
        root.addWidget(self.lbl_result)

    @staticmethod
    def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
        n = len(x)
        if n < 2:
            return 0.0
        mx, my = x.mean(), y.mean()
        sx, sy = x - mx, y - my
        denom = np.sqrt((sx ** 2).sum() * (sy ** 2).sum())
        return float((sx * sy).sum() / denom) if denom > 1e-10 else 0.0

    def _redraw(self):
        active = [p for p in self.points if p["active"]]
        self.figure.clear()
        self.figure.set_facecolor(CH_BG)

        if len(active) < 3:
            ax = self.figure.add_subplot(111)
            ax.set_facecolor(CH_BG)
            ax.text(0.5, 0.5, "需要至少 3 筆使用中資料點",
                    transform=ax.transAxes, ha="center", va="center",
                    color="#999", fontsize=13)
            self.canvas.draw()
            self.canvas.update()
            self.lbl_result.setText("資料不足")
            return

        # 決定有哪些目標有足夠資料
        targets = []
        for tgt in ["wbc", "rbc", "neu"]:
            pts = [p for p in active if p.get(tgt, 0) > 0]
            if len(pts) >= 3:
                targets.append(tgt)

        if not targets:
            ax = self.figure.add_subplot(111)
            ax.set_facecolor(CH_BG)
            ax.text(0.5, 0.5, "WBC / RBC / NEU 皆無足夠資料（需 ≥3 筆 > 0）",
                    transform=ax.transAxes, ha="center", va="center",
                    color="#999", fontsize=13)
            self.canvas.draw()
            self.canvas.update()
            return

        # ── 計算 Pearson R 矩陣  shape: (n_metrics, n_targets) ──
        n_m = len(METRICS)
        n_t = len(targets)
        R = np.zeros((n_m, n_t))
        for j, tgt in enumerate(targets):
            pts = [p for p in active if p.get(tgt, 0) > 0]
            tgt_arr = np.array([p[tgt] for p in pts], dtype=float)
            for i, m in enumerate(METRICS):
                met_arr = np.array([p[m] for p in pts], dtype=float)
                R[i, j] = self._pearson_r(met_arr, tgt_arr)

        # ── 子圖佈局 ────────────────────────────────────────────────
        gs = self.figure.add_gridspec(
            1, 2, wspace=0.45,
            left=0.06, right=0.97, top=0.90, bottom=0.12
        )
        ax_heat = self.figure.add_subplot(gs[0, 0])
        ax_bar  = self.figure.add_subplot(gs[0, 1])

        # ── 熱圖 ────────────────────────────────────────────────────
        im = ax_heat.imshow(R, aspect="auto", cmap="RdYlGn",
                            vmin=-1, vmax=1, interpolation="nearest")
        ax_heat.set_xticks(range(n_t))
        ax_heat.set_xticklabels([t.upper() for t in targets],
                                 color=CH_LABEL, fontsize=13, fontweight="bold")
        ax_heat.set_yticks(range(n_m))
        ax_heat.set_yticklabels(METRICS, color=CH_LABEL, fontsize=11)
        # 在格內標示數值
        for i in range(n_m):
            for j in range(n_t):
                r = R[i, j]
                txt_c = "white" if abs(r) > 0.65 else "black"
                ax_heat.text(j, i, f"{r:+.2f}", ha="center", va="center",
                             fontsize=12, fontweight="bold", color=txt_c)
        # 高亮目前 target 欄
        if self.target in targets:
            tj = targets.index(self.target)
            for i in range(n_m):
                ax_heat.add_patch(
                    matplotlib.patches.Rectangle(
                        (tj - 0.5, i - 0.5), 1, 1,
                        linewidth=2.5, edgecolor="#1144BB", facecolor="none"
                    )
                )
        cbar = self.figure.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors=CH_TICK, labelsize=9)
        _ax_style(ax_heat, title="相關係數熱圖 (Pearson R)", fontsize_title=12)
        ax_heat.tick_params(bottom=False, left=False)

        # ── |r| 長條排行圖 ──────────────────────────────────────────
        x_pos = np.arange(n_m)
        w = 0.28
        tgt_colors = ["#1144BB", "#CC2222", "#44BB44"]
        for j, tgt in enumerate(targets):
            ax_bar.bar(
                x_pos + (j - (n_t - 1) / 2) * w,
                np.abs(R[:, j]), w,
                label=tgt.upper(),
                color=tgt_colors[j % 3], alpha=0.82, zorder=3
            )
        ax_bar.axhline(0.85, color="#117733", linewidth=1.5,
                       linestyle="--", alpha=0.7, label="高相關 0.85")
        ax_bar.axhline(0.50, color="#AA7700", linewidth=1.5,
                       linestyle="--", alpha=0.7, label="中相關 0.50")
        ax_bar.set_xticks(x_pos)
        ax_bar.set_xticklabels(METRICS, color=CH_LABEL, fontsize=10, rotation=20, ha="right")
        ax_bar.set_ylim(0, 1.12)
        ax_bar.set_ylabel("|Pearson R|", color=CH_LABEL, fontsize=11)
        ax_bar.legend(facecolor="#FFFFFF", edgecolor="#AAAAAA",
                      labelcolor="#333333", fontsize=9)
        _ax_style(ax_bar, title="|相關係數| 排行", fontsize_title=12)

        self.canvas.draw()
        self.canvas.update()

        # ── 結果標籤：各目標最佳指標 ────────────────────────────────
        summary_parts = []
        for j, tgt in enumerate(targets):
            best_i = int(np.argmax(np.abs(R[:, j])))
            r_best = R[best_i, j]
            direction = "正相關" if r_best > 0 else "負相關"
            if abs(r_best) >= 0.85:
                grade = "高度"
            elif abs(r_best) >= 0.50:
                grade = "中度"
            else:
                grade = "低度"
            summary_parts.append(
                f"{tgt.upper()} 最相關指標：{METRICS[best_i]}（r={r_best:+.3f}，{grade}{direction}）"
            )
        self.lbl_result.setText("　　|　　".join(summary_parts))
        self.lbl_result.setStyleSheet(
            f"font-size:16px; font-weight:bold; color:#111;"
            f" background:{PANEL_BG}; padding:10px;"
            f" border:2px solid #1144BB; border-radius:6px;"
        )


# ─────────────────────────── 模型選擇元件 ────────────────────────
MODEL_CONFIG_PATH = Path(__file__).resolve().parent / "model_config.json"


class ModelSelectionWidget(QWidget):
    """
    模型選擇與比較：
      - 以 Orange（或 scikit-learn 後備）對多種迴歸模型做交叉驗證
      - 依 R² 排名，自動標出「最相關」的模型
      - 使用者可挑選一個模型「保留」（存進 model_config.json）並畫出預測曲線
      - 由診斷結果取前 N 名指標，一鍵推導並套用至「綜合預測」權重
    """

    # 要求把推導出的權重套到綜合預測（dict: metric→weight）+ 說明文字
    weights_suggested = pyqtSignal(dict, str)

    def __init__(self, points: list, parent=None):
        super().__init__(parent)
        self.points = points
        self.target = "wbc"
        self.engine = ModelEngine()
        self._results = []          # evaluate() 的結果
        self._kept_name = None      # 目前保留的模型名稱
        self.setStyleSheet(f"background:{DARK_BG}; color:#E0E0E0;")
        self._setup_ui()
        self._load_kept()
        self._evaluate()

    # ── 對外 API（與其他分頁一致）─────────────────────────────────
    def update_points(self, points: list):
        self.points = points
        self._evaluate()

    def update_target(self, target: str):
        self.target = target
        self._load_kept()
        self._evaluate()

    # ── UI ──────────────────────────────────────────────────────
    def _setup_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setStyleSheet(
            "QSplitter::handle { background:#CCCCCC; }"
            " QSplitter::handle:horizontal { width:6px; }"
        )

        # ── 左：控制面板（可捲動）──
        left = QFrame()
        left.setStyleSheet(
            f"QFrame {{ background:{PANEL_BG}; border:1px solid #333; border-radius:6px; }}"
        )
        ll = QVBoxLayout(left)
        ll.setContentsMargins(10, 10, 10, 10)
        ll.setSpacing(8)

        title = QLabel("🤖 分析模型選擇")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size:14px; font-weight:bold; color:#378ADD; border:none;")
        ll.addWidget(title)

        backend_txt = (f"後端：{self.engine.backend}" if self.engine.available
                       else "⚠ 未安裝 Orange 或 scikit-learn")
        self.lbl_backend = QLabel(backend_txt)
        self.lbl_backend.setWordWrap(True)
        self.lbl_backend.setStyleSheet(
            f"color:{'#117733' if self.engine.available else '#CC2222'};"
            " font-size:11px; border:none;"
        )
        ll.addWidget(self.lbl_backend)

        if not _HAS_ORANGE:
            tip = QLabel("（建議安裝 Orange：pip install Orange3，\n目前以 scikit-learn 後備執行）")
            tip.setWordWrap(True)
            tip.setStyleSheet("color:#888; font-size:10px; border:none;")
            ll.addWidget(tip)

        sel_lbl = QLabel("要比較的模型：")
        sel_lbl.setStyleSheet("color:#555; font-size:11px; border:none; padding-top:4px;")
        ll.addWidget(sel_lbl)

        self.model_checks = {}
        for nm in MODEL_NAMES:
            cb = QCheckBox(nm)
            cb.setChecked(True)
            cb.setStyleSheet("color:#333; font-size:12px; border:none;")
            ll.addWidget(cb)
            self.model_checks[nm] = cb

        # k 折
        kf_row = QHBoxLayout()
        kf_lbl = QLabel("交叉驗證 k 折：")
        kf_lbl.setStyleSheet("color:#555; font-size:11px; border:none;")
        self.spin_k = QSpinBox()
        self.spin_k.setRange(2, 10)
        self.spin_k.setValue(5)
        self.spin_k.setStyleSheet(
            "QSpinBox { background:#FFF; color:#333; border:1px solid #AAA; padding:3px; }"
        )
        kf_row.addWidget(kf_lbl)
        kf_row.addWidget(self.spin_k)
        ll.addLayout(kf_row)

        btn_eval = QPushButton("🔄 重新評估模型")
        btn_eval.setStyleSheet(
            "QPushButton { background:#1A3A1A; color:#00DC00; border:1px solid #00DC00;"
            " padding:7px; border-radius:4px; font-weight:bold; font-size:12px; }"
            " QPushButton:hover { background:#1E5A1E; }"
        )
        btn_eval.clicked.connect(self._evaluate)
        ll.addWidget(btn_eval)

        ll.addSpacing(6)
        keep_lbl = QLabel("保留模型：")
        keep_lbl.setStyleSheet("color:#555; font-size:11px; border:none;")
        ll.addWidget(keep_lbl)

        self.combo_keep = QComboBox()
        self.combo_keep.setStyleSheet(
            "QComboBox { background:#FFF; color:#333; border:1px solid #AAA; padding:5px; }"
        )
        self.combo_keep.currentTextChanged.connect(self._on_keep_combo_changed)
        ll.addWidget(self.combo_keep)

        btn_keep = QPushButton("💾 保留此模型")
        btn_keep.setStyleSheet(
            "QPushButton { background:#252525; color:#378ADD; border:1px solid #444;"
            " padding:7px; border-radius:4px; font-weight:bold; }"
            " QPushButton:hover { background:#333; }"
        )
        btn_keep.clicked.connect(self._keep_selected)
        ll.addWidget(btn_keep)

        self.lbl_kept = QLabel("尚未保留任何模型")
        self.lbl_kept.setWordWrap(True)
        self.lbl_kept.setStyleSheet("color:#117733; font-size:11px; border:none; padding-top:4px;")
        ll.addWidget(self.lbl_kept)

        ll.addStretch()

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left)
        left_scroll.setMinimumWidth(210)
        left_scroll.setStyleSheet("QScrollArea { border:none; background:transparent; }")

        # ── 右：圖表 ──
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(4)

        # 上：模型比較 / 預測；下：模型診斷（特徵重要度）——上下可拖曳縮放
        v_split = QSplitter(Qt.Vertical)
        v_split.setChildrenCollapsible(False)
        v_split.setHandleWidth(6)
        v_split.setStyleSheet(
            "QSplitter::handle { background:#CCCCCC; }"
            " QSplitter::handle:hover { background:#378ADD; }"
        )

        self.figure = Figure(facecolor=CH_BG)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet(f"background:{CH_BG};")
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v_split.addWidget(self.canvas)

        # ── 模型診斷區 ──
        diag_box = QFrame()
        diag_box.setStyleSheet(
            f"QFrame {{ background:{CH_BG}; border:1px solid #CFCFCF; border-radius:6px; }}"
        )
        dl = QVBoxLayout(diag_box)
        dl.setContentsMargins(6, 4, 6, 6)
        dl.setSpacing(2)

        diag_title = QLabel("📈 模型診斷 — 特徵重要度 / 係數")
        diag_title.setStyleSheet(
            "font-size:12px; font-weight:bold; color:#378ADD; border:none;"
        )
        dl.addWidget(diag_title)

        self.diag_figure = Figure(facecolor=CH_BG)
        self.diag_canvas = FigureCanvas(self.diag_figure)
        self.diag_canvas.setStyleSheet(f"background:{CH_BG};")
        self.diag_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        dl.addWidget(self.diag_canvas, 1)

        self.lbl_diag = QLabel("選定模型後，這裡顯示各指標對預測的貢獻。")
        self.lbl_diag.setWordWrap(True)
        self.lbl_diag.setStyleSheet("color:#666; font-size:11px; border:none;")
        dl.addWidget(self.lbl_diag)

        # ── 串接流程：取前 N 名指標 → 套用到綜合預測權重 ──
        apply_row = QHBoxLayout()
        apply_row.setSpacing(6)
        apply_lbl = QLabel("保留前")
        apply_lbl.setStyleSheet("color:#555; font-size:11px; border:none;")
        self.spin_topn = QSpinBox()
        self.spin_topn.setRange(1, len(METRICS))
        self.spin_topn.setValue(3)
        self.spin_topn.setStyleSheet(
            "QSpinBox { background:#FFF; color:#333; border:1px solid #AAA; padding:2px; }"
        )
        apply_lbl2 = QLabel("名指標")
        apply_lbl2.setStyleSheet("color:#555; font-size:11px; border:none;")
        btn_apply = QPushButton("⚡ 套用至綜合預測權重")
        btn_apply.setStyleSheet(
            "QPushButton { background:#1E2E40; color:#FFD93D; border:1px solid #FFD93D;"
            " padding:6px 10px; border-radius:4px; font-weight:bold; font-size:12px; }"
            " QPushButton:hover { background:#2A3E55; }"
        )
        btn_apply.clicked.connect(self._apply_to_comprehensive)
        apply_row.addWidget(apply_lbl)
        apply_row.addWidget(self.spin_topn)
        apply_row.addWidget(apply_lbl2)
        apply_row.addWidget(btn_apply, 1)
        dl.addLayout(apply_row)

        v_split.addWidget(diag_box)
        v_split.setStretchFactor(0, 3)
        v_split.setStretchFactor(1, 2)
        v_split.setSizes([520, 340])
        rl.addWidget(v_split, 1)

        self.lbl_result = QLabel("—")
        self.lbl_result.setAlignment(Qt.AlignCenter)
        self.lbl_result.setWordWrap(True)
        self.lbl_result.setStyleSheet(
            f"font-size:15px; font-weight:bold; color:#111;"
            f" background:{PANEL_BG}; padding:10px;"
            f" border:1px solid #BBBBBB; border-radius:6px;"
        )
        rl.addWidget(self.lbl_result)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([240, 900])
        root.addWidget(splitter)

    # ── 資料 ─────────────────────────────────────────────────────
    def _feature_matrix(self):
        active = [p for p in self.points if p["active"] and p.get(self.target, 0) > 0]
        if len(active) < 3:
            return None, None
        X = np.array([[p[m] for m in METRICS] for p in active], dtype=float)
        y = np.array([p[self.target] for p in active], dtype=float)
        return X, y

    # ── 設定檔（保留的模型）──────────────────────────────────────
    def _load_kept(self):
        self._kept_name = None
        try:
            if MODEL_CONFIG_PATH.exists():
                cfg = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
                entry = cfg.get(self.target)
                if entry:
                    self._kept_name = entry.get("model")
        except Exception:
            self._kept_name = None
        if hasattr(self, "lbl_kept"):
            self._refresh_kept_label()

    def _refresh_kept_label(self):
        if self._kept_name:
            self.lbl_kept.setText(f"目前保留（{self.target.upper()}）：{self._kept_name}")
        else:
            self.lbl_kept.setText("尚未保留任何模型")

    def _keep_selected(self):
        name = self.combo_keep.currentText()
        if not name:
            return
        res = next((r for r in self._results if r["name"] == name), None)
        try:
            cfg = {}
            if MODEL_CONFIG_PATH.exists():
                cfg = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
            cfg[self.target] = {
                "model": name,
                "backend": self.engine.backend,
                "r2": (res["r2"] if res else None),
                "rmse": (res["rmse"] if res else None),
                "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            MODEL_CONFIG_PATH.write_text(
                json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self._kept_name = name
            self._refresh_kept_label()
            QMessageBox.information(
                self, "完成",
                f"已保留模型「{name}」作為 {self.target.upper()} 的分析模型。\n"
                f"設定已寫入：\n{MODEL_CONFIG_PATH}"
            )
            self._redraw()
        except Exception as e:
            QMessageBox.warning(self, "錯誤", f"儲存失敗：{e}")

    def _on_keep_combo_changed(self, _text):
        # 切換要預覽的模型時，重畫下方的「預測 vs 實際」
        if self._results:
            self._redraw()

    # ── 評估 ─────────────────────────────────────────────────────
    def _evaluate(self):
        if not self.engine.available:
            self._results = []
            self._show_message("未偵測到 Orange 或 scikit-learn，無法執行模型比較。\n"
                               "請執行：pip install Orange3  或  pip install scikit-learn")
            return
        X, y = self._feature_matrix()
        if X is None:
            self._results = []
            self._show_message(f"使用中且 {self.target.upper()} > 0 的資料點不足（至少需 3 筆）。")
            return
        names = [nm for nm, cb in self.model_checks.items() if cb.isChecked()]
        if not names:
            self._results = []
            self._show_message("請至少勾選一個要比較的模型。")
            return
        try:
            self._results = self.engine.evaluate(X, y, names, self.spin_k.value())
        except Exception as e:
            self._results = []
            self._show_message(f"模型評估發生錯誤：\n{e}")
            return

        # 更新「保留模型」下拉選單（預設選最佳，或已保留的）
        self.combo_keep.blockSignals(True)
        self.combo_keep.clear()
        self.combo_keep.addItems([r["name"] for r in self._results])
        default_name = self._kept_name or (self._results[0]["name"] if self._results else "")
        idx = self.combo_keep.findText(default_name)
        if idx >= 0:
            self.combo_keep.setCurrentIndex(idx)
        self.combo_keep.blockSignals(False)
        self._redraw()

    def _show_message(self, msg):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(CH_BG)
        self.figure.set_facecolor(CH_BG)
        ax.axis("off")
        ax.text(0.5, 0.5, msg, transform=ax.transAxes,
                ha="center", va="center", color="#888", fontsize=12, wrap=True)
        self.canvas.draw()
        self.diag_figure.clear()
        self.diag_figure.set_facecolor(CH_BG)
        self.diag_canvas.draw()
        self.lbl_diag.setText("—")
        self.lbl_result.setText(msg.replace("\n", "  "))
        self.lbl_result.setStyleSheet(
            f"font-size:14px; font-weight:bold; color:#888;"
            f" background:{PANEL_BG}; padding:10px;"
            f" border:1px solid #BBBBBB; border-radius:6px;"
        )

    def _redraw(self):
        if not self._results:
            return
        tgt = self.target.upper()
        best = self._results[0]
        sel_name = self.combo_keep.currentText() or best["name"]

        self.figure.clear()
        self.figure.set_facecolor(CH_BG)
        gs = self.figure.add_gridspec(
            2, 1, hspace=0.45, left=0.30, right=0.96, top=0.93, bottom=0.10
        )
        ax_bar = self.figure.add_subplot(gs[0, 0])
        ax_fit = self.figure.add_subplot(gs[1, 0])

        # ── 上：R² 排名長條圖 ──
        names = [r["name"] for r in self._results]
        r2s = [r["r2"] if not math.isnan(r["r2"]) else 0.0 for r in self._results]
        ypos = np.arange(len(names))[::-1]   # 最佳在最上
        colors = ["#117733" if r is best else "#1144BB" for r in self._results]
        ax_bar.barh(ypos, r2s, color=colors, alpha=0.85, zorder=3)
        ax_bar.set_yticks(ypos)
        ax_bar.set_yticklabels(names, fontsize=9, color=CH_LABEL)
        ax_bar.set_facecolor(CH_BG)
        ax_bar.tick_params(colors=CH_TICK, labelsize=9)
        for sp in ax_bar.spines.values():
            sp.set_edgecolor(CH_SPINE)
        ax_bar.grid(axis="x", color=CH_GRID, linewidth=0.6, linestyle="--")
        ax_bar.set_xlabel("交叉驗證 R²（越高越相關）", color=CH_LABEL, fontsize=10)
        ax_bar.set_title(f"模型比較 — {tgt}  ({self.engine.backend})",
                         color=CH_TITLE, fontsize=12, pad=8)
        for yp, r in zip(ypos, self._results):
            rv = r["r2"]
            txt = f"{rv:.3f}" if not math.isnan(rv) else "N/A"
            ax_bar.annotate(txt, xy=(max(rv, 0.0), yp), xytext=(4, 0),
                            textcoords="offset points", va="center",
                            fontsize=8, color="#333")

        # ── 下：選定模型的「預測 vs 實際」──
        X, y = self._feature_matrix()
        try:
            y_pred = self.engine.fit_predict(sel_name, X, y, X)
        except Exception:
            y_pred = None

        ax_fit.set_facecolor(CH_BG)
        ax_fit.tick_params(colors=CH_TICK, labelsize=9)
        for sp in ax_fit.spines.values():
            sp.set_edgecolor(CH_SPINE)
        ax_fit.grid(color=CH_GRID, linewidth=0.6, linestyle="--")
        ax_fit.set_xlabel(f"實際 {tgt}", color=CH_LABEL, fontsize=10)
        ax_fit.set_ylabel(f"預測 {tgt}", color=CH_LABEL, fontsize=10)
        kept_tag = "（已保留）" if sel_name == self._kept_name else ""
        ax_fit.set_title(f"預測 vs 實際 — {sel_name}{kept_tag}",
                         color=CH_TITLE, fontsize=11, pad=6)

        if y_pred is not None:
            lo = float(min(y.min(), y_pred.min()))
            hi = float(max(y.max(), y_pred.max()))
            ax_fit.plot([lo, hi], [lo, hi], color="#888", linestyle="--",
                        linewidth=1.5, label="理想 (y=x)", zorder=2)
            ax_fit.scatter(y, y_pred, c=y, cmap="plasma", s=70,
                           edgecolors="#444", linewidths=0.8, zorder=5)
            ax_fit.legend(facecolor="#FFFFFF", edgecolor="#AAAAAA",
                          labelcolor="#333333", fontsize=9)

        self.canvas.draw()

        # ── 結果標籤 ──
        rv = best["r2"]
        if math.isnan(rv):
            c, verdict = "#CC2222", "無法計算"
        elif rv >= 0.85:
            c, verdict = "#117733", "高度相關"
        elif rv >= 0.50:
            c, verdict = "#AA7700", "中度相關"
        else:
            c, verdict = "#CC2222", "相關性低"
        kept_txt = f"｜目前保留：{self._kept_name}" if self._kept_name else "｜尚未保留"
        self.lbl_result.setText(
            f"最相關模型：{best['name']}　R²={rv:.4f}　RMSE={best['rmse']:.2f}　【{verdict}】{kept_txt}"
        )
        self.lbl_result.setStyleSheet(
            f"font-size:16px; font-weight:bold; color:{c};"
            f" background:{PANEL_BG}; padding:10px;"
            f" border:2px solid {c}; border-radius:6px;"
        )

        # ── 模型診斷：選定模型的特徵重要度 / 係數 ──
        self._redraw_diagnostics(sel_name)

    def _redraw_diagnostics(self, model_name):
        """畫出選定（或保留）模型的各指標貢獻：重要度 / 係數 / 排列重要度。"""
        self.diag_figure.clear()
        self.diag_figure.set_facecolor(CH_BG)
        ax = self.diag_figure.add_subplot(111)
        self.diag_figure.subplots_adjust(left=0.16, right=0.97, top=0.86, bottom=0.20)
        ax.set_facecolor(CH_BG)
        ax.tick_params(colors=CH_TICK, labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor(CH_SPINE)

        X, y = self._feature_matrix()
        if X is None:
            ax.axis("off")
            self.diag_canvas.draw()
            self.lbl_diag.setText("資料不足，無法計算特徵重要度。")
            return

        try:
            values, kind = self.engine.feature_importance(model_name, X, y)
        except Exception as e:
            ax.axis("off")
            ax.text(0.5, 0.5, f"特徵重要度計算失敗：\n{e}",
                    transform=ax.transAxes, ha="center", va="center",
                    color="#CC2222", fontsize=10, wrap=True)
            self.diag_canvas.draw()
            self.lbl_diag.setText("特徵重要度計算失敗。")
            return

        kind_label = {
            "coef":        "標準化係數（含正負，數值越大影響越強）",
            "importance":  "內建特徵重要度（越大越重要）",
            "permutation": "排列重要度：打亂該指標後誤差增加量（越大越重要）",
        }.get(kind, kind)

        # 依絕對值由大到小排序，最重要的放最上面
        order = np.argsort(np.abs(values))          # 由小到大 → barh 由下往上即最大在上
        sorted_metrics = [METRICS[i] for i in order]
        sorted_vals = values[order]
        colors = [METRIC_COLORS[m] for m in sorted_metrics]

        ypos = np.arange(len(sorted_metrics))
        ax.barh(ypos, sorted_vals, color=colors, alpha=0.9, zorder=3)
        ax.set_yticks(ypos)
        ax.set_yticklabels(sorted_metrics, fontsize=9, color=CH_LABEL)
        ax.grid(axis="x", color=CH_GRID, linewidth=0.6, linestyle="--")
        ax.set_xlabel(kind_label, color=CH_LABEL, fontsize=9)
        ax.set_title(f"特徵貢獻 — {model_name}",
                     color=CH_TITLE, fontsize=11, pad=6)
        if kind == "coef":
            ax.axvline(0, color="#777", linewidth=0.9, zorder=2)
        for yp, v in zip(ypos, sorted_vals):
            ax.annotate(f"{v:+.3f}" if kind == "coef" else f"{v:.3f}",
                        xy=(v, yp),
                        xytext=(4 if v >= 0 else -4, 0),
                        textcoords="offset points",
                        va="center", ha="left" if v >= 0 else "right",
                        fontsize=8, color="#333")

        self.diag_canvas.draw()

        # 文字摘要：最具影響力的前 3 個指標
        top = [sorted_metrics[-(i + 1)] for i in range(min(3, len(sorted_metrics)))]
        self.lbl_diag.setText(
            f"方法：{kind_label}　｜　最具影響力指標：{ '、'.join(top) }"
        )

    def _apply_to_comprehensive(self):
        """串接流程：取目前選定模型診斷出的前 N 名指標 → 推導權重 → 廣播套用。"""
        if not self._results:
            QMessageBox.information(self, "提示", "請先評估模型，才能套用權重。")
            return
        sel_name = self.combo_keep.currentText() or self._results[0]["name"]
        X, y = self._feature_matrix()
        if X is None:
            QMessageBox.information(self, "提示", "使用中資料點不足，無法推導權重。")
            return
        try:
            values, kind = self.engine.feature_importance(sel_name, X, y)
        except Exception as e:
            QMessageBox.warning(self, "錯誤", f"特徵重要度計算失敗：{e}")
            return

        absvals = np.abs(np.asarray(values, dtype=float))
        n = min(self.spin_topn.value(), len(METRICS))
        top_idx = np.argsort(absvals)[::-1][:n]
        total = float(absvals[top_idx].sum())
        if total <= 1e-12:
            QMessageBox.warning(self, "錯誤", "重要度全為 0，無法推導權重。")
            return

        weights = {m: 0.0 for m in METRICS}
        for i in top_idx:
            weights[METRICS[i]] = float(absvals[i] / total)
        top_names = [METRICS[i] for i in top_idx]

        kind_txt = {"coef": "係數", "importance": "重要度",
                    "permutation": "排列重要度"}.get(kind, kind)
        note = (f"來源模型：{sel_name}（{kind_txt}）　前 {n} 名指標："
                f"{ '、'.join(top_names) }")
        self.weights_suggested.emit(weights, note)


# ─────────────────────────── 主視窗 ──────────────────────────────
class CurveEditorWindow(QMainWindow):
    def __init__(self, points):
        super().__init__()
        self.setWindowTitle("WBC 標準曲線編輯器")
        # 視窗最小尺寸 + 不超過螢幕可用範圍（修正 Mac 上放大／高 DPI 後看不到整頁的問題）
        self.setMinimumSize(900, 600)
        avail = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1500, avail.width()), min(900, avail.height()))
        self.setStyleSheet(f"background:{DARK_BG}; color:#E0E0E0;")

        self.points               = points
        self._current_metric      = "Intensity"
        self._current_target      = "wbc"   # "wbc" / "rbc" / "neu"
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

        # 三大面板放進可拖曳縮放的 QSplitter（左／中／右皆可手動調寬）
        self._main_splitter = QSplitter(Qt.Horizontal)
        self._main_splitter.setChildrenCollapsible(False)
        self._main_splitter.setHandleWidth(6)
        self._main_splitter.setStyleSheet(
            "QSplitter::handle { background:#CCCCCC; }"
            " QSplitter::handle:hover { background:#378ADD; }"
        )
        root.addWidget(self._main_splitter)

        # ── 左側面板 ──────────────────────────────────────────────
        left = QFrame()
        left.setMinimumWidth(160)
        left.setStyleSheet(
            f"QFrame {{ background:{PANEL_BG}; border:1px solid #333; border-radius:6px; }}"
        )
        ll = QVBoxLayout(left)
        ll.setContentsMargins(8, 10, 8, 10)
        ll.setSpacing(6)

        # ── 分析目標切換 WBC / RBC ──
        tgt_lbl = QLabel("分析目標")
        tgt_lbl.setAlignment(Qt.AlignCenter)
        tgt_lbl.setStyleSheet("font-size:11px; color:#888; border:none;")
        ll.addWidget(tgt_lbl)

        tgt_row = QHBoxLayout()
        tgt_row.setSpacing(4)
        self._btn_wbc = QPushButton("WBC")
        self._btn_rbc = QPushButton("RBC")
        self._btn_neu = QPushButton("Neu")
        for btn, tgt, color in [
            (self._btn_wbc, "wbc", "#378ADD"),
            (self._btn_rbc, "rbc", "#FF6B6B"),
            (self._btn_neu, "neu", "#44BB44"),
        ]:
            btn.setCheckable(True)
            btn.setChecked(tgt == self._current_target)
            btn.setStyleSheet(f"""
                QPushButton {{
                    background:#2A2A2A; color:{color};
                    border:2px solid #333; border-radius:4px;
                    padding:6px; font-weight:bold; font-size:13px;
                }}
                QPushButton:checked {{ background:#1E2E40; border-color:{color}; }}
                QPushButton:hover   {{ background:#353535; }}
            """)
            btn.clicked.connect(lambda _, t=tgt: self._select_target(t))
            tgt_row.addWidget(btn)
        ll.addLayout(tgt_row)
        ll.addSpacing(4)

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
            "font-size:22px; font-weight:bold; color:#1144BB; border:none; padding:6px;"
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
        btn_savefig   = QPushButton("🖼 存圖 (PNG)")
        btn_savefig.setStyleSheet(self._btn_style("#FFAA33"))

        btn_reload.clicked.connect(self._reload_data)
        btn_restore.clicked.connect(self._restore_all)
        btn_gal_act.clicked.connect(lambda: self._show_gallery(active=True))
        btn_gal_del.clicked.connect(lambda: self._show_gallery(active=False))
        btn_export.clicked.connect(self._export)
        btn_remeasure.clicked.connect(self._remeasure)
        btn_savefig.clicked.connect(self._save_figure)
        btn_report  = QPushButton("📋 匯出 AI 分析報告")
        btn_report.setStyleSheet(self._btn_style("#CC88FF", bold=True, border=True))
        btn_report.clicked.connect(self._export_analysis_report)

        ll.addWidget(btn_reload)
        ll.addWidget(btn_restore)
        ll.addWidget(btn_gal_act)
        ll.addWidget(btn_gal_del)
        ll.addWidget(btn_remeasure)
        ll.addWidget(btn_savefig)
        ll.addWidget(btn_report)
        ll.addWidget(btn_export)

        # 左面板放進捲動區：在 Mac 上放大或縮放時，按鈕不會被切掉而看不到
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left)
        left_scroll.setMinimumWidth(170)
        left_scroll.setStyleSheet("QScrollArea { border:none; background:transparent; }")
        self._main_splitter.addWidget(left_scroll)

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

        # Tab 3 — PCA 分析
        self.pca_widget = PCAWidget(self.points)
        self.center_tabs.addTab(self.pca_widget, "🔬  PCA 分析")

        # 綜合預測的權重變動時，PCA 同步重跑
        self.comp_widget.weights_changed.connect(self.pca_widget.update_weights)

        # Tab 4 — 相關性總覽
        self.corr_widget = CorrelationWidget(self.points)
        self.center_tabs.addTab(self.corr_widget, "📊  相關性總覽")

        # Tab 5 — 模型選擇（Orange / scikit-learn）
        self.model_widget = ModelSelectionWidget(self.points)
        self.center_tabs.addTab(self.model_widget, "🤖  模型選擇")

        # 模型診斷 → 推導權重 → 套用到綜合預測 → 切到綜合預測分頁
        self.model_widget.weights_suggested.connect(self._on_model_weights_suggested)

        self.center_tabs.setMinimumWidth(420)
        self._main_splitter.addWidget(self.center_tabs)

        # ── 右側：表格 ────────────────────────────────────────────
        right = QFrame()
        right.setMinimumWidth(340)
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

        # 右面板放進捲動區，避免放大後表格／縮圖被視窗邊界裁掉
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setWidget(right)
        right_scroll.setMinimumWidth(350)
        right_scroll.setStyleSheet("QScrollArea { border:none; background:transparent; }")
        self._main_splitter.addWidget(right_scroll)

        # 初始三欄寬度與伸縮係數（中間吃掉多餘空間）
        self._main_splitter.setStretchFactor(0, 0)
        self._main_splitter.setStretchFactor(1, 1)
        self._main_splitter.setStretchFactor(2, 0)
        self._main_splitter.setSizes([180, 870, 450])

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
                background:#FFFFFF; color:#111111;
                border:none; gridline-color:#DDDDDD; font-size:12px;
            }}
            QTableWidget::item {{ padding:4px; background:#FFFFFF; }}
            QTableWidget::item:alternate {{ background:#F8F8F8; }}
            QTableWidget::item:selected {{ background:{ROW_SEL}; color:#111111; }}
            QHeaderView::section {{
                background:#EEEEEE; color:#333333; padding:5px;
                border:none; border-bottom:1px solid #CCCCCC; font-size:12px; font-weight:bold;
            }}
        """)
        return tbl

    # ─────────────────────── Refresh ─────────────────────────────
    def _refresh(self):
        self._draw_chart()
        self._update_tables()
        self.comp_widget.update_points(self.points)
        self.pca_widget.update_points(self.points)
        self.corr_widget.update_points(self.points)
        self.model_widget.update_points(self.points)

    # ─────────────────────── 圖表 ────────────────────────────────
    def _draw_chart(self):
        m     = self._current_metric
        color = METRIC_COLORS[m]
        tgt   = self._current_target          # "wbc" 或 "rbc"
        tgt_label = tgt.upper()

        # 只顯示目標值 > 0 的點
        active  = [p for p in self.points if p["active"]     and p.get(tgt, 0) > 0]
        deleted = [p for p in self.points if not p["active"] and p.get(tgt, 0) > 0]

        wbc_a = np.array([p[tgt] for p in active],  dtype=float)
        val_a = np.array([p[m]   for p in active],  dtype=float)
        wbc_d = np.array([p[tgt] for p in deleted], dtype=float)
        val_d = np.array([p[m]   for p in deleted], dtype=float)

        # 斷開舊 pick callback
        if self._pick_cid is not None:
            try:
                self.canvas.mpl_disconnect(self._pick_cid)
            except Exception:
                pass
            self._pick_cid = None

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(CH_BG)
        ax.figure.set_facecolor(CH_BG)
        ax.tick_params(colors=CH_TICK, labelsize=10)
        for sp in ax.spines.values():
            sp.set_edgecolor(CH_SPINE)
        ax.set_xlabel(tgt_label, color=CH_LABEL, fontsize=11)
        ax.set_ylabel(m, color=CH_LABEL, fontsize=11)
        ax.set_title(f"{m}  vs  {tgt_label}", color=CH_TITLE, fontsize=13, pad=10)
        ax.grid(color=CH_GRID, linewidth=0.7, linestyle="--")
        ax.xaxis.label.set_color(CH_LABEL)
        ax.yaxis.label.set_color(CH_LABEL)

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
                    color="#AAAAAA", s=50, zorder=3,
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
            facecolor="#FFFFFF", edgecolor="#AAAAAA",
            labelcolor="#333333", fontsize=9,
        )

        self.canvas.draw()
        self._pick_cid = self.canvas.mpl_connect("pick_event", self._on_pick)

        # stat labels
        n_act = len(active)
        n_all = len(self.points)
        self.lbl_pts.setText(f"使用中: {n_act} / 總計: {n_all}")

        if r2_val is not None:
            if r2_val >= 0.85:
                rc = "#117733"
            elif r2_val >= 0.50:
                rc = "#AA7700"
            else:
                rc = "#CC2222"
        else:
            rc = "#777"
        self.lbl_r2.setText(f"R² = {r2_text}")
        self.lbl_r2.setStyleSheet(
            f"font-size:22px; font-weight:bold; color:{rc}; border:none; padding:6px;"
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
            key=lambda p: (p.get(self._current_target, 0), p["name"])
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
            key=lambda p: (p.get(self._current_target, 0), p["name"])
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
            key=lambda p: (p.get(self._current_target, 0), p["name"])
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
                key=lambda p: (p.get(self._current_target, 0), p["name"])
            )
            deleted_sorted = sorted(
                [p for p in self.points if not p["active"]],
                key=lambda p: (p.get(self._current_target, 0), p["name"])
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
            key=lambda p: (p.get(self._current_target, 0), p["name"])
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
            key=lambda p: (p.get(self._current_target, 0), p["name"])
        )
        if 0 <= row < len(deleted_sorted):
            deleted_sorted[row]["active"] = True
            self._refresh()

    # ─────────────────────── 更新表格 ────────────────────────────
    def _update_tables(self):
        m = self._current_metric
        active_sorted = sorted(
            [p for p in self.points if p["active"]],
            key=lambda p: (p.get(self._current_target, 0), p["name"])
        )
        deleted_sorted = sorted(
            [p for p in self.points if not p["active"]],
            key=lambda p: (p.get(self._current_target, 0), p["name"])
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
        tgt = self._current_target
        tbl.setHorizontalHeaderLabels(["樣本名稱", tgt.upper(), "指標", "數值"])
        tbl.blockSignals(True)
        tbl.setRowCount(len(pts))
        for row, p in enumerate(pts):
            items = [
                QTableWidgetItem(p["name"]),
                QTableWidgetItem(str(p.get(tgt, 0))),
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
    def _on_model_weights_suggested(self, weights: dict, note: str):
        """套用模型診斷推導的權重到綜合預測，切換分頁並回報新的相關性。"""
        self.comp_widget.apply_weights(weights)
        # 切到「綜合預測」分頁
        idx = self.center_tabs.indexOf(self.comp_widget)
        if idx >= 0:
            self.center_tabs.setCurrentIndex(idx)
        r2 = self.comp_widget.last_r2_text()
        kept = [m for m, w in weights.items() if w > 0]
        QMessageBox.information(
            self, "已套用權重",
            f"{note}\n\n已套用至「綜合預測」權重（其餘指標歸 0）。\n"
            f"目前分析目標：{self._current_target.upper()}\n"
            f"新的綜合預測相關性 R² = {r2}\n\n"
            f"可在「綜合預測」分頁查看最佳相關性的預測曲線，"
            f"用此曲線即可由量測值推估 {self._current_target.upper()}。"
        )

    def _select_target(self, target: str):
        self._current_target = target
        self._btn_wbc.setChecked(target == "wbc")
        self._btn_rbc.setChecked(target == "rbc")
        self._btn_neu.setChecked(target == "neu")
        self.comp_widget.update_target(target)
        self.pca_widget.update_target(target)
        self.corr_widget.update_target(target)
        self.model_widget.update_target(target)
        self._refresh()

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
        if choose_data_dir(self) is None:
            return
        scan_dlg = ScanProgressDialog(DATA_DIR, self)
        scan_dlg.run()
        scan_dlg.exec_()
        samples = scan_dlg.samples
        if not samples:
            QMessageBox.warning(self, "錯誤", f"找不到任何可分析的資料夾：\n{DATA_DIR}")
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

        if require_data_dir(self) is None:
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

    def _save_figure(self):
        """將目前顯示的圖表儲存為 PNG。"""
        tab_idx = self.center_tabs.currentIndex()
        widget_map = {
            0: self.figure,
            1: self.comp_widget.figure,
            2: self.pca_widget.figure,
            3: self.corr_widget.figure,
        }
        fig = widget_map.get(tab_idx)
        if fig is None:
            QMessageBox.warning(self, "錯誤", "無法取得目前圖表。")
            return
        default_name = (
            f"{self._current_target.upper()}_{self._current_metric}_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "儲存圖表", default_name, "PNG Images (*.png)"
        )
        if not path:
            return
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        QMessageBox.information(self, "完成", f"圖表已儲存至\n{path}")

    # ─────────────────────── AI 分析報告匯出 ─────────────────────
    def _generate_analysis_report(self) -> str:
        active  = [p for p in self.points if p["active"]]
        deleted = [p for p in self.points if not p["active"]]
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        lines = []
        lines.append("=" * 60)
        lines.append("BioTurbid Analyzer — 分析報告")
        lines.append(f"生成時間：{ts}")
        lines.append(f"資料點：{len(self.points)} 筆（使用中 {len(active)} 筆，已刪除 {len(deleted)} 筆）")
        lines.append(f"光學指標：{', '.join(METRICS)}")
        lines.append("=" * 60)

        # ── 1. 綜合預測權重 ─────────────────────────────────────
        lines.append("")
        lines.append("【綜合預測權重設定】")
        weights = self.comp_widget.current_weights()
        for m in METRICS:
            w = weights.get(m, 0.0)
            lines.append(f"  {m:<12}: {w:.4f}")

        # ── 2. 相關性分析（所有三個目標）───────────────────────
        lines.append("")
        lines.append("【相關性分析（Pearson R）】")

        def pearson_r(x, y):
            n = len(x)
            if n < 2:
                return 0.0
            mx, my = x.mean(), y.mean()
            sx, sy = x - mx, y - my
            denom = np.sqrt((sx ** 2).sum() * (sy ** 2).sum())
            return float((sx * sy).sum() / denom) if denom > 1e-10 else 0.0

        for tgt in ["wbc", "rbc", "neu"]:
            pts = [p for p in active if p.get(tgt, 0) > 0]
            lines.append("")
            lines.append(f"  --- {tgt.upper()} 相關性（n = {len(pts)} 筆 {tgt.upper()} > 0）---")
            if len(pts) < 3:
                lines.append("  （資料不足，需 ≥3 筆）")
                continue
            tgt_arr = np.array([p[tgt] for p in pts], dtype=float)
            r_vals = {}
            for m in METRICS:
                met_arr = np.array([p[m] for p in pts], dtype=float)
                r_vals[m] = pearson_r(met_arr, tgt_arr)
            sorted_metrics = sorted(r_vals, key=lambda m: abs(r_vals[m]), reverse=True)
            lines.append(f"  {'排名':<4} {'指標':<12} {'r 值':>8}  {'|r|':>6}  強度")
            lines.append(f"  {'-'*48}")
            for rank, m in enumerate(sorted_metrics, 1):
                r = r_vals[m]
                absr = abs(r)
                direction = "正相關" if r > 0 else "負相關"
                if absr >= 0.85:
                    grade = "高度"
                elif absr >= 0.50:
                    grade = "中度"
                else:
                    grade = "低度"
                lines.append(
                    f"  {rank:<4} {m:<12} {r:>+8.4f}  {absr:>6.4f}  {grade}{direction}"
                )

        # ── 3. PCA 分析（各目標分別跑）─────────────────────────
        lines.append("")
        lines.append("【PCA 主成分分析】")
        lines.append(f"（權重設定同上方綜合預測權重）")

        w_vec = np.array([weights.get(m, 1.0) for m in METRICS], dtype=float)
        total_w = w_vec.sum()
        if total_w > 1e-8:
            w_vec = w_vec / total_w * len(METRICS)

        for tgt in ["wbc", "rbc", "neu"]:
            pts = [p for p in active if p.get(tgt, 0) > 0]
            lines.append("")
            lines.append(f"  --- {tgt.upper()} PCA（n = {len(pts)} 筆）---")
            if len(pts) < 3:
                lines.append("  （資料不足）")
                continue
            X = np.array([[p[m] for m in METRICS] for p in pts], dtype=float)
            tgt_arr = np.array([p[tgt] for p in pts], dtype=float)
            mu = X.mean(axis=0)
            sigma = X.std(axis=0)
            sigma[sigma < 1e-8] = 1.0
            X_std = (X - mu) / sigma
            X_w   = X_std * w_vec
            U, S, Vt = np.linalg.svd(X_w, full_matrices=False)
            explained = S ** 2 / np.sum(S ** 2)
            scores    = X_w @ Vt.T
            pc1 = scores[:, 0]

            pct1 = explained[0] * 100
            pct2 = explained[1] * 100
            cum2 = pct1 + pct2
            lines.append(f"  PC1 解釋變異：{pct1:.2f}%")
            lines.append(f"  PC2 解釋變異：{pct2:.2f}%")
            lines.append(f"  前兩成分累計：{cum2:.2f}%")

            lines.append(f"  PC1 負荷量（Loadings）：")
            sorted_load = sorted(enumerate(METRICS), key=lambda x: abs(Vt[0, x[0]]), reverse=True)
            for idx, m in sorted_load:
                sign = "+" if Vt[0, idx] > 0 else ""
                lines.append(f"    {m:<12}: {sign}{Vt[0, idx]:.4f}")

            lines.append(f"  PC2 負荷量（Loadings）：")
            sorted_load2 = sorted(enumerate(METRICS), key=lambda x: abs(Vt[1, x[0]]), reverse=True)
            for idx, m in sorted_load2:
                sign = "+" if Vt[1, idx] > 0 else ""
                lines.append(f"    {m:<12}: {sign}{Vt[1, idx]:.4f}")

            # PC1 vs target regression R²
            deg = min(2, len(np.unique(tgt_arr)) - 1)
            if deg >= 1:
                coeffs = np.polyfit(tgt_arr, pc1, deg)
                y_pred = np.poly1d(coeffs)(tgt_arr)
                ss_res = np.sum((pc1 - y_pred) ** 2)
                ss_tot = np.sum((pc1 - pc1.mean()) ** 2)
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-10 else 0.0
                if r2 >= 0.85:
                    verdict = "高度相關"
                elif r2 >= 0.50:
                    verdict = "中度相關"
                else:
                    verdict = "低度相關"
                lines.append(f"  PC1 vs {tgt.upper()} 迴歸 R² = {r2:.4f}（{verdict}）")
            else:
                lines.append(f"  PC1 vs {tgt.upper()} 迴歸：資料不足")

        # ── 4. 各樣本原始數值 ────────────────────────────────────
        lines.append("")
        lines.append("【各樣本使用中資料點原始數值】")
        hdr = f"{'樣本名稱':<30} {'WBC':>6} {'RBC':>6} {'NEU':>6}"
        for m in METRICS:
            hdr += f"  {m:>10}"
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for p in sorted(active, key=lambda x: x["name"]):
            row = f"{p['name']:<30} {p.get('wbc',0):>6} {p.get('rbc',0):>6} {p.get('neu',0):>6}"
            for m in METRICS:
                row += f"  {p.get(m, 0.0):>10.2f}"
            lines.append(row)

        lines.append("")
        lines.append("=" * 60)
        lines.append("（報告結束）")
        return "\n".join(lines)

    def _export_analysis_report(self):
        try:
            text = self._generate_analysis_report()
        except Exception as e:
            QMessageBox.warning(self, "錯誤", f"報告生成失敗：{e}")
            return
        dlg = ExportDialog(text, self)
        dlg.setWindowTitle("AI 分析報告")
        dlg.resize(800, 700)
        dlg.exec_()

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
            tgt = self._current_target
            tgt_colors = {"wbc": "#FFD93D", "rbc": "#FF6B6B", "neu": "#44BB44"}
            tgt_color  = tgt_colors.get(tgt, "#FFD93D")
            status = "✅ 使用中" if pt["active"] else "🗑️ 已刪除"
            self.lbl_thumb_info.setText(
                f"<b>{name}</b><br>"
                f"{tgt.upper()}: <span style='color:{tgt_color}'>{pt.get(tgt, 0)}</span><br>"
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
        dlg = ImageGalleryDialog(pts, title, self, target=self._current_target)
        dlg.exec_()

    def _export(self):
        tgt = self._current_target
        active = [p for p in self.points if p["active"] and p.get(tgt, 0) > 0]
        if not active:
            QMessageBox.warning(self, "警告", f"沒有使用中且 {tgt.upper()} > 0 的資料點！")
            return
        bucket: dict = defaultdict(list)
        for p in active:
            bucket[p[tgt]].append(p)

        var = f"STANDARD_DB_{tgt.upper()}"
        lines = [f"{var}: Dict[int, Dict[str, float]] = {{"]
        for key in sorted(bucket):
            grp = bucket[key]
            lines.append(f"    {key}: {{")
            for metric in METRICS:
                avg = sum(p[metric] for p in grp) / len(grp)
                lines.append(f'        "{metric}":{avg:>12.3f},')
            lines.append("    },")
        lines.append("}")
        ExportDialog("\n".join(lines) + "\n", self).exec_()


# ─────────────────────────── 掃描進度對話框 ──────────────────────
class ScanProgressDialog(QDialog):
    """掃描資料夾並顯示進度，完成後回傳 samples。"""

    def __init__(self, data_dir: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("掃描中...")
        self.setFixedSize(520, 160)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowCloseButtonHint)
        self.setStyleSheet(f"background:{DARK_BG}; color:#E0E0E0;")
        self.data_dir = data_dir
        self.samples  = []

        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(20, 16, 20, 16)

        mode = "OpenCV 圖片分析" if _HAS_CV2 else "summary.txt 讀取"
        self.lbl_mode = QLabel(f"模式：{mode}（讀取資料夾中所有圖片並平均）")
        self.lbl_mode.setStyleSheet("color:#378ADD; font-size:12px;")
        layout.addWidget(self.lbl_mode)

        self.lbl_folder = QLabel("準備中...")
        self.lbl_folder.setStyleSheet("color:#CCC; font-size:11px;")
        layout.addWidget(self.lbl_folder)

        self.lbl_imgs = QLabel("")
        self.lbl_imgs.setStyleSheet("color:#FFD93D; font-size:11px;")
        layout.addWidget(self.lbl_imgs)

        self.prog = QProgressBar()
        self.prog.setMinimum(0)
        self.prog.setValue(0)
        self.prog.setStyleSheet(
            "QProgressBar { background:#1C1C1C; color:#FFF; border:1px solid #333;"
            " border-radius:4px; text-align:center; }"
            " QProgressBar::chunk { background:#378ADD; border-radius:3px; }"
        )
        layout.addWidget(self.prog)

    def run(self):
        QTimer.singleShot(50, self._start_scan)

    def _start_scan(self):
        def cb(cur, total, name, img_count):
            self.prog.setMaximum(max(total, 1))
            self.prog.setValue(cur)
            if name:
                short = name[:50] + "…" if len(name) > 50 else name
                self.lbl_folder.setText(f"[{cur + 1}/{total}]  {short}")
                if img_count > 0:
                    self.lbl_imgs.setText(f"本資料夾共 {img_count} 張圖片，分析中...")
                else:
                    self.lbl_imgs.setText("")
            else:
                self.lbl_folder.setText(f"掃描完成，共 {total} 個資料夾")
                self.lbl_imgs.setText("")
            QApplication.processEvents()

        self.samples = scan_folder(self.data_dir, progress_cb=cb)
        self.accept()


# ─────────────────────────── Entry Point ─────────────────────────
def main():
    global DATA_DIR
    app = QApplication(sys.argv)
    if len(sys.argv) > 1:
        DATA_DIR = Path(sys.argv[1])
    app.setStyle("Fusion")

    from PyQt5.QtGui import QPalette
    pal = app.palette()
    pal.setColor(QPalette.Window,          QColor(DARK_BG))
    pal.setColor(QPalette.WindowText,      QColor("#111111"))
    pal.setColor(QPalette.Base,            QColor("#FFFFFF"))
    pal.setColor(QPalette.AlternateBase,   QColor("#F4F4F4"))
    pal.setColor(QPalette.Text,            QColor("#111111"))
    pal.setColor(QPalette.Button,          QColor("#E8E8E8"))
    pal.setColor(QPalette.ButtonText,      QColor("#111111"))
    pal.setColor(QPalette.Highlight,       QColor(ROW_SEL))
    pal.setColor(QPalette.HighlightedText, QColor("#111111"))
    app.setPalette(pal)

    points = load_cache()

    if not points:
        if require_data_dir() is None:
            sys.exit(0)
        scan_dlg = ScanProgressDialog(DATA_DIR)
        scan_dlg.run()
        scan_dlg.exec_()
        samples = scan_dlg.samples
        if not samples:
            QMessageBox.critical(None, "錯誤", f"找不到任何可分析的資料夾：\n{DATA_DIR}")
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
