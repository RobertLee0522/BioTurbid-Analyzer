#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
BioTurbid Analyzer 啟動器
--------------------------------
提供一個帶啟動畫面（Splash Screen）的啟動流程：
  1. 顯示啟動畫面（Logo + 進度條 + 狀態文字）
  2. 背景載入主程式所需的重量級模組（OpenCV / matplotlib / scikit-learn 等）
  3. 建立主視窗並顯示，關閉啟動畫面

供桌面捷徑呼叫：
    <venv>\\Scripts\\pythonw.exe launcher.py
"""
import os
import sys

# 確保工作目錄為本檔案所在目錄，讓 single_cam_analysis.py 內的相對路徑
# （default.json、raw_points.json 等）能正確被讀到，不受捷徑啟動時的
# 「起始位置」影響。
APP_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(APP_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPixmap, QPainter, QColor, QFont, QLinearGradient, QIcon
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QProgressBar

APP_TITLE = "BioTurbid Analyzer"
APP_SUBTITLE = "濁度分析與感染程度分級系統"
ICON_PATH = os.path.join(APP_DIR, "assets", "app_icon.ico")


class SplashScreen(QWidget):
    """自繪啟動畫面：深色底 + Logo + 標題 + 進度條 + 狀態文字。"""

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.SplashScreen)
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.resize(460, 300)
        self._center_on_screen()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # 背景 + Logo + 標題，用一張自繪的 QPixmap 當底圖
        self.banner = QLabel()
        self.banner.setPixmap(self._build_banner())
        self.banner.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.banner)

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(28, 18, 28, 22)
        body_layout.setSpacing(10)

        self.status_label = QLabel("正在啟動…")
        self.status_label.setStyleSheet("color:#5b6b7c; font-size:12px;")
        self.status_label.setAlignment(Qt.AlignLeft)
        body_layout.addWidget(self.status_label)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        self.progress.setStyleSheet("""
            QProgressBar { background:#e6ebf0; border:none; border-radius:4px; }
            QProgressBar::chunk { background:#2fb3a3; border-radius:4px; }
        """)
        body_layout.addWidget(self.progress)

        layout.addWidget(body)

        self.setStyleSheet("background:#ffffff;")
        # 外框陰影感：加一層淡邊框
        self.setObjectName("splashRoot")
        self.setStyleSheet(self.styleSheet() + "#splashRoot{border:1px solid #d6dde3;}")

    def _center_on_screen(self):
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(
            screen.center().x() - self.width() // 2,
            screen.center().y() - self.height() // 2,
        )

    def _build_banner(self):
        w, h = 460, 170
        pix = QPixmap(w, h)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.Antialiasing)

        grad = QLinearGradient(0, 0, w, h)
        grad.setColorAt(0.0, QColor("#14304a"))
        grad.setColorAt(1.0, QColor("#0e3d3a"))
        painter.fillRect(0, 0, w, h, grad)

        # Logo（讀取 ico，若不存在則略過）
        logo_size = 64
        logo_x, logo_y = w // 2 - logo_size // 2, 24
        if os.path.exists(ICON_PATH):
            logo = QIcon(ICON_PATH).pixmap(logo_size, logo_size)
            painter.drawPixmap(logo_x, logo_y, logo)
        else:
            painter.setBrush(QColor("#2fb3a3"))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(logo_x, logo_y, logo_size, logo_size)

        # 標題
        painter.setPen(QColor("#ffffff"))
        title_font = QFont("Microsoft JhengHei", 17, QFont.Bold)
        painter.setFont(title_font)
        painter.drawText(0, logo_y + logo_size + 12, w, 30, Qt.AlignCenter, APP_TITLE)

        # 副標
        painter.setPen(QColor("#9fd8cf"))
        sub_font = QFont("Microsoft JhengHei", 10)
        painter.setFont(sub_font)
        painter.drawText(0, logo_y + logo_size + 42, w, 22, Qt.AlignCenter, APP_SUBTITLE)

        painter.end()
        return pix

    def set_progress(self, value, message):
        self.progress.setValue(value)
        self.status_label.setText(message)
        QApplication.processEvents()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    if os.path.exists(ICON_PATH):
        app.setWindowIcon(QIcon(ICON_PATH))

    font = app.font()
    font.setPointSize(11)
    app.setFont(font)

    splash = SplashScreen()
    splash.show()
    splash.set_progress(5, "正在啟動…")

    # 用 singleShot 讓 splash 先畫出來，再進行後續（避免 import 卡住時畫面空白）
    state = {}

    def step_import():
        splash.set_progress(20, "載入影像處理模組（OpenCV）…")
        import cv2  # noqa: F401
        splash.set_progress(40, "載入圖表模組（matplotlib）…")
        import matplotlib  # noqa: F401
        splash.set_progress(60, "載入分析模組（NumPy / SciPy / scikit-learn）…")
        import numpy, scipy  # noqa: F401
        try:
            import sklearn  # noqa: F401
        except ImportError:
            pass
        splash.set_progress(80, "載入主程式…")
        import single_cam_analysis
        state["module"] = single_cam_analysis
        QTimer.singleShot(50, step_build_window)

    def step_build_window():
        splash.set_progress(90, "建立使用者介面…")
        module = state["module"]
        window = module.MainWindow()
        state["window"] = window
        # 視窗本身這時就可以顯示了（建立 UI 不需要等相機連線）。相機連線
        # 是否成功不影響介面能不能開啟，兩者分開處理。
        window.show()
        QTimer.singleShot(50, step_wait_cameras)

    # 相機連線完成/失敗的判定文字，來自 CameraStationWidget.auto_connect()
    # 送出的 camera_status_changed 訊號。
    _TERMINAL_STATUSES = {"已連線", "自動連線失敗", "未找到相機"}

    def step_wait_cameras():
        """載入動畫先前只到「建立使用者介面」就算完成，但實際上相機掃描/
        連線是在介面顯示之後才非同步進行，使用者會看到動畫已跑完、視窗卻
        還要空等一段時間——這段「載入相機」的真實耗時應該反映在載入畫面
        上，而不是悄悄在背景發生。這裡訂閱每一站的連線狀態，即時更新
        進度文字，全部站都連線完成（或失敗回報）才真正關閉載入畫面；
        另外設一個安全逾時，避免硬體異常時載入畫面永遠關不掉。"""
        window = state["window"]
        stations = getattr(window, "stations", [])
        status = {s.station_id: "等待中…" for s in stations}
        state["cameras_done"] = False

        def refresh_splash_text():
            desc = "  ".join(f"站{sid}:{txt}" for sid, txt in sorted(status.items()))
            done = sum(1 for txt in status.values() if txt in _TERMINAL_STATUSES)
            pct = 90 + int(9 * done / max(1, len(status)))
            splash.set_progress(min(pct, 99), f"正在連接相機… {desc}" if desc else "正在連接相機…")

        def on_status(station_id, text):
            status[station_id] = text
            refresh_splash_text()
            if all(txt in _TERMINAL_STATUSES for txt in status.values()):
                finish()

        for s in stations:
            s.camera_status_changed.connect(on_status)

        def finish():
            if state["cameras_done"]:
                return
            state["cameras_done"] = True
            splash.set_progress(100, "完成")
            splash.close()

        refresh_splash_text()
        if not stations:
            finish()
        else:
            # 安全逾時：相機連線最多等 20 秒（涵蓋掃描 + 3 站冷卻延遲 +
            # 讀取重試），逾時就不再等，讓使用者直接進主畫面手動處理。
            QTimer.singleShot(20000, finish)

    QTimer.singleShot(80, step_import)

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
