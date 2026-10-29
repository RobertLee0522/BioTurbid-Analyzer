#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
BioTurbid Analyzer 啟動器
--------------------------------
提供一個帶啟動畫面（Splash Screen）的啟動流程：
  1. 顯示啟動畫面（Logo + 進度條 + 狀態文字）
  2. 背景載入主程式所需的重量級模組（OpenCV / matplotlib / SciPy 等）
  3. 建立主視窗並顯示，關閉啟動畫面

供桌面捷徑呼叫：
    <venv>\\Scripts\\pythonw.exe launcher.py
"""
import os
import sys
import time
import logging
import traceback

# 啟動各階段的耗時紀錄（相對於行程啟動），載入畫面關閉時一次寫進
# camera_debug.log。不同電腦的啟動時間差很多，有這份紀錄才看得出慢在
# 載入模組、建立介面、還是連接相機。
_T0 = time.perf_counter()
_startup_timeline = []

# 確保工作目錄為本檔案所在目錄，讓 single_cam_analysis.py 內的相對路徑
# （default.json、raw_points.json 等）能正確被讀到，不受捷徑啟動時的
# 「起始位置」影響。
APP_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(APP_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

# 關閉 MSMF 硬體轉換以加快相機開啟（理由見 single_cam_analysis.py），
# 必須在下面 step_import() 第一次 import cv2 之前設定。
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")


def _log_uncaught_exception(exc_type, exc_value, exc_tb):
    """PyQt5 對「slot / 事件處理常式內未攔截的例外」預設只會印到 stderr，
    某些情況下甚至會直接讓整個 App 中止且畫面上完全看不出發生什麼事
    （尤其是用 pythonw.exe 啟動、沒有主控台可看 stderr 時）。這裡把它
    也寫進 camera_debug.log，方便事後查證「為什麼整支程式自己關掉」。"""
    text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    try:
        logging.critical(f"[launcher] 未攔截例外，App 即將結束:\n{text}")
    except Exception:
        pass
    sys.__excepthook__(exc_type, exc_value, exc_tb)


sys.excepthook = _log_uncaught_exception

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPixmap, QPainter, QColor, QFont, QLinearGradient, QIcon
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QLabel,
                             QProgressBar, QMessageBox)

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

    def set_progress(self, value, message, process_events=True):
        """process_events=False 供「從 camera_status_changed 訊號回來」的
        路徑使用。那個訊號是 open_camera() 執行到一半同步發出的，若在這裡
        再 processEvents() 就會在相機初始化中途開出巢狀事件迴圈，把排隊中
        的使用者點擊（例如「中斷連線」）插進來釋放掉 self.cam，讓
        open_camera() 後半段對著已釋放的相機繼續操作。那條路徑本來也不需要
        自己 processEvents——scan_cameras()/open_camera() 內部已經有了。"""
        _startup_timeline.append((time.perf_counter() - _T0, message))
        self.progress.setValue(value)
        self.status_label.setText(message)
        if process_events:
            QApplication.processEvents()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    # 這是造成「整支程式跑一跑自己關掉」的關鍵之一：Qt 預設
    # quitOnLastWindowClosed=True，會把「啟動畫面」這種 Qt.SplashScreen
    # 類型的視窗也算進「視窗數」——一旦相機都連完、啟動畫面 close()，
    # Qt 認定的可見視窗數量在某個時間點降到 0（即使主視窗其實還開著、
    # 只是還沒被計入或時序上剛好交錯），就會自動觸發 app 結束。改成
    # 手動控制：只有真正關閉主視窗時才結束整個 App。
    app.setQuitOnLastWindowClosed(False)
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

    def fatal(stage, exc_text):
        """啟動流程中的致命錯誤。PyQt5 對 slot（這裡就是 QTimer 回呼）內
        未攔截的例外，是印完 traceback 後直接中止行程——用 pythonw.exe 從
        桌面捷徑啟動時沒有主控台，使用者只會看到啟動畫面無聲消失，完全
        不知道發生了什麼事（正是這個版本要根治的症狀）。這裡攔下來，寫進
        log 並明確跳一個錯誤對話框，再結束。"""
        try:
            logging.critical(f"[launcher] {stage}失敗:\n{exc_text}")
        except Exception:
            pass
        try:
            splash.close()
        except Exception:
            pass
        QMessageBox.critical(None, f"{APP_TITLE} 啟動失敗",
                             f"{stage}時發生錯誤，程式無法啟動。\n"
                             f"詳細訊息已寫入 camera_debug.log。\n\n"
                             f"{exc_text[-1200:]}")
        app.quit()

    def step_import():
        try:
            splash.set_progress(20, "載入影像處理模組（OpenCV）…")
            import cv2  # noqa: F401
            splash.set_progress(40, "載入圖表模組（matplotlib）…")
            import matplotlib  # noqa: F401
            # scikit-learn 只有 wbc_curve_editor.py 會用到，主程式不需要，
            # 不在這裡預先載入（實測可省 0.5~1.5 秒）。
            splash.set_progress(60, "載入分析模組（NumPy / SciPy）…")
            import numpy, scipy  # noqa: F401
            # 主程式在建立 NTU 曲線時才 import scipy.interpolate（冷啟動
            # 實測可達 1.8 秒），放在這裡先載入，耗時紀錄才會算在「載入
            # 模組」而不是被誤算成「建立使用者介面」。
            import scipy.interpolate  # noqa: F401
            splash.set_progress(80, "載入主程式…")
            import single_cam_analysis
            state["module"] = single_cam_analysis
            QTimer.singleShot(50, step_build_window)
        except Exception:
            fatal("載入模組", traceback.format_exc())

    def step_build_window():
        try:
            splash.set_progress(90, "建立使用者介面…")
            module = state["module"]
            window = module.MainWindow()
            _startup_timeline.append((time.perf_counter() - _T0, "MainWindow() 建立完成"))
            state["window"] = window
            # 上面關掉了 quitOnLastWindowClosed，改成明確控制：真正關閉主視窗
            # （使用者按右上角 X）時才結束整個 App。WA_DeleteOnClose 讓
            # close() 觸發實際的 C++ 物件銷毀（destroyed 訊號），藉此收尾。
            window.setAttribute(Qt.WA_DeleteOnClose)
            window.destroyed.connect(app.quit)
            # 視窗本身這時就可以顯示了（建立 UI 不需要等相機連線）。相機連線
            # 是否成功不影響介面能不能開啟，兩者分開處理。三站並排需要寬一點
            # 的畫面，直接放到最大。
            window.showMaximized()
            _startup_timeline.append((time.perf_counter() - _T0, "主視窗 show() 完成"))
            # 必須在回到事件迴圈「之前」就訂閱各站的連線狀態：各站的
            # auto_connect 計時器（300ms 起跳）在建立介面期間早就到期了，
            # 一回到事件迴圈就會先執行。若這裡再用 singleShot 延後訂閱，
            # 很快完成的站（例如沒接相機、0.2 秒就失敗）會在訂閱前就送出
            # 終局狀態，載入畫面收不到，只能白等 20 秒逾時。
            step_wait_cameras()
        except Exception:
            fatal("建立使用者介面", traceback.format_exc())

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
            splash.set_progress(min(pct, 99),
                                f"正在連接相機… {desc}" if desc else "正在連接相機…",
                                process_events=False)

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
            # 一定要斷開訊號：這個 handler 若留著，之後每一次連線（含使用者
            # 手動按「連線選定相機」）open_camera() 發出的 camera_status_changed
            # 都還是會跑進來更新一個早就關掉的載入畫面。載入畫面的任務到此
            # 為止，不該再跟著主程式的正常操作跑。
            for st in stations:
                try:
                    st.camera_status_changed.disconnect(on_status)
                except (TypeError, RuntimeError):
                    # 已經斷開、或 C++ 物件已銷毀，都不影響收尾。
                    pass
            splash.set_progress(100, "完成")
            splash.close()
            # logging 是在 import single_cam_analysis 時才設定好的（寫入
            # camera_debug.log），所以前面的階段先記在清單裡，到這裡一次寫出。
            logging.info("[launcher] 啟動耗時：\n" + "\n".join(
                f"  {t:6.2f}s  {msg}" for t, msg in _startup_timeline))

        refresh_splash_text()
        if not stations:
            finish()
        else:
            # 安全逾時：相機連線最多等 20 秒（涵蓋 3 站依序開啟 + 讀取
            # 重試），逾時就不再等，讓使用者直接進主畫面手動處理。
            QTimer.singleShot(20000, finish)

    QTimer.singleShot(80, step_import)

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
