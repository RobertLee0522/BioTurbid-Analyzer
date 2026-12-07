# 🧬 BioTurbid Analyzer 

> **基於計算機視覺的即時濁度分析與感染程度分級系統**

[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📖 專案簡介

BioTurbid Analyzer 是一款整合了即時影像處理與數據分析的專業工具。它專為監測樣本的濁度與感染情況而設計，能透過普通攝影機擷取影像特徵，並將其與 **NTU 濁度標準** 進行自動化比對。

本系統能精準識別樣本的 **無感染 (No Infection)**、**輕度 (Mild)** 與 **重度 (Severe)** 狀況，並提供完整的數據圖表與報告。

---

## ✨ 核心功能

*   **🔍 智能 ROI 選擇**：支援手動框選觀測區域 (Include) 與排除雜訊區域 (Exclude)。
*   **📊 即時數據監控**：即時顯示並繪製 Intensity, RGB, HLS 等關鍵光學指標。
*   **📈 NTU 標準曲線對比**：內建標準儲存庫，支援三次樣條插值比對量測值。
*   **⚖️ 自定義權重分析**：可針對不同實驗環境，調整各指標對預測結果的權重。
*   **🔴 分級警報系統**：色彩直觀顯示判定結果（綠色/黃色/紅色）。
*   **💾 自動紀錄**：量測數據逐筆寫入 `.csv`，結束時產生平均值 `_summary.txt`，並可依設定同時儲存截圖。
*   **🖥 三站同時監測**：最多 3 台相機並排顯示，各站獨立設定、記錄，也可一鍵同時儲存／記錄。

---

## 🛠 系統需求

在開始之前，請確保您的環境已安裝以下組件：

*   Python 3.8+
*   USB 攝影機 或 支援 OpenCV 的取像設備

---

## 🚀 快速開始

### 1. 安裝依賴項目

```bash
pip install -r requirements.txt
```

### 2. 執行程式

```bash
python launcher.py
```

`launcher.py` 會先顯示啟動畫面，載入模組並等待各站相機連線完成後再進入主視窗（主視窗預設最大化）。也可以直接執行 `python single_cam_analysis.py`，略過啟動畫面。

Windows 桌面捷徑可用 `<venv>\Scripts\pythonw.exe launcher.py` 啟動（不顯示主控台視窗）。

---

## 📂 專案結構

*   `launcher.py`：啟動器，顯示啟動畫面並載入主程式。
*   `single_cam_analysis.py`：主程式與 PyQt5 GUI 介面（3 站並排）。
*   `NTUstandard.py`：核心運算邏輯、標準資料庫 (`STANDARD_DB`) 與比對演算法。
*   `wbc_curve_editor.py`：WBC 標準曲線互動編輯器，讀取量測資料夾、刪除離群點後匯出 `STANDARD_DB`。資料夾可用 `python wbc_curve_editor.py <量測資料夾>` 指定，沒指定時會跳出視窗選擇，並記在本機的 `data_dir.json`。
*   `generate_standard_db.py`：命令列工具，從量測資料夾的 `_summary.txt` 產生 `STANDARD_DB`：`python generate_standard_db.py <量測資料夾>`。
*   `default_station1.json` ~ `default_station3.json`：各站的參數存檔（曝光、白平衡、FPS、ROI、權重、儲存路徑等），檔名前綴改完會自動寫入，其他參數按「💾 參數保留」時寫入。
*   `default.json`：舊版單站設定檔（3 站版改用上面各站的設定檔）。
*   `raw_points.json`：`wbc_curve_editor.py` 的資料快取。
*   `assets/`：程式圖示 `app_icon.ico` 與產生圖示的 `make_icon.py`。
*   `result/`：(自動產生) 記錄資料預設存放位置，依站台分為 `station1/`～`station3/` 子資料夾；「一鍵儲存」的畫面則存到 `snapshots/`。
*   `camera_debug.log`：(自動產生) 相機連線與啟動耗時紀錄，排查問題用。

---

## 🖥 介面概覽

主視窗分成兩個分頁，底部狀態列則放三站共用的操作：

1.  **📷 即時監看**：三站並排，每站一欄，顯示連線狀態、即時畫面、曝光／白平衡調整，光強與預測 WBC，最下方是可直接修改的檔名前綴（改完自動保存，記錄中為唯讀）。在畫面上拖曳可框選 ROI。
2.  **⚙ 各站設定**：點各站右上角的「⚙ 設定」開啟，包含相機連線與解析度、即時影像統計、目標 FPS、NTU 比對標準、ROI 設定與數值記錄（儲存路徑、截圖）。
3.  **📈 分析圖表**：
    *   **NTU 總覽（3站同步）**：三站的 NTU 標準曲線與即時量測點並排比較。
    *   **站台 1～3**：每站各有「綜合預測分析」（自訂權重）、「單一 NTU 曲線」與「即時折線圖」。
4.  **狀態列**：「📸 一鍵儲存（3站）」、「▶ 全部開始記錄」、儲存位置與「📂 開啟資料夾」，以及 CPU / RAM 使用率。

### 截圖

> 以下截圖是在未連接相機的環境下擷取，所以影像區顯示「自動連線失敗」，圖表上也沒有即時量測點。

**即時監看（3站並排）**

![即時監看（3站並排）](screenshots/1_live_monitor_3stations.png)

**站台設定**

<img src="screenshots/4_station_settings.png" alt="站台設定" width="360">

**NTU 總覽（3站同步）**

![NTU 總覽（3站同步）](screenshots/2_ntu_overview.png)

**站台 1 綜合預測分析**

![站台 1 綜合預測分析](screenshots/3_station1_charts.png)

---
