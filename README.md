# 🧬 BioTurbid Analyzer 

> **基於計算機視覺的即時濁度分析與感染程度分級系統**

[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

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
*   **💾 自動紀錄與紀錄**：支援將量測數據與平均值導出為 `.txt` 檔案。

---

## 🛠 系統需求

在開始之前，請確保您的環境已安裝以下組件：

*   Python 3.8+
*   USB 攝影機 或 支援 OpenCV 的取像設備

---

## 🚀 快速開始

### 1. 安裝依賴項目

```bash
pip install numpy opencv-python PyQt5 matplotlib scipy psutil
```

### 2. 執行程式

```bash
python single_cam_analysis.py
```

---

## 📂 專案結構

*   `single_cam_analysis.py`：主程式與 PyQt5 GUI 介面。
*   `NTUstandard.py`：核心運算邏輯、標準資料庫與比對演算法。
*   `default.json`：系統配置與 ROI 設定存檔。
*   `result/`：(自動產生) 用於存放數據報告與分析日誌。

---

## 🖥 介面概覽

1.  **取像控制區**：啟動相機、調整解析度與曝光。
2.  **儀表板**：顯示當前各頻道之平均數值。
3.  **趨勢圖 (Real-time Chart)**：監控數值變動趨勢。
4.  **曲線分析 (NTU Curve)**：觀察量測點在標準曲線上的位置。
5.  **綜合預測**：自定義權重的進階分析功能。

### 截圖（3 站版）

**即時監看**：三站並排，各站有獨立的影像、曝光／白平衡調整，以及光強與預測 WBC 讀數；底部狀態列提供「一鍵儲存（3站）」與「全部開始記錄」。

![即時監看（3站並排）](screenshots/1_live_monitor_3stations.png)

**NTU 總覽（3站同步）**：同時檢視三站的 NTU 標準曲線與即時量測點。

![NTU 總覽（3站同步）](screenshots/2_ntu_overview.png)

**各站分析圖表**：每站各有「綜合預測分析」、「單一 NTU 曲線」與「即時折線圖」分頁（下圖為站台 1 的綜合預測分析）。

![站台 1 綜合預測分析](screenshots/3_station1_charts.png)

> 截圖是在未連接相機的環境下擷取，所以影像區顯示「自動連線失敗」，圖表上也沒有即時量測點。

---
