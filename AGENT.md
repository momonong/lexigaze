# 🤖 LexiGaze: Developer Rules & AI Agent Guidelines

This document defines guidelines, design principles, and coding standards for all AI agents and developers working on the **LexiGaze** repository.

---

## 研究文件與產品方向

實驗結果與資料來源統一從[實驗成果與分析總覽](REPORT.md)查找。採用結果時要帶上資料集、切分、評分單位、分母與原始來源。2026-12-03 下午的跨行分析、逐區段時間視窗、碩論草稿與收據見[開發摘要](AFTERNOON_SUMMARY.md)。較早的模型訓練、文字消融與題庫審查見[夜間實驗報告](OVERNIGHT_EXPERIMENT_REPORT_20261203.md)。

LexiGaze 研究如何在英語閱讀任務中結合作答、信心、複習偏好及品質合格的眼動證據。系統能產生描述性閱讀紀錄。以個人資料預測下一次作答、選擇何時提示，以及提示能否改善學習，分別需要對應的驗證。[可攜閱讀工作區](docs/CHI/2026-09-07-reading-learner-profile-core-v1.md)

---

## 🏛️ System Architecture Overview

LexiGaze is divided into four main subsystems:
1. **Perception Module (`core/unigaze_personalization/`)**: Captures video frames via webcam, runs MediaPipe face mesh and landmark preprocessing, passes normalized face crops to the UniGaze-B16 ViT neural net, and fits polynomial calibration models to correct systematic eye-tracking offsets.
2. **Cognition Module (`core/cognition/`)**: Computes word-level linguistic complexity metrics (surprisal, contextual entropy, zipf frequency) to determine text difficulty.
3. **Fusion & Orchestrator (`scripts/`)**: Integrates raw gaze dwell duration and cognitive load weights using math fusion models (RRF, Bayesian Integration, etc.) to yield a final Reading Difficulty Score (RDS).
4. **Web UI & Server (`web/`)**: Renders the document reading dashboard (word layout mapping and highlight overlay) and handles calibration recording and automated post-calibration training.

---

## ⚙️ Coding Standards & Constraints

### 1. Unified Modular Packages
Do NOT use legacy path-injection hacks inside Python files. All modules must be imported natively using the consolidated package layouts:
* Core logic and submodules (gaze calculation, deep learning preprocessing, NLP pipelines) are imported from the `core` package.
* Flask routes and web application elements are imported from the `web` package.

### 2. Relative API Routes
All API endpoints inside HTML or Javascript files under `web/` must use relative paths (e.g., `/api/gaze/predict`). This allows the frontend to run seamlessly through public `ngrok` tunnels without domain rewrites.

### 3. Unicode & Console Printing
* Always launch Python scripts containing non-ASCII print outputs using the UTF-8 flag:
  ```bash
  python -X utf8 run.py
  ```
* Always open project text files with explicit UTF-8 encoding:
  ```python
  with open(filepath, 'w', encoding='utf-8') as f:
  ```

### 4. Running Backend Headlessly
Ensure OpenCV face extraction processes do not rely on X11 display environments, using `opencv-python-headless` for server tasks.

---

## 閱讀行為與作答紀錄

研究介面的舊版 Cognitive Inspector 會摘要停留、回看與詞頻等觀測，並可產生 Markdown 報告。閱讀能力、注意力、疲勞、英語程度或 CEFR 等名稱是歷史介面中的啟發式標籤，其測量效度尚待建立。引用報告時應回到可觀測的事件、時間與資料品質。

本機閱讀工作區保存閱讀完成時間、鎖定的選項、後續信心與自選複習。解讀時應區分不知道、缺答與未提供自評，並保留答案出現前後的時間順序。[資料意義與版本紀錄](docs/CHI/2026-09-07-reading-learner-profile-core-v1.md)
