# LexiGaze: Multimodal Eye-Gaze & Cognitive Load Integration Platform

**agy 與團隊成員查閱研究時，先讀[實驗成果與分析總覽](REPORT.md)。** 目前進度、跨行定位瓶頸、逐區段防洩漏驗證與碩論草稿見 [12 月 3 日下午的開發摘要](AFTERNOON_SUMMARY.md)。同日的 WebEye 校正、閱讀時間消融與題庫審查見[夜間實驗報告](OVERNIGHT_EXPERIMENT_REPORT_20261203.md)。

LexiGaze 是英語閱讀研究原型。眼動研究介面把 webcam 座標、詞框與文字特徵對齊，用來檢查閱讀定位及其誤差。另一個本機閱讀工作區讓讀者鎖定作答、記錄信心、選擇複習項目，並可匯出與重開 JSON 紀錄。[閱讀工作區與分版本驗收](docs/CHI/2026-09-07-reading-learner-profile-core-v1.md)

---

## 🚀 Key Features

* **Gaze Tracking & Personalization**: Real-time webcam gaze prediction using MediaPipe and UniGaze-B16, with a calibration grid and a person-specific regression model.
* **Cognitive Load Analysis**: NLP analysis utilizing GPT-2 (English) and BERT (Chinese) to calculate word surprisal, contextual entropy, lexical frequency, and syntactic complexity.
* **Multimodal Data Fusion**: Joint algorithms (Linear, Multiplicative, Attention-Gated, Sigmoid, Bayesian, and Reciprocal Rank Fusion) that combine gaze attention and cognitive features into a unified **Reading Difficulty Score (RDS)**.
* **Reading observations**: The research interface summarizes dwell and regression patterns. The learner workspace records answers and reflections. Personal proficiency, fatigue, and learning effects still require independent validation.

---

## 📂 Project Structure & Module Ownership

The project is structured into three main research modules and an integration hub:

```
lexigaze/
├── core/                           # 🧠 CORE BUSINESS LOGIC CONTAINER
│   ├── cognition/                  # NLP cognitive pipeline and pre-trained weights
│   ├── cognitive_inspector/        # Diagnostic analyzer and Markdown report generator
│   ├── gaze_core/                  # Gaze prediction filters, training, and registries
│   └── unigaze_personalization/    # MediaPipe preprocessing, datasets, and ONNX models
│
├── web/                            # 🌐 THE MAIN FLASK WEB APPLICATION PACKAGE
│   ├── routes/                     # Blueprints (cognitive, gaze, demo, fusion, inspector)
│   ├── static/                     # Frontend scripts (mapping.js, gaze_integration.js) and styles
│   └── templates/                  # HTML views (word_track.html, gaze_page.html)
│
├── scripts/                        # 🧪 BENCHMARKS & EXPERIMENTAL UTILITIES
│   ├── fusion/                     # Offline data fusion orchestrator
│   ├── geco/                       # NeurIPS gaze correction and Viterbi decoding benchmark
│   ├── inspect_performance_demo.py  # Sandboxed comparative dashboard for system metrics
│   └── experiment_fusion.py        # Compares fusion methods on GECO human eye-tracking data
│
├── data/                           # Document coordinate layouts and calibration databases
├── output/                         # Auto-generated experiment plots and evaluation reports
└── docs/                           # 📄 SYSTEM DOCUMENTATION & ARCHIVE
```

---

## 📖 Documentation Sitemap

研究現況、系統設計與操作分別由下列文件維護。

| Document | Purpose | Key Contents |
| :--- | :--- | :--- |
| [實驗成果與分析總覽](REPORT.md) | 研究現況 | OZ、WebEye、自有校正、GECO、跨語料文字模型、融合、題庫與閱讀紀錄。 |
| [系統總覽](PROJECT_OVERVIEW.md) · [架構](ARCHITECTURE.md) | Technical architecture | Subsystems, pipelines, file and API schemas. |
| [作品說明](docs/portfolio.md) | 專案簡介 | 適合第一次了解系統的人。 |
| [操作與測試](INSTRUCTION.md) · [分散式設定](INSTRUCTION_DATA.md) | Operations | Local setup, reading workflow, Ubuntu server and Windows client. |
| [開發規則](AGENT.md) · [Git 協作](CONTRIBUTING.md) | Development | Coding standards, branch names and contributions. |

---

## ⚡ Quick Start

For detailed requirements and alternative installations, see the [operations guide](INSTRUCTION.md).

### 1. Fast Setup with uv
```bash
# Sync dependency environment
uv sync

# Download spaCy English model for NLP pipeline
.venv/bin/python -m spacy download en_core_web_sm
```

### 2. Configure Environment
Create a `.env` file in the project root:
```env
# Optional: Path where Hugging Face weights are cached (defaults to ~/.cache/huggingface)
# HF_HOME="/home/ubuntu/.cache/huggingface"

GEMINI_API_KEY=your_gemini_api_key_here
MODEL_NAME="gemma-4-26b-a4b-it"
```

### 3. Run the Server
Launch the Flask backend:
```bash
# Use the UTF-8 flag to avoid console printing crashes
.venv/bin/python -X utf8 run.py
```
Open **`http://localhost:8080`** in your browser.
